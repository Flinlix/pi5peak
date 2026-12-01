#!/usr/bin/env python3
"""pi5peak web UI: the browser simulates the devices (standard library only).

The browser is the microphone (getUserMedia, 16 kHz int16 to the pipeline), the push-to-talk
button (hold the button or the space bar) and the loudspeaker (the reply's 24 kHz PCM, played
as it arrives). The server runs the pipeline through the public package (python/pi5peak) with
no devices configured, so the daemon and the engines are the same as on the device.

    python3 webui/server.py                 # http://localhost:8080 (a microphone works on localhost)
    python3 webui/server.py --tls           # https on all interfaces (self-signed certificate)

A browser allows the microphone only on https or localhost. Served beyond localhost (--tls or
--host), the page asks for an access key: the address the server prints carries it (?key=...).

Browser <-> server, one WebSocket (/ws):
  text frames, JSON: browser -> {"type": "press" | "release" | "voice" (voice) | "begin"
                     (system_prompt) | "mode" (mode: "push_to_talk" or "vad") | "wake_word"
                     (wake_word)};
                     server -> the adapter's events (partial, final, sentence, tool_call, turn,
                     voice, error, ...) and {"type": "state", ...} on connect
  binary frames:     browser -> microphone, 16 kHz mono s16le;
                     server -> reply audio, 24 kHz mono s16le
Every browser streams its microphone all the time, but only the browser that holds the button
feeds the utterance (with its own 300 ms before the press); the others' audio is dropped.
Hands-free (mode "vad"): the browser that switched it on feeds the daemon all the time and the
daemon's VAD starts and ends each turn; a press from any browser interrupts the reply.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import http.server
import io
import ipaddress
import json
import os
import queue
import secrets
import signal
import socket
import socketserver
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "python"))
from pi5peak import Event, Pi5peak, Voice  # noqa: E402

# the prompt with which Gemma E2B calls its tools (decision 0003: "in ganzen Sätzen" keeps it from calling);
# without "kurz" for longer answers, and why no sentence tells it to call them: decision 0039
DEFAULT_SYSTEM = "Du bist ein freundlicher Sprachassistent. Antworte auf Deutsch, ohne Aufzählungen, Markdown oder Emojis."
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX_SYSTEM_PROMPT = 4000   # characters
MAX_WAKE_WORD = 200
MAX_MESSAGE = 1 << 20   # a whole WebSocket message: the browser sends 80 ms of audio or a short JSON
MIC_RATE = 32000        # bytes per second of 16 kHz s16le
PREROLL = 300 * MIC_RATE // 1000   # the audio before a press that starts the utterance (the daemon's preroll_ms)
MIC_SLACK_S = 2.0       # how far a browser's audio may run ahead of real time (a network stall caught up)
CACHE = os.path.expanduser("~/.cache/pi5peak-webui")   # the certificate and the access key
MIN_KEY = 16            # characters: a stored key shorter than this (an empty file) is not a key
HEAD_BYTES = 32768      # a request's line and headers together
WAITING, WAITING_EACH = 64, 16   # connections without a checked key: in all, and from one address
LOST_S = 20             # a browser that answers nothing for this long has gone (its network was cut)
REQUEST_S = 30.0        # a connection's time to send its request and pass the key check


# ---------------------------------------------------------------- WebSocket (RFC 6455, server side)

class WebSocket:
    def __init__(self, rfile: io.BufferedIOBase, sock: socket.socket) -> None:
        self.rfile, self.sock = rfile, sock
        self.out: queue.Queue[bytes | None] = queue.Queue(maxsize=2000)   # a slow browser is dropped, it never stalls the pipeline
        self.alive = True
        self.writer = threading.Thread(target=self._writer, daemon=True)
        self.writer.start()

    def _frame(self, opcode: int, payload: bytes) -> bytes:
        n = len(payload)
        if n < 126:
            head = struct.pack("!BB", 0x80 | opcode, n)
        elif n < 65536:
            head = struct.pack("!BBH", 0x80 | opcode, 126, n)
        else:
            head = struct.pack("!BBQ", 0x80 | opcode, 127, n)
        return head + payload

    def send(self, obj: dict[str, Any]) -> None:
        self._put(self._frame(0x1, json.dumps(obj, ensure_ascii=False).encode("utf-8", "replace")))

    def send_binary(self, data: bytes) -> None:
        self._put(self._frame(0x2, data))

    def _put(self, frame: bytes) -> None:
        if not self.alive:
            return
        try:
            self.out.put_nowait(frame)
        except queue.Full:
            self.abort()

    def abort(self) -> None:
        """End the connection now, so that its reader ends too and the browser connects again."""
        self.close()
        try:   # the plain socket's shutdown, also under TLS
            socket.socket.shutdown(self.sock, socket.SHUT_RDWR)
        except OSError:
            pass

    def _writer(self) -> None:
        while self.alive:
            f = self.out.get()
            if f is None:
                break
            try:
                self.sock.sendall(f)
            except OSError:
                break
        self.alive = False

    def close(self) -> None:
        if self.alive:
            self.alive = False
            try:
                self.out.put_nowait(None)
            except queue.Full:
                pass

    def _read(self, n: int) -> bytes:
        b = self.rfile.read(n)
        if len(b) < n:
            raise EOFError
        return b

    def recv(self) -> tuple[int, bytes] | None:
        """(opcode, payload) of the next whole message: 1 text, 2 binary; None at the end."""
        msg, op = bytearray(), 0
        try:
            while True:
                b0, b1 = self._read(2)
                fin, opcode, masked, n = b0 & 0x80, b0 & 0x0F, b1 & 0x80, b1 & 0x7F
                if n == 126:
                    n = struct.unpack("!H", self._read(2))[0]
                elif n == 127:
                    n = struct.unpack("!Q", self._read(8))[0]
                if not masked:   # a client masks every frame (RFC 6455 5.1)
                    self._fail(1002)
                    return None
                if opcode & 0x8 and (n > 125 or not fin):
                    # a control frame is whole and at most 125 bytes (RFC 6455 5.5): each ping is
                    # answered with a pong of its size, so a big one would fill the send queue
                    self._fail(1002)
                    return None
                if len(msg) + n > MAX_MESSAGE:   # the whole message, also across continuation frames
                    self._fail(1009)
                    return None
                mask = self._read(4)
                # unmasked as one big integer: a loop over the bytes would hold the GIL for seconds
                data = (int.from_bytes(self._read(n)) ^ int.from_bytes((mask * (n // 4 + 1))[:n])).to_bytes(n)
                if opcode == 0x8:
                    return None
                if opcode == 0x9:
                    self._put(self._frame(0xA, data))
                    continue
                if opcode == 0xA:
                    continue
                if opcode != 0:
                    op = opcode
                msg += data
                if fin:
                    return op, bytes(msg)
        except (EOFError, OSError, ValueError):
            return None

    def _fail(self, code: int) -> None:
        """Close with this status code (1002 protocol error, 1009 too big)."""
        self._put(self._frame(0x8, struct.pack("!H", code)))
        self.close()


# ---------------------------------------------------------------- the simulated device

class Device:
    """The pipeline and the browsers attached to it (each one sees and controls the same device)."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.clients: set[WebSocket] = set()
        self.lock = threading.Lock()
        # one command at a time, with what it changes here and what it sends to the daemon (or two
        # browsers' commands reach it in another order than they were decided in). Never taken by
        # the event reader, which a send may have to wait for; self.lock is taken inside it
        self.commands = threading.RLock()
        self.turn_open = False      # a turn began and has not ended
        self.stale_turn = False     # and belongs to the conversation before the last "begin"
        self.holder: WebSocket | None = None   # the browser that holds the button
        self.preroll: dict[WebSocket, bytearray] = {}   # each browser's last PREROLL bytes while not holding
        self.t_press, self.taken = 0.0, 0   # the holder's press and the audio taken since
        self.hands_free: WebSocket | None = None   # hands-free: the browser whose microphone feeds the daemon
        self.t_hf, self.hf_taken = 0.0, 0
        self.system_prompt = args.system or DEFAULT_SYSTEM
        self.wake_word: str = args.wake_word   # as the daemon last confirmed it
        self.history: list[Event] = []   # events of the current conversation, replayed to a browser that connects
        self.v = Pi5peak({"system_prompt": self.system_prompt, "voice": args.voice,
                         "max_reply_tokens": args.max_tokens, "wake_word": args.wake_word}, tool_policy="registry", log=print)
        self._tools()
        self.v.on("*", self._event)

    def _tools(self) -> None:
        v = self.v

        @v.tool
        def get_time() -> str:
            "Gibt die aktuelle Uhrzeit zurück (Stunden:Minuten)."
            return time.strftime("%H:%M")

        @v.tool
        def get_date() -> str:
            "Gibt das heutige Datum und den Wochentag zurück."
            days = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]
            return f"{days[time.localtime().tm_wday]}, {time.strftime('%d.%m.%Y')}"

    def start(self) -> None:
        t0 = time.time()
        self.v.open()
        print(f"pi5peak ready after {time.time() - t0:.1f} s")

    # pipeline -> browsers
    def _event(self, ev: Event) -> None:
        t = ev.get("type")
        if t == "audio_out":
            pcm = base64.b64decode(ev["pcm"])
            for c in self._clients():
                c.send_binary(pcm)
            return
        ev = dict(ev)
        if t in ("press", "release") and ev.get("source") == "vad":   # a hands-free turn began or ended
            with self.lock:
                self.turn_open = True
            self._broadcast({"type": "button", "pressed": t == "press"})
            return
        if t == "mode":   # set_mode sends each browser its own, with whether it is the microphone
            return
        if t == "voice":
            ev = {"type": "voice", "voice": self._voice_info(self.v.voice or {})}
        if t == "wake_word":
            self.wake_word = ev["wake_word"]
        # the history and the browsers that get the event change together: one that connects now
        # (join) has it either way, and only once
        with self.lock:
            if t in ("partial", "final", "sentence", "tool_call"):
                self.turn_open = True
            if self.stale_turn and t in ("partial", "final", "sentence", "tool_call", "turn"):
                if t != "turn":
                    return   # the turn that was open at "begin" is not shown in the new conversation
                ev = {"type": "stale_turn"}   # the browsers only stop waiting for it
            elif t == "turn" and ev["stop"] == "no_wake_word":   # talk not meant for the assistant is not kept
                for i in range(len(self.history) - 1, -1, -1):
                    if self.history[i]["type"] == "final":
                        del self.history[i]
                        break
            elif t in ("final", "sentence", "tool_call", "turn", "error"):
                self.history.append(ev)
                del self.history[:-200]
            if t == "turn":
                self.turn_open = self.stale_turn = False
            for c in self.clients:
                c.send(ev)   # (it only queues)

    def _clients(self) -> list[WebSocket]:
        with self.lock:
            return list(self.clients)

    @staticmethod
    def _voice_info(v: Voice) -> dict[str, Any]:
        return {k: v.get(k) for k in ("name", "voice_id", "language", "locale", "gender", "age", "description")}

    def join(self, ws: WebSocket) -> None:
        """A browser connected: it gets the state, and from then on every event."""
        voices = [self._voice_info(x) for x in self.v.voices()]
        with self.lock:
            hf = self.hands_free
            ws.send({"type": "state", "voices": voices, "voice": self._voice_info(self.v.voice or {}),
                     "system_prompt": self.system_prompt, "wake_word": self.wake_word,
                     "pressed": self.holder is not None, "history": self.history,
                     "mode": "vad" if hf is not None else "push_to_talk", "mode_mine": hf is ws})
            self.clients.add(ws)

    # browsers -> pipeline
    def press(self, ws: WebSocket) -> None:
        with self.commands:
            with self.lock:
                hf = self.hands_free is not None
                if not hf:
                    if self.holder is not None:   # another browser holds it: one speaker per utterance
                        return
                    self.holder, self.t_press, self.taken = ws, time.monotonic(), 0
                    pre = bytes(self.preroll.pop(ws, b""))
                self.turn_open = True
            try:
                self.v.press()   # hands-free: it interrupts the reply; the daemon's VAD ends the turn
                if not hf and pre:   # the daemon got no audio since the last release, so this is its pre-roll
                    self.v.send_audio(pre)
            except Exception:   # not pressed (the daemon has ended): the button is not held
                with self.lock:
                    if not hf:
                        self.holder = None
                raise
            self._broadcast({"type": "button", "pressed": True})

    def release(self, ws: WebSocket) -> None:
        with self.commands:
            with self.lock:
                if ws is not self.holder:
                    return
                self.holder = None
            self.v.release()
            self._broadcast({"type": "button", "pressed": False})

    def leave(self, ws: WebSocket) -> None:
        with self.commands:
            with self.lock:
                self.clients.discard(ws)
                self.preroll.pop(ws, None)
                hf = self.hands_free is ws
            try:
                self.release(ws)   # if this browser held the button, nobody else can let it go
            finally:
                if hf:   # its microphone fed the hands-free mode
                    self.set_mode(ws, "push_to_talk")

    def set_mode(self, ws: WebSocket, mode: Any) -> None:
        if mode not in ("push_to_talk", "vad"):
            ws.send({"type": "error", "message": f"mode must be 'push_to_talk' or 'vad', not {mode!r}"})
            return
        with self.commands:
            with self.lock:
                if mode == "vad":
                    if self.hands_free is not None and self.hands_free is not ws:
                        ws.send({"type": "error", "message": "another browser is hands-free"})
                        return
                    if self.holder is not None:
                        ws.send({"type": "error", "message": "the button is held: let go first"})
                        return
                    self.hands_free, self.t_hf, self.hf_taken = ws, time.monotonic(), 0
                else:
                    self.hands_free = None
                owner = self.hands_free
            self.v.set_mode(mode)
            for c in self._clients():
                c.send({"type": "mode", "mode": mode, "mine": c is owner})

    def _broadcast(self, ev: dict[str, Any]) -> None:
        for c in self._clients():
            c.send(ev)

    def mic(self, ws: WebSocket, pcm: bytes) -> None:
        with self.lock:
            if ws is self.hands_free:
                # no faster than real time, as below
                if self.hf_taken + len(pcm) > (time.monotonic() - self.t_hf + MIC_SLACK_S) * MIC_RATE:
                    return
                self.hf_taken += len(pcm)
                hf = True
            else:
                hf = False
        if hf:
            self.v.send_audio(pcm)
            return
        with self.lock:
            if ws is not self.holder:
                # kept as this browser's pre-roll; another browser's microphone never reaches the
                # utterance (two rooms interleaved, or a room recorded by someone else's press)
                buf = self.preroll.setdefault(ws, bytearray())
                buf += pcm
                del buf[:-PREROLL]
                return
            # no faster than real time: the daemon buffers what it is sent while the button is held
            if self.taken + len(pcm) > (time.monotonic() - self.t_press + MIC_SLACK_S) * MIC_RATE:
                return
            self.taken += len(pcm)
        self.v.send_audio(pcm)

    def handle(self, ws: WebSocket, op: int, data: bytes) -> None:
        if op == 2:
            self.mic(ws, data)
            return
        m = json.loads(data)
        t = m.get("type")
        if t == "press":
            self.press(ws)
        elif t == "release":
            self.release(ws)
        elif t == "mode":
            self.set_mode(ws, m.get("mode"))
        elif t == "wake_word":
            word = m.get("wake_word")
            if not isinstance(word, str) or len(word) > MAX_WAKE_WORD:
                ws.send({"type": "error", "message": f"the wake word is limited to {MAX_WAKE_WORD} characters"})
                return
            self.v.set_wake_word(word)   # its event goes to every browser
        elif t == "voice":
            # catalog voices only: a path from a browser would let it probe and open any file
            want = str(m.get("voice", ""))
            hit = [x for x in self.v.voices() if want == x.get("voice_id") or want.lower() == str(x.get("name", "")).lower()]
            if not hit:
                ws.send({"type": "error", "message": f"no voice {want!r} in the catalog"})
                return
            try:
                self.v.set_voice(hit[0]["voice_id"])
            except (KeyError, FileNotFoundError) as e:
                ws.send({"type": "error", "message": str(e)})
        elif t == "begin":
            prompt = m.get("system_prompt") or DEFAULT_SYSTEM
            if not isinstance(prompt, str) or len(prompt) > MAX_SYSTEM_PROMPT:
                # each new prompt costs a prefill and a KV snapshot on disk: keep it to a prompt's size
                ws.send({"type": "error", "message": f"the system prompt is limited to {MAX_SYSTEM_PROMPT} characters"})
                return
            with self.commands:
                self.v.new_conversation(prompt)   # raises for text that cannot be sent, before it is kept
                with self.lock:
                    self.system_prompt = prompt
                    self.history.clear()
                    self.stale_turn = self.turn_open   # the daemon begins anew once that turn has ended
                self._broadcast({"type": "begin", "system_prompt": prompt})


# ---------------------------------------------------------------- HTTP

def _loopback(host: str | None) -> bool:
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def make_handler(dev: Device, key: str | None, tls: bool) -> type[http.server.BaseHTTPRequestHandler]:
    """key: the access key a browser must show (None when served on localhost only)."""
    cookie_name = "pi5peak_key"

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _key_ok(self, query: dict[str, list[str]]) -> bool:
            if key is None:
                return True
            given = query.get("key", [""])[0]
            if not given:
                for part in self.headers.get("Cookie", "").split(";"):
                    name, _, value = part.strip().partition("=")
                    if name == cookie_name:
                        given = value
            # an empty key is never one (access_key() refuses to serve with one, this keeps it so)
            return bool(given) and hmac.compare_digest(given.encode(), key.encode())

        def setup(self) -> None:
            super().setup()
            self.expired = False
            # the whole request within REQUEST_S, not each read: a client that sends its headers a
            # byte at a time, or nothing, would otherwise hold a thread and a descriptor for good
            self.deadline = threading.Timer(REQUEST_S, self._expire)
            self.deadline.daemon = True
            self.deadline.start()
            self.rfile = _Head(self.rfile, HEAD_BYTES)   # type: ignore[assignment]

        def _expire(self) -> None:
            self.expired = True
            try:   # the plain socket's shutdown, also under TLS: the blocked read then ends (EOF)
                socket.socket.shutdown(self.connection, socket.SHUT_RDWR)
            except OSError:
                pass

        def finish(self) -> None:
            self.deadline.cancel()
            super().finish()

        def do_GET(self) -> None:
            if getattr(self.rfile, "over", False):
                self.close_connection = True
                self.send_error(431)
                return
            if self.expired:   # the headers were cut off at the deadline: no request to answer
                self.close_connection = True
                return
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            if url.path == "/ws":
                self._ws(query)
                return
            if url.path not in ("/", "/index.html"):
                self.send_error(404)
                return
            if not self._key_ok(query):
                self._send(403, b"This pi5peak web UI needs its access key: open the address the server printed "
                                b"(.../?key=...; as a service: journalctl -u pi5peak-webui).\n", "text/plain; charset=utf-8")
                return
            if key is not None and "key" in query:   # the key goes into a cookie and out of the address bar
                self.send_response(303)
                self.send_header("Location", "/")
                self.send_header("Set-Cookie", f"{cookie_name}={key}; Path=/; Max-Age=315360000; HttpOnly; SameSite=Strict"
                                 + ("; Secure" if tls else ""))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            # no other page may show this one in a frame and have its buttons clicked there
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _origin_ok(self) -> bool:
            """Any web page can open a WebSocket to this server (browsers apply no same-origin
            policy to it): only this page's own origin may, and on localhost only a localhost
            name (a rebound DNS name would match its own origin)."""
            host = self.headers.get("Host", "").lower()
            origin = self.headers.get("Origin")
            if origin is not None:
                o = urlsplit(origin)
                # (with TLS, a page sent without it under the same name is another one's)
                if o.netloc.lower() != host or (tls and o.scheme.lower() != "https"):
                    return False
            return key is not None or _loopback(urlsplit("//" + host).hostname)

        def _ws(self, query: dict[str, list[str]]) -> None:
            key_ = self.headers.get("Sec-WebSocket-Key")
            if not key_ or "websocket" not in self.headers.get("Upgrade", "").lower():
                self.send_error(400)
                return
            if not self._origin_ok() or not self._key_ok(query):
                self.send_error(403)
                return
            self.deadline.cancel()   # an open WebSocket may stay as long as the browser does
            acc = base64.b64encode(hashlib.sha1((key_ + WS_GUID).encode()).digest()).decode()
            self.send_response(101)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", acc)
            self.end_headers()
            self.wfile.flush()
            self.server.key_checked(self.client_address)   # type: ignore[attr-defined]
            self.rfile = self.rfile.whole   # type: ignore[attr-defined]
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            # a browser whose network is cut says no goodbye: without these, it would hold the
            # button or the hands-free mode until the server restarts
            for level, option, value in ((socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1), (socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, LOST_S // 2),
                                         (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, LOST_S // 4), (socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 2),
                                         (socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT, LOST_S * 1000)):
                self.connection.setsockopt(level, option, value)
            ws = WebSocket(self.rfile, self.connection)
            try:
                dev.join(ws)
                while ws.alive:
                    r = ws.recv()
                    if r is None:
                        break
                    try:
                        dev.handle(ws, *r)
                    except Exception as e:  # a bad message is reported to that browser
                        ws.send({"type": "error", "message": f"{type(e).__name__}: {e}"})
            finally:
                try:
                    dev.leave(ws)
                except RuntimeError:   # the daemon has ended, and main() ends with it
                    pass
                finally:
                    ws.close()
                    ws.writer.join(1.0)   # the frames still queued (a close frame) go out before the socket closes
                    self.close_connection = True
    return Handler


class _Head:
    """A connection's input up to its checked key: the request's line and headers, at most so many
    bytes in all (http.server alone takes 6.5 MB). Past them it looks ended, and over is set: such
    a request is refused, as a header that a check needs may be missing. whole: the input itself."""

    def __init__(self, whole: Any, left: int) -> None:
        self.whole, self.left, self.over = whole, left, False

    def readline(self, size: int = -1) -> bytes:
        # one byte more than is left tells a line that ends there from one that goes on
        line: bytes = self.whole.readline(min(size, self.left + 1) if size >= 0 else self.left + 1)
        self.left -= len(line)
        if self.left < 0:
            self.left, self.over = 0, True
            return b""
        return line

    def close(self) -> None:
        self.whole.close()


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    tls: ssl.SSLContext | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.waiting: dict[Any, None] = {}   # the addresses (with port) whose key is not checked yet
        self.waiting_lock = threading.Lock()
        super().__init__(*args, **kwargs)

    def process_request(self, request: Any, client_address: Any) -> None:
        # each connection has a thread and memory before its key is checked: so many, and no more
        with self.waiting_lock:
            each = sum(a[0] == client_address[0] for a in self.waiting)
            full = len(self.waiting) >= WAITING or each >= WAITING_EACH
            if not full:
                self.waiting[client_address] = None
        if full:
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:   # no thread could start
            self.key_checked(client_address)
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.key_checked(client_address)

    def key_checked(self, client_address: Any) -> None:
        """This connection waits no longer: its key is right, or it has ended."""
        with self.waiting_lock:
            self.waiting.pop(client_address, None)

    def handle_error(self, request: Any, client_address: Any) -> None:
        if isinstance(sys.exc_info()[1], OSError):   # a connection the browser cut or the deadline ended
            return
        super().handle_error(request, client_address)

    def finish_request(self, request: Any, client_address: Any) -> None:
        if self.tls is None:
            super().finish_request(request, client_address)
            return
        # the TLS handshake runs here, on this connection's thread and bounded in time: done in
        # accept() (a wrapped listening socket) one silent connection would hold up every browser
        request.settimeout(10)
        try:
            conn = self.tls.wrap_socket(request, server_side=True)
        except OSError:   # ssl.SSLError and the timeout too; the socket is closed
            return
        conn.settimeout(None)
        try:
            super().finish_request(conn, client_address)
        finally:
            self.shutdown_request(conn)


def fingerprint(crt: str) -> str:
    """The certificate's SHA-256 fingerprint as a browser's certificate view shows it."""
    with open(crt, encoding="ascii") as f:
        der = ssl.PEM_cert_to_DER_cert(f.read())
    return ":".join(f"{b:02X}" for b in hashlib.sha256(der).digest())


def self_signed(dirpath: str) -> tuple[str, str]:
    os.makedirs(dirpath, exist_ok=True)
    crt, key = os.path.join(dirpath, "cert.pem"), os.path.join(dirpath, "key.pem")
    if not (os.path.exists(crt) and os.path.exists(key)):
        host = socket.gethostname()
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "3650",
                        "-keyout", key, "-out", crt, "-subj", f"/CN={host}",
                        "-addext", f"subjectAltName=DNS:{host},DNS:{host}.local,DNS:localhost,IP:127.0.0.1"],
                       check=True, capture_output=True)
    return crt, key


def _usable(k: str) -> bool:
    """A key long enough to guard the page, in the characters that pass a URL and a cookie as they are."""
    return len(k) >= MIN_KEY and all(c.isascii() and (c.isalnum() or c in "-_") for c in k)


def access_key(dirpath: str) -> str:
    """The access key for a server reachable beyond localhost, made once (0600).

    A stored key that is empty, short or has other characters (a write cut by a power loss, a
    truncated file) is replaced by a new one: an empty key would let every browser in."""
    os.makedirs(dirpath, exist_ok=True)
    path = os.path.join(dirpath, "key")
    for _ in range(2):   # a second start may make the file at the same moment: read that one then
        try:
            with open(path, encoding="ascii", errors="replace") as f:
                k = f.read().strip()
            if _usable(k):
                return k
            print(f"the access key in {path} is not usable (empty, shorter than {MIN_KEY} characters "
                  "or not only A-Z a-z 0-9 - _): a new one replaces it", flush=True)
            stale = True
        except FileNotFoundError:
            stale = False
        # written whole to a new file (0600) and synced before it takes the name, so the key file
        # is never seen empty or half written, not even after a power loss
        fd, tmp = tempfile.mkstemp(dir=dirpath, prefix=".key-")
        try:
            k = secrets.token_urlsafe(18)
            with os.fdopen(fd, "w", encoding="ascii") as f:
                f.write(k + "\n")
                f.flush()
                os.fsync(f.fileno())
            if stale:
                os.replace(tmp, path)
            else:
                try:
                    os.link(tmp, path)   # takes the name only if it is still free
                except FileExistsError:
                    continue
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        dfd = os.open(dirpath, os.O_RDONLY)
        try:
            os.fsync(dfd)   # the name itself survives a power loss too
        finally:
            os.close(dfd)
        return k
    raise RuntimeError(f"the access key {path} changed while it was read twice: another start is making it, start again")


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--host", default=None, help="default: localhost, or all interfaces with --tls (then with an access key)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--tls", action="store_true", help=f"https with a self-signed certificate ({CACHE})")
    ap.add_argument("--voice", default="Jette", help="catalog name, voice id or .safetensors path")
    ap.add_argument("--system", default=None, help="system prompt")
    ap.add_argument("--wake-word", default="", help="hands-free: answer only questions with this word (commas separate alternatives)")
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()
    host = args.host or ("0.0.0.0" if args.tls else "127.0.0.1")
    key = None if _loopback(host) else access_key(CACHE)   # beyond localhost: whoever reaches the port
    if key is not None and not args.tls:
        print(f"warning: served on {host} without --tls: the access key, its cookie, the conversation and "
              "the microphone cross the network in clear text (and a browser allows the microphone "
              "only on https or localhost)", file=sys.stderr, flush=True)
    stopping = threading.Event()   # stopped from outside (the daemon may get the signal, too, and end first)

    def stop(*_: Any) -> None:
        stopping.set()
        sys.exit(0)   # the finally below ends the daemon too

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    dev = Device(args)
    # the port and the certificate first: if one fails, no engine was loaded for it
    srv = Server((host, args.port), make_handler(dev, key, args.tls))
    ended = threading.Event()   # the daemon ended on its own

    def watch() -> None:
        dev.v.wait()
        ended.set()
        srv.shutdown()

    failed = False
    try:
        if args.tls:
            crt, crt_key = self_signed(CACHE)
            srv.tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            srv.tls.load_cert_chain(crt, crt_key)
        dev.start()
        threading.Thread(target=watch, daemon=True).start()
        scheme = "https" if args.tls else "http"
        shown = socket.gethostname() if host == "0.0.0.0" else host
        print(f"pi5peak web UI on {scheme}://{shown}:{args.port}" + (f"/?key={key}" if key else ""), flush=True)
        if args.tls:   # what the browser's certificate view must show on the first visit (no one in between)
            print(f"certificate SHA-256 {fingerprint(crt)}", flush=True)
        srv.serve_forever()
        failed = ended.is_set()   # before close(), which ends the daemon too
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        srv.server_close()
        dev.v.close()
    if failed and not stopping.wait(1.0):
        sys.exit("pi5peak ended on its own, so the web UI ends too (as a service, both start again)")


if __name__ == "__main__":
    main()
