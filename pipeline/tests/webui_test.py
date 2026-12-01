#!/usr/bin/env python3
"""The web UI end to end without a browser: starts webui/server.py, connects as a browser would
(WebSocket), streams question WAVs as the microphone with the button held, switches the voice
in between, and checks the events and the reply audio. A second browser streams noise all the
time (only the holder's microphone may reach the utterance), presses and leaves (its press must
end), and a foreign web page's WebSocket and a voice given as a file path are refused.

Before that, without the models: the access key of a server beyond localhost (a missing, wrong or
empty key is refused, an empty key file is replaced), the request deadline, the limit on control
frames and the certificate's fingerprint."""

import base64
import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import wave

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
with socket.create_server(("127.0.0.1", 0)) as free:   # a port that is free
    PORT = free.getsockname()[1]
KEY_PORT = 18081  # the model-free server of the key checks
sys.path.insert(0, os.path.join(root, "webui"))
import server  # noqa: E402


def upgrade(s, headers="", path="/ws", port=PORT):
    """Sends the WebSocket upgrade; the status line of the answer."""
    key = base64.b64encode(os.urandom(16)).decode()
    s.sendall(
        f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n{headers}\r\n".encode()
    )
    f = s.makefile("rb")
    return f, f.readline()


def get(headers="", path="/"):
    """A GET of the key checks' server: the status line and the headers of the answer."""
    with socket.create_connection(("127.0.0.1", KEY_PORT), timeout=5) as s:
        s.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{KEY_PORT}\r\n{headers}\r\n".encode())
        f = s.makefile("rb")
        line, head = f.readline(), b""
        while (h := f.readline()) not in (b"\r\n", b""):
            head += h
        return line, head


class StubDevice:
    """What the handler needs of server.Device, without the pipeline."""

    def __init__(self):
        self.lock, self.clients = threading.Lock(), set()

    def join(self, ws):
        ws.send({"type": "state"})
        self.clients.add(ws)

    def handle(self, ws, op, data):
        pass

    def leave(self, ws):
        pass


def key_checks():
    with tempfile.TemporaryDirectory() as d:
        k = server.access_key(d)
        path = os.path.join(d, "key")
        made = server._usable(k) and server.access_key(d) == k and os.stat(path).st_mode & 0o777 == 0o600
        open(path, "w").close()  # a key file left empty (a power loss after its creation)
        k2 = server.access_key(d)
        replaced = server._usable(k2) and k2 != k and open(path).read().strip() == k2
        crt, _ = server.self_signed(d)
        out = subprocess.run(["openssl", "x509", "-in", crt, "-noout", "-fingerprint", "-sha256"],
                             check=True, capture_output=True, text=True).stdout
        fp = out.strip().split("=", 1)[1] == server.fingerprint(crt)
    key = "k" * 24
    server.REQUEST_S = 1.0  # read when a connection starts
    srv = server.Server(("127.0.0.1", KEY_PORT), server.make_handler(StubDevice(), key, False))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        refused = all(b" 403 " in get(h)[0] for h in ("", "Cookie: pi5peak_key=\r\n", "Cookie: pi5peak_key=wrong\r\n"))
        refused = refused and b" 403 " in get(path="/?key=")[0] and b" 403 " in get(path="/?key=wrong")[0]
        line, head = get(path=f"/?key={key}")
        cookie = b" 303 " in line and f"pi5peak_key={key};".encode() in head
        page = b" 200 " in get(f"Cookie: pi5peak_key={key}\r\n")[0]
        origin = f"Origin: http://127.0.0.1:{KEY_PORT}\r\n"
        with socket.create_connection(("127.0.0.1", KEY_PORT), timeout=5) as s:
            ws_refused = b" 403 " in upgrade(s, origin, port=KEY_PORT)[1]
        # a ping of 126 bytes is no control frame: the server closes with 1002 (protocol error)
        with socket.create_connection(("127.0.0.1", KEY_PORT), timeout=5) as s:
            f, line = upgrade(s, origin, f"/ws?key={key}", KEY_PORT)
            ws_open = b" 101 " in line
            while f.readline() not in (b"\r\n", b""):
                pass
            time.sleep(1.5)  # past the request deadline: an open WebSocket is not cut by it
            s.sendall(bytes([0x89, 0x80 | 126]) + struct.pack("!H", 126) + b"\0" * 4 + b"x" * 126)
            frames = []
            while (b := f.read(2)) and len(b) == 2:
                frames.append((b[0] & 0x0F, f.read(b[1] & 0x7F)))
            big_ping = (0x8, struct.pack("!H", 1002)) in frames
        # a request that never ends is cut at the deadline
        with socket.create_connection(("127.0.0.1", KEY_PORT), timeout=5) as s:
            t0 = time.time()
            s.sendall(b"GET / HTTP/1.1\r\nHost: x\r\n")
            try:
                while True:
                    s.sendall(b"X")
                    time.sleep(0.2)
                    if time.time() - t0 > 4:
                        break
            except OSError:
                pass
            cut = time.time() - t0 < 3
    finally:
        srv.shutdown()
        srv.server_close()
    print(f"key file made {made}, empty file replaced {replaced}, fingerprint {fp}; missing/empty/wrong key "
          f"refused {refused}, key to cookie {cookie}, page with cookie {page}, WebSocket without key "
          f"refused {ws_refused}, with key open {ws_open}, big ping closed {big_ping}, slow request cut {cut}")
    return made and replaced and fp and refused and cookie and page and ws_refused and ws_open and big_ping and cut


keys_ok = key_checks()


class Client:
    def __init__(self, port):
        self.s = socket.create_connection(("127.0.0.1", port))
        self.f, line = upgrade(self.s, f"Origin: http://127.0.0.1:{port}\r\n")
        assert b" 101 " in line, line
        while self.f.readline() not in (b"\r\n", b""):
            pass
        self.lock = threading.Lock()

    def _send(self, op, data):
        mask = os.urandom(4)
        n = len(data)
        head = bytes([0x80 | op]) + (
            bytes([0x80 | n])
            if n < 126
            else bytes([0x80 | 126]) + struct.pack("!H", n)
            if n < 65536
            else bytes([0x80 | 127]) + struct.pack("!Q", n)
        )
        body = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
        with self.lock:
            self.s.sendall(head + mask + body)

    def send(self, obj):
        self._send(1, json.dumps(obj).encode())

    def send_binary(self, b):
        self._send(2, b)

    def recv(self):
        b0, b1 = self.f.read(2)
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack("!H", self.f.read(2))[0]
        elif n == 127:
            n = struct.unpack("!Q", self.f.read(8))[0]
        return b0 & 0x0F, self.f.read(n)


srv = subprocess.Popen(
    [
        sys.executable,
        os.path.join(root, "webui", "server.py"),
        "--port",
        str(PORT),
        "--max-tokens",
        "80",
    ],
    stderr=(server_log := tempfile.TemporaryFile(mode="w+", errors="replace")),
)
try:
    deadline = time.time() + 120
    while True:
        try:
            c = Client(PORT)
            break
        except (OSError, AssertionError):
            if time.time() > deadline or srv.poll() is not None:
                raise
            time.sleep(0.3)
    events, audio, turns, buttons, errors, modes = [], [0], [], [], [], []
    turn_done, voice_ok = threading.Event(), threading.Event()

    def reader():
        while True:
            try:
                op, data = c.recv()
            except Exception:
                return
            if op == 2:
                audio[0] += len(data) // 2
                continue
            ev = json.loads(data)
            events.append(ev)
            t = ev["type"]
            if t == "state":
                print(
                    "state:", len(ev["voices"]), "voices, current", ev["voice"]["name"]
                )
            elif t in ("final", "sentence", "tool_call", "error", "voice", "button"):
                print(t + ":", {k: v for k, v in ev.items() if k != "type"})
            if t == "voice":
                voice_ok.set()
            if t == "button":
                buttons.append(ev["pressed"])
            if t == "mode":
                modes.append((ev["mode"], ev["mine"]))
            if t == "error":
                errors.append(ev["message"])
            if t == "turn":
                turns.append(ev)
                print(
                    "turn:",
                    ev["transcript"],
                    "|",
                    ev["reply"],
                    "| audible",
                    round(ev["ms_from_release"]["audible"]),
                    "ms",
                )
                turn_done.set()

    threading.Thread(target=reader, daemon=True).start()

    def speak(name):  # the browser's microphone (binary frames) with the button held
        with wave.open(os.path.join(root, "bench", "audio", name)) as w:
            pcm = w.readframes(w.getnframes()) + b"\0\0" * 4800
        c.send({"type": "press"})
        t1 = time.time()
        for i in range(0, len(pcm), 2560):
            c.send_binary(pcm[i : i + 2560])
            time.sleep(max(0, t1 + (i + 2560) / 32000 - time.time()))
        c.send({"type": "release"})
        turn_done.wait(60)
        turn_done.clear()

    # a web page from another origin may not open the WebSocket (the browser sends its Origin)
    s = socket.create_connection(("127.0.0.1", PORT))
    foreign = b" 403 " in upgrade(s, "Origin: https://example.com\r\n")[1]
    s.close()

    speak("q04.wav")
    a1 = audio[0]
    n_turns = len(turns)

    # a second browser presses and goes away: its press ends (a turn with nothing heard)
    c2 = Client(PORT)
    c2.send({"type": "press"})
    c2.send_binary(b"\0" * 2560)
    time.sleep(0.5)
    c2.s.shutdown(socket.SHUT_RDWR)  # (close() alone keeps the socket open for the makefile)
    c2.s.close()
    turn_done.wait(30)
    turn_done.clear()
    left = buttons[-2:] == [True, False]

    c.send({"type": "voice", "voice": "/etc/passwd"})  # a browser names catalog voices only
    c.send({"type": "voice", "voice": "Henrik"})  # then another voice
    voice_ok.wait(10)
    path_refused = any("no voice '/etc/passwd'" in e for e in errors)

    # a third browser streams loud noise all the time: it must not reach the utterance
    c3, noisy = Client(PORT), threading.Event()
    c3_errors = []

    def c3_reader():   # what the server answers this browser alone
        while True:
            try:
                op, data = c3.recv()
            except Exception:
                return
            if op == 1:
                ev = json.loads(data)
                if ev.get("type") == "error":
                    c3_errors.append(ev["message"])

    threading.Thread(target=c3_reader, daemon=True).start()

    def noise():
        while not noisy.is_set():
            try:
                c3.send_binary(os.urandom(2560))
            except OSError:
                return
            time.sleep(0.08)

    threading.Thread(target=noise, daemon=True).start()
    speak("q13.wav")
    noisy.set()
    time.sleep(0.5)

    # hands-free from this browser: no press or release, the daemon's VAD makes the turn (shown
    # as the button); another browser may not switch it on meanwhile
    c.send({"type": "mode", "mode": "vad"})
    time.sleep(0.5)
    c3.send({"type": "mode", "mode": "vad"})
    time.sleep(0.3)
    hf_refused = any("another browser is hands-free" in e for e in c3_errors)
    n_buttons = len(buttons)
    with wave.open(os.path.join(root, "bench", "audio", "q13.wav")) as w:
        pcm = b"\0\0" * 9600 + w.readframes(w.getnframes())
    t1, i = time.time(), 0
    while not turn_done.is_set() and time.time() < t1 + 40:   # the microphone streams on
        c.send_binary(pcm[i : i + 2560] if i < len(pcm) else b"\0" * 2560)
        i += 2560
        time.sleep(max(0, t1 + i / 32000 - time.time()))
    turn_done.clear()
    hf_buttons = buttons[n_buttons:]
    c.send({"type": "mode", "mode": "push_to_talk"})
    time.sleep(0.5)
    hands_free = (modes[:1] == [("vad", True)] and modes[-1][0] == "push_to_talk" and hf_buttons[:2] == [True, False]
                  and len(turns) == 4 and "Australien" in turns[3]["transcript"] and turns[3]["speech_end_ms"] >= 600)

    # a wake word: set by one browser, told to all; hands-free, the question without it gets no
    # answer, and a browser that connects later does not get its text
    c.send({"type": "wake_word", "wake_word": "x" * 1000})
    c.send({"type": "wake_word", "wake_word": "Jette"})
    time.sleep(0.5)
    told = [e["wake_word"] for e in events if e["type"] == "wake_word"] == ["Jette"]
    wake_refused = any("the wake word is limited" in e for e in errors)
    c.send({"type": "mode", "mode": "vad"})
    turn_done.clear()
    t1, i = time.time(), 0
    while not turn_done.is_set() and time.time() < t1 + 40:
        c.send_binary(pcm[i : i + 2560] if i < len(pcm) else b"\0" * 2560)
        i += 2560
        time.sleep(max(0, t1 + i / 32000 - time.time()))
    c.send({"type": "mode", "mode": "push_to_talk"})
    c4 = Client(PORT)
    state = json.loads(c4.recv()[1])
    finals = [e["text"] for e in state["history"] if e["type"] == "final"]
    answered = [e["transcript"] for e in state["history"] if e["type"] == "turn"]
    wake = (told and wake_refused and len(turns) == 5 and turns[4]["stop"] == "no_wake_word" and not turns[4]["reply"]
            and "Australien" in turns[4]["transcript"] and state["wake_word"] == "Jette"
            and finals == answered == [t["transcript"] for t in turns[:4]])
    print(f"wake word {wake} (told {told}, too long refused {wake_refused}, stop {turns[-1]['stop']}, finals kept {finals})")
    print(
        f"turns {len(turns)}, reply audio {a1 / 24000:.1f} s + {(audio[0] - a1) / 24000:.1f} s; "
        f"foreign origin refused {foreign}, press ended on leave {left}, path refused {path_refused}, "
        f"hands-free {hands_free} (modes {modes}, buttons {hf_buttons}), a second hands-free refused {hf_refused}"
    )
    ok = (
        keys_ok
        and n_turns == 1
        and len(turns) == 5
        and wake
        and not turns[1]["transcript"]
        and a1 > 0
        and audio[0] > a1
        and voice_ok.is_set()
        and turns[0]["tool_calls"] >= 1
        and "Australien" in turns[2]["transcript"]
        and foreign
        and left
        and path_refused
        and hands_free
        and hf_refused
    )
finally:
    srv.terminate()
    srv.wait(20)
    server_log.seek(0)
    said = server_log.read()
    print(said, end="", file=sys.stderr)
# the server's end, and what a crash or a sanitizer says at the daemon's (the server has its exit status)
ended = srv.returncode == 0 and not re.search(r"Sanitizer|runtime error:|terminate called", said)
print(f"the server ended with status {srv.returncode}, {'nothing' if ended else 'or something'} went wrong at the end")
print("PASS" if ok and ended else "FAIL")
sys.exit(0 if ok and ended else 1)
