#!/usr/bin/env python3
"""The web UI's server without the models (decision 0042): the real server.py with a stand-in for the
package, over real connections.

- Browsers that come, go or stall: a lost connection is noticed (the socket's options), a slow browser is
  cut off, one that connects during a turn gets each event once, and two browsers' commands reach the
  daemon in the order in which they were decided.
- The conversation: a new one during a reply shows nothing more of it.
- What must not work: a system prompt that cannot be sent, too many connections or too long headers before the
  key is checked, with TLS an origin without it, the page in another page's frame.
- The program: it ends with an error when the daemon ends on its own, with none when it is stopped, and
  loads nothing if its port is taken.

    python3 tests/webui_unit_test.py [CASE...]    # PI5PEAK_WEBUI=DIR: another server.py (a comparison)
"""
import argparse
import base64
import contextlib
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

PIPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEBUI = os.environ.get("PI5PEAK_WEBUI", os.path.join(PIPE, "webui"))
sys.path.insert(0, os.path.join(PIPE, "python"))
sys.path.insert(0, WEBUI)
import server  # noqa: E402

KEY = "k" * 24


class FakePeak:
    """What server.Device uses of Pi5peak; the commands it gets are noted."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.voice: dict[str, Any] = {"name": "Jette", "voice_id": "x"}
        self.sent: list[str] = []
        self.handlers: list[Callable[[dict[str, Any]], None]] = []
        self.slow = 0.0   # a release reaches the daemon this much later
        self.dead = False

    def tool(self, f: Any) -> Any:
        return f

    def on(self, kind: str, f: Callable[[dict[str, Any]], None]) -> None:
        self.handlers.append(f)

    def event(self, **e: Any) -> None:
        for f in self.handlers:
            f(e)

    def voices(self) -> list[dict[str, Any]]:
        return []

    def _command(self, name: str) -> None:
        if self.dead:
            raise RuntimeError("not open")
        self.sent.append(name)

    def press(self) -> None:
        self._command("press")

    def release(self) -> None:
        time.sleep(self.slow)
        self._command("release")

    def set_mode(self, mode: str) -> None:
        if mode == "vad":
            time.sleep(self.slow)
        self._command(mode)

    def send_audio(self, pcm: bytes) -> None:
        pass

    def new_conversation(self, prompt: str) -> None:
        prompt.encode("utf-8")   # as the package's socket
        self._command("begin")


def device() -> Any:
    real, server.Pi5peak = server.Pi5peak, FakePeak   # type: ignore[misc]
    try:
        return server.Device(argparse.Namespace(system=None, voice="Jette", max_tokens=10, wake_word=""))
    finally:
        server.Pi5peak = real   # type: ignore[misc]


@contextlib.contextmanager
def serving(dev: Any, key: str | None = KEY, tls: bool = False) -> Iterator[Any]:
    srv = server.Server(("127.0.0.1", 0), server.make_handler(dev, key, tls))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()


class Browser:
    def __init__(self, srv: Any, headers: str = "", key: str = KEY) -> None:
        self.port = srv.server_address[1]
        self.s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        ws_key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall(f"GET /ws?key={key} HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                       f"Sec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n{headers}\r\n".encode())
        self.f = self.s.makefile("rb")
        self.status = self.f.readline().decode(errors="replace").strip()
        while self.f.readline() not in (b"\r\n", b""):
            pass

    def send(self, obj: dict[str, Any]) -> None:
        data = json.dumps(obj).encode()
        self.s.sendall(bytes([0x81]) + (bytes([0x80 | len(data)]) if len(data) < 126 else bytes([0x80 | 126]) + struct.pack("!H", len(data))) + bytes(4) + data)

    def recv(self, timeout: float = 3.0) -> dict[str, Any] | None:
        """The next message; None at the end of the connection, or if none comes."""
        self.s.settimeout(timeout)
        try:
            head = self.f.read(2)
            if len(head) < 2 or head[0] & 15 == 8:
                return None
            n = head[1]
            if n == 126:
                n = struct.unpack("!H", self.f.read(2))[0]
            elif n == 127:
                n = struct.unpack("!Q", self.f.read(8))[0]
            return dict(json.loads(self.f.read(n)))
        except OSError:
            return None

    def close(self) -> None:
        self.f.close()
        self.s.close()


def lost_connection() -> str:
    dev = device()
    with serving(dev) as srv:
        b = Browser(srv)
        b.recv()
        sock = next(iter(dev.clients)).sock
        alive = sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE)
        limit = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT)
        idle = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE)
        b.close()
        return "" if alive and 0 < limit <= 60000 and idle <= 60 else f"keepalive {alive}, idle {idle} s, user timeout {limit} ms"


def slow_browser() -> str:
    dev = device()
    with serving(dev) as srv:
        b = Browser(srv)
        b.recv()
        ws = next(iter(dev.clients))
        dev.v.event(type="error", message="x" * 5000000)   # more than the socket takes: its writer waits
        time.sleep(0.2)
        for _ in range(3000):
            dev.v.event(type="error", message="x")
        end = time.monotonic() + 5
        while ws in dev.clients and time.monotonic() < end:
            time.sleep(0.05)
        gone = ws not in dev.clients
        b.close()
        return "" if gone else "it is not cut off: it would get no more events, and not connect again"


def joining() -> str:
    """Browsers that connect while events come get each once: in the state's history, or after it."""
    dev = device()
    missing = twice = 0
    with serving(dev) as srv:
        stop = threading.Event()
        count = [0]

        def events() -> None:
            while not stop.is_set():
                count[0] += 1
                dev.v.event(type="sentence", text=str(count[0]))
                time.sleep(0.0005)
        t = threading.Thread(target=events)
        t.start()
        try:
            for _ in range(25):
                b = Browser(srv)
                state = b.recv()
                assert state and state["type"] == "state"
                got = [int(e["text"]) for e in state["history"]]
                while len(got) < len(state["history"]) + 20 and (e := b.recv()):
                    got.append(int(e["text"]))
                missing += sum(y > x + 1 for x, y in zip(got, got[1:]))
                twice += sum(y <= x for x, y in zip(got, got[1:]))
                b.close()
        finally:
            stop.set()
            t.join()
    return "" if not missing and not twice else f"{missing} gaps and {twice} repeated events for 25 browsers"


def command_order() -> str:
    """A lets go while B presses, and the daemon hears of A's release late."""
    dev = device()
    a, b = object(), object()
    dev.press(a)
    dev.v.slow = 0.2
    t = threading.Thread(target=dev.release, args=(a,))
    t.start()
    time.sleep(0.05)
    dev.press(b)
    t.join()
    if dev.v.sent != ["press", "release", "press"]:
        return f"the daemon gets {dev.v.sent}"
    dev.v.slow = 0.0
    dev.release(b)
    dev.v.sent.clear()
    dev.v.slow = 0.2

    class Page:
        def send(self, obj: Any) -> None:
            pass
    p = Page()
    t = threading.Thread(target=dev.set_mode, args=(p, "vad"))
    t.start()
    time.sleep(0.05)
    dev.set_mode(p, "push_to_talk")
    t.join()
    return "" if dev.v.sent == ["vad", "push_to_talk"] else f"the daemon gets the modes {dev.v.sent}"


def dead_daemon_press() -> str:
    dev = device()
    dev.v.dead = True
    with contextlib.suppress(RuntimeError):
        dev.press(object())
    return "" if dev.holder is None else "a press that failed holds the button"


def new_conversation() -> str:
    dev = device()
    with serving(dev) as srv:
        b = Browser(srv)
        b.recv()
        b.send({"type": "press"})
        b.send({"type": "release"})
        b.recv()
        b.recv()
        dev.v.event(type="final", text="Eins")
        dev.v.event(type="sentence", text="Antwort.")
        b.recv()
        b.recv()
        b.send({"type": "begin", "system_prompt": "Neu"})
        if (e := b.recv()) is None or e["type"] != "begin":
            return f"no begin event: {e}"
        turn = {"type": "turn", "transcript": "Eins", "reply": "Antwort. Mehr.", "stop": "end"}
        dev.v.event(type="sentence", text="Mehr.")
        dev.v.event(**turn)
        dev.v.event(type="final", text="Zwei")
        got = [(e or {}).get("type") for e in (b.recv(), b.recv())]
        b.close()
        history = [(e["type"], e.get("text")) for e in dev.history]
        if got != ["stale_turn", "final"] or history != [("final", "Zwei")]:
            return f"the browser gets {got}, the history has {history}"
    return ""


def bad_prompt() -> str:
    dev = device()
    with serving(dev) as srv:
        a = Browser(srv)
        a.recv()
        a.s.sendall(bytes([0x81, 0x80 | 44]) + bytes(4) + b'{"type": "begin", "system_prompt": "\\ud800"}')
        if (e := a.recv()) is None or e["type"] != "error":
            return f"it is not refused: {e}"
        b = Browser(srv)
        state = b.recv()
        a.close()
        b.close()
        return "" if state and state["type"] == "state" and "\ud800" not in state["system_prompt"] else f"a browser that connects after it gets {state}"


def too_many() -> str:
    """Connections without a checked key: a few more than one address may have; one with the key still works after."""
    with serving(device()) as srv:
        port = srv.server_address[1]
        waiting = []
        cut = 0
        try:
            for _ in range(30):
                s = socket.create_connection(("127.0.0.1", port), timeout=2)
                s.sendall(b"GET / HTTP/1.1\r\n")
                waiting.append(s)
            time.sleep(0.5)
            for s in waiting:
                s.settimeout(0.05)
                try:
                    cut += s.recv(1) == b""
                except TimeoutError:
                    pass
                except OSError:
                    cut += 1
        finally:
            for s in waiting:
                s.close()
        time.sleep(0.5)
        open_ones = [Browser(srv) for _ in range(20)]   # with the key they do not count
        ok = all(" 101 " in b.status for b in open_ones)
        for b in open_ones:
            b.close()
        return "" if cut >= 10 and ok else f"{cut} of 30 connections are cut off; with the key all open: {ok}"


def long_headers() -> str:
    with serving(device()) as srv:
        s = socket.create_connection(("127.0.0.1", srv.server_address[1]), timeout=5)
        answer = b""
        try:
            # (40 KB, then the cookie, which must not count any more)
            s.sendall(b"GET / HTTP/1.1\r\nHost: x\r\n" + b"".join(b"X-%d: %s\r\n" % (i, b"y" * 4000) for i in range(10)) +
                      f"Cookie: pi5peak_key={KEY}\r\n\r\n".encode())
            answer = s.recv(200)
        except ConnectionResetError:
            pass   # refused before all of it was read
        finally:
            s.close()
        return "" if b" 200 " not in answer and b" 303 " not in answer else f"it is answered: {answer[:40]!r}"


def origin_and_frames() -> str:
    dev = device()
    with serving(dev, tls=True) as srv:   # (only the checks: TLS itself is not on here)
        port = srv.server_address[1]
        for scheme, want in (("https", " 101 "), ("http", " 403 ")):
            b = Browser(srv, f"Origin: {scheme}://127.0.0.1:{port}\r\n")
            b.close()
            if want not in b.status:
                return f"with TLS, the origin {scheme}://... gets {b.status!r}"
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            s.sendall(f"GET / HTTP/1.1\r\nHost: x\r\nCookie: pi5peak_key={KEY}\r\nConnection: close\r\n\r\n".encode())
            head = s.recv(4000).split(b"\r\n\r\n")[0].lower()
    if b"x-frame-options: deny" not in head or b"frame-ancestors 'none'" not in head:
        return "the page may be shown in another page's frame"
    return ""


# the program itself, with a package whose daemon ends after 1 s (or never)
FAKE_PACKAGE = """
import os, threading
Event = Voice = dict
class Pi5peak:
    def __init__(self, *a, **k): self.voice = {}; self.closed = threading.Event()
    def tool(self, f): return f
    def on(self, *a): pass
    def voices(self): return []
    def open(self):
        print("OPENED", flush=True)
        if os.environ.get("FAKE_ENDS"): threading.Timer(1.0, self.closed.set).start()
    def wait(self): self.closed.wait()
    def close(self): self.closed.set(); print("CLOSED", flush=True)
"""


def program(env: dict[str, str], port: int, stop: bool = False) -> tuple[int | None, str]:
    """(exit status, output) of server.py with the fake package; None if it still runs after 6 s."""
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "python", "pi5peak"))
        with open(os.path.join(d, "python", "pi5peak", "__init__.py"), "w") as f:
            f.write(textwrap.dedent(FAKE_PACKAGE))
        # server.py takes the package from beside its own folder: a copy of the file runs there
        os.makedirs(os.path.join(d, "webui"))
        with open(os.path.join(WEBUI, "server.py"), encoding="utf-8") as src, open(os.path.join(d, "webui", "server.py"), "w", encoding="utf-8") as dst:
            dst.write(src.read())
        p = subprocess.Popen([sys.executable, "-B", os.path.join(d, "webui", "server.py"), "--port", str(port)],
                             env={**os.environ, **env, "HOME": d}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if stop:
            time.sleep(2)
            p.send_signal(signal.SIGTERM)
        try:
            out = p.communicate(timeout=6)[0]
            return p.returncode, out
        except subprocess.TimeoutExpired:
            p.kill()
            return None, p.communicate()[0]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def daemon_ends() -> str:
    code, out = program({"FAKE_ENDS": "1"}, free_port())
    if code is None:
        return "the server goes on without its daemon"
    if code == 0 or "CLOSED" not in out:
        return f"exit status {code}: {out[-300:]}"
    code, out = program({}, free_port(), stop=True)
    return "" if code == 0 and "CLOSED" in out else f"stopped from outside: exit status {code}: {out[-300:]}"


def port_taken() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        code, out = program({}, s.getsockname()[1])
    if code in (0, None):
        return f"exit status {code}"
    return "" if "OPENED" not in out or "CLOSED" in out else "the engines were loaded, and not closed"


CASES: list[tuple[str, Callable[[], str]]] = [
    ("a lost connection is noticed", lost_connection),
    ("a browser that reads nothing is cut off", slow_browser),
    ("a browser that connects during events gets each once", joining),
    ("two browsers' commands keep their order", command_order),
    ("a press that fails does not hold the button", dead_daemon_press),
    ("a new conversation shows nothing more of the old turn", new_conversation),
    ("a system prompt that cannot be sent", bad_prompt),
    ("many connections without the key", too_many),
    ("headers of 40 KB", long_headers),
    ("the origin with TLS, and frames", origin_and_frames),
    ("the daemon ends on its own; the server is stopped", daemon_ends),
    ("the port is taken", port_taken),
]


def main() -> int:
    fails = ran = 0
    for name, case in CASES:
        if sys.argv[1:] and not any(w in name for w in sys.argv[1:]):
            continue
        ran += 1
        try:
            why = case()
        except Exception as e:
            why = f"{type(e).__name__}: {e}"
        fails += bool(why)
        print(("FAIL " if why else "ok   ") + name + (f": {why[:400]}" if why else ""), flush=True)
    print("PASS" if ran and not fails else f"{fails} FAILED")
    sys.stdout.flush()
    os._exit(0 if ran and not fails else 1)   # (a server's thread may still wait for its browser)


if __name__ == "__main__":
    main()
