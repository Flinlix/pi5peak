#!/usr/bin/env python3
"""The Python package without the models (decision 0042), with a small program in place of the daemon:

- close(), and an open() that runs out of time, end also when the daemon reads nothing and a command
  waits for it;
- a tool that returns after its daemon was closed does not answer the next daemon's call;
- a tool result that cannot be sent (a lone surrogate) is told as a failure at once;
- nothing of the connection's folder is left while the daemon runs (so none after a killed program).

    python3 tests/client_test.py [CASE...]    # PI5PEAK_PACKAGE=DIR: another package (a comparison)
"""
import json
import os
import stat
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from typing import Any

PIPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("PI5PEAK_PACKAGE", os.path.join(PIPE, "python")))
from pi5peak import Pi5peak  # noqa: E402

# reads its config and answers "ready" (not with NOREADY); then reads nothing more (STUCK), or calls
# the tool and notes the results it gets in the file RESULTS
DAEMON = r'''#!/usr/bin/env python3
import json, os, socket, sys, time
path = sys.argv[sys.argv.index("--socket") + 1]
s = socket.socket(socket.AF_UNIX); s.bind(path); s.listen(1); c, _ = s.accept(); s.close()
try: os.unlink(path)
except FileNotFoundError: pass
f = c.makefile("rb"); f.readline()
def send(o): c.sendall((json.dumps(o) + "\n").encode())
mode = os.environ["FAKE_DAEMON"]
if mode != "NOREADY": send({"type": "ready", "load_ms": 1})
if mode in ("STUCK", "NOREADY"): time.sleep(40); sys.exit(0)
send({"type": "tool_call", "id": "call1", "name": "work", "arguments": {}})
for line in f:
    m = json.loads(line)
    if m["type"] == "tool_result":
        with open(os.environ["RESULTS"], "a") as r: r.write(json.dumps(m) + "\n")
    if m["type"] == "shutdown": break
'''


def make(folder: str, mode: str, **options: Any) -> Pi5peak:
    path = os.path.join(folder, "daemon")
    with open(path, "w") as f:
        f.write(DAEMON)
    os.chmod(path, stat.S_IRWXU)
    os.environ["FAKE_DAEMON"] = mode
    os.environ["RESULTS"] = os.path.join(folder, "results")
    # a catalog of one voice whose file the stand-in never reads: no model or voice is needed
    voices = os.path.join(folder, "voices")
    os.makedirs(voices, exist_ok=True)
    with open(os.path.join(voices, "voices.jsonl"), "w") as f:
        f.write(json.dumps({"filename": "voices/test.safetensors", "name": "Jette", "voice_id": "test", "language": "de",
                            "locale": "de-de", "gender": "female", "age": "Adult", "description": "a stand-in"}) + "\n")
    open(os.path.join(voices, "test.safetensors"), "wb").close()
    return Pi5peak({}, binary=path, voice_dir=voices, log=lambda s: None, **options)


def results(folder: str) -> list[dict[str, Any]]:
    path = os.path.join(folder, "results")
    return [json.loads(x) for x in open(path)] if os.path.exists(path) else []


def flood(v: Pi5peak) -> threading.Thread:
    """A thread that sends audio until it is refused."""
    def run() -> None:
        try:
            while True:
                v.send_audio(bytes(25600))
        except RuntimeError:
            pass
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def close_stuck() -> str:
    with tempfile.TemporaryDirectory() as d:
        v = make(d, "STUCK")
        v.open()
        sender = flood(v)
        time.sleep(1.0)
        t = time.monotonic()
        closer = threading.Thread(target=v.close, daemon=True)
        closer.start()
        closer.join(16)   # 10 s until a daemon that does not end is killed
        if closer.is_alive():
            return "close() still waits after 16 s"
        sender.join(2)
        if sender.is_alive():
            return "the command that waited is still waiting"
        return "" if time.monotonic() - t < 14 else f"close() took {time.monotonic() - t:.1f} s"


def open_stuck() -> str:
    with tempfile.TemporaryDirectory() as d:
        v = make(d, "NOREADY")
        failed: list[str] = []

        def opening() -> None:
            try:
                v.open(timeout=2.0)
            except RuntimeError as e:
                failed.append(str(e))
        o = threading.Thread(target=opening, daemon=True)
        o.start()
        time.sleep(1.0)
        flood(v)
        o.join(12)
        return "open() still waits 13 s after it began" if o.is_alive() else "" if failed and "within 2 s" in failed[0] else f"it raised {failed}"


def late_tool() -> str:
    with tempfile.TemporaryDirectory() as d:
        v = make(d, "TOOL")
        go, calls = threading.Event(), [0]

        @v.tool
        def work() -> str:
            "d"
            calls[0] += 1
            if calls[0] == 1:
                go.wait(10)
                return "old"
            time.sleep(0.5)
            return "new"

        v.open()
        time.sleep(0.3)
        v.close()
        v.open()
        time.sleep(0.1)
        go.set()   # the first daemon's call returns while the second one's still runs
        time.sleep(1.0)
        v.close()
        got = [r["result"] for r in results(d)]
        return "" if got == ["new"] else f"the second daemon got {got}"


def surrogate_result() -> str:
    with tempfile.TemporaryDirectory() as d:
        v = make(d, "TOOL")

        @v.tool
        def work() -> str:
            "d"
            return os.fsdecode(b"Datei\xff.txt")

        v.open()
        end = time.monotonic() + 3
        while not results(d) and time.monotonic() < end:
            time.sleep(0.05)
        v.close()
        got = [r["result"] for r in results(d)]
        return "" if len(got) == 1 and json.loads(got[0])["error"] == "unwritable_result" else f"the daemon got {got}"


def folder_left() -> str:
    with tempfile.TemporaryDirectory() as d:
        before, tempfile.tempdir = tempfile.tempdir, d
        try:
            v = make(d, "STUCK")
            v.open()
            left = [x for x in os.listdir(d) if x.startswith("pi5peak-")]
            v.close()
        finally:
            tempfile.tempdir = before
        return "" if not left else f"{left} while the daemon runs"


CASES: list[tuple[str, Callable[[], str]]] = [
    ("close() while a command waits for a daemon that reads nothing", close_stuck),
    ("an open() out of time, the same", open_stuck),
    ("a tool that returns after its daemon was closed", late_tool),
    ("a tool result that cannot be sent", surrogate_result),
    ("the connection's folder", folder_left),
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
        print(("FAIL " if why else "ok   ") + name + (f": {why[:300]}" if why else ""), flush=True)
    print("PASS" if ran and not fails else f"{fails} FAILED")
    sys.stdout.flush()
    os._exit(0 if ran and not fails else 1)   # (a thread that waits must not hold up the end)


if __name__ == "__main__":
    main()
