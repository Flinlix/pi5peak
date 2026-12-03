#!/usr/bin/env python3
"""The time limit of the test steps (tools/checks/limited.py): the command's exit status, output and
input pass through; a step past its limit is named, its threads are shown, and what it started is
ended, also when limited.py itself is stopped."""
import os
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "checks")
LIMITED = [sys.executable, os.path.join(HERE, "limited.py")]
fails = 0

# a step that hangs in a function, beside a child in a session of its own (as a daemon may be)
HANG = """
import subprocess, sys, time
def stuck_here():
    time.sleep(600)
c = subprocess.Popen(["sleep", "601"], start_new_session=True)
open(sys.argv[1], "w").write(str(c.pid))
stuck_here()
"""


def check(what: str, ok: bool, detail: str = "") -> None:
    global fails
    fails += not ok
    print(("ok   " if ok else "FAIL ") + what + ("" if ok else f"\n{detail}"))


def gone(pid: int) -> bool:
    for _ in range(50):
        try:
            with open(f"/proc/{pid}/stat") as f:
                if f.read().rpartition(")")[2].split()[0] in "ZX":
                    return True
        except OSError:
            return True
        time.sleep(0.1)
    return False


def child(path: str) -> int:
    for _ in range(100):
        if os.path.isfile(path) and (text := open(path).read()):
            return int(text)
        time.sleep(0.1)
    raise SystemExit("the step did not start")


p = subprocess.run(LIMITED + ["20", "sh", "-c", "cat; exit 3"], input="through\n", capture_output=True, text=True, timeout=60)
check("the exit status, the input and the output pass through", p.returncode == 3 and p.stdout == "through\n" and not p.stderr, repr(p))
p = subprocess.run(LIMITED + ["20", "sh", "-c", "kill -SEGV $$"], capture_output=True, text=True, timeout=60)
check("a crash is a failure", p.returncode == 128 + signal.SIGSEGV, repr(p))
p = subprocess.run(LIMITED + ["20", "/no/such/program"], capture_output=True, text=True, timeout=60)
check("a program that cannot start is a failure", p.returncode == 127 and "/no/such/program" in p.stderr, repr(p))

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "pid")
    p = subprocess.run(LIMITED + ["2", sys.executable, "-c", HANG, path], capture_output=True, text=True, timeout=180)
    check("past the limit: status 124, and the step is named", p.returncode == 124 and "TIME LIMIT" in p.stderr and "after 2 s" in p.stderr, p.stderr)
    check("the Python function it hangs in is shown", "in stuck_here" in p.stderr, p.stderr)
    check("and its child with its threads", "sleep 601" in p.stderr and "hread " in p.stderr.split("sleep 601")[-1], p.stderr)
    check("the child is ended", gone(child(path)))

    path = os.path.join(d, "pid2")
    q = subprocess.Popen(LIMITED + ["100", sys.executable, "-c", HANG, path], stderr=subprocess.DEVNULL)
    pid = child(path)
    q.terminate()
    check("stopped from outside: its own status", q.wait(30) == 128 + signal.SIGTERM)
    check("and the child is ended too", gone(pid))

print("all passed" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
