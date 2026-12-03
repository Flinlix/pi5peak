#!/usr/bin/env python3
"""limited.py SECONDS COMMAND...: run one step of the tests with a time limit.

Within the limit, the exit status is the command's (128 + the signal's number if one ended it).
Past it, the step is named and every process it started is shown with its threads: a Python
process by its Python stacks, any other by gdb, or without gdb by what /proc tells. Then all of
them are ended and the exit status is 124. They are ended too when this script is (Ctrl-C, a
stopped make). Input and output are the command's own, so it can stand in a shell pipeline.
"""
import os
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import time
from types import FrameType


def stat(pid: int) -> list[str]:
    """The fields of /proc/PID/stat after the name (state, parent, group, ...); [] once it is gone."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rpartition(")")[2].split()
    except OSError:
        return []


def tree(root: int) -> list[int]:
    """The running processes of the step: root, all that descend from it, and those of its session
    whose parent has ended (init is their parent then)."""
    info = {int(p): s for p in os.listdir("/proc") if p.isdigit() and (s := stat(int(p))) and s[0] not in "ZX"}
    found = {p for p, s in info.items() if p == root or int(s[3]) == root}
    while new := {p for p, s in info.items() if int(s[1]) in found} - found:
        found |= new
    return sorted(found)


def name(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        return "?"


def is_python(pid: int) -> bool:
    try:
        return os.path.basename(os.readlink(f"/proc/{pid}/exe")).startswith("python")
    except OSError:
        return False


def threads(pid: int) -> str:
    if gdb := shutil.which("gdb"):
        try:
            p = subprocess.run([gdb, "-nx", "-batch", "-p", str(pid), "-ex", "thread apply all backtrace 20"],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=60)
            if "Thread " in p.stdout:
                return p.stdout[p.stdout.index("Thread "):]
        except subprocess.TimeoutExpired:
            pass
    out = ""
    for t in sorted(os.listdir(f"/proc/{pid}/task"), key=int):
        fields = []
        for what in ("comm", "wchan", "syscall"):
            try:
                with open(f"/proc/{pid}/task/{t}/{what}") as f:
                    fields.append(f"{what} {f.read().strip()}")
            except OSError:
                pass
        out += f"thread {t}: {', '.join(fields)}\n"
    return out


def show(root: int) -> None:
    pids = tree(root)
    for pid in pids:
        print(f"--- process {pid}: {name(pid)[:300]}", file=sys.stderr, flush=True)
        if is_python(pid):   # faulthandler (PYTHONFAULTHANDLER below) prints its stacks and ends it
            try:
                os.kill(pid, signal.SIGABRT)
            except ProcessLookupError:
                pass
            time.sleep(1)
        else:
            try:
                print(threads(pid), file=sys.stderr, flush=True)
            except OSError as e:
                print(f"(its threads cannot be read: {e})", file=sys.stderr, flush=True)
    end(pids)   # a daemon whose Python parent has just ended is not found below root any more


def end(pids: list[int]) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def stopped(signum: int, frame: FrameType | None) -> None:
    raise SystemExit(128 + signum)


def main() -> int:
    if len(sys.argv) < 3 or not sys.argv[1].isdigit() or int(sys.argv[1]) == 0:
        print("usage: limited.py SECONDS COMMAND...", file=sys.stderr)
        return 2
    limit, command = int(sys.argv[1]), sys.argv[2:]
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, stopped)
    resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))   # SIGABRT leaves no core file
    try:
        p = subprocess.Popen(command, start_new_session=True, env=dict(os.environ, PYTHONFAULTHANDLER="1"))
    except OSError as e:
        print(f"limited.py: cannot run {command[0]}: {e.strerror}", file=sys.stderr)
        return 127
    try:
        rc = p.wait(limit)
        return rc if rc >= 0 else 128 - rc
    except subprocess.TimeoutExpired:
        print(f"\nTIME LIMIT: {shlex.join(command)} (in {os.getcwd()}) was not done after {limit} s", file=sys.stderr, flush=True)
        show(p.pid)
        return 124
    finally:
        end(tree(p.pid))


if __name__ == "__main__":
    sys.exit(main())
