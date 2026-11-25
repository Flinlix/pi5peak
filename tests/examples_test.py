#!/usr/bin/env python3
"""The examples that need no hardware run as documented: headless.py answers a recorded question
and writes its reply, tools.py calls a tool, voices.py answers in three voices. Each runs in a
temporary folder (they write WAV files)."""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(ROOT, "examples")
BENCH = os.path.join(ROOT, "pipeline", "bench", "audio")
env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "pipeline", "python"))
fails = 0


def run(name: str, args: list[str], want: list[str], files: list[str]) -> None:
    global fails
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run([sys.executable, os.path.join(EX, name)] + args, cwd=d, env=env, capture_output=True, text=True, timeout=300)
        written = [f for f in files if os.path.isfile(os.path.join(d, f)) and os.path.getsize(os.path.join(d, f)) > 44]
        missing = [w for w in want if w not in p.stdout] + [f for f in files if f not in written]
        if p.returncode or missing:
            fails += 1
            print(f"FAIL {name}: exit {p.returncode}, missing {missing}\n{p.stdout[-800:]}{p.stderr[-800:]}")
        else:
            print(f"PASS {name}")


run("headless.py", [os.path.join(BENCH, "q13.wav")], ["Canberra"], ["reply1.wav"])
run("tools.py", [], ["tool:  get_time", "1 tool call(s)"], [])
run("voices.py", [], ["Jette:", "Henrik:", "Nele:"], ["voice_Jette.wav", "voice_Henrik.wav", "voice_Nele.wav"])
print("all passed" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
