#!/usr/bin/env python3
"""Every step of make check and make test runs with a time limit (tools/checks/limited.py).

Reads the recipes as make would run them (make -n: nothing is built or run) and looks for a test
program (tests/..., build/...) or a Python module started without one. Exits 1 with each found.
"""
import os
import re
import subprocess
import sys

TARGETS = {".": ["check", "test", "test-nomodels"], "engines/common": ["test"], "engines/stt": ["test"], "engines/tts": ["test"], "engines/llm": ["test", "tools-check", "tool-test"], "pipeline": ["test"]}
PROGRAM = re.compile(r"^(?:\S*python3?\s+(?:tests/|tools/|-m\s)|(?:\./)?build/|timeout\s)")


def main() -> int:
    env = {k: v for k, v in os.environ.items() if k not in ("MAKEFLAGS", "MAKELEVEL", "MFLAGS")}
    found, limited = [], 0
    for folder, targets in TARGETS.items():
        # the root's recipes start make in the parts, which -n runs too: MAKE=true leaves them out
        command = ["make", "-n", "-C", folder, "--no-print-directory", *targets] + (["MAKE=true"] if folder == "." else [])
        p = subprocess.run(command, capture_output=True, text=True, env=env)
        if p.returncode:
            print(f"{' '.join(command)} failed:\n{p.stderr}")
            return 1
        for line in p.stdout.replace("\\\n", " ").splitlines():
            for step in re.split(r"\|\|?|;|&&|\bdo\b|\bthen\b", line):
                step = step.strip().lstrip("@")
                limited += "tools/checks/limited.py " in step
                if PROGRAM.search(step) and "tools/checks/limited.py " not in step:
                    found.append(f"{folder}: no time limit: {step}")
    if not limited:
        found.append("no step with a time limit was found: this check reads the recipes wrongly")
    for f in found:
        print(f)
    if not found:
        print(f"{limited} steps, each with a time limit")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
