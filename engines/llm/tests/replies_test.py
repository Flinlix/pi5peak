#!/usr/bin/env python3
"""The model's greedy replies to the 14 questions of bench/conversation.txt must be those recorded in
tests/data/replies_expected.txt, and the same without the MTP drafter, and with the questions word by word
and speculated on (the stale drafts too). Speed work must not change a word.

With PI5PEAK_OTHER_BUILD=1 (tools/checks/sanitize.py) the replies are only compared with each other, and not
word by word, which waits in real time.

    python3 tests/replies_test.py [--update]    # from the llm folder; --update records them anew
"""
import os
import subprocess
import sys

EXPECTED = "tests/data/replies_expected.txt"
MODES = {"with the drafter": [], "without it": ["--no-mtp"], "word by word, speculated": ["--live", "200", "--eager"]}


def replies(options: list[str]) -> list[str]:
    """The last column (the reply) of each turn's line."""
    out = subprocess.run(["./build/g4", "bench", "models/gemma4-e2b.g4w", "bench/conversation.txt", *options],
                         capture_output=True, text=True, check=True).stdout
    return [line.split("\t")[-1] for line in out.splitlines() if line.split("\t")[0].isdigit()]


def main() -> int:
    other = os.environ.get("PI5PEAK_OTHER_BUILD") == "1"
    got = {mode: replies(options) for mode, options in MODES.items() if not (other and "--live" in options)}
    first = next(iter(got.values()))
    if "--update" in sys.argv:
        with open(EXPECTED, "w", encoding="utf-8") as f:
            f.write("\n".join(first) + "\n")
    with open(EXPECTED, encoding="utf-8") as f:
        want = first if other else f.read().splitlines()
    fails = 0
    for mode, lines in got.items():
        bad = [i for i in range(max(len(want), len(lines))) if want[i:i + 1] != lines[i:i + 1]]
        fails += bool(bad) or not lines
        print(f"{'FAIL' if bad or not lines else 'ok  '} {mode}: {len(lines) - len(bad)} of {len(want)} replies as {'the first' if other else 'recorded'}")
        for i in bad[:3]:
            print(f"     {i}: want {want[i:i + 1]}\n     {i}: got  {lines[i:i + 1]}")
    print("PASS" if not fails else "FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
