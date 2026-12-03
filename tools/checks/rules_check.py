#!/usr/bin/env python3
"""The project's rules name their tests, and the development guide names every test.

The numbered rules are in the "## Rules" section of each part's AGENTS.md. They are numbered 1, 2,
3, ... without a gap, and each ends with one line "Checked by: ", which names existing files
(`tests/x.py`, from the part's folder) or says "no automatic test". What a test covers of its rule
stands in brackets after it, and is for a reader to judge: this script only finds missing files,
lines and numbers. Exits 1 with each place found.
"""
import glob
import os
import re
import sys

PARTS = ("engines/stt", "engines/tts", "engines/llm", "pipeline")
GUIDE = "docs/guide/development.md"
# the tests that make test runs under these names; the other programs in the engines' tests/
# folders are benchmarks and comparisons, run by hand
TESTS = ("tools/checks/*_check.py", "tests/*_test.py", "pipeline/tests/*_test.py", "pipeline/tests/*_test.cpp")


def check_rules(part: str) -> list[str]:
    path = f"{part}/AGENTS.md"
    text = open(path, encoding="utf-8").read()
    section = re.search(r"^## Rules.*?\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not section:
        return [f"{path}: no section ## Rules"]
    rules = re.split(r"^(\d+)\. ", section.group(1), flags=re.M)[1:]
    numbers, bodies = [int(n) for n in rules[::2]], rules[1::2]
    found = [] if numbers and numbers == list(range(1, len(numbers) + 1)) else [f"{path}: the rules are numbered {numbers}"]
    for n, body in zip(numbers, bodies):
        lines = re.findall(r"^ {3}Checked by: (.*(?:\n {3}.*)*)", body, re.M)
        if len(lines) != 1:
            found.append(f"{path}: rule {n} has {len(lines)} lines \"Checked by: \", not 1")
            continue
        files = re.findall(r"`([^`]+)`", re.sub(r"\([^)]*\)", "", lines[0]))
        if not files and not lines[0].startswith("no automatic test"):
            found.append(f"{path}: rule {n} names no test and does not say \"no automatic test\"")
        found += [f"{path}: rule {n} names {f}, which does not exist" for f in files if not os.path.isfile(os.path.join(part, f))]
    return found


def main() -> int:
    found = [f for part in PARTS for f in check_rules(part)]
    guide = open(GUIDE, encoding="utf-8").read()
    for test in sorted(t for pattern in TESTS for t in glob.glob(pattern)):
        if os.path.splitext(test)[0] not in guide:
            found.append(f"{GUIDE}: does not name {test}")
    for f in found:
        print(f)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
