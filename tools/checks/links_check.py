#!/usr/bin/env python3
"""Every link between the repository's files works, and every results folder is in its index.

Reads the Markdown files git tracks (not the measured results themselves, nor third-party
checkouts): a link [text](target) to a file of the repository must name one that exists. Each
part's results/ folder holds only folders named YYYY-MM-DD-topic, each listed in its README.md.
Exits 1 with each place found.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
FOLDER = re.compile(r"^\d{4}-\d{2}-\d{2}-[a-z0-9][a-z0-9-]*$")
PARTS = ("engines/stt", "engines/llm", "engines/tts", "pipeline")


# the documentation build writes docs/decisions/ from the parts' records (docs/conf.py)
DECISIONS = {"pipeline": "pipeline", "stt": "engines/stt", "llm": "engines/llm", "tts": "engines/tts"}


def generated(path: str) -> bool:
    parts = path.split("/")
    if parts[:2] != ["docs", "decisions"]:
        return False
    if parts[2:] == ["index.md"]:
        return True
    return (len(parts) == 4 and parts[2] in DECISIONS
            and os.path.isfile(os.path.join(ROOT, DECISIONS[parts[2]], "docs", "decisions", parts[3])))


def links(files: list[str]) -> list[str]:
    found = []
    for f in files:
        text = open(os.path.join(ROOT, f), encoding="utf-8").read()
        text = re.sub(r"```.*?```", "", text, flags=re.S)   # code blocks hold no links
        for m in LINK.finditer(text):
            target = m.group(1).split("#")[0]
            if not target or re.match(r"^[a-z]+:", target):
                continue
            path = os.path.normpath(os.path.join(os.path.dirname(f), target))
            if not os.path.exists(os.path.join(ROOT, path)) and not generated(path):
                line = text.count("\n", 0, m.start()) + 1
                found.append(f"{f}:{line}: the link to {m.group(1)} names no file")
    return found


def results() -> list[str]:
    found = []
    for part in PARTS:
        folder = os.path.join(ROOT, part, "results")
        index = os.path.join(folder, "README.md")
        listed = open(index, encoding="utf-8").read() if os.path.isfile(index) else ""
        if not listed:
            found.append(f"{part}/results: no README.md")
        for name in sorted(os.listdir(folder)):
            if name == "README.md":
                continue
            if not os.path.isdir(os.path.join(folder, name)) or not FOLDER.match(name):
                found.append(f"{part}/results/{name}: not a folder named YYYY-MM-DD-topic")
            elif f"]({name}/)" not in listed:
                found.append(f"{part}/results/{name}: not in {part}/results/README.md")
    return found


def main() -> int:
    tracked = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.md"],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    files = [f for f in tracked if f and "/results/" not in f and "/third_party/" not in f
             and os.path.isfile(os.path.join(ROOT, f))]
    files += [f"{p}/results/README.md" for p in PARTS if os.path.isfile(os.path.join(ROOT, p, "results", "README.md"))]
    found = links(files) + results()
    for f in found:
        print(f)
    print(f"links: {len(files)} files read, {len(found)} found")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
