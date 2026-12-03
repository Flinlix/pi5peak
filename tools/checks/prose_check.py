#!/usr/bin/env python3
"""The prose rule: no em dash (U+2014) in the repository's prose.

Prose is Markdown outside code spans and code blocks, and the comments of Python, C++ and shell
files (with every Makefile and the git hooks). Left alone: text that is data rather than prose (test inputs, a copied third-party
template, generated tables, measured results) and the character where code handles it (string
and character literals). Exits 1 with each place found.
"""
import os
import re
import subprocess
import sys

DASH = "\u2014"
# data, not prose: what a test feeds in, a copy of a third party's file, generated tables, results
SKIP = re.compile(r"(^|/)(results|data)/|/tests/[^/]*corpus[^/]*\.txt$|^engines/llm/docs/reference/gemma4-chat-template\.jinja$|\.inc$|\.jsonl$|\.tsv$|\.wav$")


def markdown(text: str) -> list[tuple[int, str]]:
    out, fenced = [], False
    for n, line in enumerate(text.split("\n"), 1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if not fenced:
            out.append((n, re.sub(r"`[^`]*`", "", line)))
    return out


def comments(text: str, marker: str) -> list[tuple[int, str]]:
    out, block = [], False
    # literals are data, up to the comment: in it an apostrophe begins none
    tokens = re.compile(r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|" + ("(//.*|/\\*.*)" if marker == "//" else "(#.*)"))
    for n, line in enumerate(text.split("\n"), 1):
        code = line if block else tokens.sub(lambda m: m[1] or '""', line)
        if marker == "//":
            if block:
                end = code.find("*/")
                out.append((n, code if end < 0 else code[:end]))
                block = end < 0
                continue
            start = code.find("/*")
            if start >= 0 and "//" not in code[:start]:
                end = code.find("*/", start)
                out.append((n, code[start:] if end < 0 else code[start:end]))
                block = end < 0
        i = code.find(marker)
        if i >= 0:
            out.append((n, code[i:]))
    return out


def main() -> int:
    # the working tree as it will be committed: tracked files and new ones not yet added (not the
    # git-ignored), less those deleted but not yet removed from the index
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                           capture_output=True, text=True, check=True).stdout.split()
    found = []
    for path in files:
        if SKIP.search(path) or not os.path.isfile(path):
            continue
        if path.endswith((".md", ".cff")):
            parts = markdown(open(path, encoding="utf-8").read())
        elif path.endswith((".py", ".sh", ".toml", ".yml", ".yaml", "Makefile")) or path.startswith("scripts/hooks/"):
            parts = comments(open(path, encoding="utf-8").read(), "#")
        elif path.endswith((".cpp", ".h", ".c", ".in", ".html")):
            parts = comments(open(path, encoding="utf-8").read(), "//")
        else:
            continue
        found += [f"{path}:{n}: {s.strip()}" for n, s in parts if DASH in s]
    for f in found:
        print(f"em dash in prose: {f}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
