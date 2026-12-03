#!/usr/bin/env python3
"""make mutation: do the tests without models notice mistakes in the code they cover?

Makes one small mistake at a time in a copy of a file (a comparison turned around, "and" for "or", a
number one higher, a statement left out, ...) and runs the file's test on it. A mistake no test
notices is listed as SURVIVED. Not every one is a gap: some mistakes change nothing that can be seen.
So a reader judges the list, and the exit status is 1 only if a test fails without any mistake, or no
mistake could be made. Text in quotes (such as the abbreviations' list) is not changed.

    python3 tools/checks/mutation.py [sentences] [wake] [tools]    # default: all three; by hand, some minutes
"""
import concurrent.futures
import difflib
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tokenize

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CXX = ["g++", "-O1", "-std=c++17", "-w"]
TIMEOUT = 20   # a mistake can make a loop endless, which the test's time limit notices

# (what is found in the code, what stands there instead)
BOTH = [(r"==", "!="), (r"!=", "=="), (r"<=", "<"), (r">=", ">"), (r"(?<=\s)<(?=\s)", "<="), (r"(?<=\s)>(?=\s)", ">="),
        (r"(?<=\s)\+(?=\s)", "-"), (r"(?<=\s)-(?=\s)", "+"), (r"\+=", "-=")]
CPP = BOTH + [(r"&&", "||"), (r"\|\|", "&&"), (r"\+\+", "--"), (r"\btrue\b", "false"), (r"\bfalse\b", "true"),
              (r"\bcontinue;", "break;"), (r"\bbreak;", "continue;"), (r"!(?=[\w(])", "")]
PY = BOTH + [(r"\band\b", "or"), (r"\bor\b", "and"), (r"\bis not\b", "is"), (r"\bis\b(?! not)", "is not"), (r"\bnot\b(?! in\b)", ""),
             (r"\bnot in\b", "in"), (r"(?<!not )\bin\b", "not in"), (r"\bTrue\b", "False"), (r"\bFalse\b", "True")]

# name -> the file, its test, the other files both need, and the expected output of the test, if it prints one
TARGETS = {
    "sentences": ("pipeline/src/sentences.cpp", "pipeline/tests/split_test.cpp", ["pipeline/src/sentences.h"], "pipeline/tests/data/split_expected.txt"),
    "wake": ("pipeline/src/wake.cpp", "pipeline/tests/wake_test.cpp", ["pipeline/src/wake.h"], ""),
    "tools": ("pipeline/python/pi5peak/_tools.py", "pipeline/tests/tool_spec_test.py", ["pipeline/python/pi5peak"], ""),
}


def masked(path: str, text: str) -> str:
    """The text with comments and quoted text as spaces of the same length (Python's docstrings too)."""
    chars = list(text)

    def blank(a: int, b: int) -> None:
        for i in range(a, b):
            if chars[i] != "\n":
                chars[i] = " "
    if path.endswith(".py"):
        starts = [0]
        for line in text.splitlines(keepends=True):
            starts.append(starts[-1] + len(line))
        for t in tokenize.generate_tokens(io.StringIO(text).readline):
            # an f-string is several tokens from Python 3.12 on
            if t.type in (tokenize.STRING, tokenize.COMMENT) or tokenize.tok_name[t.type].startswith("FSTRING"):
                blank(starts[t.start[0] - 1] + t.start[1], starts[t.end[0] - 1] + t.end[1])
    else:
        for m in re.finditer(r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])+'|^\s*#[^\n]*", text, re.S | re.M):
            blank(*m.span())
    return "".join(chars)


def mutants(path: str, text: str) -> list[str]:
    code, python = masked(path, text), path.endswith(".py")
    out = [text[:m.start()] + new + text[m.end():] for old, new in (PY if python else CPP) for m in re.finditer(old, code)]
    out += [text[:m.start()] + str(int(m[0]) + 1) + text[m.end():] for m in re.finditer(r"(?<![\w.])\d+(?![\w.])", code)]
    if not python:   # a statement of its own left out: an assignment, a step or a call on its own line
        statement = r"^[ \t]*(?!(?:return|const|auto|size_t|bool|int|unsigned|std::string|std::vector|static|using)\b)[\w:.\[\]>*-]+[ \t]*(?:[-+]?=(?!=)|\(|\+\+|--)[^{}\n]*;"
        out += [text[:m.start()] + text[m.end():] for m in re.finditer(statement, code, re.M)]
    else:   # an assignment or a call in a function left out (pass keeps its block)
        for m in re.finditer(r"^([ \t]+)(?:[\w.]+(?:\[[^\n]*?\])?[ \t]*=(?!=)|[\w.]+\()[^\n]*$", code, re.M):
            out.append(text[:m.end(1)] + "pass" + text[m.end():])
    return list(dict.fromkeys(m for m in out if m != text))


def run_test(name: str, text: str) -> str:
    """"passed", "failed" or "invalid" (it does not compile) for the target's test with this text as its file."""
    path, test, needs, expected = TARGETS[name]
    with tempfile.TemporaryDirectory(prefix="pi5peak-mutation-") as d:
        for f in [test, *needs]:
            src, dst = os.path.join(ROOT, f), os.path.join(d, f)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                shutil.copy(src, dst)
        with open(os.path.join(d, path), "w", encoding="utf-8") as fh:
            fh.write(text)
        if path.endswith(".py"):
            try:
                compile(text, path, "exec")
            except SyntaxError:
                return "invalid"
            command = [sys.executable, "-B", os.path.join(d, test)]
        else:
            binary = os.path.join(d, "test")
            if subprocess.run([*CXX, os.path.join(d, path), os.path.join(d, test), "-o", binary], capture_output=True).returncode:
                return "invalid"
            command = [binary]
        # a mistake can also make the test take all the memory: 2 GB of address space, no core file
        command = ["sh", "-c", "ulimit -v 2000000; ulimit -c 0; exec \"$@\"", "sh", *command]
        try:
            p = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            return "failed"
        if p.returncode or (expected and p.stdout != open(os.path.join(ROOT, expected), "rb").read()):
            return "failed"
        return "passed"


def main() -> int:
    names = sys.argv[1:] or list(TARGETS)
    if unknown := [n for n in names if n not in TARGETS]:
        print(f"mutation.py: unknown target {unknown[0]} ({', '.join(TARGETS)})", file=sys.stderr)
        return 2
    for name in names:
        path = TARGETS[name][0]
        text = open(os.path.join(ROOT, path), encoding="utf-8").read()
        if (state := run_test(name, text)) != "passed":
            print(f"{path}: its test gives \"{state}\" without any mistake")
            return 1
        found = mutants(path, text)
        with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
            results = list(pool.map(lambda m: run_test(name, m), found))   # noqa: B023 (used before name changes)
        survived = [m for m, r in zip(found, results) if r == "passed"]
        for m in survived:
            lines = [x for x in difflib.unified_diff(text.splitlines(), m.splitlines(), lineterm="", n=0)]
            at = re.search(r"-(\d+)", next(x for x in lines if x.startswith("@@")))
            print(f"SURVIVED {path}:{at[1] if at else '?'}")
            print("\n".join("  " + x for x in lines if not x.startswith(("---", "+++", "@@"))))
        noticed, valid = results.count("failed"), len(found) - results.count("invalid")
        print(f"{path}: {noticed} of {valid} mistakes noticed, {len(survived)} survived ({len(found) - valid} do not compile)\n", flush=True)
        if not valid:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
