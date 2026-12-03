#!/usr/bin/env python3
"""make sanitize: the tests with AddressSanitizer and UndefinedBehaviorSanitizer.

They find what a normal build may hide: reads and writes outside an object or after its end, leaks, and
undefined behavior such as signed overflow, bad shifts and misaligned access. The first one found ends
its test.

Everything is built in a copy of the working tree, build/sanitize/tree, with the normal optimization,
so that make's own builds stay as they are. The copy links to the models, and the tests get a home
folder of their own for the caches. It needs the models converted already (run make test once), and
takes much longer than make test, so it is run by hand and before a release. All parts are run even
after one fails.

    python3 tools/checks/sanitize.py [stt] [tts] [llm] [pipeline]    # default: all four

ThreadSanitizer is not part of it: GCC's (14.2) does not start on the Pi 5's standard kernel, whose
programs have 47 bits of address space ("unsupported VMA range").
"""
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(ROOT, "build", "sanitize")
TREE = os.path.join(BASE, "tree")
# as the Makefiles, plus the sanitizers; without -Werror, as they bring warnings of their own
FLAGS = ("-O3 -mcpu=cortex-a76 -std=c++17 -pthread -g -fno-omit-frame-pointer "
         "-fsanitize=address,undefined -fno-sanitize-recover=all")
TARGETS = {"common": ["test"], "stt": ["test"], "tts": ["test"], "llm": ["test", "tools-check", "tool-test"], "pipeline": ["test"]}
FOLDERS = {"common": "engines/common", "stt": "engines/stt", "tts": "engines/tts", "llm": "engines/llm", "pipeline": "pipeline"}
CONVERTED = ("engines/stt/models/nemo/pk-i8b256.pkw", "engines/llm/models/gemma4-e2b.g4w", *(f"engines/tts/models/{x}/p40-q8-dd0.p40w" for x in ("de", "en")))


def copy_tree() -> None:
    """The files of the working tree as git sees them (not the ignored ones); only changed ones are
    written, so that make builds only what changed."""
    listed = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                            cwd=ROOT, capture_output=True, check=True).stdout.decode().split("\0")
    files = {f for f in listed if f and "/results/" not in f and os.path.isfile(os.path.join(ROOT, f))}
    for f in files:
        src, dst = os.path.join(ROOT, f), os.path.join(TREE, f)
        if os.path.isfile(dst) and open(src, "rb").read() == open(dst, "rb").read():
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src, dst)
    for folder, dirs, names in os.walk(TREE):   # os.walk does not follow the links to the models
        dirs[:] = [d for d in dirs if d not in ("build", "__pycache__")]
        for name in names:
            path = os.path.join(folder, name)
            if not os.path.islink(path) and os.path.relpath(path, TREE) not in files:
                os.remove(path)   # deleted from the working tree since
    for part in ("stt", "llm", "tts"):
        link = os.path.join(TREE, FOLDERS[part], "models")
        if not os.path.lexists(link):
            os.symlink(os.path.realpath(os.path.join(ROOT, FOLDERS[part], "models")), link)


def main() -> int:
    parts = sys.argv[1:] or list(TARGETS)
    if unknown := [p for p in parts if p not in TARGETS]:
        print(f"sanitize.py: unknown part {unknown[0]} (common, stt, tts, llm, pipeline)", file=sys.stderr)
        return 2
    for f in CONVERTED:   # or a sanitized build would write it next to the models
        if not os.path.isfile(os.path.join(ROOT, f)):
            print(f"sanitize.py: no {f}: run make test first", file=sys.stderr)
            return 1
    copy_tree()
    home = os.path.join(BASE, "home")
    shutil.rmtree(home, ignore_errors=True)   # the voices and the system prompt are prepared anew each time
    os.makedirs(home)
    env = {k: v for k, v in os.environ.items() if k not in ("MAKEFLAGS", "MAKELEVEL", "MFLAGS", "PYTHONPATH", "XDG_CACHE_HOME")}
    env.update(HOME=home, ASAN_OPTIONS="detect_stack_use_after_return=1:strict_string_checks=1",
               UBSAN_OPTIONS="print_stacktrace=1", PI5PEAK_OTHER_BUILD="1")
    failed = []
    for part in parts:
        t0 = time.monotonic()
        print(f"=== {part}", flush=True)
        # the limits of make test are for the normal build; -B is not needed, the copy has its own objects
        p = subprocess.run(["make", "-k", "-C", os.path.join(TREE, FOLDERS[part]), *TARGETS[part], f"CXXFLAGS={FLAGS}",
                            f"T=python3 {TREE}/tools/checks/limited.py 1200", f"TM=python3 {TREE}/tools/checks/limited.py 3600"], env=env)
        failed += [part] if p.returncode else []
        print(f"=== {part}: {'FAILED' if p.returncode else 'passed'} after {time.monotonic() - t0:.0f} s", flush=True)
    print("sanitize: " + (f"FAILED: {', '.join(failed)}" if failed else "all passed"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
