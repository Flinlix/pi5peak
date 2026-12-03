#!/usr/bin/env python3
"""The public interface is the one written down in tools/checks/public_api.txt (docs/guide/compatibility.md
says what that means for a version).

The Python part: every name pi5peak exports, with its signature, and the public methods and
attributes of its classes. The socket part, read from pipeline/src/server.cpp: the messages the daemon
takes with their keys, the config's keys, and the events it sends with their fields. Each of their names must
also stand in pipeline/docs/reference/protocol.md.

    python3 tools/checks/api_check.py [--update]    # --update writes the list anew, for a deliberate change
"""
import ast
import difflib
import inspect
import os
import re
import sys
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIST = os.path.join(ROOT, "tools", "checks", "public_api.txt")
SERVER = os.path.join(ROOT, "pipeline", "src", "server.cpp")
PROTOCOL = os.path.join(ROOT, "pipeline", "docs", "reference", "protocol.md")
CLIENT = os.path.join(ROOT, "pipeline", "python", "pi5peak", "_client.py")
sys.path.insert(0, os.path.join(ROOT, "pipeline", "python"))
import pi5peak  # noqa: E402


def attributes() -> list[str]:
    """The public attributes Pi5peak sets on itself (self.name), from its source."""
    found = set()
    for cls in ast.parse(open(CLIENT, encoding="utf-8").read()).body:
        if isinstance(cls, ast.ClassDef) and cls.name == "Pi5peak":
            for n in ast.walk(cls):
                if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name) and n.value.id == "self":
                    found.add(n.attr)
    return sorted(a for a in found if not a.startswith("_"))


def python_part() -> list[str]:
    out = []
    for name in sorted(pi5peak.__all__):
        obj: Any = getattr(pi5peak, name)
        if name == "Voice":
            out += [f"pi5peak.Voice[{k!r}]: {v if isinstance(v, str) else getattr(v, '__forward_arg__', v)}" for k, v in obj.__annotations__.items()]
        elif inspect.isclass(obj) and obj.__module__.startswith("pi5peak"):
            out.append(f"pi5peak.{name}{inspect.signature(obj)}")
            for m, f in sorted(vars(obj).items()):
                if inspect.isfunction(f) and (not m.startswith("_") or m in ("__enter__", "__exit__")):
                    out.append(f"pi5peak.{name}.{m}{inspect.signature(f)}")
                elif isinstance(f, property):
                    out.append(f"pi5peak.{name}.{m} (property)")
            out += [f"pi5peak.{name}.{a} (attribute)" for a in attributes()]
        elif inspect.isfunction(obj):
            out.append(f"pi5peak.{name}{inspect.signature(obj)}")
        elif name == "__version__":
            out.append("pi5peak.__version__: str")   # its value changes with each release
        else:
            out.append(f"pi5peak.{name} = {obj!r}")
    return out


def socket_part() -> list[str]:
    s = open(SERVER, encoding="utf-8").read()
    names = lambda text: [n for n in re.findall(r'"(\w+)"', text) if n != "type"]   # noqa: E731
    out = {}
    # config: the keys of k.only, and of b.only for the object named just before it
    config = s[s.index("auto configure = "):s.index("auto handle = ")]
    out["message config"] = names(re.search(r"k\.only\(\{(.*?)\}\)", config, re.S)[1])   # type: ignore[index]
    for obj, keys in re.findall(r'k\.object\("(\w+)"\)\).*?b\.only\(\{(.*?)\}\)', config, re.S):
        out[f"message config.{obj}"] = names(keys)
    handle = s[s.index("auto handle = "):]
    for t, body in re.findall(r'type == "(\w+)"\)(.*?)(?=type == "|unknown message type)', handle, re.S):
        if t != "config":
            only = re.search(r"k\.only\(\{(.*?)\}\)", body, re.S)
            out[f"message {t}"] = names(only[1]) if only else []
    # events: what is put into one object from its type until it is sent or returned
    for var, types, body in re.findall(r'put\((\w+), "type", S\(([^;]*?)\)\);(.*?)(?=\.send\(\1\)|return \1;)', s, re.S):
        fields = re.findall(rf'put\({var}, "(\w+)"', body)
        for t in re.findall(r'"(\w+)"', types):
            key = f"event {t}"
            out[key] = out.get(key, []) + [f for f in fields if f not in out.get(key, [])]
            if "ms_from_release" in fields:
                out[f"{key}.ms_from_release"] = re.findall(r'put\(ms, "(\w+)"', body)
    return [f"{k}: {', '.join(sorted(v)) or '(no fields)'}" for k, v in sorted(out.items())]


def main() -> int:
    socket = socket_part()
    now = ["# Python package", *python_part(), "", "# daemon socket", *socket]
    # the parsing itself: the known ends of both lists must be there
    for want in ("message config: ", "message config.button: ", "message tool_result: id, result", "message shutdown: ",
                 "event turn: ", "event turn.ms_from_release: ", "event press: source", "event error: message, request"):
        if not any(line.startswith(want) for line in socket):
            print(f"{os.path.relpath(SERVER, ROOT)}: no line \"{want}...\" was read: this check reads the source wrongly")
            return 1
    protocol, missing = open(PROTOCOL, encoding="utf-8").read(), []
    for line in socket:
        what, _, fields = line.partition(": ")
        own = [what.split()[1].split(".")[-1]]
        missing += [f"{what}: {n}" for n in own + ([] if fields == "(no fields)" else fields.split(", ")) if not re.search(rf"\b{n}\b", protocol)]
    for m in missing:
        print(f"{os.path.relpath(PROTOCOL, ROOT)} does not name {m}")
    if "--update" in sys.argv[1:]:
        open(LIST, "w", encoding="utf-8").write("\n".join(now) + "\n")
        print(f"{os.path.relpath(LIST, ROOT)} written: {len(now)} lines")
        return 1 if missing else 0
    old = open(LIST, encoding="utf-8").read().splitlines() if os.path.isfile(LIST) else []
    if old != now:
        print("the public interface differs from tools/checks/public_api.txt (- written down, + now):")
        print("\n".join(line for line in difflib.unified_diff(old, now, lineterm="", n=0) if not line.startswith(("---", "+++", "@@"))))
        print("If that is meant, see docs/guide/compatibility.md and run tools/checks/api_check.py --update.")
        return 1
    if not missing:
        print(f"public interface: {sum(1 for x in now if x and not x.startswith('#'))} entries, as written down")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
