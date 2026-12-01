#!/usr/bin/env python3
"""Tool specs and arguments without the models (python/pi5peak/_tools.py): the spec each kind of
parameter gives, what is refused and why, and how a call's JSON arguments become the function's."""

import enum
import inspect
import os
import sys
from collections.abc import Callable
from typing import Annotated, Any, Literal, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from pi5peak import tool_spec  # noqa: E402
from pi5peak._tools import convert_arguments  # noqa: E402

fails = 0


class Color(enum.Enum):
    RED = "red"
    BLUE = "blue"


class Level(enum.Enum):
    LOW = 1
    HIGH = 2


class Mixed(enum.Enum):
    A = "a"
    B = 1


def check(what: str, got: Any, want: Any) -> None:
    global fails
    if got != want or repr(got) != repr(want):   # repr: 1, 1.0 and True are equal
        fails += 1
        print(f"FAIL {what}:\n  got  {got!r}\n  want {want!r}")


def refused(what: str, call: Callable[[], Any], error: type[Exception], text: str) -> None:
    global fails
    try:
        got = call()
    except error as e:
        if text not in str(e):
            fails += 1
            print(f"FAIL {what}: refused with another cause: {e}")
        return
    fails += 1
    print(f"FAIL {what}: not refused: {got!r}")


def one(annotation: Any) -> Any:
    """The schema of a parameter with this annotation."""
    def f(x): "d"  # noqa: E704
    f.__annotations__ = {"x": annotation}
    return tool_spec(f)["parameters"]["properties"]["x"]


for annotation, schema in (
    (str, {"type": "string"}), (bool, {"type": "boolean"}), (int, {"type": "integer"}), (float, {"type": "number"}),
    (list, {"type": "array"}), (tuple, {"type": "array"}), (dict, {"type": "object"}), (dict[str, int], {"type": "object"}),
    (list[int], {"type": "array", "items": {"type": "integer"}}),
    (tuple[str, ...], {"type": "array", "items": {"type": "string"}}),
    (list[list[bool]], {"type": "array", "items": {"type": "array", "items": {"type": "boolean"}}}),
    (int | None, {"type": "integer", "nullable": True}), (Optional[str], {"type": "string", "nullable": True}),
    (Literal["a", "b"], {"type": "string", "enum": ["a", "b"]}), (Literal[True, False], {"type": "boolean", "enum": [True, False]}),
    (Literal[1, 2], {"type": "integer", "enum": [1, 2]}),
    (Color, {"type": "string", "enum": ["red", "blue"]}), (Level, {"type": "integer", "enum": [1, 2]}),
    (Annotated[int, "minutes"], {"type": "integer", "description": "minutes"}),
    (Annotated[int, 5, "minutes"], {"type": "integer", "description": "minutes"}),
    (Annotated[int | None, "minutes"], {"type": "integer", "nullable": True, "description": "minutes"}),
):
    check(f"schema of {annotation}", one(annotation), schema)

for annotation, text in (
    (int | str, "one type or that type or None"), (int | str | None, "one type or that type or None"),
    (tuple[int, str], "one type for every item"), (tuple[int], "one type for every item"), (bytes, "unsupported parameter type"),
    (Mixed, "must be all str, all bool or all numbers"), (Literal[1, "a"], "must be all str, all bool or all numbers"),
    (Literal[True, 1], "must be all str, all bool or all numbers"),
):
    refused(f"schema of {annotation}", lambda annotation=annotation: one(annotation), TypeError, text)


class FloatLevel(enum.Enum):
    LOW = 0.5
    HIGH = 1


check("an Enum of numbers", one(FloatLevel), {"type": "number", "enum": [0.5, 1]})


def timer(minutes: Annotated[int, "Dauer"], label: str = "Timer", factor: float = float("inf"), color: Color = Color.RED) -> str:
    "Stellt einen Timer."
    return f"{minutes} {label} {factor} {color}"


# a default that JSON cannot write (inf, an object) is left out, and the parameter is still optional
check("a whole spec", tool_spec(timer), {
    "name": "timer", "description": "Stellt einen Timer.",
    "parameters": {"type": "object", "properties": {
        "minutes": {"type": "integer", "description": "Dauer"}, "label": {"type": "string", "default": "Timer"},
        "factor": {"type": "number"}, "color": {"type": "string", "enum": ["red", "blue"]}},
        "required": ["minutes"]}})
check("a given name and description", {k: v for k, v in tool_spec(timer, "t", "D").items() if k != "parameters"}, {"name": "t", "description": "D"})


def nothing() -> None:
    "Nichts."


check("without parameters", tool_spec(nothing), {"name": "nothing", "description": "Nichts.", "parameters": {"type": "object", "properties": {}}})


def keyword(*, x: int) -> None:
    "d"


check("a keyword-only parameter", tool_spec(keyword)["parameters"]["required"], ["x"])


def written(x: "int | None", c: "Color" = Color.RED) -> None:
    "d"


check("annotations written as text", tool_spec(written)["parameters"]["properties"], {
    "x": {"type": "integer", "nullable": True}, "c": {"type": "string", "enum": ["red", "blue"]}})


async def later() -> None:
    "d"


def undocumented() -> None:
    pass


def positional(x: int, /) -> None:
    "d"


def args(*x: int) -> None:
    "d"


def kwargs(**x: int) -> None:
    "d"


def unannotated(x):  # type: ignore[no-untyped-def]
    "d"


refused("an async tool", lambda: tool_spec(later), TypeError, "later: async tools are not supported")
refused("no description", lambda: tool_spec(undocumented), TypeError, "undocumented: a tool needs a description")
check("a description instead of a docstring", tool_spec(undocumented, description="D")["description"], "D")
for f in (positional, args, kwargs):
    refused(f.__name__, lambda f=f: tool_spec(f), TypeError, f"{f.__name__}: parameter x must be a named parameter")
refused("no annotation", lambda: tool_spec(unannotated), TypeError, "unannotated: parameter x needs a type annotation")


def takes(a: int, b: Color = Color.RED, c: tuple[Color, ...] = (), d: list[Level] | None = None, e: Annotated[Color, "x"] = Color.RED,
          f: tuple = (), g: list = [], h: dict[str, Any] = {}, i: int | str = 0, j: Optional[Color] = None) -> None:  # noqa: B006
    "d"


SIG = inspect.signature(takes)
check("converted arguments", convert_arguments(SIG, {
    "a": 1, "b": "blue", "c": ["red", "blue"], "d": [1, 2], "e": "blue", "f": [1], "g": [1], "h": {"k": [1]}, "i": "x", "j": "red"}),
    {"a": 1, "b": Color.BLUE, "c": (Color.RED, Color.BLUE), "d": [Level.LOW, Level.HIGH], "e": Color.BLUE, "f": (1,), "g": [1],
     "h": {"k": [1]}, "i": "x", "j": Color.RED})
check("only the given arguments, None as it is", convert_arguments(SIG, {"a": 1, "d": None}), {"a": 1, "d": None})
check("no list where a list is expected stays as it is", convert_arguments(SIG, {"a": 1, "c": "red", "g": "ab"}), {"a": 1, "c": "red", "g": "ab"})
refused("a missing argument", lambda: convert_arguments(SIG, {}), TypeError, "'a'")
refused("an unknown argument", lambda: convert_arguments(SIG, {"a": 1, "z": 2}), TypeError, "'z'")
refused("a value none of the Enum's", lambda: convert_arguments(SIG, {"a": 1, "b": "green"}), ValueError, "green")

print("PASS tool specs" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
