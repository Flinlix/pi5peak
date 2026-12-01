#!/usr/bin/env python3
"""The Python examples in the README and the guides work (the programs in examples/ are run by
examples_test.py).

Every ```python block has a case here, so a new one fails until it gets its own. A block that
needs no hardware runs as it stands. One with devices runs up to open(); its settings go to the
daemon with the names of devices that do not exist, which checks every setting and then fails to
open the first device: nothing is opened, and no model is loaded. A "..." in a block stands
for the reader's own code, and its case says what is run in its place.

    python3 tests/docs_examples_test.py [--no-models]    # without the cases that load the models
"""
import glob
import os
import re
import sys
import threading
from collections.abc import Callable
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pipeline", "python"))
import pi5peak  # noqa: E402
from pi5peak import Pi5peak, tool_spec  # noqa: E402

MODELS = "--no-models" not in sys.argv[1:]
NO_DEVICE = "pi5peak_no_such_device"
Names = dict[str, Any]


class NotOpened(Pi5peak):
    """A Pi5peak whose daemon is not started: the example's code and calls run, its devices do not open."""

    def open(self, timeout: float = 180.0) -> Pi5peak:
        return self

    def wait(self) -> None:
        pass


def run(code: str, where: str, names: Names) -> Names:
    exec(compile(code, where, "exec"), names)
    return names


def settings_accepted(config: dict[str, Any]) -> None:
    """The daemon takes every setting, and fails only at the first device, which does not exist."""
    cfg = {k: dict(v) if isinstance(v, dict) else v for k, v in config.items()}
    assert cfg.get("playback") and cfg.get("capture") and cfg.get("button"), "an example without its devices"
    cfg["playback"]["device"] = cfg["capture"]["device"] = NO_DEVICE
    cfg["button"]["chip"] = "/dev/" + NO_DEVICE
    try:
        with Pi5peak(cfg):
            pass
    except RuntimeError as e:
        assert NO_DEVICE in str(e) and "config:" not in str(e), f"refused for another cause: {e}"
    else:
        raise AssertionError("a device that does not exist was opened")


def with_imports(code: str, where: str, **names: Any) -> Names:
    """Runs a block whose own imports of pi5peak give NotOpened instead of Pi5peak."""
    real = pi5peak.Pi5peak
    pi5peak.Pi5peak = NotOpened   # type: ignore[misc]
    try:
        return run(code, where, dict(names))
    finally:
        pi5peak.Pi5peak = real   # type: ignore[misc]


def quick_start(code: str, where: str) -> None:
    a = with_imports(code, where)["assistant"]
    assert list(a._tools) == ["get_time"] and {"final", "sentence"} <= set(a._handlers), "the tool or a handler is missing"
    settings_accepted(a.config)


def devices(code: str, where: str) -> None:
    settings_accepted(run(code, where, {})["config"])


def tools(code: str, where: str) -> None:
    n = run(code, where, {"assistant": NotOpened({})})
    assert n["set_light"]("Küche", True) == "Licht im Küche ist an."
    light, timer = tool_spec(n["set_light"])["parameters"], tool_spec(n["set_timer"])["parameters"]
    assert light["properties"]["room"]["enum"] == ["Küche", "Wohnzimmer"] and light["required"] == ["room", "on"], light
    assert timer["properties"]["minutes"]["description"] == "Dauer in Minuten" and timer["required"] == ["minutes"], timer


def yield_policy(code: str, where: str) -> None:
    assert code.count("Pi5peak({...}") == 1   # the reader's own config
    n = run(code.replace("Pi5peak({...}", "Pi5peak({}"), where, {"Pi5peak": NotOpened})
    answers: list[Any] = []
    n["assistant"].tool_result = lambda call_id, result: answers.append((call_id, result))
    for handler in n["assistant"]._handlers["tool_call"]:
        handler({"id": "1", "name": "get_weather", "arguments": {"city": "Bonn"}})
        handler({"id": "2", "name": "other", "arguments": {}})
    assert answers[0] == ("1", {"city": "Bonn", "sky": "sonnig"}) and answers[1][1]["error"] == "unknown_tool", answers


def voices(code: str, where: str) -> None:
    """With the models: the assistant is opened at the "...", and the last line waits for its event."""
    before, after = code.split("\n...\n")
    last = "print(assistant.language)"
    assert after.count(last) == 1
    n = run(before, where, {})
    a = n["assistant"]
    changed = threading.Event()
    a.on("voice", lambda e: changed.set() if e.get("language") == "en" else None)
    with a:
        run(after.split(last)[0], where, n)
        assert changed.wait(120), "no voice event with the language en"
        assert a.language == "en", a.language


Case = tuple[Callable[[str, str], None], bool]   # what runs it, and whether it loads the models
CASES: dict[str, list[Case]] = {
    "README.md": [(quick_start, False)],
    "docs/guide/devices.md": [(devices, False)],
    "docs/guide/tools.md": [(tools, False), (yield_policy, False)],
    "docs/guide/voices.md": [(voices, True)],
}


def main() -> int:
    os.chdir(ROOT)
    fails = skipped = 0
    pages = ["README.md", "pipeline/README.md"] + sorted(glob.glob("docs/*.md") + glob.glob("docs/guide/*.md"))
    for page in pages:
        text = open(page, encoding="utf-8").read()
        blocks = list(re.finditer(r"^```(?:python|py)\n(.*?)^```", text, re.M | re.S))
        cases = CASES.get(page, [])
        if len(blocks) != len(cases):
            fails += 1
            print(f"FAIL {page}: {len(blocks)} Python examples, {len(cases)} cases in this test")
            continue
        for block, (case, models) in zip(blocks, cases):
            line = text[:block.start()].count("\n") + 2
            where = f"{page}:{line}"
            if models and not MODELS:
                skipped += 1
                print(f"skip {where} ({case.__name__}: needs the models)")
                continue
            try:
                case("\n" * (line - 1) + block.group(1), os.path.join(ROOT, page))
                print(f"ok   {where} ({case.__name__})")
            except Exception as e:
                fails += 1
                print(f"FAIL {where} ({case.__name__}): {type(e).__name__}: {e}")
    print(f"{fails} FAILED" if fails else "all passed" + (f", {skipped} skipped" if skipped else ""))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
