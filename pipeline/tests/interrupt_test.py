#!/usr/bin/env python3
"""A press in the middle of a spoken reply: no more audio of it comes, its turn ends at once as
interrupted, and `heard` is the beginning of the reply, as long as what was played. What the model keeps
of it (exactly `heard` and the cut mark) is checked by ../engines/llm/tests/turns_test.cpp. The next question
gets its answer, and the daemon ends with status 0 in the middle of that.

    python3 tests/interrupt_test.py
"""
import os
import sys
import threading
import time
import wave
from typing import Any

PIPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PIPE, "python"))
from daemon_exit import close  # noqa: E402
from pi5peak import Pi5peak  # noqa: E402

PLAYED_S = 2.5   # how long the reply plays before the press
events: list[tuple[float, dict[str, Any]]] = []
new = threading.Condition()
ok = True


def check(what: str, passed: bool, seen: object = "") -> None:
    global ok
    ok = ok and passed
    print(("ok   " if passed else "FAIL ") + what + (f" ({seen})" if seen != "" else ""), flush=True)


def on_any(e: dict[str, Any]) -> None:
    with new:
        events.append((time.monotonic(), e))
        new.notify_all()


def wait(kind: str, n: int, timeout: float) -> tuple[float, dict[str, Any]] | None:
    """The n-th event of a kind (from 1), or None."""
    def found() -> list[tuple[float, dict[str, Any]]]:
        return [x for x in events if x[1]["type"] == kind]
    with new:
        new.wait_for(lambda: len(found()) >= n, timeout)
        return found()[n - 1] if len(found()) >= n else None


v = Pi5peak({"system_prompt": "Du bist ein freundlicher Sprachassistent. Antworte ausführlich, in vielen Sätzen.",
             "max_reply_tokens": 200}, log=lambda s: None)
v.on("*", on_any)
v.open()


def ask(name: str) -> None:
    with wave.open(os.path.join(PIPE, "bench", "audio", name)) as w:
        pcm = w.readframes(w.getnframes())
    v.press()
    t = time.monotonic()
    for i in range(0, len(pcm), 2560):
        v.send_audio(pcm[i:i + 2560])
        time.sleep(max(0.0, t + (i + 2560) / 32000 - time.monotonic()))
    v.release()


ask("q01.wav")   # a question with a longer answer
first = wait("audio_out", 1, 30)
check("the reply is spoken", first is not None)
if first is not None:
    time.sleep(max(0.0, first[0] + PLAYED_S - time.monotonic()))
    check("it still plays at the press", wait("turn", 1, 0) is None)
    pressed = time.monotonic()
    v.press()
    turn = wait("turn", 1, 5)
    time.sleep(1.0)
    v.release()
    if turn is None:
        check("its turn ends", False)
    else:
        e, took = turn[1], turn[0] - pressed
        late = [t - pressed for t, x in events if x["type"] == "audio_out" and t > pressed + 0.15]
        check("its turn ends at once", took < 0.5, f"{1000 * took:.0f} ms")
        check("no more of its audio comes", not late, f"{len(late)} blocks after 150 ms")
        check("it is marked as interrupted", e["interrupted"] is True, e["stop"])
        heard, reply = e["heard"].strip(), e["reply"].strip()
        words = len(heard.split())
        # 1 to 5 words a second: the voice speaks about 2.5
        check("heard is the beginning of the reply", bool(heard) and reply.startswith(heard) and len(heard) < len(reply) or heard == reply, repr(heard))
        check("as long as what was played", PLAYED_S <= words <= 5 * PLAYED_S, f"{words} words in {PLAYED_S} s")
    n = 2 if turn else 1
    silent = wait("turn", n, 10)
    check("the press without speech ends as no speech", silent is not None and silent[1]["stop"] == "no_speech")
    # its answer is long, so only its beginning is waited for, not its playback (99 s in all with the
    # sanitizers); close() then comes in the middle of it
    said, heard_before = len([1 for _, x in events if x["type"] == "sentence"]), len([1 for _, x in events if x["type"] == "audio_out"])
    ask("q13.wav")   # "Was ist die Hauptstadt von Australien?"
    answer, audio = wait("sentence", said + 1, 60), wait("audio_out", heard_before + 1, 60)
    check("the next question is answered", answer is not None and "Canberra" in answer[1]["text"] and audio is not None, answer and repr(answer[1]["text"][:60]))
check("no error", not [x for _, x in events if x["type"] == "error"])
check("the daemon ends with status 0", close(v))
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
