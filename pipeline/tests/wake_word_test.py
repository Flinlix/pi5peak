#!/usr/bin/env python3
"""The wake word (decision 0034) through the adapter, without devices, hands-free: a question WAV
streamed in real time between stretches of silence. Without the word it gets its transcript but no
answer, no speech and no drafting, and the model never sees it; with the word (one of two
alternatives, set at run time) it is answered, with a draft. A turn that a press began, or during
which the button was pressed, needs no word. A wake word without a letter is refused."""

import os
import sys
import threading
import time
import wave

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from daemon_exit import close  # noqa: E402
from pi5peak import Pi5peak

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
v = Pi5peak({"system_prompt": "Du bist ein freundlicher Sprachassistent. Antworte kurz auf Deutsch.",
             "max_reply_tokens": 40, "mode": "vad", "wake_word": "Jette"}, log=print)
lock = threading.Lock()
log: list[dict] = []
n_audio = 0


def on_any(e):
    global n_audio
    with lock:
        if e.get("type") == "audio_out":
            n_audio += 1
            return
        log.append(e)
    if e.get("type") == "turn":
        print("turn:", repr(e["transcript"]), "->", repr(e["reply"]), e["stop"], "drafted", e["spec_tokens"])
    elif e.get("type") in ("press", "release", "wake_word", "error"):
        print({k: x for k, x in e.items() if k != "pcm"})


v.on("*", on_any)
with wave.open(os.path.join(root, "bench", "audio", "q13.wav")) as w:   # "Was ist die Hauptstadt von Australien?"
    question = w.readframes(w.getnframes())
BLOCK = 2560   # 80 ms of int16
t_next = 0.0


def stream(pcm: bytes) -> None:
    """In real time, 80 ms blocks."""
    global t_next
    for i in range(0, len(pcm), BLOCK):
        v.send_audio(pcm[i : i + BLOCK])
        t_next += 0.08
        time.sleep(max(0.0, t_next - time.time()))


def events(kind: str) -> list[dict]:
    with lock:
        return [e for e in log if e.get("type") == kind]


def wait_for(kind: str, n: int, seconds: float) -> bool:
    """Silence until there are n events of the kind."""
    deadline = time.time() + seconds
    while len(events(kind)) < n and time.time() < deadline:
        stream(bytes(BLOCK))
    return len(events(kind)) >= n


def turn(press_at: int | None = None) -> tuple[dict, int, int]:
    """The question (press() before its byte press_at), then silence until its turn ends: the turn
    event, and the sentences and audio chunks it gave."""
    global n_audio
    n, s = len(events("turn")), len(events("sentence"))
    with lock:
        n_audio = 0
    stream(bytes(BLOCK * 8))
    if press_at is not None:
        stream(question[:press_at])
        v.press()
        stream(question[press_at:])
    else:
        stream(question)
    if not wait_for("turn", n + 1, 40):
        print("FAIL: no turn")
        v.close()
        sys.exit(1)
    time.sleep(0.2)
    with lock:
        audio = n_audio
    return events("turn")[n], len(events("sentence")) - s, audio


ok = True


def check(name: str, cond: bool) -> None:
    global ok
    ok = ok and cond
    print("ok  " if cond else "FAIL", name)


v.open()
t_next = time.time()

t, sentences, audio = turn()
check("without the word: transcribed, not answered", "Australien" in t["transcript"] and t["stop"] == "no_wake_word" and t["reply"] == "")
check("and nothing spoken or drafted", sentences == 0 and audio == 0 and t["spec_tokens"] == 0)

v.set_wake_word("Berlin, AUSTRALIEN")
check("the change is confirmed", wait_for("wake_word", 1, 5) and events("wake_word")[0]["wake_word"] == "Berlin, AUSTRALIEN")
t, sentences, audio = turn()
check("with an alternative: answered and spoken", t["stop"] != "no_wake_word" and t["reply"] != "" and sentences > 0 and audio > 0)
if os.environ.get("PI5PEAK_OTHER_BUILD") != "1":   # tools/checks/sanitize.py's build is too slow to draft in time
    check("and drafted before the release", t["spec_tokens"] > 0)
stream(bytes(BLOCK * 8))   # past the tail after the reply

v.set_wake_word("Jette")
wait_for("wake_word", 2, 5)
n_vad = len([e for e in events("press") if e.get("source") == "vad"])
t, _, audio = turn(press_at=0)
check("a press begins the turn: answered without the word", t["reply"] != "" and audio > 0)
check("(the VAD did not begin it)", len([e for e in events("press") if e.get("source") == "vad"]) == n_vad)
stream(bytes(BLOCK * 8))

t, _, audio = turn(press_at=BLOCK * 14)
check("a press during a turn that speech began: answered", t["reply"] != "" and audio > 0)
check("(the VAD began it)", len([e for e in events("press") if e.get("source") == "vad"]) == n_vad + 1)
stream(bytes(BLOCK * 8))

n_err = len(events("error"))
v.set_wake_word(" , ?")
check("a wake word without a letter is refused", wait_for("error", n_err + 1, 5) and "wake_word" in events("error")[-1]["message"])
t, _, audio = turn()
check("and the one before it stays", t["stop"] == "no_wake_word" and audio == 0)
check("no other error, and the daemon ends with status 0", close(v) and len(events("error")) == 1)

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
