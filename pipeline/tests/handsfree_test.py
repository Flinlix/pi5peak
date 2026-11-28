#!/usr/bin/env python3
"""The hands-free mode (decision 0031) through the adapter, without devices: switched on at run
time, a question WAV streamed in real time between stretches of silence, as a microphone records.
The VAD starts the turn and its pause ends it (press and release events with source "vad"); the
same question streamed again while the reply plays starts no turn (half duplex); once the reply
is over it does. Then push-to-talk again, whose release is honored."""

import os
import sys
import threading
import time
import wave

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from pi5peak import Pi5peak

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
v = Pi5peak({"system_prompt": "Du bist ein freundlicher Sprachassistent. Antworte kurz auf Deutsch.", "max_reply_tokens": 60}, log=print)
lock = threading.Lock()
log: list[tuple[float, str, dict]] = []   # (time, type, event)
turn_done = threading.Event()
mode_seen = threading.Event()


def on_any(e):
    t = e.get("type")
    if t == "audio_out":
        return
    with lock:
        log.append((time.time(), t, e))
    if t == "turn":
        print("turn:", repr(e["transcript"]), e["stop"], "speech_end_ms", e.get("speech_end_ms"), e["ms_from_release"]["audible"])
        turn_done.set()
    elif t == "mode":
        mode_seen.set()
    elif t in ("press", "release", "error"):
        print(t, e.get("source", e.get("message", "")))


v.on("*", on_any)
with wave.open(os.path.join(root, "bench", "audio", "q13.wav")) as w:   # "Was ist die Hauptstadt von Australien?"
    question = w.readframes(w.getnframes())
silence = bytes(2560)   # 80 ms of int16
t_next = 0.0


def stream(pcm: bytes) -> None:
    """In real time, 80 ms blocks."""
    global t_next
    for i in range(0, len(pcm), 2560):
        v.send_audio(pcm[i : i + 2560])
        t_next += 0.08
        time.sleep(max(0.0, t_next - time.time()))


def quiet(seconds: float) -> None:
    stream(silence * int(seconds / 0.08))


def events(kind: str, source: str | None = None) -> list[dict]:
    with lock:
        return [e for _, t, e in log if t == kind and (source is None or e.get("source") == source)]


v.open()
v.set_mode("vad")
mode_ok = mode_seen.wait(10)
t_next = time.time()
quiet(0.6)                 # the VAD's noise floor
stream(question)
# the pause ends the turn: silence until the reply has begun, then the question again while it plays
deadline = time.time() + 30
while not events("release", "vad") and time.time() < deadline:
    quiet(0.08)
while not [e for _, t, e in log if t == "sentence"] and time.time() < deadline:
    quiet(0.08)
stream(question)           # heard by the microphone while the reply plays: no turn
while not turn_done.is_set() and time.time() < deadline:
    quiet(0.08)
presses_during_reply = len(events("press", "vad"))
quiet(0.6)                 # past the tail after the reply
turn_done.clear()
stream(question)           # now a turn again
while not turn_done.is_set() and time.time() < deadline + 30:
    quiet(0.08)
turns = events("turn")

# push-to-talk again: the release ends the turn
v.set_mode("push_to_talk")
time.sleep(0.5)
turn_done.clear()
v.press()
stream(question)
v.release()
ptt_ok = turn_done.wait(30)
v.close()

turns = events("turn")
print(f"mode event {mode_ok}, vad presses {len(events('press', 'vad'))} (during the reply {presses_during_reply - 1}), "
      f"vad releases {len(events('release', 'vad'))}, turns {len(turns)}, push-to-talk turn {ptt_ok}")
ok = (
    mode_ok
    and len(turns) == 3
    and all("Australien" in t["transcript"] for t in turns)
    and all(t["stop"] == "end" for t in turns)
    and presses_during_reply == 1          # the question during the reply started nothing
    and len(events("press", "vad")) == 2
    and len(events("release", "vad")) == 2
    and all(600 <= t["speech_end_ms"] < 800 for t in turns[:2])
    and turns[2]["speech_end_ms"] == -1   # a release
    and ptt_ok
)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
