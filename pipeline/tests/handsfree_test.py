#!/usr/bin/env python3
"""The hands-free mode (decision 0031) through the adapter, without devices: switched on at run
time, a question WAV streamed in real time between stretches of silence, as a microphone records.
The VAD starts the turn and its pause ends it (press and release events with source "vad"); the
same question streamed again while the reply plays starts no turn (half duplex); once the reply
is over it does. A steady noise at about -33 dBFS (a fan, a microphone's gain turned up; the
question about 10 dB above it) that begins suddenly starts at most one turn, which ends without
words; the question in it gets its turn, which ends. Then push-to-talk again, whose
release is honored."""

import array
import os
import random
import sys
import threading
import time
import wave

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from daemon_exit import close  # noqa: E402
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

# steady noise (deterministic): 4 s alone, the question in it, then noise until the turn ends
rng = random.Random(7)
noise = array.array("h", (max(-32768, min(32767, int(rng.gauss(0, 700)))) for _ in range(16000 * 14)))
q = array.array("h", question)
mixed = array.array("h", (max(-32768, min(32767, q[i] + noise[64000 + i])) for i in range(len(q))))
n_turns, n_press = len(events("turn")), len(events("press", "vad"))
stream(noise[:64000].tobytes())
alone = events("turn")[n_turns:]
noise_alone_quiet = len(events("press", "vad")) - n_press <= 1 and all(t["stop"] == "no_speech" for t in alone)
turns = events("turn")
turn_done.clear()
stream(mixed.tobytes())
t_q = time.time()
k = 64000 + len(q)
while not turn_done.is_set() and time.time() < t_q + 20:
    stream(noise[k : k + 1280].tobytes())
    k = k + 1280 if k + 2560 < len(noise) else 64000
noisy_turn = events("turn")[len(turns):]
noisy_ok = noise_alone_quiet and len(noisy_turn) == 1 and "Australien" in noisy_turn[0]["transcript"] and time.time() - t_q < 15
print(f"noise: alone at most one empty turn {noise_alone_quiet} ({[t['stop'] for t in alone]}), the turn in it {[t['transcript'] for t in noisy_turn]}, ended {time.time() - t_q:.1f} s after the question")
quiet(1.0)
turns = [t for t in events("turn") if t["stop"] != "no_speech"]

# push-to-talk again: the release ends the turn
v.set_mode("push_to_talk")
time.sleep(0.5)
turn_done.clear()
v.press()
stream(question)
v.release()
ptt_ok = turn_done.wait(30)
exit_ok = close(v)

turns = [t for t in events("turn") if t["stop"] != "no_speech"]
print(f"mode event {mode_ok}, vad presses {len(events('press', 'vad'))} (during the reply {presses_during_reply - 1}), "
      f"vad releases {len(events('release', 'vad'))}, turns {len(turns)}, push-to-talk turn {ptt_ok}")
ok = (
    mode_ok
    and exit_ok
    and not events("error")
    and len(turns) == 4
    and noisy_ok
    and all("Australien" in t["transcript"] for t in turns)
    and all(t["stop"] == "end" for t in turns)
    and presses_during_reply == 1          # the question during the reply started nothing
    and len(events("press", "vad")) in (3, 4)
    and len(events("release", "vad")) == len(events("press", "vad"))
    # (600 ms of pause; up to 1000 when the recording's faint tail counts against the digital silence before it)
    and all(600 <= t["speech_end_ms"] <= 1000 for t in turns[:2])
    and turns[3]["speech_end_ms"] == -1   # a release
    and ptt_ok
)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
