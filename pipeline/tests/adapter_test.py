#!/usr/bin/env python3
"""The adapter end to end without devices: software push-to-talk, a question WAV streamed in
real time, the reply's audio received as audio_out events, a tool run in Python, a voice switch,
a switch to a voice of another language (its model loaded, its question heard); then the same
object started again under the yield policy, its tool call answered by the program; then its
daemon killed: the object counts as closed (wait() returns, a command raises "not open") and
opens again."""

import os
import sys
import time
import wave
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from daemon_exit import close
from pi5peak import Pi5peak

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
v = Pi5peak(
    {
        "system_prompt": "Du bist ein freundlicher Sprachassistent. Antworte kurz auf Deutsch. Nutze die verfügbaren Werkzeuge, wenn sie helfen.",
        "max_reply_tokens": 80,
    },
    tool_policy="registry",
    log=print,
)


ran = []   # the calls get_time ran (under registry only)


@v.tool
def get_time() -> str:
    "Gibt die aktuelle Uhrzeit zurück."
    ran.append(1)
    return "14:32"


got = {"audio": [0, 0, 0, 0], "turns": []}   # audio: samples per turn
done = threading.Event()
v.on("final", lambda e: print("final:", e["text"]))
v.on("sentence", lambda e: print("sentence:", e["text"]))
v.on("tool_call", lambda e: print("tool_call:", e["name"], e["arguments"]))
errors = []


@v.on("error")
def on_error(e):
    errors.append(e["message"])
    print("ERROR:", e["message"])


switched = threading.Event()


def on_voice(e):
    print("voice:", e["name"], e.get("language"), f"{time.time() - t_sw:.2f} s after set_voice")
    switched.set()


v.on("voice", on_voice)


def on_audio(e):
    # base64: 4 characters per 3 bytes, 2 bytes per sample
    got["audio"][min(len(got["turns"]), 3)] += len(e["pcm"]) * 3 // 8


v.on("audio_out", on_audio)


def on_turn(e):
    got["turns"].append(e)
    print(
        "turn:",
        {k: e[k] for k in ("transcript", "stop", "tool_calls")},
        e["ms_from_release"],
    )
    done.set()


v.on("turn", on_turn)
def ask(q, folder="audio"):
    """Speak a question WAV in real time with software push-to-talk; whether its turn ended."""
    done.clear()
    with wave.open(os.path.join(root, "bench", folder, q)) as w:
        pcm = w.readframes(w.getnframes())
    v.press()
    blk = 2560  # 80 ms of int16
    t1 = time.time()
    for i in range(0, len(pcm), blk):
        v.send_audio(pcm[i : i + blk])
        time.sleep(max(0, t1 + (i + blk) / 32000 - time.time()))
    v.release()
    return done.wait(60)


t0 = time.time()
v.open()
print(f"ready after {time.time() - t0:.1f} s")
waited = [ask("q04.wav")]
t_sw = time.time()  # the second turn in another voice
v.set_voice("Mats")
switched.wait(10)
waited.append(ask("q13.wav"))
voice_ok = switched.is_set() and v.voice["name"] == "Mats" and v.language == "de"
switched.clear()
t_sw = time.time()  # the third turn in a voice of another language: its model
v.set_voice("Zoey")
switched.wait(10)
waited.append(ask("q13.wav", "audio_en"))   # "What is the capital of Australia?"
language_ok = switched.is_set() and v.voice["name"] == "Zoey" and v.language == "en"
registry_runs = len(ran)
exit_ok = close(v)

# the same object again, under yield: the program answers the call, the function does not run
yielded = []


def on_yield(e):
    yielded.append(e["name"])
    v.tool_result(e["id"], "09:15")


v.on("tool_call", on_yield)
v.config["tool_policy"] = "yield"
v.config["voice"] = "Jette"
t0 = time.time()
v.open()
print(f"ready again after {time.time() - t0:.1f} s")
waited.append(ask("q04.wav"))

# a daemon that ends on its own (killed here) leaves the object closed, not half open
v._proc.kill()
ended = threading.Thread(target=v.wait, daemon=True)
ended.start()
ended.join(10)
try:
    v.press()
    press_refused = False
except RuntimeError as e:
    press_refused = "not open" in str(e)
v.open()   # no close() needed first
reopened = v.voice is not None and v.voice["name"] == "Jette"
exit_ok = close(v) and exit_ok
dead_ok = not ended.is_alive() and press_refused and reopened
print(f"after the daemon was killed: wait returned {not ended.is_alive()}, press refused {press_refused}, opened again {reopened}")

print(f"turns {len(got['turns'])}, reply audio " + ", ".join(f"{a / 24000:.1f} s" for a in got["audio"]))
ok = (
    waited == [True, True, True, True]
    and exit_ok
    and not errors
    and len(got["turns"]) == 4
    and all(a > 0 for a in got["audio"])
    and all(t["transcript"].strip() and t["stop"] == "end" for t in got["turns"])
    and got["turns"][0]["tool_calls"] >= 1
    and registry_runs >= 1
    and voice_ok
    and language_ok
    and "Australia" in got["turns"][2]["transcript"]
    # the new language's engine starts its first chunk as fast as the first one's (its workers on
    # every core, not on the TTS thread's: 1.4 s when they were)
    and got["turns"][2]["ms_from_release"]["tts_first"] - got["turns"][2]["ms_from_release"]["first_sentence"] < 500
    and got["turns"][3]["tool_calls"] >= 1
    and yielded
    and set(yielded) == {"get_time"}
    and len(ran) == registry_runs
    and ("9" in got["turns"][3]["reply"] or "neun" in got["turns"][3]["reply"].lower())
    and dead_ok
)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
