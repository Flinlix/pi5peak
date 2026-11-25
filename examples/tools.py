#!/usr/bin/env python3
"""Tools: functions the model may call while it answers. A tool's description is its docstring
and its parameters are its typed arguments (Annotated adds a description, Literal an enum,
a default makes a parameter optional). The result goes into the model's context; an exception
is told to the model as a failure.

    python3 examples/tools.py [question.wav]     (default: "Wie spät ist es gerade?")

Without devices, as examples/headless.py; on the device, add the "playback", "capture" and
"button" keys of examples/device_assistant.py instead of speaking a file.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import wave
from typing import Annotated, Literal

from pi5peak import Event, Pi5peak, home

root = home()
if len(sys.argv) < 2 and root is None:
    sys.exit("pass a question WAV, or set PI5PEAK_HOME to the checkout (its pipeline/bench/audio has the recorded ones)")
question = sys.argv[1] if len(sys.argv) > 1 else os.path.join(str(root), "pipeline", "bench", "audio", "q04.wav")

assistant = Pi5peak({"system_prompt": "Du bist ein freundlicher Sprachassistent. Antworte kurz auf Deutsch, ohne Aufzählungen, Markdown oder Emojis.",
                     "max_reply_tokens": 80}, tool_policy="registry", max_calls=4)
timers: dict[str, float] = {}


@assistant.tool
def get_time() -> str:
    "Gibt die aktuelle Uhrzeit zurück (Stunden:Minuten)."
    return time.strftime("%H:%M")


@assistant.tool
def set_timer(minutes: Annotated[int, "Dauer in Minuten"], label: Annotated[str, "Wofür der Timer ist"] = "Timer") -> dict[str, object]:
    "Stellt einen Timer, der nach der angegebenen Zahl von Minuten klingelt."
    if not 1 <= minutes <= 600:
        raise ValueError("minutes must be between 1 and 600")
    timers[label] = time.time() + 60 * minutes
    return {"label": label, "rings_at": time.strftime("%H:%M", time.localtime(timers[label]))}


@assistant.tool
def set_light(room: Literal["Küche", "Wohnzimmer", "Schlafzimmer"], on: bool) -> str:
    "Schaltet das Licht in einem Raum ein oder aus."
    return f"Licht im {room} ist {'an' if on else 'aus'}."


done = threading.Event()
assistant.on("tool_call", lambda e: print(f"tool:  {e['name']}({e['arguments']})", flush=True))


def on_turn(e: Event) -> None:
    print(f"you:   {e['transcript']}\nreply: {e['reply']}\n       {e['tool_calls']} tool call(s)", flush=True)
    done.set()


assistant.on("turn", on_turn)

with assistant:
    with wave.open(question) as w:
        pcm = w.readframes(w.getnframes()) + bytes(9600)
    assistant.press()
    t0 = time.monotonic()
    for i in range(0, len(pcm), 2560):
        assistant.send_audio(pcm[i:i + 2560])
        time.sleep(max(0.0, t0 + (i + 2560) / 32000 - time.monotonic()))
    assistant.release()
    done.wait(120)
