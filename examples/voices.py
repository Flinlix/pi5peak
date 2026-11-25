#!/usr/bin/env python3
"""Voices: list the catalog and switch while running. The same question is answered three times,
each time in another German voice, and each reply is written to voice_NAME.wav.

    python3 examples/voices.py [question.wav]    (default: "Was ist die Hauptstadt von Australien?")

set_voice() takes a catalog name, a voice id or a .safetensors path; the switch happens before the
next sentence and is confirmed by a "voice" event. All 102 voices of the catalog can be used; a
voice of another language speaks with that language's model (the answer's language stays the
system prompt's). A switch that fails ends the example with its cause.
"""

from __future__ import annotations

import base64
import os
import sys
import threading
import time
import wave

from pi5peak import Event, Pi5peak, home, list_voices

root = home()
if len(sys.argv) < 2 and root is None:
    sys.exit("pass a question WAV, or set PI5PEAK_HOME to the checkout (its pipeline/bench/audio has the recorded ones)")
question = sys.argv[1] if len(sys.argv) > 1 else os.path.join(str(root), "pipeline", "bench", "audio", "q13.wav")

print("German voices:")
for v in list_voices(language="de"):
    print(f"  {v['name']:<9} {v.get('gender') or '':<7} {v.get('age') or '':<12} {v['description'][:60]}")

assistant = Pi5peak({"system_prompt": "Du bist ein freundlicher Sprachassistent. Antworte kurz auf Deutsch.", "max_reply_tokens": 60})
reply = bytearray()
done, switched = threading.Event(), threading.Event()
failed: list[str] = []   # the daemon's error events: why a switch failed
assistant.on("audio_out", lambda e: reply.extend(base64.b64decode(e["pcm"])))
assistant.on("voice", lambda e: switched.set())
assistant.on("error", lambda e: failed.append(str(e.get("message"))))


def on_turn(e: Event) -> None:
    done.set()


assistant.on("turn", on_turn)

with assistant:
    with wave.open(question) as w:
        pcm = w.readframes(w.getnframes()) + bytes(9600)
    for name in ("Jette", "Henrik", "Nele"):
        switched.clear()
        if assistant.voice is None or assistant.voice["name"] != name:
            assistant.set_voice(name)
            if not switched.wait(10) or assistant.voice is None or assistant.voice.get("name") != name:
                sys.exit(f"the switch to {name} failed: {failed[-1] if failed else 'no voice event within 10 s'}")
        reply.clear()
        done.clear()
        assistant.press()
        t0 = time.monotonic()
        for i in range(0, len(pcm), 2560):
            assistant.send_audio(pcm[i:i + 2560])
            time.sleep(max(0.0, t0 + (i + 2560) / 32000 - time.monotonic()))
        assistant.release()
        done.wait(120)
        with wave.open(f"voice_{name}.wav", "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(bytes(reply))
        print(f"{name}: {len(reply) / 48000:.1f} s in voice_{name}.wav")
