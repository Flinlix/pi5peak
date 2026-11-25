#!/usr/bin/env python3
"""A voice assistant on the device: ReSpeaker 4-mic USB array for microphone and speaker, a push
button on GPIO17 (to ground), German, with two tools. Hold the button, speak, let go; press again
at any moment to interrupt. Ctrl-C ends it.

    python3 examples/device_assistant.py [--voice Henrik]

The devices are configuration, not code: another sound card or button pin only changes the
dictionaries below (`aplay -L` and `arecord -L` list the ALSA names, `gpioinfo` the lines).
"""

from __future__ import annotations

import argparse
import time

from collections.abc import Callable

from pi5peak import Event, Pi5peak

DEVICE = "plughw:CARD=ArrayUAC10,DEV=0"   # the ReSpeaker 4-mic USB array

ap = argparse.ArgumentParser(description="pi5peak on the device: ReSpeaker and a GPIO button")
ap.add_argument("--voice", default="Jette", help="catalog name, voice id or .safetensors path")
args = ap.parse_args()

assistant = Pi5peak({
    "system_prompt": "Du bist ein freundlicher Sprachassistent. Antworte kurz auf Deutsch, ohne Aufzählungen, Markdown oder Emojis.",
    "voice": args.voice,
    "playback": {"device": DEVICE},
    # the array delivers 6 channels: 0 is the processed beam, 1 to 4 the raw microphones
    "capture": {"device": DEVICE, "channels": 6, "speech_channel": 0},
    "button": {"chip": "/dev/gpiochip0", "line": 17, "active_low": True, "bias": "pull-up", "debounce_ms": 10},
}, log=print)


@assistant.tool
def get_time() -> str:
    "Gibt die aktuelle Uhrzeit zurück (Stunden:Minuten)."
    return time.strftime("%H:%M")


@assistant.tool
def get_date() -> str:
    "Gibt das heutige Datum zurück (Tag.Monat.Jahr)."
    return time.strftime("%d.%m.%Y")


def show(prefix: str) -> Callable[[Event], None]:
    return lambda e: print(prefix, e.get("text", ""), flush=True)


assistant.on("final", show("you:"))
assistant.on("sentence", show("  ->"))
assistant.on("error", lambda e: print("error:", e["message"], flush=True))
assistant.on("turn", lambda e: print(f"     (audio {e['ms_from_release']['audible']:.0f} ms after release)", flush=True))

with assistant:
    print(f"ready: hold the button and speak (voice {assistant.voice['name'] if assistant.voice else '?'}); Ctrl-C ends")
    try:
        assistant.wait()
    except KeyboardInterrupt:
        pass
