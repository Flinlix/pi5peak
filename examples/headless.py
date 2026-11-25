#!/usr/bin/env python3
"""No devices: the program is the microphone, the button and the speaker. It speaks WAV files
into the assistant in real time (holding the button) and writes each reply's audio to a WAV.

    python3 examples/headless.py question.wav [more.wav ...] [--out reply]

Each question is 16 kHz mono 16-bit (the recorded benchmark questions are in
pipeline/bench/audio). The replies go to reply1.wav, reply2.wav, ... (24 kHz mono).
"""

from __future__ import annotations

import argparse
import base64
import threading
import time
import wave

from pi5peak import Event, Pi5peak

ap = argparse.ArgumentParser(description="pi5peak without devices: WAV in, WAV out")
ap.add_argument("questions", nargs="+", help="16 kHz mono 16-bit WAV files")
ap.add_argument("--out", default="reply", help="prefix of the reply WAV files")
args = ap.parse_args()

assistant = Pi5peak({"system_prompt": "Du bist ein freundlicher Sprachassistent. Antworte kurz auf Deutsch.",
                     "max_reply_tokens": 80})
reply = bytearray()
done = threading.Event()


def on_audio(e: Event) -> None:
    reply.extend(base64.b64decode(e["pcm"]))


def on_turn(e: Event) -> None:
    print(f"you:   {e['transcript']}\nreply: {e['reply']}\n       audio {e['ms_from_release']['audible']:.0f} ms after the release", flush=True)
    done.set()


assistant.on("audio_out", on_audio)
assistant.on("turn", on_turn)


def speak(path: str) -> None:
    """Hold the button and send the file in real time, 80 ms at a time, then 300 ms of silence."""
    with wave.open(path) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            raise SystemExit(f"{path}: needs 16 kHz mono 16-bit")
        pcm = w.readframes(w.getnframes()) + bytes(9600)
    assistant.press()
    t0 = time.monotonic()
    for i in range(0, len(pcm), 2560):
        assistant.send_audio(pcm[i:i + 2560])
        time.sleep(max(0.0, t0 + (i + 2560) / 32000 - time.monotonic()))
    assistant.release()


with assistant:
    for n, q in enumerate(args.questions, 1):
        reply.clear()
        done.clear()
        speak(q)
        if not done.wait(120):
            raise SystemExit(f"{q}: no reply within 120 s")
        out = f"{args.out}{n}.wav"
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(bytes(reply))
        print(f"       {len(reply) / 48000:.1f} s of audio in {out}\n", flush=True)
