#!/usr/bin/env python3
"""Listening samples for the first-clause start (rejected after the owner's check, decision 0004): each
sentence as one TTS utterance (A) and as the pipeline would speak it with --clause 4: the first
clause, then the rest as a second utterance, back to back (B)."""

import os
import subprocess
import tempfile
import wave

root = os.path.dirname(os.path.abspath(__file__)) + "/.."
tts = os.path.abspath(root + "/../tts")
out = root + "/results/listening"
os.makedirs(out, exist_ok=True)
tmp = tempfile.mkdtemp()
pairs = [
    ("Man sieht immer nur eine Seite des Mondes,", "weil er sich um die Erde dreht."),
    (
        "Um besser schlafen zu können,",
        "solltest du versuchen, eine regelmäßige Schlafroutine einzuhalten.",
    ),
    (
        "Der Himmel ist blau,",
        "weil das Sonnenlicht durch die Erdatmosphäre gestreut wird.",
    ),
]


def say(text, path):
    subprocess.run(
        [
            tts + "/build/p40",
            "say",
            "--model",
            tts + "/models/de",  # one checkpoint per language (tts decision 0004)
            "--voice",
            tts + "/models/voices/4Mn9VfG2wsLLEzi5.safetensors",
            "--seed",
            "7",
            "-o",
            path,
            text,
        ],
        check=True,
        capture_output=True,
    )


def frames(path):
    with wave.open(path) as w:
        return w.getparams(), w.readframes(w.getnframes())


for i, (a, b) in enumerate(pairs, 1):
    say(a + " " + b, f"{out}/clause{i}_A_whole.wav")
    say(a, os.path.join(tmp, "a.wav"))
    say(b, os.path.join(tmp, "b.wav"))
    pa, fa = frames(os.path.join(tmp, "a.wav"))
    _, fb = frames(os.path.join(tmp, "b.wav"))
    with wave.open(f"{out}/clause{i}_B_split.wav", "wb") as w:
        w.setparams(pa)
        w.writeframes(fa + fb)
    print(f"clause{i}: A = whole, B = '{a}' + '{b}'")
