#!/usr/bin/env python3
"""Render bench/questions.txt to 16 kHz mono WAVs (bench/audio/qNN.wav) with the TTS engine in a
voice that is not the reply voice (default: Henrik). The synthesizer's own silence before and after
the speech is trimmed (20 ms frames at the STT's speech threshold, -60 dBFS), then each file gets
300 ms of silence before and after the speech, as a push-to-talk press and release would frame it:
the release comes 300 ms after the end of speech as the STT sees it.

    python3 tools/render_questions.py [voice.safetensors] [--out DIR] [--lang L] [--questions FILE]

Defaults: bench/audio, German (the model ../engines/tts/models/<L> and its normalization), and
bench/questions.txt. Another language needs a voice of that language.

Needs numpy (apt install python3-numpy) and the built TTS CLI (../engines/tts/build/p40).
"""

import os
import subprocess
import sys
import wave
import numpy as np

root = os.path.dirname(os.path.abspath(__file__)) + "/.."
tts = os.path.abspath(root + "/../tts")
argv = sys.argv[1:]
out_dir = root + "/bench/audio"
opts = {"--out": out_dir, "--lang": "de", "--questions": root + "/bench/questions.txt"}
for o in list(opts):
    if o in argv:
        k = argv.index(o)
        opts[o] = argv[k + 1]
        del argv[k : k + 2]
out_dir, lang, questions = opts["--out"], opts["--lang"], opts["--questions"]
voice = argv[0] if argv else tts + "/models/voices/yyS1KYWs6mXoEw7D.safetensors"
FRAME, PAD = 320, 4800   # 20 ms, 300 ms at 16 kHz


def trim(y16):
    """The speech between the first and the last 20 ms frame above -60 dBFS (the STT's threshold)."""
    n = len(y16) // FRAME
    rms = np.sqrt(np.mean(y16[: n * FRAME].astype(np.float64).reshape(n, FRAME) ** 2, axis=1)) / 32768
    loud = np.nonzero(rms > 1e-3)[0]
    return y16[loud[0] * FRAME : (loud[-1] + 1) * FRAME]


def resample_24_to_16(x):
    # upsample by 2 (zero stuffing), windowed-sinc low-pass at 7.6 kHz, downsample by 3
    up = np.zeros(len(x) * 2)
    up[::2] = x * 2
    n = np.arange(-64, 65)
    fc = 7600 / 48000
    h = 2 * fc * np.sinc(2 * fc * n) * np.kaiser(len(n), 8.0)
    return np.convolve(up, h, mode="same")[::3]


qs = [
    line.strip()
    for line in open(questions, encoding="utf-8")
    if line.strip()
]
for i, q in enumerate(qs):
    tmp = f"/tmp/q{i:02d}_24k.wav"
    subprocess.run(
        [
            tts + "/build/p40",
            "say",
            "--model",
            tts + "/models/" + lang,
            "--lang",
            lang,
            "--voice",
            voice,
            "--seed",
            str(100 + i),
            "-o",
            tmp,
            q,
        ],
        check=True,
        capture_output=True,
    )
    with wave.open(tmp) as w:
        rate = w.getframerate()
        raw = w.readframes(w.getnframes())
        sw = w.getsampwidth()
    x = np.frombuffer(raw, dtype=np.int16 if sw == 2 else np.float32).astype(np.float64)
    if sw == 2:
        x /= 32768
    assert rate == 24000, rate
    y16 = trim((np.clip(resample_24_to_16(x), -1, 1) * 32767).astype(np.int16))
    pad = np.zeros(PAD, dtype=np.int16)
    out = f"{out_dir}/q{i:02d}.wav"
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.concatenate([pad, y16, pad]).tobytes())
    print(f"{out}: {(len(y16) + 2 * PAD) / 16000:.2f} s  {q}")
