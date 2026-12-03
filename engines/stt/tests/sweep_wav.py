#!/usr/bin/env python3
"""Write a test signal for the STT checks: 3 s at 16 kHz, a sweep from 100 Hz to 7 kHz with a
little noise and two pauses (deterministic). Usage: sweep_wav.py OUT.wav"""
import math
import random
import struct
import sys
import wave

rate, n = 16000, 48000
rnd = random.Random(7)
samples = []
phase = 0.0
for i in range(n):
    t = i / rate
    f = 100 * (70 ** (t / 3))   # 100 Hz to 7 kHz, exponential
    phase += 2 * math.pi * f / rate
    gate = 0.0 if 1.0 <= t < 1.3 or 2.2 <= t < 2.4 else 1.0
    samples.append(gate * 0.3 * math.sin(phase) + 0.01 * rnd.uniform(-1, 1))
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(rate)
    w.writeframes(b"".join(struct.pack("<h", max(-32768, min(32767, round(x * 32767)))) for x in samples))
