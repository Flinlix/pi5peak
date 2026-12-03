#!/usr/bin/env python3
"""Compare two 16-bit mono WAVs: length, SNR of b vs a, max abs diff, and per-80ms-frame SNR."""

import sys
import wave
import numpy as np


def rd(p):
    with wave.open(p) as w:
        return (
            np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64)
            / 32768
        )


a, b = rd(sys.argv[1]), rd(sys.argv[2])
n = min(len(a), len(b))
print(f"len {len(a)} vs {len(b)} samples")
d = a[:n] - b[:n]
snr = 10 * np.log10(np.sum(a[:n] ** 2) / max(np.sum(d**2), 1e-30))
print(
    f"SNR {snr:.1f} dB, max |diff| {np.max(np.abs(d)):.5f}, rms a {np.sqrt(np.mean(a[:n] ** 2)):.4f}"
)
F = 1920
fr = [
    10 * np.log10(np.sum(a[i : i + F] ** 2) / max(np.sum(d[i : i + F] ** 2), 1e-30))
    for i in range(0, n - F + 1, F)
]
print("per-frame SNR dB:", " ".join(f"{x:.0f}" for x in fr))
