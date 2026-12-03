# 0018: The subsampling's small GEMMs split by token rows: rejected

Date: 2026-11-28. Status: rejected (no gain).

## Where the subsampling's time goes
A per-stage timing of the subsampling (the 2.5 s question q03, 32 frames, 4 threads, the fastest
of 10 encodes per stage): conv0 and the first depthwise conv 1.29 ms, the pointwise linear
`c3` (256 x 256 over 2016 rows, with the quantization of its input) 1.47 ms, ReLU and the second
depthwise conv 0.54 ms, `c6` (256 x 256 over 512 rows) 0.25 ms, the transpose 0.10 ms and the
output linear (4096 -> 1024 over 32 rows) 0.85 ms; 4.5 ms in all. `c3` runs at about 90 GMAC/s,
less than half the rate of the encoder's products.

## Idea
`c3` and `c6` have 64 KB of weights, which stay in cache, and hundreds of token groups, so after
0014 every thread read all activation rows. For a GEMM with at most 256 KB of weights and at
least one token group per thread, each thread instead took a contiguous range of token groups
and computed every panel of a group while its activations were in L1. A tile computes the same
sums whichever thread runs it, so this would have been exact.

## Measurement
The subsampling stage of `STT_PROF=1 STT_REPS=8 pk enc` (the last of 8 encodes), three rounds
alternating, ms:

| question | 0017 | rows split |
|---|---|---|
| de q03 (2.5 s) | 4.4, 4.4, 4.5 | 4.5, 4.4, 5.8 |
| de q11 (2.7 s) | 4.7, 4.8, 4.8 | 4.8, 4.9, 4.7 |
| pt q05 | 5.6, 5.7, 5.8 | 5.4, 6.0, 5.2 |
| de q04 (1.7 s) | 3.1, 3.1, 10.4 | 7.0, 3.3, 3.2 |

No difference beyond the noise; the rate of `c3` is not set by how its tiles are split. Not
pursued further: the whole subsampling is under 5 ms of the final.
