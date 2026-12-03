# 0009. The flow LM's Q8 activations rounded with vector instructions

Date: 2026-11-28. Status: accepted (exact, faster).

`Q8Act::quantize` (the flow LM's activations, 32 values per scale, before every Q8 GEMM)
rounded each value with a call of `lroundf`: 32 k calls per step, about 2 M for an extension
of 60 rows, all on one thread. `q8_round` does it 16 values at a time: FCVTAS (round to
nearest, ties away from zero, as `lround`), then the low byte of each integer (as the cast from
`long`). FCVTAS saturates at the int32 range where `lround`'s `long` does not: for
2^31 <= x < 2^63 the long's low byte is 0 (such floats are multiples of 256) and the int32's is
0xFF, so those lanes are set to 0. The scales are computed as before.

## Exact

`tests/q8_round_check.cpp` (`make test`): all 2^32 float bit patterns (NaN, infinities,
denormals, ties, values beyond the int8 and int32 ranges) through `q8_round` with scale 1
against `(int8_t)std::lround(x)`: none differ (without the guard, the 2^28 floats in
[2^31, 2^63) did; a block reaches them only when its scale is denormal). Then 50 k random rows
(normal values at scales from 1e-42 to 1e30, exact ties, zero blocks, one large value per
block) through `Q8Act::quantize` against the scalar code: the same values and scales. The 80
outputs of decision 0007 are bit for bit as before, and `tests/incremental_test` passes for
`models/de` and `models/en`.

## Measured

As in decision 0007 (`bench_start time`, German, three runs of each build, alternating,
`results/2026-11-28-0009-ab/`; each run's median). These runs had the guard not yet; two more pairs
(`guard_*`: A without, B with it) showed no difference beyond the runs' spread:

| | before (0008) | after |
|---|---|---|
| 4 threads, `start_partial` on 4 words: frame 0 out | 19.0, 18.7, 19.0 ms | 17.7, 17.9, 18.2 ms |
| 4 threads, `start` of the sentence: frame 0 out | 31.0, 30.6, 30.6 ms | 28.2, 28.5, 27.7 ms |
| 1 thread, `start` of the sentence: frame 0 out | 68.4, 69.9, 70.3 ms | 64.1, 67.1, 64.3 ms |
| 1 thread, the first `extend` (by 3 words, after 10 frames) | 26.1, 25.0, 24.8 ms | 22.9, 23.0, 23.4 ms |
| 1 thread, an `extend` after 30 frames | 52.9, 53.5, 54.2 ms | 49.5, 49.7, 50.9 ms |
| 1 thread, a steady frame | 31.9, 31.9, 31.8 ms | 31.7, 31.7, 31.7 ms |

The prefill of a whole sentence (more rows) gains most: its first audio 2.5 ms sooner on 4
threads, 4 ms on the TTS core; an extension costs 2 to 4 ms less.
