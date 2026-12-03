# 0018. Rejected: the softmax's exp by vector instructions, bit for bit as std::exp

Date: 2026-11-28. Status: rejected (exact for every float, but no gain on a frame).

The attention softmax calls `std::exp` (glibc's `expf`) once per score: per frame about 64 000
times in Mimi (2 layers, 8 heads, 16 rows, up to 250 positions) and 15 000 to 25 000 times in
the flow LM's step. It is the only `std::exp` on a frame's path: the vector loops of ELU, SiLU
and GELU use their own polynomial (`exp_ps`), not `std::exp`, so an exact `std::exp` there would
change their values; their scalar tails never run (every length is a multiple of 4), and the
`std::exp` of the flow head's time embedding runs once, when the weights are converted.

## The function tried

`exp_sub(x, n, sub)` gave `std::exp(x[i] - sub)` for 8 values at a time, in double:
x = (32 m + j) ln2/32 + r with |r| <= ln2/64, so exp(x) = 2^m 2^(j/32) e^r. The 32 values
2^(j/32) were a table made once with `std::exp2` in double; e^r its Taylor series to r^4/24 (the
rest below 2^-39 of the value); ln2/32 in two parts kept r within 2^-60 of exact. The double
result lies within about 2^-38 of exp(x), so converted to float it is the float nearest exp(x),
unless exp(x) lies close to the midpoint between two floats.

That is the one place where `std::exp` and such a function can differ: glibc's `expf` is not
correctly rounded everywhere (its documented bound is 0.502 ulp), so near a midpoint either may
round the other way. A lane whose double lay within 2^-8 ulp of a midpoint (1 lane in 128 for
evenly spread values), and every lane outside [-87, 88] or NaN, took `std::exp` itself; away
from a midpoint both round to the same float. The softmax then summed the values in the same
order as before.

## Exact

An exhaustive test (`tests/exp_check.cpp` in the trial, 4 threads) compared `exp_sub` with
`std::exp` for all 2^32 float inputs, NaNs and infinities included: no input differed. The 80
outputs of decision 0007 for German (40m) and English (31M) and a `p40 say` WAV of each were
byte for byte as before (`bench_start dump` of both builds, fresh voice caches).

## Measured

A microbenchmark of 256 softmax-like inputs in [-12, 0]: `std::exp` 6.5 ns a value, `exp_sub`
3.8 ns (a first form without the table, its Taylor series to r^10 on |r| <= ln2/2, 4.5 to 5.6
ns). That would be about 0.2 ms of a frame. In the engine it is not there: `bench_start time`,
German, three runs of each build, alternating, each run's median (`results/2026-11-28-0018-ab/`):

| | std::exp | exp_sub |
|---|---|---|
| 4 threads, `start_partial` on 4 words: frame 2 out | 45.1, 45.1, 45.0 ms | 44.2, 44.7, 44.6 ms |
| 4 threads, `start` of the sentence: frame 2 out | 54.5, 53.1, 53.6 ms | 54.6, 54.4, 56.7 ms |
| 1 thread, a steady frame | 30.1, 30.1, 30.2 ms | 30.1, 30.1, 30.1 ms |
| 1 thread, an `extend` after 30 frames | 48.0, 47.9, 47.8 ms | 49.0, 48.2, 47.5 ms |

A steady frame on one core is the same to 0.1 ms, and the first audio moves by less than the
spread in both directions. Presumably the scalar `expf` calls overlap with the dot products and
the sum around them in the out-of-order core, so the 2.7 ns a value of the microbenchmark (where
nothing else runs) do not reach the frame. Not kept: 40 lines of kernel and a 2^32 test for no measurable gain.
