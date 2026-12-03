# 0016. Rejected: the Q8_0 block scales stored as f16

Date: 2026-11-28. Status: rejected (exact, but not faster).

The flow LM's Q8_0 weights keep one scale per 32 values of a row. The scale is rounded to f16
when the weights are quantized (as GGML's q8_0 does) but is stored as f32: per group of 4 rows
and block of 32, 16 bytes of scales and 128 of int8, so the scales are 11 % of the 31.9 MB the
40m's flow step reads per frame. Checked on the five converted weight files (de, fr, es, pt
40m: 884 736 scales each; en 31M: 589 824): every scale equals its f16 rounding, none is 0, and
16 000 to 29 000 of them are f16 subnormals, which the f16 to f32 widening (`vcvt_f32_f16`)
also keeps exactly. So the scales can be stored as f16 and widened in the kernel, with the same
f32 scales, products and sums; the layout is part of the converted weight file, whose version
would go from 2 to 3 (a file of version 2 is converted again on its first load).

## Layouts tried

| layout | bytes a block | M=1 (a frame's step), 1 / 4 threads | M=16 (a prefill), 1 / 4 threads |
|---|---|---|---|
| before: 4 f32 scales, 128 int8 | 144 | 2.30, 2.30 / 2.42, 2.36 ms | 12.38, 12.34 / 4.07, 4.04 ms |
| A: 4 f16 scales, 128 int8 | 136 | 2.21, 2.20 / 2.33, 2.39 ms | 12.74, 12.75 / 4.00, 4.01 ms |
| B: the int8 blocks apart from the f16 scales | 136 | 2.24, 2.23 / 3.11, 3.07 ms | 12.61, 12.71 / 4.29, 4.29 ms |
| C: two blocks a unit, their 16 bytes of f16 scales first | 136 | 2.21, 2.21 / 2.32, 2.32 ms | 12.79, 12.80 / 4.02, 4.03 ms |

(`make bench-kernels`, `q8 flow step`: the 36 matrices of a 40m step; two runs of each build,
alternating with the base.) A makes half the 16-byte int8 loads straddle cache lines (blocks of
136 bytes); B keeps them aligned but gives each thread two streams to read, and on 4 threads the
step is 0.7 ms slower; C keeps every load aligned in one stream. All three are exact: the 80
outputs of decision 0007 for German and English and a `p40 say` WAV of each were byte for byte
as before (A and C against the base, B against A).

The bytes save 3 to 8 % of the step with one row, but the kernel with many rows (a text prefill,
an `extend`) is 2 to 3 % slower on one thread: the widening and the pairs cost more there than
the bytes.

## Measured

`bench_start time`, German, layout C against the base, three runs each, alternating, each run's
median (`results/2026-11-28-0016-ab/`; A and B there too):

| | before | C |
|---|---|---|
| 4 threads, `start_partial` on 4 words: frame 2 out | 45.9, 45.2, 44.4 ms | 46.3, 44.7, 43.9 ms |
| 4 threads, `start` of the sentence: frame 2 out | 56.3, 60.1, 54.6 ms | 57.5, 56.5, 55.3 ms |
| 1 thread, `start`: frame 0 out | 62.6, 62.6, 63.3 ms | 63.8, 63.4, 63.5 ms |
| 1 thread, a steady frame | 31.3, 31.1, 31.1 ms | 31.3, 31.1, 31.2 ms |
| 1 thread, an `extend` after 30 frames | 48.0, 48.2, 48.2 ms | 49.6, 48.1, 48.7 ms |
| beside the memory load of decision 0011 (two runs): 1 thread, a steady frame | 88.2, 89.3 ms | 92.0, 91.2 ms |
| the same: 1 thread, `start`: frame 0 out | 181.4, 173.0 ms | 192.7, 188.6 ms |

No gain on a frame or the first audio (4 threads: inside the spread); one thread is slower on an
extend and, beside the load, on a frame (A: an extend 47.4 to 48.4 ms, the first audio on 4
threads 1 ms later; B: frame 2 on 4 threads 2.3 ms later). Not kept; the weight file stays at
version 2.
