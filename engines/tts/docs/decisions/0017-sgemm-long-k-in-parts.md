# 0017. The f32 GEMM: a long K in parts of 512, with 6-row tiles there

Date: 2026-11-28. Status: accepted (exact; a frame on one core 1.1 ms cheaper, frame 2 of the
first audio 1.7 ms sooner on 4 threads).

The f32 GEMM (Mimi) runs a tile of 4 rows x 16 columns (16 accumulators) over the whole K of a
weight panel ([K][16] floats), then the next 4 rows. A microbenchmark of the Mimi shapes with the
weights coming from DRAM, on one core, put every layer at 15 to 18 G multiply-adds a second (the
peak of two 4-wide FMAs a cycle is 19.2), so a larger register tile can only win a little.
Tried, all with every output's FMAs in k order (so the same bits); medians of 30 runs that
rotate over 6 copies of the weights, in a standalone test of the kernels (not kept):

| tile | in_proj 16 x 1536 x 512 | lin2 16 x 512 x 2048 | c0 16 x 512 x 3584 | up3 480 x 512 x 128 |
|---|---|---|---|---|
| 4 x 16 (as before) | 0.76 ms | 1.07 ms | 1.92 ms | 1.73 ms |
| 5 x 16 and 6 x 16, an array of accumulators | 0.84, 1.10 ms | 1.19, 1.45 ms | 2.09, 2.56 ms | 2.33, 3.05 ms |
| 4, 5 and 6 x 16, A broadcast per value | 0.86, 1.60, 1.44 ms | 1.14, 2.13, 1.92 ms | 2.05, 3.73, 3.35 ms | 2.03, 4.16, 4.20 ms |
| 8 x 8 (half a panel) | 0.97 ms | 1.28 ms | 2.23 ms | 2.30 ms |
| 6 x 16, named accumulators, B by pairs (32 registers) | 0.72 ms | 0.98 ms | 1.76 ms | 1.70 ms |
| 4 x 16, K in parts of 512 | 0.74 ms | 1.01 ms | 1.74 ms | 1.70 ms |
| 6 x 16 by pairs, K in parts of 512 | 0.72 ms | 0.99 ms | 1.70 ms | 1.72 ms |

The compiler spills an array of 24 accumulators; with named ones and B loaded two vectors at a
time the 6 x 16 tile fits the 32 registers. (An 8 x 12 tile would need 35 registers and panels of
12 columns.) In the engine's own kernel file the 6 x 16 tile gained nothing on the panels of K <=
512 (in_proj 0.93 ms before and after, up3 2.36 and 2.39 ms) and was kept only where K is long.
There is the clear gain: a panel of K = 2048 or 3584 is 128 or 229 KB, larger than the 64 KB L1,
so each row tile of a 16-row layer reads it again from L2. In parts of 512 values of k (32 KB of
the panel) all the row tiles use a part while it is in L1; their sums wait in a small buffer
between the parts (stored as f32 and loaded again, which changes no bit).

## The change

`sgemm`: a panel with K > 512 and at most 128 rows for its thread (Mimi's lin2, c0 and r1a) is
computed in parts of 512 values of k, with tiles of 6 rows (24 named accumulators, B by pairs)
while 10 or more rows remain or exactly 6, then of 4 and the rest; the bias is added after the
last part, as before. Every other panel runs as before; the bf16 option is unchanged.

## Exact

Every output's sum runs over k in order with the same FMAs from +0, as before; only where the
partial sums wait between the parts changes. The 80 outputs of decision 0007 for German (40m)
and English (31M) and a `p40 say` WAV of each are byte for byte as before (`bench_start dump` of
both builds, fresh voice caches), and `make test` passes.

## Measured

`make bench-kernels`, before and after (two runs each, alternating; the other shapes within
0.02 ms):

| | 1 thread | 4 threads |
|---|---|---|
| lin2 16 x 512 x 2048 | 1.23, 1.24 -> 0.99, 1.00 ms | 0.43, 0.41 -> 0.29, 0.30 ms |
| c0 16 x 512 x 3584 | 2.14, 2.14 -> 1.70, 1.69 ms | 0.94, 0.96 -> 0.65, 0.65 ms |
| r1a 96 x 128 x 768 | 0.68, 0.68 -> 0.51, 0.52 ms | 0.17, 0.17 -> 0.13, 0.13 ms |

`bench_start time`, German, three runs of each build, alternating, each run's median
(`results/2026-11-28-0017-ab/`):

| | before | after |
|---|---|---|
| 4 threads, `start_partial` on 4 words: frame 0 out | 16.2, 16.1, 16.1 ms | 15.3, 15.5, 15.4 ms |
| the same, frame 2 out | 45.7, 45.4, 45.1 ms | 43.7, 44.2, 43.2 ms |
| 4 threads, `start` of the sentence: frame 2 out | 55.6, 55.9, 55.2 ms | 55.4, 52.6, 54.2 ms |
| 1 thread, `start`: frame 0 out | 64.4, 63.2, 63.0 ms | 61.7, 61.9, 63.2 ms |
| 1 thread, a steady frame | 31.2, 31.1, 31.4 ms | 30.1, 30.3, 30.1 ms |
| 1 thread, an `extend` after 30 frames (the flow LM only) | 47.6, 48.5, 47.5 ms | 48.3, 47.8, 48.0 ms |

Beside the memory load of decision 0011 on cores 1 to 3 (two runs each; `results/2026-11-28-0017-load/`),
one thread on core 0, as a frame runs beside the language model's decode: a steady frame 90.9,
89.8 -> 88.7, 87.9 ms, the frame after an extend 70.4, 70.1 -> 68.5, 66.6 ms. (The 4-thread
rows of those runs share their cores with the load and scatter by 10 ms.) An earlier form with
6-row tiles on every panel, measured on top of decision 0016's trial layout
(`results/2026-11-28-0017-ab/on_0016*`), gave the same picture: a steady frame 31.5 -> 30.4 ms, and 95.5
-> 90.9 ms beside the load.

So a frame costs about 1.1 ms less on one core (3.6 %), 2 ms less beside the load, and the
first audio of a partial utterance comes 1.7 ms sooner on 4 threads. Kept.
