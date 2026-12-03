# 0014: The int8 GEMM's threads go through the weight panels together

Date: 2026-11-28. Status: accepted.

## Where the time goes
`perf record` of 40 encodes of the 2.5 s German question q03 (32 frames, 4 threads): 79 % of the
cycles are in `i8_tile<8>`, 5.5 % in the pool's spin, 3.3 % in SiLU, 2.4 % in the quantization of
the rows, 3 % in the attention core's `sgemm_nopack`, the rest below 1 % each. Half of the tile's
samples sit on the instruction after the weight load. A scratch benchmark of `gemm_i8` alone
(M = 32, 24 weight matrices in turn, so the weights come from memory) gives the kernel's rate:
one core 64 GMAC/s hot and cold alike (83 % of the sdot peak); two and three cores scale
perfectly (126 and 183 GMAC/s cold), but four reach only 200 to 210 GMAC/s cold, against 264
GMAC/s with a matrix that stays in the caches. Memory bandwidth is not the limit: four threads
read 12 to 14 GB/s with plain loads, and the GEMM streams 6 to 7 GB/s.

## Idea
`gemm_i8` gave each thread a contiguous quarter of the weight panels (8 columns each) and
every thread computed all token groups (8 tokens) of its panels, so the four cores streamed four
separate ranges of the weights. Now the tiles are taken in panel order and dealt out in turn: tile
g of panel p goes to thread (p (ng + sh) + g) mod nth, where ng is the number of token groups
and sh >= 0 the smallest shift for which ng + sh and nth are coprime. All threads work on the
same few neighbouring panels at a time, and every thread computes each token group once in
every nth panels, so the short last group (0006) rotates over the threads and the work stays
even. With one group (the decoder's products, up to 8 rows) the panels are dealt out one by one.

## Exactness
A tile is the same sdot chain and the same float chain over the blocks whichever thread computes
it; only the thread changes. Checked: the encoder output of 135 files (the 75 pipeline benchmark
questions in German, English, French, Spanish and Portuguese, and the first 30 de_de and 30
en_us FLEURS test utterances, up to 582 frames) is byte-identical to the build before, and so are
the stream finals (after a partial 300 ms before the end) and the offline transcripts of the same
files.

## Measurement
`gemm_i8` alone, 4 threads, weights from memory, the faster of two rounds
(`results/2026-11-28-finals/0014_gemm_shapes.txt`, s0 before, s5 after); ms per product:

| M | 4096 x 1024 | 1024 x 4096 | 3072 x 1024 | 2048 x 1024 | 1024 x 1024 |
|---|---|---|---|---|---|
| 1 | 0.386 -> 0.358 | 0.388 -> 0.318 | 0.301 -> 0.262 | 0.216 -> 0.175 | 0.114 -> 0.086 |
| 8 | 0.404 -> 0.385 | 0.388 -> 0.324 | 0.305 -> 0.282 | 0.216 -> 0.185 | 0.103 -> 0.088 |
| 22 | 0.509 -> 0.494 | 0.493 -> 0.412 | 0.387 -> 0.364 | 0.260 -> 0.239 | 0.130 -> 0.117 |
| 27 | 0.567 -> 0.535 | 0.554 -> 0.507 | 0.431 -> 0.426 | 0.287 -> 0.275 | 0.144 -> 0.136 |
| 32 | 0.627 -> 0.577 | 0.646 -> 0.550 | 0.483 -> 0.460 | 0.319 -> 0.296 | 0.162 -> 0.149 |
| 37 | 0.709 -> 0.650 | 0.727 -> 0.630 | 0.533 -> 0.509 | 0.356 -> 0.333 | 0.180 -> 0.166 |

Faster in all 30 shapes (1 to 25 %). On the finals, as in 0009 (the time of `Stream::finish()`
after a partial of all but the last 300 ms, fastest of 5 per question, summed), but over all 75
benchmark questions of the five languages (1.5 to 3.1 s), three rounds alternating
(`results/2026-11-28-finals/0014_gemm_schedule.tsv`):

| build | sum of fastest (3 rounds) | per question |
|---|---|---|
| before | 8879, 8577, 8673 ms | 116.1 ms |
| threads share panels | 8136, 7874, 7930 ms | 106.4 ms |

-743, -703 and -743 ms per round, about 9.7 ms (8.3 %) per final. By length (the fastest of
the three rounds per question, averaged): 1.5 to 2.0 s 100.7 -> 93.5 ms, 2.0 to 2.4 s 112.7 ->
103.8 ms, 2.4 to 3.1 s 131.7 -> 119.5 ms. The weight file is unchanged.
