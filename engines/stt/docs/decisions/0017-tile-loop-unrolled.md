# 0017: The int8 tile's inner loop is unrolled four times

Date: 2026-11-28. Status: accepted (a small gain, seen in every round).

## Idea
The loop over the 4-value steps of a scale block in `i8_tile` (two loads and 16 sdot per step)
ran one step per iteration. `#pragma GCC unroll 4` lets the compiler lay out four steps per
iteration. The operations and their order per accumulator are unchanged.

## Exactness
Unrolling changes neither the integer sums (each accumulator gets the same sdot chain) nor the
float operations of the block rescale. Checked: the encoder output of the 135 files of 0014 is
byte-identical to the build before, and so are the stream finals and offline transcripts.

## Measurement
`gemm_i8` alone (two rounds, ms; one thread with the weights in cache, four threads with the
weights from memory):

| shape | before | unrolled 4 | unrolled 4, block size fixed at 256 | unrolled 8 | unrolled 16 |
|---|---|---|---|---|---|
| M 32, 512 x 4096, 1 thread | 1.031, 1.028 | 1.015, 1.014 | 1.009, 1.015 | 1.009, 1.009 | 1.007, 1.008 |
| M 32, 512 x 1024, 1 thread | 0.253, 0.254 | 0.253, 0.253 | 0.252, 0.253 | 0.253, 0.253 | 0.253, 0.252 |
| M 32, 4096 x 1024 | 0.580, 0.581 | 0.575, 0.572 | 0.568, 0.567 | 0.574, 0.571 | 0.573, 0.573 |
| M 32, 1024 x 4096 | 0.559, 0.546 | 0.540, 0.540 | 0.539, 0.540 | 0.540, 0.544 | 0.549, 0.542 |
| M 22, 3072 x 1024 | 0.365, 0.365 | 0.362, 0.363 | 0.362, 0.364 | 0.365, 0.365 | 0.372, 0.376 |

1 to 2 % on the larger products; the variants are within 1 % of each other, so the simplest
(the plain pragma, the block size still read at run time) is kept. The finals, as in 0014 (75
benchmark questions, three rounds alternating, `results/2026-11-28-finals/0017_tile_unroll.tsv`):

| build | sum of fastest (3 rounds) | per question |
|---|---|---|
| 0015 | 7941, 7861, 7662 ms | 104.3 ms |
| unrolled | 7782, 7636, 7570 ms | 102.2 ms |

-159, -225 and -92 ms per round, about 2.1 ms per final; the rounds of one build differ by up
to 280 ms, but every pair favours the unrolled loop.

## 0014 to 0017 together
The build before 0014 against this one, measured the same way (three rounds alternating,
`results/2026-11-28-finals/0017_cumulative_0014_to_0017.tsv`): sums of the fastest 8787, 8808, 8749 ms
before and 7711, 7697, 7717 ms after, 117.1 -> 102.7 ms per final (-14.4 ms, 12 %). By
length (fastest of the three rounds, averaged): 1.5 to 2.0 s 102.8 -> 91.4 ms, 2.0 to 2.4 s
114.9 -> 101.0 ms, 2.4 to 3.1 s 133.8 -> 115.7 ms. The weight file is unchanged.
