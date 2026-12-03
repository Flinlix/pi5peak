# 0018. A provably exact LM-head screen rejected: its bound reaches every row

Date: 2026-11-27. Status: rejected (probed).

The 2-bit screen of decision 0005 ranks the 262144 rows of the LM head, and the best 128 are
rescored in Q8; the greedy token is the best rescored one. That equals the full Q8 head only if
no row outside the 128 scores higher, which 0005 measured (top-1 recall 1.0 on 319 states) but did
not prove. A proof is a bound: the screen and the Q8 score of a row r share the quantized
activation x, so

    |q8(r) - screen(r)| = |(w_r - w2_r) . x| <= sum_b |x_b| |w_rb - w2_rb| <= |x| |w_r - w2_r|

(Cauchy-Schwarz per 32-block, and over the whole row). A screen that rescored every row whose
screen score plus its bound reaches the best rescored score would be exact by construction; the
row bound costs one number per row, the block bound 48.

`research/experiments/screen_bound_probe.cpp` (`make build/screen_bound_probe`) counts those rows. It reads the
weight file's Q8 head and 2-bit screen, checks its own decoding against the kernels (4096 rows,
the screen within 8.6e-6 and Q8 within 5.5e-6 of them), and adds a margin for the float
evaluation of both scores (at most 0.005). The states: the 685 final hidden states of the 15
German benchmark questions, from a research build (`G4_DUMP_H`) running `research/experiments/tree_probe.cpp`
(`results/2026-11-27-screen-bound-de/screen_bound_de.txt`):

| rows to rescore, of 262144 | median | mean | states with at most 128 |
|---|---|---|---|
| greedy, row bound | 262144 | 256795 | 0 of 685 |
| greedy, block bound | 262144 | 253464 | 0 of 685 |
| the top 64, either bound | 262144 | 262144 | 0 of 685 |

The screen's best 128 held the exact best in all 685 states, as in 0005, but a proof would need
the whole head in Q8 for nearly every token, 408 MB instead of 126 MB: slower than no screen. The
2-bit error of a row is far larger than the gap between the best score and the rest, so no bound
by norms can separate them.

Consequence: the screen stays as in 0005 (exact on every state measured, not proven); the probe
stays for a finer screen.
