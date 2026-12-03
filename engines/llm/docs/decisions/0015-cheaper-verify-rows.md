# 0015. Cheaper verify rows: the screen's factors precomputed, the verify's weight rows interleaved

Date: 2026-11-26. Status: accepted.

Decision 0014's profile showed where an extra verify row's cost is: the layers' Q4 GEMMs about
2.3 ms a row, the 2-bit LM-head screen about 4.5 ms a row, and at the conversation's positions the
attention. Two exact changes (suggested by a research pass over ARM kernel libraries, which
measured both on the engine's own kernels):

- **The screen's two factors per activation block,** 2 d and -3 d sum, are computed once in
  `quantize_act` (`ActQ::d2`, `ActQ::c3`) instead of for every row group of the 262144-row screen.
  The same float expressions, evaluated earlier: the scores are bitwise the same.
- **The weight rows of a verify (3 to kMaxOut rows) are dealt to the threads in chunks of 16 row
  groups, round-robin** (`wrun` in `model.cpp`), instead of one contiguous third each; the
  threads' reads then form one roughly sequential stream. Decode (1 to 2 rows) and prefill keep
  the contiguous split. Every row group is computed by one thread with the same code: bitwise the
  same.

A verify forward on 3 threads (the pipeline's), position 0, best of 20 (`G4_PROFILE`):

| rows | before | after |
|---|---|---|
| 1 | 94.4 ms | 94.4 ms |
| 2 | 101.2 ms | 100.7 ms |
| 3 | 110.3 ms | **102.4 ms** |
| 4 | 115.3 ms | 112.2 ms |

The screen goes from 14.5 / 19.5 / 24.4 ms to 13.4 / 17.5 / 21.7 ms for 2 / 3 / 4 rows. The replies
are the same, token for token: four benchmark runs on the new library gave the 15 replies of the
run before it (`pipeline/results/2026-11-26-vadfix2/ab_*.tsv` against
`pipeline/results/2026-11-26-baseline-v1/pi5peak_notools_2.tsv`).

`research/experiments/tree_probe.cpp` again, its verify timed on 3 threads at the conversation's end (about 2400
tokens; `results/2026-11-26-tree-probe/tree_probe_3threads.txt`): 102.6, 111.1, 114.7, 134.0, 155.8, 172.2, 213.2,
222.9 ms for 1 to 8 rows. The chain in use is still the best policy (15.9 s for the 15 first
sentences; the next best, a chain of 5 stopping below 0.3, 17.4 s; trees 17.5 s and more). At these
positions an extra row also pays the attention (its K/V converted from f16 for every row, about
5 ms a row past 3 rows); with that and the rest of the screen's cost removed the best tree would
still gain only about 5 % by the probe's model, so trees stay rejected (0014).
