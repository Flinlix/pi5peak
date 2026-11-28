# 0016: Variants of the int8 GEMM's work split and prefetch: rejected

Date: 2026-11-28. Status: rejected (no gain).

Three variants measured next to 0014 with the scratch benchmark of `gemm_i8` alone (4 threads,
24 weight matrices in turn so that the weights come from memory, ms per product; each would
have been exact, since a tile computes the same sums wherever and whenever it runs).

## A spread prefetch of the next panel
Before 0014, each thread prefetched the panel after the one it was computing, spread over the
tiles of the current panel (one cache line every few sdot steps, the share of the panel's lines
of each token group), unlike 0013, which issued all lines of a panel at once. Against the
build of 0013 (two rounds, M = 32 unless noted):

| prefetch | 4096 x 1024 | 1024 x 4096 | 3072 x 1024 | 1024 x 1024 | M = 22, 4096 x 1024 |
|---|---|---|---|---|---|
| none | 0.642, 0.643 | 0.663, 0.660 | 0.486, 0.500 | 0.161, 0.161 | 0.528, 0.540 |
| to L3 | 0.678, 0.691 | 0.636, 0.631 | 0.503, 0.503 | 0.170, 0.333 | 0.568, 0.567 |
| to L2 | 0.672, 0.672 | 0.629, 0.633 | 0.502, 0.499 | 0.167, 0.168 | 0.536, 0.603 |
| to L1 | 0.676, 0.688 | 0.656, 0.638 | 0.499, 0.501 | 0.200, 0.167 | 0.611, 0.552 |

Slower in four of the five shapes; only 1024 x 4096 gained 4 to 5 %, less than 0014 gives it
(15 %). After 0014 the products run as fast with the weights from memory as
with one matrix used again and again (M = 32: 4096 x 1024 0.580 against 0.571 ms, 1024 x 4096
0.559 against 0.541 ms), so there is no memory latency left to hide.

## Two token groups per unit of work
0014 deals out single tiles (one panel, one group of 8 tokens), so at 32 frames every thread
reads every weight panel (from the shared cache). Dealing out pairs of groups instead (the
same rotation over units of two tiles of one panel) halves the panels each thread reads, but
was not faster (two rounds, the faster shown):

| M | 4096 x 1024 | 1024 x 4096 | 2048 x 1024 |
|---|---|---|---|
| 22, single tiles / pairs | 0.494 / 0.490 | 0.415 / 0.427 | 0.240 / 0.239 |
| 32 | 0.583 / 0.614 | 0.544 / 0.569 | 0.301 / 0.300 |
| 37 | 0.648 / 0.685 | 0.629 / 0.641 | 0.331 / 0.339 |

## Threads paired on panel ranges, or one group per thread
Also before the final form of 0014: pairs of threads on halves of the panels (the groups split
between the two) and, at 32 frames only, thread t computing group t of every panel. At M = 32
both gained about as much as 0014 (4096 x 1024: 0.608 and 0.598 ms against 0.669 before), but
neither handles a token count whose group count does not divide among the threads; 0014's
rotation does, and was as fast or faster.
