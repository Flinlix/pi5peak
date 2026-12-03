# 0013: Software prefetch of the next weight panel in gemm_i8: rejected

Date: 2026-11-28. Status: rejected (no gain).

## Idea
The encoder's int8 GEMMs at 32 tokens reach about 200 GMAC/s on 4 threads with the weights
streamed from memory, against 65 GMAC/s on one core (85 % of the sdot peak) and 220 to 260
GMAC/s on 4 threads with the weights in cache. The gap between cold and hot (8 to 25 %) looked
like memory latency the hardware prefetcher does not hide, so each thread prefetched the
weight panel D panels ahead of the one it computes (all its cache lines, before the panel's
tiles). The arithmetic is unchanged, so this would have been exact.

## Measurement
A scratch benchmark (gemm_i8 alone, M = 32, 24 different weight matrices in turn for "cold",
one matrix for "hot"), 4 threads, two rounds in the CPU lock; times per GEMM, cold:

| prefetch | 4096 x 1024 | 1024 x 4096 | 2048 x 1024 |
|---|---|---|---|
| none | 0.661, 0.770 ms | 0.654, 1.246 ms | 0.326, 0.332 ms |
| 1 panel ahead, to L1 | 0.717, 0.730 | 0.670, 0.648 | 0.349, 0.686 |
| 2 panels, L1 | 0.696, 0.856 | 0.678, 0.662 | 0.342, 0.537 |
| 1 panel, L2 | 0.854, 0.698 | 0.663, 0.685 | 0.343, 0.347 |
| 4 panels, L2 | 0.670, 0.690 | 0.684, 0.698 | 0.677, 0.336 |
| 8 panels, L3 | 0.693, 0.750 | 0.921, 0.706 | 0.348, 0.342 |

Hot, without prefetch: 0.578, 0.616 and 0.276 ms. No prefetch distance or cache level is
faster than none; the stream of 6 to 7 GB/s is already prefetched by the hardware, and the
remaining cold cost is not latency. The one-core numbers (65 GMAC/s hot and cold alike) also
show that a single stream is not the limit.

## Decision
No software prefetch. In the encoder the GEMMs already run at about the cold speed measured
here (the feed-forward GEMMs are 12.9 GMAC per encode of 32 frames, 64 ms at 200 GMAC/s, and
the profile's feed-forward stage, with its quantization and SiLU, is 76 to 84 ms), so what is
left of the GEMM time is the 4-core compute and memory bound, not overhead.
