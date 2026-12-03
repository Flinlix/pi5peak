# 0011. Attention head by head

Date: 2026-11-28. Status: accepted (exact; cheaper extensions and frames when the DRAM is
contended).

The attention of the flow LM and of Mimi gave the threads (row, head) tasks in row-major order,
so each row went through all 8 heads and read every head's keys and values: about 1 MB a layer
for a Mimi frame (250 rows of context) and for the flow LM at 250 to 300 rows, more than a
core's 512 KB L2. An extension of 60 rows read that 60 times a layer. Now the tasks are
head-major and each thread takes a contiguous range of them, so a thread runs whole heads
(with 4 threads, 2 each) through all their rows and one head's keys and values (L x 64 floats
each, about 130 KB) stay in its cache.

## Exact

Each (row, head) is computed as before, by the same function on the same inputs; only which
thread computes it and when changes. The 80 outputs of decision 0007 are bit for bit as before,
and `tests/incremental_test` passes for `models/de` and `models/en`.

## Measured

`bench_start time`, German, three runs of each build, alternating, each run's median; first
with the machine otherwise idle (`results/2026-11-28-0011-ab/`), then beside a decode-like memory load on
cores 1 to 3 (`research/microbench/membw.cpp`, `make build/membw`: 3 threads each streaming 200 MB, as a
decode reads its weights; `results/2026-11-28-0011-load/`; only the one-thread lines count there, the
four-thread ones share their cores with the load):

| | idle, before (0010) | idle, after | loaded, before | loaded, after |
|---|---|---|---|---|
| 1 thread, the first `extend` (after 10 frames) | 22.8, 22.8, 22.9 ms | 22.1, 22.0, 22.0 ms | 91.7, 85.6, 89.0 ms | 63.2, 71.8, 67.0 ms |
| 1 thread, an `extend` after 30 frames | 48.6, 48.5, 49.4 ms | 48.4, 48.7, 47.8 ms | 192.6, 180.4, 190.8 ms | 147.0, 150.9, 153.0 ms |
| 1 thread, a steady frame | 31.7, 31.6, 31.7 ms | 31.7, 31.5, 31.5 ms | 97.0, 95.7, 97.0 ms | 92.1, 92.2, 91.6 ms |
| 4 threads, `start_partial` on 4 words: frame 2 out | 49.7, 49.6, 50.1 ms | 49.8, 52.6, 50.2 ms | | |

Alone, the gain is small (an extension 0.7 ms); beside the load an extension costs 20 to 25 %
less and a frame 5 % less. The load is harsher than the language model's decode (the pipeline
measured about 64 ms a frame beside it), so the real gain lies between.
