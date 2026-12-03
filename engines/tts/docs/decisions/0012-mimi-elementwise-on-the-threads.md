# 0012. Mimi's elementwise work on all the threads

Date: 2026-11-28. Status: accepted (exact; first audio 4 to 5 ms sooner).

A per-stage profile of `Mimi::decode` (timers around each stage, not kept) gave, per frame on 4
threads, 11.7 ms in all, of it 8.8 ms in the GEMMs; most of the other 2.9 ms ran on one thread
while three waited: the ELUs (about 0.5 M values a frame), the staging copies, the residual
adds, the GELU of the transformer's feed-forward, the transposed convs' overlap-add and the
last conv (1920 dot products). These now run on the pool's threads:

- the ELUs, copies, adds and the GELU in parts of whole vectors of 4 values (so every value
  goes through the same vector code as before);
- the overlap-add by output row: a row is its bias, plus the GEMM rows of t = r/s - 1 and r/s
  (ascending, those that exist), plus the old tail for the first k - s rows, the order of the
  loop it replaces; the new tail goes to a second buffer (another thread may still read the
  old one);
- the last conv by sample.

## Exact

Every value is computed by the same operations in the same order as before; only the thread
that computes it changes. The 80 outputs of decision 0007 are bit for bit as before, and
`tests/incremental_test` passes for `models/de` and `models/en`.

## Measured

`bench_start time`, German, three runs of each build, alternating (`results/2026-11-28-0012-ab/`), each
run's median:

| | before (0011) | after |
|---|---|---|
| 4 threads, `start_partial` on 4 words: frame 0 out | 17.8, 18.8, 18.5 ms | 16.3, 16.5, 16.3 ms |
| the same, frame 2 out | 50.3, 51.5, 57.4 ms | 46.1, 46.7, 47.2 ms |
| 4 threads, `start` of the sentence: frame 2 out | 59.8, 61.0, 63.0 ms | 54.9, 56.1, 55.9 ms |
| 1 thread, a steady frame | 31.5, 31.4, 31.5 ms | 31.2, 31.2, 31.3 ms |
| 1 thread, an `extend` after 30 frames | 48.2, 47.7, 47.4 ms | 47.8, 48.1, 47.6 ms |

On 4 threads a frame costs about 1.6 ms less, so frame 2 of a partial utterance comes 4.5 ms
sooner. On one thread nothing changes (0.2 ms a frame: the pool is not used there).
