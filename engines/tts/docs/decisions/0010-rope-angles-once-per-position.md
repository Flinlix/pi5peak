# 0010. The RoPE angles made once per position

Date: 2026-11-28. Status: accepted (exact, a small gain).

`rope()` computed its 32 frequencies (`powf`) and their cosines and sines (`sincosf`) on every
call, for q and for k of every row in every layer: 96 libm calls a row and layer, for the
flow LM (9 layers) and Mimi (2 layers, 16 rows a frame). The frequencies are now one table, made
once with the same expression, and a forward computes the angles of each of its positions once
(`rope_angles`, the same expressions as before) for all its layers and for q and k.

## Exact

The same functions on the same inputs, in the same order of operations (whether the compiler
contracts them to FMA, as GCC does here, is the same for both: the outputs below show it), so the same values. The 80 outputs of decision 0007 are bit for bit as before,
and `tests/incremental_test` passes for `models/de` and `models/en`.

## Measured

As in decision 0007 (`bench_start time`, German, three runs of each build, alternating,
`results/2026-11-28-0010-ab/`; each run's median):

| | before (0009) | after |
|---|---|---|
| 4 threads, `start_partial` on 4 words: frame 0 out | 17.6, 17.5, 17.6 ms | 17.5, 17.7, 17.6 ms |
| 4 threads, `start` of the sentence: frame 0 out | 30.2, 27.6, 27.1 ms | 26.9, 27.4, 26.6 ms |
| 1 thread, `start` of the sentence: frame 0 out | 64.4, 64.2, 64.4 ms | 63.6, 63.6, 63.9 ms |
| 1 thread, an `extend` after 30 frames | 48.9, 49.1, 49.8 ms | 48.3, 48.4, 49.0 ms |
| 1 thread, a steady frame | 31.7, 31.7, 31.8 ms | 31.6, 31.7, 31.7 ms |

On one thread a sentence's start and a long extension cost 0.6 ms less and a frame 0.1 ms
less (the runs do not overlap); on four threads the gain is within the spread.
