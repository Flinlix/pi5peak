# 0008. The text prefill and the first frame's step in one pass

Date: 2026-11-28. Status: accepted (exact, faster).

A chunk began with the text's prefill (one batched forward of the flow LM over its tokens),
and its first `next()` then ran the step for BOS (a second forward). Each forward reads all of
the flow LM's weights (30 MB in Q8 for a 40m). `begin_chunk` now makes both in one batched
forward, `FlowLM::prefill_text_frames(tokens, nullptr, 1)`, the function `extend` already uses
(decision 0005), and the first `next()` takes the step's output.

## Exact

A row's arithmetic does not depend on the rows beside it (Q8 activations per row, attention
per row, the GELU on whole vectors of 4). The 80 outputs of decision 0007 (10 German and 10
English sentences, 1 and 4 threads, whole and extended word by word) are bit for bit as before,
and `tests/incremental_test` passes for `models/de` and `models/en`.

## Measured

As in decision 0007 (`bench_start time`, German, three runs of each build, alternating,
`results/2026-11-28-0008-ab/`; each run's median):

| | before (0007) | after |
|---|---|---|
| 4 threads, `start_partial` on 4 words: frame 0 out | 22.0, 23.6, 21.2 ms | 18.8, 18.2, 18.7 ms |
| the same, frame 2 out | 54.9, 57.7, 54.1 ms | 50.8, 51.3, 51.3 ms |
| 4 threads, `start` of the sentence: frame 0 out | 34.7, 35.4, 35.2 ms | 32.4, 32.6, 30.9 ms |
| 1 thread, `start` of the sentence: frame 0 out | 71.5, 72.3, 70.3 ms | 67.3, 68.5, 69.9 ms |
| 1 thread, a steady frame | 32.0, 32.1, 32.0 ms | 31.8, 31.9, 31.9 ms |

The first audio comes about 3 ms sooner on 4 threads, and a sentence's start on the TTS core
costs about 3 ms less.
