# 0026: An engine's idle workers park at each handoff

Date: 2026-11-28. Status: accepted (measured; exact).

A worker of an engine's thread pool spins after a job and goes to sleep 2 ms after the last job
it took part in. At a handoff (the speculation to a partial, a partial to the LLM, the release
to the final, the LLM to the TTS boost and back) the engine that is done kept spinning on the
cores the next one uses for up to 2 ms. Each pool now has `park()`: a worker that sees a
`park()` made after its last job began goes to sleep at once. The pipeline calls it on the
engine that hands over (`park_pools`, bench `--no-park`). It changes when a core sleeps, never
what is computed: the transcripts, replies and audio are the same with and without it.

`bench bench/audio/q*.wav`, German, alternating, one run at a time (`results/2026-11-28-park/`):

| | median time to first audio | mean | hits of 15 | the final's encode, mean |
|---|---|---|---|---|
| parked (`park_r1` to `_r5`) | 368, 319, 385, 337, 384 ms | 426, 402, 417, 432, 424 ms | 12 to 14 | 120.5 ms (75 turns) |
| not parked (`nopark_r1` to `_r5`) | 388, 312, 484, 286, 379 ms | 433, 421, 514, 389, 417 ms | 10 to 14 | 126.0 ms (75 turns) |

The final's encode is about 5 ms shorter (the LLM's workers no longer spin beside it); the time
to first audio is inside the spread (a mean of 420 against 435 ms over the five runs, 415 ms
without `nopark_r3`, whose turn 12 ran dry 6 times).

Consequences: `park_pools` on by default; `Session::park()`, `Recognizer::park()`,
`Synth::park()` in the engines' public headers.
