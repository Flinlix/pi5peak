# 0029: Mimi with bf16 weights in the pipeline: measured, for the owner

Date: 2026-11-28. Status: removed (2026-11-28, the owner's decision).

tts decision 0014: Mimi's 16-row layers can use bf16 weights (half the bytes read) instead of
f32. `tts_mimi_bf16` (bench `--mimi-bf16`) gives the option to the pipeline's synthesizer. The
replies are the same; the audio is not.

`bench bench/audio/q*.wav`, German, per-utterance seeds (decision 0028) in all, alternating,
one run at a time (`results/2026-11-28-nonexact/`):

| | median time to first audio | mean | underruns |
|---|---|---|---|
| f32 (`sbase_r1` to `_r3`) | 293, 402, 297 ms | 463, 452, 395 ms | 3, 0, 0 |
| bf16 (`bf16_r1` to `_r3`) | 371, 308, 319 ms | 421, 402, 406 ms | 0 |

Inside the spread: the first audio waits for the flow model's frames and the LLM, not for Mimi.

Blind pairs: `build/listen_bf16/` (8 turns of these runs) and tts `build/listen_bf16/` (12
sentences, one engine, the same seed).

Consequences: `tts_mimi_bf16` stays, off by default; the bench takes `--mimi-bf16`.

## Removed

`tts_mimi_bf16` and bench `--mimi-bf16` are removed from the pipeline: no gain in the time to
first audio, and no difference the owner heard in either set of blind pairs. The engine's option
(tts decision 0014) stays.
