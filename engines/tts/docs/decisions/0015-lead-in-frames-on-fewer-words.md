# 0015. The silent lead-in frames made from fewer words: measured, for the owner

Date: 2026-11-28. Status: rejected (2026-11-28, the owner's decision). The engine was unchanged.

The pipeline starts an utterance on the reply's first 4 words (pipeline decision 0014) and
holds its audio until the speech's onset, which comes 120 to 200 ms in: frames 0 and 1 (80 ms
each) are mostly the silent lead-in. They could be made from the first 1 or 2 words while the
language model writes words 3 and 4, and the utterance extended to 4 words when they come
(`start_partial` and `extend`, decision 0005). From frame 2 on it then has the text it has now,
but frames 0 and 1 were sampled with less text, so the audio is not the same.

## Measured in the engine

`tests/leadin_probe.cpp` (`make build/leadin_probe`), `time`: German, the 17 sentences of the
benchmark replies with at least 8 words, 4 threads (the boost), the language model idle, three
runs (medians of 34 each; `results/2026-11-28-0015-leadin/time.txt`):

| | run 1 | run 2 | run 3 |
|---|---|---|---|
| A: `start_partial` on 4 words, frame 2 out | 50.4 ms | 51.2 ms | 50.3 ms |
| A: frame 1 out | 34.1 ms | 34.7 ms | 33.9 ms |
| B1: frames 0 and 1 made on word 1; `extend` to 4 words, frame 2 out | 18.2 ms | 18.5 ms | 18.3 ms |
| B2: the same on words 1 and 2 | 17.9 ms | 17.7 ms | 17.6 ms |

From the fourth word to frame 2, B takes 32 ms less of TTS work on the critical path (when the
onset is in frame 1, 16 ms). The two frames move before the fourth word, where they run while
the language model writes words 3 and 4 (they cost it the boost's cores for about 33 ms, as
now, only earlier).

## Listening and ASR

`leadin_probe listen`: 16 blind pairs in `engines/tts/build/listen_leadin/` (`pNN_x.wav`,
`pNN_y.wav`; git-ignored), the key apart in `engines/tts/build/listen_leadin_key.txt`: 8 of those
sentences, each as A against B1 and against B2, voice Jette, the same seed; words arrive one
every 100 ms after the fourth and each frame has the words that have arrived when it plays. The
speech recognizer (`pk`; `results/2026-11-28-0015-leadin/asr_blind.tsv`) gives the same transcript for A and B in all 16 pairs (3 word errors
against the text in 111 words, the same in each).

## For the pipeline

No new API: the start rule would start the utterance at word 1 or 2 (`start_partial`), make
frames 0 and 1, and `extend` at word 4 as it extends now. Whether the onset moves or the
prosody of the first word changes is the open question for the owner's listening check.

## Rejected

In the pipeline (pipeline decision 0027) no turn was sooner beyond the spread, and the owner
heard no difference in these pairs nor in the pipeline's. `tests/leadin_probe.cpp` is removed
(it is in the history).
