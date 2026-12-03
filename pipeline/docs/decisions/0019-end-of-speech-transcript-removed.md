# 0019: No transcript at the end of speech while the button is held

Date: 2026-11-27. Status: accepted (measured; the owner's decision to remove it).

While the button was held, 200 ms of silence after speech (`eos_ms`) made the speech recognizer
compute the transcript at once and the LLM speculate on it until speech resumed or the button
was released (decisions 0012, 0013; `eos_final` could make it the final, off by default). It
helps only when the speaker pauses before releasing, and only if the regular partials (every
500 ms of new audio) have not caught the whole question by then. Measured, it never did.

`bench bench/audio/q*.wav`, German, each speed measure that works on some turns only switched off
alone against the full pipeline, alternating, one run at a time (`results/2026-11-27-ablation/`):

| | median time to first audio | mean | speculation hits |
|---|---|---|---|
| as it was (`base_r1`, `_r2`) | 513, 403 ms | 572, 488 ms | 7, 9 of 15 |
| `--eos 0` (`noeos_r1`, `_r2`) | 421, 418 ms | 502, 490 ms | 8, 8 of 15 |

The benchmark releases the button 300 ms after the speech. With 1 s (the same audio and 700 ms of
silence more; `pause1s_*`):

| | median | mean | speech recognizer after the release, median | hits |
|---|---|---|---|---|
| as it was (`pause1s_base_r1`, `_r2`) | 299, 313 ms | 319, 330 ms | 228, 239 ms | 15, 15 |
| `--eos 0` (`pause1s_noeos_r1`, `_r2`) | 256, 258 ms | 339, 339 ms | 178, 174 ms | 15, 15 |

With a long pause the partials catch the whole question anyway; the end-of-speech encode was then
often still running at the release, and the final transcript waited about 55 ms for it. The
replies are the same with and without.

Consequences: the path is removed (the config keys `eos_ms` and `eos_final`, refused now as
unknown keys; the turn's `eos_final`; bench `--eos`, `--eos-final`). The energy VAD stays (a
press without speech gets no transcript), and the speculation still feeds the audio to the
speech recognizer between its forwards (decision 0013), so the next partial is due on time.

## The build after this and llm decisions 0019 and 0020

`results/2026-11-27-final3/` (`bench --save`, one run at a time; time to speech as in decision 0015): German
speech at a median of 478 and 410 ms (first sample 448, 380 ms; mean 572, 512 ms), French 579 ms
(first sample 539 ms; decision 0016's build: 628 ms); no underruns. The median of the two German
runs, 444 ms, is the same as decision 0016's build (0.44 s, 6.5 times sooner than the baseline).
