# 0028: A noise seed per utterance: measured, for the owner

Date: 2026-11-28. Status: removed (2026-11-28, the owner's decision).

The flow model's noise comes from one stream for the life of the pipeline, so the draws an
utterance gets depend on how many frames every utterance before it made. `tts_seed_per_utterance`
(bench `--seed-per-utterance`) seeds each utterance's stream from its turn and its number in the
turn. It is not exact only in that the draws are others than now: the distribution is the same,
nothing is approximated, and the time is the same.

`bench bench/audio/q*.wav`, German, alternating, one run at a time (`results/2026-11-28-nonexact/`):

| | median time to first audio | mean |
|---|---|---|
| one stream (`shared_r1`, `_r2`) | 310, 306 ms | 439, 412 ms |
| a seed per utterance (`sbase_r1` to `_r3`) | 293, 402, 297 ms | 463, 452, 395 ms |

The hoped-for gain, the same audio for the same turn, does not come: two runs with a seed per
utterance give the same bytes in 2 and 4 of 15 turns (one stream: 1 of 15), and the rest differ
from 0.15 to 3.4 s on. An utterance is extended as the text comes (tts decision 0005), and the
frames made before an extend stay; how many there are depends on when the LLM's tokens come, so
the audio depends on timing either way.

Blind pairs: `build/listen_seeding/` (8 pairs, one stream against a seed per utterance).

Consequences: `tts_seed_per_utterance` stays, off by default; the bench takes
`--seed-per-utterance`.

## Removed

`tts_seed_per_utterance` and bench `--seed-per-utterance` are removed: no gain in the time to
first audio, and no difference the owner heard in the blind pairs. The noise is one stream, as
before.
