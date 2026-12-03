# 0027: The lead-in frames in the pipeline: measured, for the owner

Date: 2026-11-28. Status: removed (2026-11-28, the owner's decision).

tts decision 0015: an utterance can start on its first one or two words and make its first
frames (the silence before the speech) before the rest of the text is there. `lead_in_words`
(bench `--lead-in WORDS`) does this in the pipeline: when the reply's first sentence has that
many words and the start rule (decision 0014: 4 words, 24 bytes) is not met yet, the utterance
starts on them and makes 2 frames on the TTS core while the LLM writes on; when the start rule
is met the utterance is extended, boosted, and the held frames play first. The replies are the
same; the first frames are made with less of the sentence ahead of them, so the audio is not.

`bench bench/audio/q*.wav`, German, per-utterance seeds (decision 0028) in all, alternating,
one run at a time (`results/2026-11-28-nonexact/`):

| | median time to first audio | mean | underruns |
|---|---|---|---|
| off (`sbase_r1` to `_r3`) | 293, 402, 297 ms | 463, 452, 395 ms | 3, 0, 0 |
| 1 word (`lead1_r1` to `_r3`) | 298, 296, 287 ms | 409, 403, 410 ms | 0, 3, 0 |
| 2 words (`lead2_r1` to `_r3`) | 282, 318, 294 ms | 391, 412, 392 ms | 0, 0, 0 |
| off, no speculation (`nospec_sbase_r1`, `_r2`) | 695, 700 ms | 742, 747 ms | 0 |
| 1 word, no speculation (`nospec_lead1_r1`, `_r2`) | 711, 719 ms | 747, 743 ms | 0 |

It ran in 14 of 15 turns of each run. Without speculation, where the LLM writes the first words
after the release, no turn is sooner beyond the spread of its two runs (turn by turn within 50
ms either way): the boost after the extend redoes the rows from the first changed token, so the
lead frames save little, and they are made on the TTS core while the LLM decodes. With
speculation the first sentence's words are mostly there at the release and the lead has nothing
to wait for.

Blind pairs: `build/listen_leadin/` (8 pairs, the first 6 s, no speculation, off against 1 word).

Consequences: `lead_in_words` stays, 0 by default; the bench takes `--lead-in WORDS`.

## Removed

`lead_in_words` and bench `--lead-in` are removed: no gain in the time to first audio, and no
difference the owner heard in the blind pairs.
