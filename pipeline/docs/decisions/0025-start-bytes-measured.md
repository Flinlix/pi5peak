# 0025: The speech started on fewer bytes: measured, for the owner

Date: 2026-11-28. Status: superseded by decision 0030 (the bytes chosen in each turn).

The first sentence is spoken once it has 4 complete words and 24 bytes (decision 0014); the
bytes were added because 4 short words were spoken before the language model had the next one.
`incremental_bytes` (bench `--start-bytes N`) lowers them. The replies' text is the same; the
speech starts on fewer words (4 instead of 4 to 6 in German), so its first frames are made with
less of the sentence ahead of them and the audio is not the same.

`bench`, one run at a time (`results/2026-11-28-series/`):

| | median time to first audio | mean | underruns |
|---|---|---|---|
| German, 24 bytes, partials 500 ms (`base_r1` to `_r3`) | 391, 427, 386 ms | 471, 461, 452 ms | 0 |
| German, 16 bytes (`b16_r1`, `_r2`) | 279, 355 ms | 364, 416 ms | 0 |
| German, 12 bytes (`b12_r1`, `_r2`) | 314, 331 ms | 391, 346 ms | 0 |
| German, 24 bytes, partials 300 ms (`p300_r4`, `_r5`) | 408, 382 ms | 423, 407 ms | 0 |
| German, 16 bytes, partials 300 ms (`p300b16_r4`, `_r5`) | 286, 275 ms | 321, 323 ms | 0 |
| Spanish, 24 bytes (`es_base_r1`, `_r2`) | 430, 467 ms | 491, 471 ms | 0 |
| Spanish, 16 bytes (`es_b16_r1`, `_r2`) | 440, 420 ms | 423, 421 ms | 2, 1 |

German about 80 ms sooner on the mean; Spanish about 60 ms, but in both runs turn 10 ("¿Qué le
dice un semáforo a otro semáforo?") ran dry: the speech started on "¿Qué le dice un" (15
bytes) and reached its end before the next word came, the wait decision 0014's bytes were made
to prevent. The transcripts and replies are the same in all runs.

Open: the sound of a start on 4 short words (whether the first words' prosody changes), and a
rule by language or by the model's lead instead of one number.
