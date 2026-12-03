# 0030: The speech starts on as many bytes as the LLM's rate needs

Date: 2026-11-28. Status: accepted (measured in five languages; not exact; the owner's decision
to try it and to switch on what is sooner). Since decision 0036 a last word still being written counts.

The first sentence is spoken once it has 4 complete words and 24 bytes (decision 0014). 16
bytes were about 90 ms sooner in German, but in Spanish the speech ran dry in one turn (decision
0025). The owner heard no difference between the two in blind pairs, so the question was only
when fewer bytes are safe.

## Why it ran dry

A trace of that turn ("¿Qué le dice un semáforo a otro semáforo?", no speculation): the start
came on "¿Qué le dice un" (17 bytes) 555 ms after the release. The incremental speech makes
frames up to 6 bytes before the end of its text (decision 0014), here 7 frames, of which the
leading 150 ms are not played; the audio queued ran out 444 ms after the start. The LLM wrote a
token every 100 ms, about 110 ms more in the step the boost slowed, and "semáforo" took 3 tokens
and the next word's start one more: the next complete word came 461 ms after the start.

## The rule

`start_lead_tokens` (bench `--start-lead TOKENS`): from 12 bytes on (and 4 words), the speech
starts once the audio its words give before it waits for text, (bytes - 6) / 1.7 frames of 80 ms
less 150 ms of silence plus 75 ms to the first audio, is at least `start_lead_tokens` times the
LLM's time a token in this turn plus 110 ms; at 24 bytes it starts in any case, as before. The
time a token is the mean gap between the reply's pieces before the start (gaps under 30 ms, the
speculation's tokens delivered at once, left out), or the last turn's if there is none yet. At
100 ms a token, 4 tokens start on 19 bytes, 3 on 17.

## Measured

`bench`, one run at a time, alternating (`results/2026-11-28-startlead/`); the start column of each turn
reads `inc<words>@<bytes>b<ms a token>`:

| mean time to first audio | 24 bytes | 16 bytes | 3 tokens | **4 tokens** |
|---|---|---|---|---|
| German (`de*_r1`, `_r2`) | 402, 405 ms | 309, 321 ms | 316, 339 ms | **350, 358 ms** |
| Spanish (`es*_r1`, `_r2`) | 424, 400 ms | 359, 347 ms | 384, 345 ms | **381, 412 ms** |
| French (`fr*_r1`) | 467 ms | | | **425 ms** |
| Portuguese (`pt*_r1`) | 446 ms | | | **409 ms** |
| English (`en*_r1`) | 359 ms | | | **324 ms** |

Underruns: with 16 bytes and with 3 tokens the Spanish turn 10 ran dry in each run; with 24
bytes and with 4 tokens no turn in any language. The measured time a token was 94 to 151 ms.
The medians: German 366 and 367 ms with 24 bytes, 358 and 360 ms with 4 tokens; French 432 and
348 ms, Portuguese 451 and 395 ms, English 356 and 322 ms. The transcripts and replies are the
same in all runs; the audio of a turn that starts on other words is not.

Consequences: `start_lead_tokens` 4 by default (a config key; 0 restores the fixed 24 bytes);
`incremental_bytes` stays 24 as the most a start waits for.

## A finer rule (later the same day)

The owner asked for a finer rule, adopted only after a blind A/B. On the build with decision
0032 (`results/2026-11-28-startfine/`, German two runs each, Spanish one): 3 tokens a mean of 395 and 339 ms
against 374 and 359 ms with 4, and in Spanish turn 10 ran dry again with 3; fixed 16 bytes 335 and
331 ms, about 33 ms sooner in German, but it is the rule that ran dry in Spanish above. No rule
between them gained without that wait, so there was nothing for a blind A/B; 4 tokens stay.
