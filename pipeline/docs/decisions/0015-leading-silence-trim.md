# 0015: The silence before a reply's first words is not played

Date: 2026-11-27. Status: accepted (measured; the owner's blind listening check).

The speech model begins every utterance with 100 to 170 ms at about -80 dBFS before the voice
rises (decision 0014: speech 120 to 200 ms after the first sample). The reference runtime does the
same: xn-ptts q8 on 4 threads, the 15 first sentences of the baseline (decision 0011), speech (the
first 10 ms above -40 dBFS) 120 to 200 ms after its first sample, median 180 ms. That silence was
counted as the first audio but is not heard.

## How

`trim_leading_silence` (default on; bench `--no-trim`). The TTS thread holds the reply's first
samples (in `put_audio`, the turn's first sentence, as rendered, pre-rendered or growing) until
the first 10 ms above -60 dBFS (the model's silence is near -80; the softest onset of the
benchmark, "Hallo", rises through -70 and -58), and plays from 30 ms before it, at the latest
from 400 ms in. A sentence that ends before its speech begins is played as it is. Only the reply's
start is trimmed; the pauses between sentences are the model's and stay. The turn reports
`silence_trimmed_ms`.

The silent frames are still made (the model needs them, and the onset is only known once it is
there), about 50 ms on all cores, so the gain is less than the silence.

## Measured

`bench bench/audio/q*.wav --save DIR`, the same build, one run at a time
(`results/2026-11-26-incremental/trim_r1`, `_r2`, `notrim_r1`, `_r2`); time to speech is the time to first
audio plus the first 10 ms above -40 dBFS in the turn's saved audio:

| | time to first audio, median | time to speech, median | time to speech, mean |
|---|---|---|---|
| `--no-trim` | 418, 412 ms | 584, 602 ms | 706, 677 ms |
| **trimmed** | 492, 467 ms | **552, 516 ms** | **614, 578 ms** |

The speech begins about 95 ms sooner on the mean (60 ms on the median); the silence trimmed was
80 to 160 ms (median 150 ms). The first sample comes later, because it is now the speech's.

The baseline's time to speech is its time to first audio plus the onset of its audio: 2872 ms
at the median (2732 + 180), against which the comparison is made from now on (pi5peak's speech
then about 30 ms after its first sample).

## The lead of the first frames

The first frames of a growing first sentence are made on all cores while the LLM waits, to give
the audio a lead for the extensions that follow on one core (decision 0014). Four frames gave
about 250 ms; with the silence not played, four frames left about 100 ms, and turns 4, 11 and 12
ran dry once to three times (`results/2026-11-27-prerender/removed_r1.tsv`). So the boost now lasts until
250 ms of audio are queued (at most 8 frames, about 30 ms more of the LLM's wait): no underrun
but the one of decision 0014's long number (`removed_lead_r1`, `_r2`: median 428 and 424 ms,
mean 517 and 524 ms). The same holds for a first sentence that is complete at once (a short
answer, a tool turn: "Es ist momentan 14:32 Uhr." ran dry once in `results/2026-11-27-final2` before it):
its boost also lasts until 250 ms are queued, no longer only until its first block.

## Listening

Seven pairs (`engines/tts/build/listen_trim/`): the first 4 s of seven replies with soft beginnings
("Hallo", "Als", "Ich", "Gerne", "Um", "Die", "Gern"), each as rendered and with the trim applied
to the same audio, in random order. The owner, blind: no difference (no start sounds clipped).
