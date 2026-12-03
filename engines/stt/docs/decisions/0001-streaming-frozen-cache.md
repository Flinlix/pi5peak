# 0001: Frozen-cache chunked streaming: rejected for the final transcript

Date: 2026-11-24. Status: rejected (the frozen-cache code was removed afterwards).

## Idea
While push-to-talk is held, run the encoder in chunks of C encoder frames (80 ms each) with R
lookahead frames, freeze the keys/values and conv history of committed frames, and at release
process only the remaining frames. Release latency would then be independent of utterance length.

## Measurement
FLEURS test, first 100 de_de + 100 en_us utterances, q8 encoder, against offline q8 on the same
utterances (offline q8: de 4.93 %, en 5.08 % WER). `scripts/sweep_stream.sh` (removed with the frozen-cache code), results in
`results/2026-11-24-sweep/`. "final ms" is the work left at release.

| config (C,R, norm)      | de WER  | en WER  | final ms median / p90 |
|-------------------------|---------|---------|-----------------------|
| offline q8              | 4.93 %  | 5.08 %  | (full encode)         |
| 16,16 running stats     | 7.76 %  | 12.02 % | 299 / 401             |
| 8,16 blend prior        | 12.98 % | (stopped) |                     |
| 8,8 running stats       | 40.7 %  | 34.4 %  | 167 / 218             |
| 8,8 blend prior         | 49.5 %  | 45.5 %  | 166 / 222             |
| 4,8 blend prior         | 56.8 %  | 53.8 %  | 148 / 194             |

The quality floor is about 0.2 points absolute WER against offline. The best configuration is
2.8 / 6.9 points worse, and its release work (300 ms) is no cheaper than an exact re-encode of
a typical question would be with fast kernels.

## Why
parakeet-tdt-0.6b-v3 is a full-context model: per-utterance feature normalization, full self
attention in all 24 layers, and 7.68 s of right receptive field from the convolutions alone.
Encoder frame 0 computed from the first 2.7 s of audio has cosine 0.05 against the same frame
computed with the whole utterance. Frozen frames are wrong in a way the model never saw in
training; errors include dropped clauses and hallucinated tails.

## Decision
The transcript at release comes from an exact full re-encode of the utterance (identical to
offline). The work at release is then reduced by making the encoder fast, not by approximating
it. Exact re-encodes of the audio so far can still run while the button is held, to give
partial transcripts (for example to let the LLM prefill a stable prefix early).
