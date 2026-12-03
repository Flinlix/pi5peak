# 0004: The end-of-speech transcript is not used as the final

Date: 2026-11-24. Status: rejected (the pipeline uses it for speculation only).

## Idea
While the button is held, an energy VAD (`EnergyVad`) finds the end of speech; the transcript
of the audio up to it (+200 ms) is computed at once. If only silence follows until the release,
that transcript would be the final, and the release would not wait for an encode.

## Measurement
`pk eos` on the first 300 de_de + 300 en_us FLEURS test utterances (`results/2026-11-24-eos-hang200/eos_hang200.jsonl`),
the same binary for both transcripts:

| | de_de WER | en_us WER |
|---|---|---|
| transcript at the end of speech | 4.96 % | **11.89 %** |
| transcript of the whole clip | 5.08 % | 5.93 % |

Identical transcripts: 362/600 (409 after WER normalization). The median audio after the cut
was 0.68 s. 37 English clips lost more than two words: the VAD's noise floor rose with long
continuous speech until speech no longer counted (fixed after this run: the floor now adapts
only to frames near it). Even where the cut was right, the transcript often differs from the
whole clip's (the per-utterance feature normalization sees different audio).

## Decision
The final transcript stays an exact encode of everything at release. The end-of-speech
transcript is used only for LLM speculation during the silence before the release (a wrong
guess costs only that work; since 27 November 2026 not for that either, pipeline decision 0019). A better VAD could be measured again; the gain is bounded by the
pause between the end of speech and the release.
