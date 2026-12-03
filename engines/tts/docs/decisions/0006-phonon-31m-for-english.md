# 0006: English speaks with Phonon 31M

Date: 2026-11-27. Status: accepted (the owner's blind listening check: no difference).

Gradium published `gradium/phonon-31m-en` under Apache 2.0 (the 40m models are CC BY-NC 4.0).
Its `config.json` equals the 40m English one except for the model signature and the number of
flow-LM layers, 6 instead of 9; the Mimi decoder is the same (`mimi_sig b77c7ffa`), so the voices
of the catalog work with it. Its `tokenizer.json` is the 40m English one (the same SHA-256).
xn-ptts, the reference runtime, uses it as its default model.

## The engine

The flow-LM layer count is now the checkpoint's (`Weights::flow_layers`, counted from its tensors;
1 to 9, else refused with its cause). The converted weight file (`p40-q8-dd0.p40w`) is version 2:
it holds the layer count and the source checkpoint (its size and a hash of 65 samples of 4 KiB),
and a file converted from another checkpoint, or of version 1, is converted again (once, about 3 s
for a 40m). The 40m checkpoints speak bit for bit as before (the same WAV for the same sentence,
seed and voice); the 31M in this engine speaks bit for bit as in a copy built with 6 layers.

## Checked against the reference

As decision 0004: the f32 engine against xn-ptts (`--lang none`, temperature 0.3, the same noise
replayed), `research/reference/cmp_wav.py`, the three English sentences of 0004:

| sentence | SNR (31M) | 0004 (40m) |
|---|---|---|
| "I can help you with that." | 80.6 dB | 81.4 dB |
| "The capital of Australia is Canberra, not Sydney." | 60.1 dB | 60.9 dB |
| "Hello! The weather is nice today, so let's take a walk in the park." | 73.3 dB | 18.7 dB (drift) |

Tokens against `research/reference/reftool tok`: identical on `tests/data/tok_corpus.txt` (456 lines) and on
`tests/data/norm_corpus_en.txt` but for its two empty lines, where this tokenizer gives one token and
the reference none, as with the 40m English tokenizer (an empty text is never spoken).

## Measured

The 20 sentences of the English benchmark replies, voice Zoey, the same seed
(`pipeline/results/2026-11-27-survey/phonon31m/`): the speech recognizer heard 0 of their 321 words wrong in
the 31M's audio (the 40m: 1, "tidally" as "tedily"); first audio on 4 threads 35 ms against 49 ms
(median); a frame on 1 thread 30.9 against 32.5 ms (the Mimi decoder, the same in both, is most of
a frame: the flow LM 3.0 against 4.3 ms).

In the pipeline (`pipeline/results/2026-11-27-phonon31m/`, `bench --lang en --voice Zoey`, alternating, one
run at a time): the same replies, and the first audio the same within the runs' spread:

| | first sample, median | mean | speech, median | underruns |
|---|---|---|---|---|
| 31M (`m31_r1`, `_r2`, `_r3`) | 501, 469, 458 ms | 516, 472, 452 ms | 541, 509, 512 ms | 1, 0, 0 |
| 40m (`m40_r1`, `_r2`, `_r3`) | 457, 464, 479 ms | 461, 470, 476 ms | 497, 504, 519 ms | 0, 0, 7 |

The 14 ms the 31M saves on its first frames are within what the speculation's timing varies.

## Listening

Seven blind pairs (`engines/tts/build/listen_31m/`): one sentence of the benchmark replies spoken by each
model, in random order. The owner had decided to keep the 40m if it sounded better; they heard no
difference.

Consequences: `scripts/fetch-models.sh en` fetches `gradium/phonon-31m-en` (revision 8f7a37c, not
gated) and replaces a 40m English checkpoint it finds; the installer asks for a token only for the
gated 40m models; the README, NOTICE and the guides name the 31M for English and its license.
