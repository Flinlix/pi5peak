# p40: Phonon 40m speech synthesis for the Raspberry Pi 5

A technical note on the speech synthesis part of [pi5peak](../README.md); the project's
documentation is at https://flinlix.github.io/pi5peak/.

p40 runs gradium/phonon-40m-de, -en, -fr, -es and -pt (one checkpoint per language, the same
architecture: a flow language model, its flow head and the Mimi decoder) in C++ with no runtime
dependencies, sentence by sentence and frame by frame, with the 102 voices of
the Phonon catalog. The text is prepared exactly as the reference runtime xn-ptts prepares it
(normalization, tokens, chunks; decision 0001), and a sentence's first audio comes after 32 ms on
four cores (the reference: 115 ms; decision 0002). The models are CC BY-NC 4.0:
non-commercial use only.

## Build, run, test

```bash
scripts/fetch-models.sh                  # the five gated checkpoints into models/<lang>/ (about 600 MB) and Jette
scripts/fetch-voices.sh                  # all 102 voices
make                                     # build/p40, build/libp40.a (the library the pipeline links)
build/p40 say -o out.wav "Hallo, wie geht es dir?"
make test                                # the thread pool; each language's normalization against tests/norm_expected_<lang>.txt
make bench-kernels                       # the kernels' speeds
```

The checkpoints are gated: the download needs a Hugging Face token and the terms accepted on
each model page (https://huggingface.co/gradium/phonon-40m-de, `-en`, `-fr`, `-es`, `-pt`), and
it stops at the first one that is not accepted; `scripts/fetch-models.sh de en` fetches only
those languages. The first load of a checkpoint (a `say` in its language, or the pipeline)
writes the converted weights to `models/<lang>/p40-q8-dd0.p40w`, which later loads read.

`build/p40 say --lang en ...` normalizes the text in English (de, en, fr, es or pt; default de)
and loads the checkpoint `models/<lang>`. `scripts/setup-reference.sh` builds xn-ptts and
`tools/reftool`; then `tests/compare_norm.py` and `tests/compare_chunks.py` compare the text
preparation with the reference in all five languages (decision 0003), and
`tools/normgen/` regenerates the normalizer (its README). The pipeline's
`tests/engines_test.py` checks that the output for a fixed seed stays the same.

## Layout

| path | what |
|---|---|
| `src/` | the engine: tokenizer, normalizer for de, en, fr, es and pt (`normalize.*`, generated), model and kernels, `synth.h` (the library's entry point) |
| `docs/` | the model's architecture and the decision records |
| `tests/`, `tools/`, `scripts/`, `results/` | comparisons with the reference and corpora, reftool and the normalizer generator, setup scripts, measured results |
