# p40: Phonon speech synthesis for the Raspberry Pi 5

A technical note on the speech synthesis part of [pi5peak](../../README.md); the project's
documentation is at https://flinlix.github.io/pi5peak/.

p40 runs gradium/phonon-40m-de, -fr, -es and -pt and gradium/phonon-31m-en (one checkpoint per
language, the same architecture: a flow language model, its flow head and the Mimi decoder; the
31M has 6 flow layers instead of 9, decision 0006) in C++ with no runtime
dependencies, sentence by sentence and frame by frame, with the 102 voices of
the Phonon catalog. The text is prepared exactly as the reference runtime xn-ptts prepares it
(normalization, tokens, chunks; decision 0001), and a sentence's first audio comes after 32 ms on
four cores (the reference: 115 ms; decision 0002). The 40m models are CC BY-NC 4.0
(non-commercial use only), the 31M Apache 2.0.

## Build, run, test

```bash
scripts/fetch-models.sh                  # the five checkpoints into models/<lang>/ (about 600 MB) and Jette
scripts/fetch-voices.sh                  # all 102 voices
make                                     # build/p40, build/libp40.a (the library the pipeline links)
build/p40 say -o out.wav "Hallo, wie geht es dir?"
make test                                # each language's normalization against tests/data/norm_expected_<lang>.txt
make bench-kernels                       # the kernels' speeds
```

The 40m checkpoints are gated: the download needs a Hugging Face token and the terms accepted on
each model page (https://huggingface.co/gradium/phonon-40m-de, `-fr`, `-es`, `-pt`), and it stops
at the first one that is not accepted; the English one (gradium/phonon-31m-en) is not gated;
`scripts/fetch-models.sh de en` fetches only those languages, and a file already there that is
not the pinned one (the 40m English of before 2026-11-27) is downloaded again. The first load of
a checkpoint (a `say` in its language, or the pipeline) writes the converted weights to
`models/<lang>/p40-q8-dd0.p40w`, which later loads read; a file converted from another checkpoint
is converted again.

`build/p40 say --lang en ...` normalizes the text in English (de, en, fr, es or pt; default de)
and loads the checkpoint `models/<lang>`. `research/setup-reference.sh` builds xn-ptts and
`research/reference/reftool`; then `research/reference/compare_norm.py` and `research/reference/compare_chunks.py` compare the text
preparation with the reference in all five languages (decision 0003), and
`tools/normgen/` regenerates the normalizer (its README). The pipeline's
`tests/engines_test.py` checks that the output for a fixed seed stays the same.

## Layout

| path | what |
|---|---|
| `include/p40/` | the public headers: `synth.h` (the library's entry point), the normalizer for de, en, fr, es and pt (`normalize.h`), model and kernels |
| `src/` | the engine's sources (`normalize.cpp` is generated) and its private headers (tokenizer, safetensors) |
| `tests/` | checks, with the normalization corpora and their expected output in `tests/data/` |
| `tools/` | the normalizer generator (`tools/normgen/`) |
| `scripts/` | the model and voice downloads |
| `research/` | the reference runtime (`reftool`) and the comparisons with it, kernel benchmarks |
| `docs/` | the decision records, and the model's architecture in `docs/reference/` |
| `results/` | measured results, one folder each (`results/README.md`) |
