# p40: a Phonon text-to-speech engine for the Raspberry Pi 5

This is the TTS stage of an interruptible push-to-talk voice pipeline. Sentences of text
come in, and streamed 24 kHz PCM goes out. A cancel can come at any moment.

## Goals (in priority order)

1. **Fastest time to first audio** for a sentence: from the moment its text is handed
   over until the first PCM chunk is ready. Audio then streams frame by frame (80 ms).
2. **Never run dry.** Streaming must stay faster than real time while the LLM decodes on
   the other cores. The real-time factor is measured with the LLM running alongside, not
   only alone.
3. **Fast startup.** The weights are pre-converted to the kernels' layout (read into memory, not memory-mapped), and each
   voice's primed prompt is cached on disk.
4. **Cancel within one frame.**

## Fixed constraints (owner's decisions, 2026-11-24)

- **Target:** the Raspberry Pi 5 (measured on 8 GB; 4 GB supported, pipeline decision
  0007). It has 4x Cortex-A76 at 2.4 GHz with NEON, dotprod and fp16, and no i8mm, SVE or
  bf16.
- **Models:** `gradium/phonon-40m-de` (German) and, since 2026-11-25, `-fr`, `-es` and
  `-pt`; English since 2026-11-27 `gradium/phonon-31m-en` (the owner's blind check: no
  difference to `-en` of the 40m; decision 0006). The same architecture, the 31M with 6 flow
  layers instead of 9 (`models/<lang>/`), with any voice file from `gradium/phonon-voices`
  (default Jette, `4Mn9VfG2wsLLEzi5`). The 40m weights are CC BY-NC 4.0 and gated on Hugging
  Face; the 31M is Apache 2.0.
- **Quality floor:** at least as good as the reference runtime with its shipped q8
  weights. This is measured by comparison with the reference on fixed noise, by an ASR
  round trip, and by listening checks from the owner. Approximations must be measured.
- **Deliverable:** a standalone C/C++ library and CLI. The reference runtime (xn-ptts,
  Rust, in `third_party/`) is used only as the speed baseline and the correctness
  reference. It is never a runtime dependency.
- **System:** packages, the CPU governor, and OS tuning are allowed. Overclocking is not.
- **Reproducible:** `../../install.sh` sets up a fresh Pi.
- **Work style:** an autonomous loop of research -> compare -> implement -> measure ->
  keep or drop -> repeat. Commit progress, with no Claude attribution, and revert what
  does not pay off.

## Rules (adopted where they fit)

1. Do as little work as possible before the first sample. The voice prompt is primed
   once, and the text prefill is batched.
   Checked by: no automatic test (measured, `results/`).
2. Stream every frame as soon as nothing can change it.
   Checked by: no automatic test.
3. A cancel ends synthesis within one frame.
   Checked by: no automatic test.
4. What cannot be done is refused with its cause, never approximated silently.
   Checked by: `../../tools/checks/fuzz_inputs.cpp` (broken voice and tokenizer files, any text).
5. Every loop ends, and every error names its cause.
   Checked by: `../common/tests/pool_test.cpp` (the shared thread pool only).
6. Decisions are recorded in `docs/decisions/`, one record per decision with the
   measurement behind it, in the same commit as the code.
   Checked by: no automatic test.

## Measuring

- The benchmark sentence is fixed ("Hallo, ich bin Jette. Wie kann ich dir heute helfen?",
  `results/2026-11-24-v0/v0_reference_xn-ptts.txt`). We measure time to first audio, the real-time factor
  alone and alongside a decode-like memory load, and startup.
- The CPU governor is `performance`. Run one benchmark at a time, and keep the results
  in `results/`.

## Layout

- `include/p40/`: the public headers (`synth.h` is the library's entry point)
- `src/`: the engine's sources and private headers
- `tests/`: the tests, with the normalization corpora and their expected output in `tests/data/`
- `tools/`: `normgen/` (how the normalizer is generated)
- `scripts/`: model and voice download
- `research/`: `setup-reference.sh` (xn-ptts and reftool), the comparisons with the reference
  (`reference/`: `reftool/`, `compare_norm.py`, `compare_chunks.py`, `cmp_wav.py`), the kernel
  benchmarks (`microbench/`, `make bench-kernels`) and the probes (`experiments/`)
- `docs/reference/phonon-40m-architecture.md`: the model spec, with citations into the reference
- `docs/decisions/`: the decision log
- `results/`: measured results, one folder each (`results/README.md`)
- `third_party/`: the reference runtimes (git-ignored)
- `models/`: the checkpoints, one per language in `models/<lang>/` with its converted weight
  file `p40-q8-dd0.p40w`, and the voices (git-ignored, fetched by `scripts/fetch-models.sh`)
- The helpers the engines share (JSON, writing a file whole, the thread pool) are `../common/`
