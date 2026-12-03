# pk: a parakeet-tdt-0.6b-v3 speech recognition engine for the Raspberry Pi 5

This is the STT stage of an interruptible push-to-talk voice pipeline. 16 kHz audio comes
in while the button is held, and partial transcripts go out. On release, the final
transcript follows as fast as possible.

## Goals (in priority order)

1. **Fastest final transcript after release.** The time from the push-to-talk release
   (the end of the audio) to the final text. Work is done while the user speaks: the growing
   utterance is re-encoded exactly for the partials, and at release one exact encode of the
   whole utterance gives the final (chunked streaming with a frozen cache was measured and
   rejected, docs/decisions/0001).
2. **Quality.** Word error rate on German and English (FLEURS test) is compared with the
   offline fp32 model, which is the onnx-asr fp32 export of the same checkpoint. The final
   transcript is the offline one, so no chunking error is allowed. Reduced precision (fp16/int8) is used
   only where the test-set transcripts are word-for-word identical to fp32 (owner's
   decision, 2026-11-24), except that an int8 encoder is allowed as in the reference
   pipeline, which runs the onnx-asr int8 export: its WER must be no worse than onnx-asr
   int8 on the full test sets (owner's decision, 2026-11-24, docs/decisions/0002).
3. **Partials while held** (for the LLM's speculation), cheap enough not to starve the
   other stages.
4. **Fast startup.** Pre-converted weights in the kernels' layout (read into memory, not memory-mapped).

## Fixed constraints (owner's decisions, 2026-11-24)

- **Target:** the Raspberry Pi 5 (measured on 8 GB; 4 GB supported, pipeline decision
  0007). 4x Cortex-A76 at 2.4 GHz with NEON, dotprod and fp16; no i8mm, SVE or bf16.
- **Model:** `nvidia/parakeet-tdt-0.6b-v3` (FastConformer + TDT, 25 European
  languages). German and English are both kept working and measured.
- **Input:** push-to-talk; the release marks the end of speech. An energy detector
  (`src/vad.*`) skips utterances without speech. (Until pipeline decision 0019 it also found
  pauses while the button was held, to compute the transcript at once.)
- **Deliverable:** a standalone C/C++ library and CLI. This includes conversion: the
  `.nemo` checkpoint is read in C++. NeMo and onnx-asr (in `third_party/`) are only the
  correctness reference and the speed baseline, never runtime dependencies.
- **System:** packages, the CPU governor and OS tuning are allowed. Overclocking is not.
- **Reproducible:** `../../install.sh` sets up a fresh Pi.
- **Work style:** an autonomous loop of research -> compare -> implement -> measure ->
  keep or drop -> repeat. Commit progress, with no Claude attribution, and revert what
  does not pay off.

## Rules (adopted where they fit)

1. Process as little as possible after release. Everything that can be computed while
   the user speaks is computed then.
   Checked by: no automatic test (measured, `results/`).
2. Emit a partial as soon as nothing can change it any more.
   Checked by: no automatic test.
3. A cancel (a new press, a reset) ends work within one chunk.
   Checked by: no automatic test.
4. What cannot be done is refused with its cause, never approximated silently.
   Checked by: `../../tools/checks/fuzz_inputs.cpp` (broken WAV, checkpoint and vocabulary files).
5. Every loop ends, and every error names its cause.
   Checked by: `../common/tests/pool_test.cpp` (the shared thread pool only).
6. Decisions are recorded in `docs/decisions/`, one record per decision with the
   measurement behind it, in the same commit as the code.
   Checked by: no automatic test.

## Measuring

- **Quality:** `tools/wer.py` on FLEURS de_de and en_us test (`data/fleurs`, 862 + 647
  utterances).
- **Latency:** release to final, measured by feeding audio in real time; also the cost of
  the partial re-encodes while the button is held (`StreamStats`, `pk transcribe --stream MS`).
- **Conditions:** the CPU governor is `performance`. Run one benchmark at a time, and
  keep the results in `results/`.

## Layout

- `include/pk/`: the public headers (`recognizer.h` is the library's entry point).
- `src/`: the engine's sources and private headers. `ckpt.*` reads the `.nemo` / torch zip checkpoint.
- `tests/`: `mel_check` (a real Stream's mel and transcripts against the offline ones,
  `make test`), `i8_check` (the int8 kernel's exactness, `make i8-check`).
- `tools/`: `wer.py` (the WER scorer) and `ckpt_list.cpp` (the tensors of a checkpoint).
- `scripts/`: model and data download.
- `research/`: the onnx-asr reference (`setup-reference.sh`, `reference/`), `list_ckpt.py`,
  `bench_enc.sh` (encoder timing), `eval_queue.sh` (the full-test-set evaluations) and
  `microbench/i8_cold.cpp` (the int8 kernel's speed, `make i8-check`).
- `docs/reference/parakeet-tdt-0.6b-v3-architecture.md`: the model spec.
- `docs/decisions/`: the decision log.
- `results/`: measured results, one folder each (`results/README.md`).
- `third_party/` (git-ignored): `venv/`, the onnx-asr reference (`research/setup-reference.sh`),
  and `nemo-src/`, the NeMo source the spec's `N/` citations point into (cloned by hand at the
  commit the spec names; no script fetches it).
- `models/`, `data/`: the checkpoint and the test sets (git-ignored).
- The helpers the engines share (writing a file whole, the thread pool) are `../common/`.
