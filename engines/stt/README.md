# pk: parakeet-tdt-0.6b-v3 speech recognition for the Raspberry Pi 5

A technical note on the speech recognition part of [pi5peak](../../README.md); the project's
documentation is at https://flinlix.github.io/pi5peak/.

pk runs nvidia/parakeet-tdt-0.6b-v3 (FastConformer encoder, TDT decoder, 25 European languages)
in C++ with no runtime dependencies; the `.nemo` checkpoint is read in C++ and converted once to
a weight file for this machine. While the push-to-talk button is held, the growing utterance is
re-encoded exactly for the partial transcripts; at the release one exact encode of the whole
utterance gives the final transcript, so the result is the offline one (decision 0001).

| | measured |
|---|---|
| release to transcript, 4 s FLEURS question | 252-265 ms (onnx-asr int8: 435-503 ms), decision 0003 |
| word errors, FLEURS test (862 de, 647 en) | German 5.22 %, English 5.48 % (onnx-asr int8: 7.20 %, 7.40 %), decision 0002 |

## Build, run, test

```bash
scripts/fetch-models.sh          # the checkpoint (the installer does this)
make                             # build/pk, build/libpk.a (the library the pipeline links)
build/pk transcribe q.wav        # path, milliseconds, transcript (16 kHz mono WAV)
make test                        # the incremental mel spectrogram against the offline one
make i8-check                    # the int8 kernel against its scalar reference, and its speed
```

`build/pk eval out.jsonl` transcribes the FLEURS test sets (`scripts/fetch-data.sh`) and
`tools/wer.py out.jsonl` scores them; `research/setup-reference.sh` installs onnx-asr, the
reference (`research/reference/`). `research/eval_queue.sh` runs the evaluations one at a time and
`research/bench_enc.sh` times the encoder.

## Layout

| path | what |
|---|---|
| `include/pk/` | the public headers: `recognizer.h` (the library's entry point), streaming (`stream.h`), the energy speech detector (`vad.h`), model, kernels and audio |
| `src/` | the engine's sources and its private headers (the checkpoint reader `ckpt.h`) |
| `tests/` | checks |
| `tools/` | the WER scorer (`wer.py`) and the checkpoint lister (`ckpt_list.cpp`) |
| `scripts/` | the model and FLEURS downloads |
| `research/` | the reference runtime, its evaluation and the encoder timing |
| `docs/` | the decision records, and the model's architecture in `docs/reference/` |
| `results/` | measured results, one folder each (`results/README.md`) |
