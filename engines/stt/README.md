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
make test                        # the incremental mel spectrogram against the offline one; the thread pool
make i8-check                    # the int8 kernel against its scalar reference, and its speed
```

`build/pk eval out.jsonl` transcribes the FLEURS test sets (`scripts/fetch-data.sh`) and
`tools/wer.py out.jsonl` scores them; `scripts/setup-reference.sh` installs onnx-asr, the
reference (`tools/ref/`). `scripts/eval_queue.sh` runs the evaluations one at a time and
`scripts/bench_enc.sh` times the encoder.

## Layout

| path | what |
|---|---|
| `src/` | the engine: checkpoint reader (`ckpt.*`), model and kernels, streaming (`stream.*`), the energy speech detector (`vad.*`), `recognizer.h` (the library's entry point) |
| `docs/` | the model's architecture and the decision records |
| `tests/`, `tools/`, `scripts/`, `results/` | checks, the WER scorer and references, setup and evaluation scripts, measured results |
