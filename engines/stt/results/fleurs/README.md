# The FLEURS test sets, as this engine is scored on them

For scoring another engine of the same model (parakeet-tdt-0.6b-v3) on the same utterances:

- **The audio and references:** FLEURS (`google/fleurs`, CC BY 4.0) at revision
  `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, the `test` split of `de_de` (862 utterances) and
  `en_us` (647), checked by SHA-256 (`scripts/fetch-data.sh` downloads and checks them). The
  reference of an utterance is column 3 of its row in the language's `test.tsv` (column 2 is the
  file name).
- **The lists:** `de_de.txt`, `en_us.txt`, one utterance per line as `<lang>/<file name>`, in the
  order the evaluations ran (sorted file names). These ids are the `id` of every transcript below.
- **The transcripts,** one JSON line per utterance (`id`, `text`; `sec` the time it took):
  - `../own_i8256_final.jsonl`: this engine, int8 encoder (stt decision 0002), the build in use;
  - `../ref_fp32_fleurs.jsonl`: onnx-asr 0.12.0 (onnxruntime 1.32.0), the fp32 ONNX export
    (`istupakov/parakeet-tdt-0.6b-v3-onnx` at `8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce`);
  - `../ref_int8_fleurs.jsonl`: the same export's int8 model.
- **The score:** `tools/wer.py` (word error rate over the language: edit distance over the
  reference words). Both sides are normalized the same way first: Unicode NFC, lowercase, every
  character that is neither a word character nor whitespace (and `_`) becomes a space, whitespace
  collapsed. `tools/wer.py A.jsonl B.jsonl` also counts the utterances whose normalized
  transcripts differ.

| | de_de (862) | en_us (647) |
|---|---|---|
| this engine, int8 (`own_i8256_final.jsonl`) | 5.22 % | 5.48 % |
| onnx-asr fp32 (`ref_fp32_fleurs.jsonl`) | 5.19 % | 5.41 % |
| onnx-asr int8 (`ref_int8_fleurs.jsonl`) | 7.20 % | 7.40 % |

The int8 engine and fp32 differ in 182 of the 1509 normalized transcripts (`tools/wer.py
../own_i8256_final.jsonl ../ref_fp32_fleurs.jsonl` lists them). The fp32 run was completed on
2026-11-27 (its English utterances after the first 67); it resumes where it stopped
(`tools/ref/eval_ref.py fp32 results/ref_fp32_fleurs.jsonl`).
