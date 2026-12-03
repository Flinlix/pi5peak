# 0002: int8 encoder allowed, measured against the onnx-asr int8 export

Date: 2026-11-24. Status: accepted (owner's decision).

## Context
After 0001 the final transcript is an exact re-encode at release, so the encoder's speed is
the STT part of the release latency. The first rule allowed reduced precision only with
transcripts word-for-word identical to fp32. Q8_0 (int8 weights and activations, blocks of
32) was not: 1-2 of 20 German test sentences differ from fp32. f32 compute costs about 4x
int8 (sdot) on the A76, so a 4 s question would need roughly 0.5 s at release instead of
roughly 0.15 s with good int8 kernels.

The reference pipeline (Flinlix/raspberry-pi-optimized-full-voice-pipeline,
assistant/speech/stt.py) runs parakeet-tdt-0.6b-v3 with `quantization="int8"` through
onnx-asr.

## Decision
The owner allowed the int8 encoder as in the reference. The floor: WER on the full FLEURS
de_de and en_us test sets no worse than the onnx-asr int8 export. fp32 (onnx-asr and this
engine) stays the reference that both are reported against.

## Measurement
FLEURS test, full sets (`tools/wer.py`). Own int8 = `--prec i8256` (gemm_i8 with scales per
256 values, int8 decoder and subsampling linears; docs/decisions/0003).

| | de_de (862) | en_us (647) |
|---|---|---|
| own int8 (`results/2026-11-24-own-i8256/own_i8256_full.jsonl`) | **5.12 %** | **5.40 %** |
| onnx-asr int8 (`results/2026-11-24-ref-int8-fleurs/ref_int8_fleurs.jsonl`) | 7.20 % | 7.40 % |
| own int8, final build (vectorized softmax, tail tile; `results/2026-11-24-own-i8256/own_i8256_final.jsonl`) | 5.22 % | 5.48 % |

(`research/eval_queue.sh` runs the evaluations one at a time: the onnx-asr int8 reference, the own
int8 encoder, then the fp32 reference; `tools/wer.py` scores them.)

Against fp32 (`results/2026-11-24-ref-fp32-fleurs/ref_fp32_fleurs.jsonl`, a run stopped after all 862 German and the first
67 English utterances), on the same utterances: German own int8 5.12 %, onnx-asr fp32 5.19 %
(onnx-asr int8 7.20 %); English own int8 5.54 %, onnx-asr fp32 5.27 % (67 utterances only).
The own int8 encoder is at the fp32 level; the floor (no worse than onnx-asr int8) is met by
about 2 points in both languages.

The fp32 reference was completed on 2026-11-27 (all 647 English utterances): onnx-asr fp32
5.19 % German, **5.41 % English**; the final build's own int8 5.22 % and 5.48 % on the same full
sets. The test lists, the transcripts and the scoring, for scoring another engine of the same
model on the same set: `results/2026-11-27-fleurs/README.md`.
