# 0003: Exact re-encode at release, made fast (int8 path)

Date: 2026-11-24. Status: accepted (WER check in 0002).

Release latency = mel tail + full encoder + greedy TDT decoding of the utterance (0001). Measured
on two 4 s FLEURS questions (de_de/16685090897367040825, de_de/14127459823697664767), 4 threads,
performance governor, nothing else running (`research/bench_enc.sh`, `pk transcribe --stream 0`).

| step | release -> text, 4 s question |
|------|------|
| onnx-asr int8 reference (`recognize`, whole) | 435-503 ms |
| Q8_0 encoder, f32 decoder, scalar attention | ~370 ms (encoder ~275) |
| + int8 GEMM with 256-blocks, parallel quantization/elementwise, fused q/k/v | encoder ~230 ms |
| + attention as per-head GEMMs, position table in the weight file | (18 s clip: attention 7.4 s -> 0.83 s f32) |
| + fused fp16 LSTM, joint batched over frames, then int8 decoder | decoder 106 -> 28 ms |
| + int8 subsampling linears, incremental mel while held | **252-265 ms** |

Kept:
- `gemm_i8`: int8 weights with one scale per (column, 256 values of K), activations per (token,
  256), 8x8 tiles of int32 sdot accumulators, rescaled once per block. 56-61 GMAC/s on one core
  (75-79 % of the sdot peak), 170-210 GMAC/s on four. Weights streamed from DRAM run as fast as
  hot ones at 50 tokens (3.5 GB/s), so the kernel is compute-bound.
- The position table (r in [-750, 750], f32, 147 MB) is computed once at conversion; the encoder
  refuses utterances over 60 s with that cause.
- Joint rows for up to 4 frames in one pass while no token is emitted: bit-identical to one at a
  time (each row is summed in the same order).

The kernel's exactness against its scalar reference and its speed hot and streamed from memory:
`make i8-check` (`tests/i8_check.cpp`, `research/microbench/i8_cold.cpp`).

Done later: the 4-token tail tile (M=50 pads to 52 instead of 56; `i8_tile<4>` in the final
build, decision 0002). Not done / ideas: the 2-3 % thread pool spin, the
attention core (~23 ms at 50 frames, mostly overhead), float FFT for the mel.

Measured again 2026-11-26 (`STT_PROF=1 STT_REPS=6 pk enc`, a 2.5 s benchmark question, 32
frames, 4 threads): encoder 136 ms, of it the int8 feed-forward GEMMs 78.6 ms (59 %), q/k/v 13.0,
conv pointwise 14.2, attention core 9.2, subsampling 7.3, attention out 6.1, the rest 4.6 ms. The
GEMMs run near the sdot peak (no i8mm on the A76), so they are the floor. The subsampling of the
frames a partial already had cannot be reused: the features are normalized over the whole
utterance, so every frame's input changes when audio is added. The attention core is at most
9 ms of the about 155 ms to the final transcript; not worth the change.

