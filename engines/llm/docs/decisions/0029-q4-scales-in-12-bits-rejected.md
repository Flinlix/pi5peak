# 0029. Q4 block scales in 12 bits: rejected, the verify rows got slower

Date: 2026-11-28. Status: rejected (exact; faster for one row only).

The layers' Q4 scales are fp16 values whose low 3 mantissa bits are zero (bf16 values; a research
pass found it over all 58 million blocks) and a matrix spans few exponents. So a scale fits in a
byte (sign and the 7 kept mantissa bits) and a 4-bit exponent code (a table per matrix), and the
fp16 rebuilt from them is the stored one: the arithmetic stays bitwise the same. Per 4-row group
and 4 blocks, 24 bytes of scale codes then the 4 blocks' nibbles: 70 bytes a block instead of 72,
2.8 % fewer bytes (the 1048 MB of layer matrices become 1019 MB; 241 of the 245 matrices fit, the
other 4 would keep the old layout).

The microbenchmark first (`research/microbench/scale_bw.cpp`, `build/scale_bw`: the GEMV over 60 matrices of
10.6 MB, so the weights come from DRAM, median of 12, alternating; and every matrix of the model
rebuilt and its GEMV compared, bitwise equal):

| threads | 72-byte blocks | 70-byte blocks |
|---|---|---|
| 1 | 46.2 ms (13.78 GB/s) | 60.2 ms (+30 %: the rebuild does not hide on one core) |
| 2 | 46.6 ms (13.67 GB/s) | **45.3 ms** (-2.8 %, the same 13.67 GB/s) |
| 3 | 50.3 ms (12.65 GB/s) | **48.6 ms** (-3.5 %) |

(A first layout with the codes after the group's nibbles, a second stream, ran at half speed.)
On the 2 and 3 threads the engine uses the gain is the bytes saved, so it was built: the weight
file's version 2 (version 1 still read), the converter writing the new layout where it fits, and
both kernels (`gemv_q4` and the multi-row `gemm_q4` tile) on it. The converted file computed
byte for byte what the old one does (`fwd_bench --dump`, `tests/session_test.cpp`). Then
`build/fwd_bench` at position 2400, the same build on the old and the new file, five runs each,
alternating:

| shape | old file | new file |
|---|---|---|
| 1 row | 99.8 ms [99.0, 101.1] | **97.9 ms** [97.7, 100.5] |
| 2 rows | 108.9 ms [107.6, 110.2] | 161.9 ms [159.0, 168.1] |
| 4 rows | 139.6 ms [139.1, 140.7] | 178.8 ms [177.7, 179.7] |
| first pass (12 tokens, 5 with logits) | 189.0 ms [188.3, 193.2] | 220.4 ms [218.3, 227.5] |

(the last of three versions of the tile). One row gains about 2 ms, as the bytes predict. The
multi-row tile lost in every version: the scales rebuilt per 4 blocks inside the tile (one run:
2 rows +15 ms, 4 rows -2 ms, 5 rows +5 ms), the same with the 4 blocks unrolled (2 rows +5 ms,
4 rows +41 ms), the group's scales rebuilt first into a buffer and then the old tile (the table);
the cause was not found.
Verify rows are most of the forwards after the release, so it is not kept. The engine is
unchanged; `research/microbench/scale_bw.cpp` stays as the microbenchmark. A later attempt would start from a
microbenchmark of the multi-row tile (`gemm_bw` on the new layout), not from the engine.
