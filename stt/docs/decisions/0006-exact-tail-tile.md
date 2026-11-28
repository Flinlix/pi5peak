# 0006: The int8 GEMM's last token group computes only its real tokens

Date: 2026-11-28. Status: accepted.

## Idea
`gemm_i8` works in tiles of 8 tokens x 8 columns, and the last group of tokens was computed as
a full tile of 8 (or of 4 when it held at most 4 tokens): 26 frames computed 28 rows, 29
computed 32, and every decoder product (one row for the LSTM and j_pred, 1 to 4 joint rows)
computed 4. `i8_tile<NT>` now exists for NT = 1 to 8 and the last group uses the tile of its
size. Each output row is the same sdot chain and the same float chain over the blocks whatever
NT is, so no bit changes.

## Measurement
As in 0005 (30 benchmark questions, fastest of 5 per question, summed; three rounds, the
builds alternating).

| build | sum of fastest (3 rounds) | per question |
|---|---|---|
| 0005 | 4227, 4232, 4224 ms | 141.0 ms |
| exact tail tile | 4195, 4180, 4206 ms | 139.8 ms |

About 1.1 ms per final. The gain depends on the frame count mod 8 (none at a multiple of 8)
and on the number of decoder products.

## Exactness
`i8_check` against its scalar reference passes; the encoder output of the 105 files of 0005
(every frame count mod 8) and their transcripts are byte-identical to the build before.
