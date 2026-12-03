# 0011: The joint also computes the rows of the predicted next state

Date: 2026-11-28. Status: accepted.

## Idea
The joint (j_out, 5.25 MB of int8 weights) is computed for up to 4 frames in one pass while no
token is emitted; a token makes the rows of the remaining frames useless, so a final with 10
tokens needs 15 to 20 passes, each a full read of the weights (`STT_PROF` "decoder joint": 7 to
11 ms of a final). With the states of the last decode (0009) the decoder knows which token the
last decode emitted next and the state after it. While the tokens still agree, each pass now
also computes the rows of the next 8 frames for that next state (12 rows in one pass over the
weights instead of 4). If the predicted token is emitted, its rows are ready and the next pass
is saved; if not, they are dropped.

## Exactness
A joint row depends only on its frame and the prediction state (each row is quantized and
summed on its own in `gemm_i8`), and the predicted state is the one the decoder then uses
(the same bits, 0009), so a row computed ahead is the row a pass of its own would give.
Checked: the 105 files of 0005 with a partial before the final and an offline transcribe
after it give byte-identical transcripts to the build before.

## Measurement
As in 0009 (30 benchmark finals after a partial of all but the last 300 ms, fastest of 5
summed, three rounds alternating):

| build | sum of fastest (3 rounds) | per question |
|---|---|---|
| before | 3683, 3653, 3669 ms | 122.3 ms |
| rows for the predicted state | 3569, 3550, 3614 ms | 119.3 ms |

About 3 ms per final. The joint time of an offline transcribe of q03 whose tokens are all in
the cache: 7.0 to 7.4 ms before, 4.5 to 6.1 ms after.
