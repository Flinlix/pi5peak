# 0007: The attention core multiplies its operands in place

Date: 2026-11-28. Status: accepted.

## Idea
Per head and layer the attention core gathered q + u, q + v and K into row buffers, packed K,
the 2n - 1 position rows and a zero-padded V transpose into `PackedF32` panels (zero fill and a
scalar scatter with a division and a modulo per element), and only then ran three small
GEMMs. At 32 frames the three products are about 0.5 M multiply-adds per head; the copying cost
more than the arithmetic (the profile of 0003 gave 9.2 ms for the core).

Now q is transposed once per head into (q + u)^T and (q + v)^T, and the products are formed as
AC^T = K (q + u)^T and BD^T = P (q + v)^T with the K rows and the position table rows read in
place, and S V with the V rows read in place (`sgemm_nopack`, a row stride for B instead of a
packed panel). The scores read AC^T and BD^T transposed.

## Exactness
`sgemm` sums each output as one fma chain over k = 0..K-1 from +0. `sgemm_nopack` does the
same over the same products (a fused multiply-add does not depend on the order of its two
factors), so AC, BD and S V are the same bits. S V had a chain over np4 = n rounded up to 4
keys with zero padding; the padded steps are fma(acc, +0, +0) = acc + 0, which only turns a
-0 sum into +0, and `sgemm_nopack` adds that +0 once at the end when n < np4. Checked: the
encoder output of the 105 files of 0005 and their transcripts are byte-identical to the build
before.

## Measurement
As in 0005 (30 benchmark questions, fastest of 5 per question, summed; three rounds, the
builds alternating).

| build | sum of fastest (3 rounds) | per question |
|---|---|---|
| 0006 | 4208, 4192, 4147 ms | 139.4 ms |
| attention in place | 4038, 3995, 3977 ms | 133.4 ms |

About 6 ms per final, the same in every round (-170, -197, -170 ms over the 30).
