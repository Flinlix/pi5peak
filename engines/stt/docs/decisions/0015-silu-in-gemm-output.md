# 0015: The feed-forward SiLU is applied in the int8 GEMM's output

Date: 2026-11-28. Status: accepted.

## Idea
After 0014 a per-call-site timing of the 24 layers (the 2.5 s question q03, 32 frames, the
fastest of 10 encodes per site) gave 87 ms for the GEMMs and 15 ms for everything else; the
largest other part was the pass between the two linears of each feed-forward module, 6.2 ms
for the 48 modules: per row a copy of the 4096 hidden values, SiLU over them, then the
quantization for the second linear. Its rows were written a moment before by all four threads
(each thread wrote some panels of every row), so the pass first pulled them from the other
cores.

Now the first linear's GEMM applies SiLU to each output vector before it stores it
(`gemm_i8(..., silu = true)`), and the pass only quantizes the rows where they are, without
the copy.

## Exactness
`silu_inplace` computes x / (1 + exp(-x)) on groups of 4 values from the start of the row
(4096 is a multiple of 4, so there is no scalar tail); the GEMM stores each output row of a tile as two
groups of 4 values that start at multiples of 4 columns, the same groups, and applies the same
function (`silu_ps`, shared by both) to them after the same bias add (+0 here: the
feed-forward linears have no bias, and the store added a zero vector before as well). So every
value is the same bits, and the quantized rows are the same bytes. Checked: the encoder output
of the 135 files of 0014 is byte-identical to the build before, and so are the stream finals
and offline transcripts.

## Measurement
As in 0014 (the 75 benchmark questions, `Stream::finish()` after a partial 300 ms before the
end, fastest of 5 per question, summed; three rounds alternating,
`results/2026-11-28-finals/0015_silu_in_gemm.tsv`):

| build | sum of fastest (3 rounds) | per question |
|---|---|---|
| 0014 | 8023, 7951, 8159 ms | 107.3 ms |
| SiLU in the GEMM | 7784, 7794, 7905 ms | 104.4 ms |

-239, -156 and -254 ms per round, about 2.9 ms per final, faster in every round.
