# 0010: Layer norm, residual and activations fused with the int8 quantization

Date: 2026-11-28. Status: accepted (a small gain, seen in the encoder alone).

## Idea
A conformer layer ran about 30 parallel jobs (each a wake-up and a barrier of the pool): a
layer norm, then the quantization of its output inside `Lin::apply`, then the GEMM; SiLU over
the feed-forward hidden rows, then their quantization; the residual add as a pass of its own.
Now an I8 linear's input is made row by row and each row is quantized as soon as it is made
(`I8Act::prepare` and `quantize_row`): residual add + layer norm + quantization in one pass,
SiLU + quantization in one pass, depthwise conv + SiLU + quantization in one pass, and the
residual of each module is added in the next module's layer norm pass. 19 jobs per layer.

## Exactness
Each row goes through the same operations as before (the residual add, `layernorm`,
`silu_inplace` and the quantization code are the same functions on the same rows), only
without a barrier between them; the quantized rows are the same bytes. Checked: the encoder
output of the 105 files of 0005 and their transcripts are byte-identical to the build before.

## Measurement
The encoder alone (`pk enc`, the fastest of 8 encodes, four rounds alternating, 4 threads),
before and after:

| question | before | after |
|---|---|---|
| de q11 (2.7 s) | 132.9, 133.7, 130.3, 132.4 ms | 131.2, 132.5, 129.3, 130.4 ms |
| de q04 (1.7 s) | 101.1, 100.0, 99.3, 99.8 | 98.3, 100.4, 96.6, 97.7 |
| fr q10 (1.8 s) | 101.5, 101.4, 101.7, 101.1 | 100.0, 99.0, 100.4, 100.7 |
| fr q02 (2.2 s) | 119.2, 119.6, 117.2, 117.6 | 115.7, 118.3, 117.2, 114.5 |

Faster in 15 of 16 pairs, by 1.6 ms on average (de q03, three rounds: 3.6 ms). On the 30
benchmark finals (as in 0009, seven rounds of 5 and of 9 releases per question) the difference
was -1.5 to +1.8 ms per round, about zero on average: inside the spread of that measurement.
Kept for the encoder measurement; worth at most about 2 ms.
