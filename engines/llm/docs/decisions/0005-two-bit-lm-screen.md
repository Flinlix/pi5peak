# 0005. A 2-bit screen for the LM head, rescored exactly in Q8

Date: 2026-11-24

## Context

The tied LM head is 262144 x 1536. Read in Q8_0 it is 408 MiB per token, and the 4-bit screen (0002) is 226 MB. Only the best few logits matter: greedy decoding needs the top 1, and sampling needs the top 64.

## Measurement (research/experiments/lm_screen.py, 319 real final hidden states from the bench conversation)

The hidden states come from a research build (`make clean && make RESEARCH=1`) run with `G4_DUMP_H=FILE`, which appends each final hidden state (fp32, 1536 per row) to FILE.

Recall of the exact top-1 and top-16 inside the screen's top K:

| Screen | K=64 top1 / top16 | K=256 top1 / top16 | K=1024 top1 / top16 |
|---|---|---|---|
| 4-bit blocks of 32 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| 3-bit | 1.0000 / 0.9998 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| 2-bit | 1.0000 / 0.9792 | 1.0000 / 0.9998 | 1.0000 / 1.0000 |
| 1-bit, block scale | 0.9279 / 0.7388 | 0.9875 / 0.8766 | 0.9969 / 0.9606 |
| 1-bit, row scale | 0.9091 / 0.7151 | 0.9687 / 0.8634 | 0.9937 / 0.9520 |

## Decision

- The screen is 2-bit, about 126 MB per token: 4-row interleaved, values `d*(2q-3)`, an MSE-searched scale per 32-block, and a correction of `-3*sum(x)` per activation block.
- The best 128 are rescored against the exact Q8 rows. The greedy output is identical to the full Q8 head; checked over 69 tokens.

## Result

- Decode went from 100 to 95.9 ms/token (2 threads).
- The bench's mean TTFS went from 857 to 825 ms with MTP (`results/2026-11-24-v2/v2_mtp_ttfs.txt`,
  `results/2026-11-24-v3/v3_g4w_q2screen.txt`), and from 1085 to 1041 ms without it.
- 1-bit was rejected: it misses the top token 1-3% of the time even at K=256, which would change greedy outputs.
