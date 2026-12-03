# 0009. MTP also when sampling: exact speculative sampling with a one-hot draft

Date: 2026-11-24

## Decision

- The drafter proposes its argmax, so its draft distribution q is one-hot.
  - A draft `d` is accepted with probability p(d), where p is the target's distribution after temperature, top-k and top-p, taken over the candidates the LM head rescored exactly.
  - On a rejection the token is drawn from p with `d` removed and renormalized; this is the residual max(p - q, 0).
  - After the last accepted draft, the bonus token is drawn from p.
  - The output therefore follows the target's own sampling distribution exactly.
- Greedy decoding keeps the argmax comparison.

## Measurement (bench/conversation.txt, temperature 1.0, top-k 64, top-p 0.95, 2 reps)

| | median TTFS | mean TTFS | accepted |
|---|---|---|---|
| without MTP | 924 ms | 888 ms | – |
| with MTP | 714 ms | 749 ms | 273/620 (44%) |
