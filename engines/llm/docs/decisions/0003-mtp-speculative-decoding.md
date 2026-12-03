# 0003. Speculative decoding with Gemma 4's MTP drafter, made exact

Date: 2026-11-24

## Decision

- The drafter is loaded from the safetensors of `google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant`, with its matrices quantized to Q8_0 (about 10 MB). Each step reads the target's layer-13 and layer-14 KV and takes as input the target's post-norm hidden state; all steps run at the same position pos0.
- **Centroid LM head:** top 32 of 2048 clusters, then exact logits for those 4096 tokens. llama.cpp drops these tensors and runs a dense 262k-row head.
  - One step takes 1.9 ms with it and 7.2 ms with the dense head.
  - Acceptance is 0.52 with it and 0.55 dense (sky prompt, one draft per step).
- **Verify:** one forward with `n_out = k+1`; all rows go through all 35 layers and the LM head.
- **Exactness:** `gemm_q4` accumulates even and odd blocks exactly as `gemv_q4` does. A batch therefore computes bitwise what single-token decoding computes, and speculation never changes the greedy output (80/80 tokens identical for every K).
- **Draft length:** drafting stops when the drafter's own probability (softmax over its 4096 candidates) falls below `spec_p_min`. Defaults are `spec_k_max` 3 and `p_min` 0.5. Verify runs on 4 threads.

## Measurements (bench/conversation.txt, greedy, 14 turns)

| Setting | Mean TTFS | Median TTFS | Accepted/drafted |
|---|---|---|---|
| no MTP | 1085 | 1026 | – |
| kmax 1, pmin 0.4 | 911 | 971 | 100/165 |
| kmax 2, pmin 0.4 | 868 | 943 | 132/254 |
| kmax 3, pmin 0.4 | 872 | 862 | 140/321 |
| kmax 3, pmin 0.6 | 862 | 992 | 126/223 |
| kmax 4, pmin 0.6 | 871 | 915 | 129/233 |
| kmax 6, pmin 0 | 1202 | 1167 | 156/840 |

- Verify cost: 115 ms for 2 tokens, 121 ms for 3, 129 ms for 4, 145 ms for 5, 159 ms for 6, against 100 ms for one decode.
- llama.cpp's own MTP (server, `--spec-draft-n-max 1`) accepted 30/49 on the sky prompt, but ran at 151 ms/token, slower than without MTP.

## Alternatives rejected

- The dense drafter head: +3% acceptance for 4x the draft time.
- A fixed draft length without the confidence stop: long drafts waste verify compute (see kmax 6, pmin 0).

Raw output with MTP on the conversation benchmark: `results/2026-11-24-v2/v2_mtp_ttfs.txt` (median time to first
sentence 884 ms, mean 857 ms, 132 of 269 drafts accepted).
