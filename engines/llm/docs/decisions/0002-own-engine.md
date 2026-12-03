# 0002. Our own engine, specialized on Gemma 4 E2B and the Cortex-A76

Date: 2026-11-24

## Decision

The engine is written from scratch in C++ with NEON intrinsics. It uses no ggml or llama.cpp at runtime. It is built around the fixed shapes of Gemma 4 E2B:

- Q4_0 weights repacked into groups of 4 interleaved rows. Nibbles are XOR 0x88, so `b<<4` and `b&0xF0` are the signed values times 16 with no subtract. The kernels use `sdot` by lane against int8 activation blocks.
- **Fast prefill:** layers 15-34 own no KV, so they run only for the token whose logits are needed. A decode-ahead with no logits skips them entirely.
- **LM head:** a 4-bit copy screens the vocabulary, and the best `screen_k` candidates are rescored exactly against the Q8_0 rows. The goal is Q8 quality at 4-bit bandwidth; the recall has to be measured.
- One SPMD job per forward pass on a pinned pool with spin barriers. Workers sleep on a futex when idle.

## Why

llama.cpp is general: a graph per token, generic kernels, Q8_0 LM head bandwidth, and all 35 layers for every prompt token. The specialization removes those costs.

Raw output of the first engine on the conversation benchmark: `results/2026-11-24-v1/v1_engine_ttfs.txt` (median
time to first token 220 ms, to first sentence 1053 ms).
