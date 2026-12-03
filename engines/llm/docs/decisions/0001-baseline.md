# 0001. Baseline: llama.cpp on this Pi

Date: 2026-11-24

## Measurements (llama.cpp c74c71a, GGML_NATIVE, Q4_0 ggml-org file, governor performance)

- llama-bench decode tg32: 6.28 (1 thread), **7.05 (2)**, 6.87 (3), 6.28 (4) tok/s. Decode is memory-bound and peaks at 2 threads.
- prefill (4 threads): pp1 6.4, pp2 11.3, pp4 21.2, pp8 37.1, pp32 63.8, pp128 77.6 tok/s.
- Q4_K_M: pp32 51, tg 6.07, so it is slower than Q4_0 for prefill.
- Memory read bandwidth (research/microbench/bw.c, 1 GiB NEON stream): 13.97 GB/s at 1 thread, 13.0 at 2, 12.5 at 4. A single core saturates DRAM.
- Bytes read per decoded token (Q4_0 file): about 1.50 GB:
  - 20 KV-shared layers: 697 MiB
  - 15 KV layers: 303 MiB
  - LM head (token_embd, Q8_0): 408 MiB
  - PLE projection (BF16): 26 MiB
  - The 1.26 GB PLE token table is only a row lookup.
  - Roofline at 14 GB/s: 9.3 tok/s. llama.cpp reaches 7.05, about 10.6 GB/s.
- v0 conversation benchmark (`build/llama_ttfs`, `results/2026-11-24-v0/v0_llamacpp_ttfs.txt`): KV kept across turns, `<|turn>user\n` decoded ahead, 4 threads for batch and 2 for decode, greedy. Median **TTFT 340 ms, TTFS 1477 ms**. Decode costs about 147-168 ms/token, growing with position.

## Consequence

Decode speed dominates TTFS: a first sentence is 5-16 tokens. The levers are bytes per token (LM head!), bandwidth efficiency, speculative decoding (Gemma 4 ships an MTP drafter), and moving prefill off the critical path.
