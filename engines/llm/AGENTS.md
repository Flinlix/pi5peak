# g4pi: a Gemma 4 E2B inference engine for the Raspberry Pi 5

The LLM stage of an interruptible voice pipeline: **STT -> LLM -> TTS**. Text from
speech recognition comes in, sentences for speech synthesis go out, and the user
can barge in at any moment.

## Goals (in priority order)

1. **Fastest time to first sentence.** This is measured from the moment the final user
   text is handed over until the first complete sentence of the reply is available,
   with the conversation kept in the cache across turns.
2. **Fast startup.** This means process start -> ready to answer, including the system
   prompt. Use pre-converted weights in the engine's own layout (mmap, no repacking)
   and a system-prompt KV snapshot on disk.
3. **Interruption.** A reply is cancelled within one token. It can be truncated to the
   text that was actually spoken, and the conversation then continues from there.
4. **The conversation runs indefinitely** without prefill growing with its length:
   rolling eviction of the oldest exchanges.

## Fixed constraints (owner's decisions, 2026-11-24)

- **Target:** the Raspberry Pi 5 (measured on 8 GB; 4 GB supported, pipeline decision 0007). Cortex-A76 x4 at 2.4 GHz, ARMv8.2-A with
  NEON, dotprod and fp16. There is no i8mm, no SVE and no bf16. LPDDR4X gives about
  14 GB/s on a single thread.
- **Model:** Gemma 4 E2B-it only, with text input and thinking off. Specializing on its
  exact shapes is the point.
- **Quality floor:** 4-bit weights (Q4_0 / Q4_K class) or better. Exact tricks are fine;
  approximations must be measured to be lossless at that floor (for example, greedy
  output unchanged).
- **Deliverable:** a standalone C/C++ engine, as a library plus a CLI/socket server.
  There is no Python API. llama.cpp is used only as the speed baseline and as the
  reference for correctness (logits, tokenization); it is never a runtime dependency.
- **System:** installing packages, the CPU governor, and OS tuning (hugepages,
  pinning, services, mlock) are allowed. Overclocking is **not** allowed.
- **Reproducible:** `../../install.sh` turns a fresh Pi into this environment
  (packages, governor, models, build).
- **Work style:** autonomous loop of research -> compare -> implement -> measure -> keep
  or drop -> repeat. Commit progress, revert what does not pay off, be explorative.

## Rules adopted from llama-cpp-conversation (only those that fit)

The reference is [Flinlix/llama-cpp-conversation](https://github.com/Flinlix/llama-cpp-conversation);
its tool semantics are in `docs/reference/tool-semantics-reference.md`.

1. **Prefill as little as possible.** The KV cache survives across turns, and only
   tokens that are genuinely new are decoded.
   Checked by: no automatic test (measured, `results/`).
2. **Decode ahead.** After each reply, the template text up to the next question
   (`<turn|>\n<|turn>user\n`) is decoded while the reply is being spoken, so a question
   waits only for its own tokens.
   Checked by: `tests/session_test.cpp` (the next turn's opening is in the cache after the work ahead).
3. **Stream every token as soon as nothing can change it.** A token's text is shown
   before the next decode starts.
   Checked by: no automatic test.
4. **The memory rolls.** When the context fills, whole oldest exchanges are dropped
   (never the system turn) and the survivors are shifted, not decoded again.
   Checked by: no automatic test (`pipeline/tools/long_run.py`, by hand, goes through evictions).
5. **A cancel ends a reply within one token**, and a long decode within one chunk.
   An interrupted reply is truncated to what reached the listener, and the cache
   matches it.
   Checked by: `tests/session_test.cpp` (the cache after a cancelled prefill and after truncations; not how fast a cancel is).
6. **The cache is the template's render, token for token**, except for a reply kept
   as generated.
   Checked by: `tests/session_test.cpp`, `tests/tool_test.cpp`, `tests/tools_unit.cpp`.
7. **What cannot be done is refused with its cause**, never approximated silently.
   Checked by: `tests/tool_test.cpp`, `tests/tools_unit.cpp` (tool calls), `../../tools/checks/fuzz_inputs.cpp` (broken weight files and JSON, any text).
8. **Every loop ends**; every error names its cause.
   Checked by: `tests/pool_test.cpp` (the thread pool only).
9. **Decisions are recorded** in `docs/decisions/`, one record per decision, with the
   measurement that justified it. The record is updated in the same commit as the code.
   Checked by: no automatic test.

## Measuring

- `bench/conversation.txt` is the fixed conversation: a system prompt plus 14 turns.
- `build/g4 bench` (our engine) and `build/llama_ttfs` (the llama.cpp v0 baseline)
  print, per turn: prefill time, TTFT, TTFS, the tokens in the first sentence, and ms
  per token. The headline numbers are the median TTFS and TTFT.
- A first sentence ends at the first token whose text contains `.`, `!`, `?` or a
  newline after some content.
- Decoding is greedy for benchmarks. The CPU governor must be `performance`. Run one
  benchmark at a time.
- Results are kept in `results/`.
- Research hooks are compiled only into a research build (`make clean && make RESEARCH=1`,
  never shipped): `G4_SIM_SCALE8` (8-bit block scales, rejected in 0008) and `G4_DUMP_H=FILE`
  (final hidden states for `research/experiments/lm_screen.py`, 0005). Every build reads
  `G4_DRAFT_CLUSTERS` (1..64, default 64; 0011), `G4_PROFILE` (per-phase times) and
  `G4_DUMP_CACHE` (`g4 bench`: the cache text at the end).

## Layout

- `include/g4/` holds the public headers (`session.h` is the library's entry point).
- `src/` holds the engine's sources and private headers: GGUF reader, tokenizer, the engine's own
  thread pool, kernels, model, mtp, the session (context, reply and tool calls in three files),
  CLI/server.
- `tests/` holds the session and tool tests (`make test tool-test`, `make test-nomodels` for those
  without the model), with their data in `tests/data/`.
- `research/` holds the llama.cpp-linked reference tools (`reference/`, only built for validation:
  `research/setup-reference.sh` clones and builds llama.cpp at the commit used, then `make ref`;
  the tokenizer comparison `make tok-check`), the microbenchmarks behind the decisions
  (`microbench/`, `make bench-kernels`) and the probes of ideas (`experiments/`).
- `docs/reference/gemma4-e2b-architecture.md` is the exact model spec.
- `docs/decisions/` is the decision log.
- `scripts/` holds the model download script.
- `results/` holds the measured results, one folder each (`results/README.md`).
- JSON and writing a file whole come from the engines' shared library, `../common/`.
