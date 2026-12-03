# g4pi: Gemma 4 E2B on a Raspberry Pi 5, tuned for time to first sentence

A technical note on the language model part of [pi5peak](../../README.md); the project's
documentation is at https://flinlix.github.io/pi5peak/.

g4pi is a standalone C++ inference engine for **Gemma 4 E2B-it**, and only for it. It runs on a
**Raspberry Pi 5** (Cortex-A76 with NEON dotprod and fp16) and is the LLM stage of an interruptible voice
pipeline: **STT -> LLM -> TTS**. It has no runtime dependencies. llama.cpp is used only as the
baseline and as the reference for correctness.

## Results (Pi 5 8 GB, 2.4 GHz, governor `performance`, warm page cache)

These are measured on `bench/conversation.txt` (a system prompt plus 14 spoken-style turns, greedy). TTFS is the time to the first complete sentence, measured from the moment the transcript is handed over.

| | median TTFT | median TTFS | mean TTFS | p90 TTFS |
|---|---|---|---|---|
| v0: llama.cpp, KV kept across turns, next turn decoded ahead | 340 ms | 1477 ms | – | – |
| g4, final transcript only | 149 ms | 724 ms | 698 ms | 899 ms |
| g4, STT partials prefilled while the user speaks | 111 ms | 684 ms | 644 ms | 822 ms |
| g4, partials + eager speculation (STT partials lowercase, no punctuation; 300 ms endpointing), with the normalized match (removed since, decision 0020) | 0 ms | 0 ms | 45 ms | 129 ms |
| g4, eager, but the last word appears only in the final | 216 ms | 552 ms | 489 ms | 749 ms |
| the same as the eager row (with the normalized match, too), through `g4 serve` (client side, TCP + JSON; before stale drafts) | – | 121 ms | 188 ms | – |

On the longer `bench/conversation_long.txt` (39 turns, about 1.8k tokens in the cache at the end):

| | median TTFS | mean TTFS | p90 TTFS |
|---|---|---|---|
| v0: llama.cpp (as above) | 1743 ms | 1728 ms | 2328 ms |
| g4, final transcript only | 672 ms | 724 ms | 1142 ms |
| g4, partials + eager (STT partials lowercase, no punctuation), with the normalized match (removed since, decision 0020) | 0 ms | 121 ms | 398 ms |

Raw outputs are in `results/final_*.txt`.

- Decode runs at about 92 ms/token at position 100 and 101 ms/token at position 3000. That is the DRAM bandwidth roofline for 4.5-bit weights, and llama.cpp needs about 150 ms. With MTP speculative decoding the effective cost is about 60-70 ms/token.
- Startup to ready (weights mmapped, system prompt from its KV snapshot) takes **12-40 ms** with a warm page cache. After a reboot, the first start is bound by reading about 1.3 GB of hot weights from the SD card at about 95 MB/s.
- The output is exact: speculation (MTP), eager pre-generation, stale-speculation drafts, partial prefill and batching all give byte-identical replies. The LM head is screened in 2 bits and rescored exactly in Q8. Every reply is conditioned on the exact final text (the normalized match of decision 0010 was removed, decision 0020).

The reasoning and measurements behind every choice are in [`docs/decisions/`](docs/decisions/README.md).

## Setup

`../../install.sh` sets up a fresh Pi for the whole project: packages, CPU governor, models, build
and weight conversion. For this engine alone, by hand:

```bash
./scripts/fetch-models.sh             # QAT Q4_0 GGUF + the QAT MTP assistant (safetensors)
make -j4
./build/g4 convert models/gemma-4-E2B-it-Q4_0.gguf models/assistant/model.safetensors models/gemma4-e2b.g4w
```

## Use

```bash
./build/g4 serve models/gemma4-e2b.g4w --eager --listen 127.0.0.1:8765 [--system "..."] [--mlock] [--spec-threads 2]
./build/g4 chat  models/gemma4-e2b.g4w
./build/g4 bench models/gemma4-e2b.g4w bench/conversation.txt [--live 300 [--eager]] [--reps N]
```

`g4 serve` as a systemd service (the pipeline does not need it; it links the engine):

```ini
# /etc/systemd/system/g4.service (User, WorkingDirectory and the paths are this checkout's)
[Unit]
Description=g4: Gemma 4 E2B LLM stage for the voice pipeline
After=cpu-performance.service
[Service]
User=pi
WorkingDirectory=/home/pi/pi5peak/engines/llm
ExecStart=/home/pi/pi5peak/engines/llm/build/g4 serve /home/pi/pi5peak/engines/llm/models/gemma4-e2b.g4w --eager --mlock --listen 127.0.0.1:8765
Restart=on-failure
Nice=-5
LimitMEMLOCK=infinity
[Install]
WantedBy=multi-user.target
```

### Socket protocol (`g4 serve`): one JSON object per line

Client to engine:

| message | meaning |
|---|---|
| `{"type":"system","text":"..."}` | start a conversation with this system prompt |
| `{"type":"partial","text":"..."}` | STT partial transcript of the current utterance. It is prefilled, and with `--eager` it is answered speculatively: a final with the same text uses that reply; for another text its tokens are verified as drafts |
| `{"type":"final","text":"..."}` | final transcript: reply to it |
| `{"type":"interrupt","spoken":"..."}` | barge-in: stop the reply now and keep only the spoken part (whitespace may differ; omit `spoken` to keep everything generated) |
| `{"type":"reset"}` | begin again with the same system prompt |

Engine to client: `ready`, `token` (each piece of text as soon as it is known), `sentence` (text ready for TTS, cut at sentence ends), `done` (with `stop`, `ttft_ms`, `ttfs_ms`, `total_ms`, `tokens`, `spec_tokens`), and `error`. A malformed message gets an `error`; a line that is not a JSON object (an HTTP request, for one) closes the connection. A line longer than 1 MiB also closes it. `--listen` takes an IPv4 address and port or `unix:PATH`; the server has no authentication, so keep it on 127.0.0.1. Even there every local account can connect to the port, set the system prompt and read the replies (the `G4_SERVICE=1` unit listens on 127.0.0.1:8765); `unix:PATH` in a directory only you can open (mode 0700) keeps other accounts out.

`research/experiments/pipeline_client.py` simulates a voice pipeline against the server: partials word by word, endpointing, barge-in, and a memory check after a barge-in.

## How it is fast

1. **Fixed shapes.** The kernels use Q4_0 weights repacked in 4-row groups for `sdot` by lane, int8 activations, and fused QKV. One SPMD job runs per forward pass, with spin barriers.
2. **Fast prefill.** Layers 15-34 own no KV, so prompt tokens run through only the first 15 layers. Decoding ahead (after a reply, and for partials) needs no logits at all.
3. **The LM head is screened, not read in full.** A 2-bit copy (126 MB instead of 408 MB per token) picks 128 candidates, which are rescored exactly.
4. **MTP speculative decoding** uses Gemma 4's own drafter with its centroid head, so a draft step takes 1.7 to 2.3 ms on three threads, from 100 to 3000 tokens of context (`build/draft_time`). Verification is bitwise exact. A speculative reply that was dropped because the text changed is verified as drafts for the new text.
5. **Attention** shares each K/V row across the 8 query heads (MQA). Positions are cut into fixed chunks that are merged deterministically.
6. **Threads follow the bottleneck.** 2 threads saturate DRAM for single-token GEMVs; compute-bound parts use more.
7. **The voice pipeline is part of the design.** The KV cache is kept across turns, the text up to the next question is decoded ahead, STT partials are prefilled, and the reply is pre-generated during the endpointing silence. A barge-in cancels within one step and truncates the reply to what was spoken.
8. **Startup.** The weight file is already in kernel layout (mmap, no conversion), the tokenizer tables are precompiled, and system-prompt KV snapshots are stored on disk (`~/.cache/g4`, kept at 128 MB: the least recently used go first).

## Layout

`include/g4/` holds the public headers (`session.h`, the library's entry point; tools, model, kernels). `src/` holds the engine's sources and private headers (gguf, tokenizer, the engine's own thread pool, mtp, weightfile, the session in three parts, server, main). `tests/` holds the checks, with their data in `tests/data/`. `research/` holds the llama.cpp reference tools (`research/reference/`, `make ref`), the microbenchmarks and the probes of ideas. `docs/` holds the decision records, and the model spec, chat template and tool calling notes in `docs/reference/`. `results/` holds the measured outputs, one folder each (`results/README.md`).
