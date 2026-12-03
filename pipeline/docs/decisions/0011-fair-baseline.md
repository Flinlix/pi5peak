# 0011: The baseline is the reference runtimes tuned, with llama.cpp's MTP drafter; pi5peak is 2.2 times sooner

Date: 2026-11-26. Status: accepted (supersedes the comparison with baseline v0 in the README).

Baseline v0 (`research/baseline_v0.py`, 2880 ms) ran llama.cpp with the Q4_K_M weights, no drafter,
and onnx-asr with its default threads, and the README compared it with pi5peak measured under the
benchmark's tools: not like for like. Baseline v1 (`research/baseline_v1.py`) gives each stage of the
same pipeline (the reference runtimes, one after another, each with the whole CPU) its best
setting on the benchmark itself, and pi5peak is measured with the same prompt.

## The settings tried

The 15 questions of `bench/audio` (released 300 ms after the end of speech, decision 0008), the
prompt of `pi5peak bench` without `--tools`, one conversation, replies of up to 120 tokens kept in
it, greedy, governor performance, one run at a time.

**Speech recognition**, onnx-asr (`istupakov/parakeet-tdt-0.6b-v3-onnx`, the pinned revision), the
whole utterance after the release:

| | 2 threads | 3 threads | 4 threads |
|---|---|---|---|
| int8 | **273 ms** | 281 ms | 303 ms |
| fp32 | 766 ms | 674 ms | 676 ms |

All 15 transcripts are right (one differs from pi5peak's in a punctuation mark: "Witz!").

**Language model**, llama-server (llama.cpp c74c71a) with `ggml-org/gemma-4-E2B-it-Q4_0.gguf`,
the QAT Q4_0 weights pi5peak runs, context 4096, `--swa-full` (without it the server reads the
previous answer again on every turn: 49 to 83 prompt tokens a turn instead of 12 to 20), the
prompt cache, thinking off (`enable_thinking: false`; the template then gives the prompt pi5peak
gives), the system prompt decoded before the first question; time from the request to the end of
the first sentence, by pi5peak's splitter rules:

| setting | first sentence (median) | drafts accepted |
|---|---|---|
| no drafter, 2 / 4 decode threads | 2719 (again: 2634) / 2569 ms | |
| MTP drafter (`mtp-gemma-4-E2B-it-Q4_0.gguf`, `--spec-type draft-mtp`), 1 token drafted | 2861 ms | 174 of 362 |
| 2 tokens | 3522 (again: 3484) ms | 221 of 640 |
| **3 tokens** (the default), 2 / 4 decode threads | **2328 (again: 2347)** / 2378 ms | 227 of 915 |
| 4 tokens | 3338 ms | 237 of 1188 |
| 3 and 4 tokens, `--spec-draft-p-min 0.5` | 2552 / 2717 ms | 203 of 473 / 208 of 528 |
| 3 tokens, flash attention on / off | **2335** / 2420 ms | 227 of 915 / 281 of 1089 |

The first seven rows ran while an idle llama-server of a test was still loaded; the three
repeated on a quiet machine ("again") agree within 3 %, with the same replies. The best is the MTP
drafter with 3 tokens and flash attention on, 2335 ms; about 130 ms per token on these answers.

**Speech synthesis**, xn-ptts with voice Jette, the first sentence of each answer, its first
chunk (the model load not counted):

| | 2 threads | 3 threads | 4 threads |
|---|---|---|---|
| q8_0 | 170 ms | 139 ms | **121 ms** |
| q4k | 283 ms | 244 ms | 182 ms |

## The result

| | median time to first audio |
|---|---|
| baseline v1: 273 + 2335 + 121 ms per turn (`results/2026-11-26-baseline-v1/baseline_v1.tsv`) | **2732 ms** |
| baseline v0 (untuned) | 2880 ms |
| pi5peak without tools, its LLM starting only at the release (`--no-spec --no-prerender`) | 1409 ms |
| pi5peak without tools (`results/2026-11-26-baseline-v1/pi5peak_notools_1.tsv`, `_2`) | **1220, 1221 ms** |

Like for like pi5peak is 2.2 times sooner (2732 / 1220). Most of it is the engines (2732 to 1409
ms): the language model's first sentence after the release takes about 1240 ms in pi5peak against
2335 ms in llama.cpp with its drafter (decode about 60 to 70 ms per token with pi5peak's exact MTP,
llm decisions 0003 and 0009), the speech recognizer 141 to 172 ms against 273 ms, the first audio
about 30 ms against 121 ms. The work while the button is held gives the rest on the median
(1409 to 1220 ms), and the most in turns whose answer was audio at the release (262 to 440 ms
against about 1.4 s).

The two language models' replies begin with the same first sentence in 10 of the 15 turns and
part later (llama.cpp's arithmetic differs from pi5peak's), so their first sentences are of about
the same length. The baseline's settings were chosen on the very questions they are measured on,
which favours the baseline. The first run of pi5peak began with its weights out of memory (the
llama.cpp runs had used it): its first turn took 2268 ms, against 404 ms in the second run; the
medians agree.

Consequences: the README, the documentation, the package description and the citation say "about
1.2 s, 2.2 times sooner than the same models in their tuned reference runtimes"; the earlier
numbers (with `--tools`, and baseline v0) stay as rows.
