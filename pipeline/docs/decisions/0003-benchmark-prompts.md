# 0003: Benchmark prompts; tool calls written while the user speaks

Date: 2026-11-24. Status: accepted.

Measured with the benchmark questions before decision 0008, whose speech ended about 0.85 s (not
300 ms) before the release; the comparisons here hold, the absolute times are those of 0008.

The system prompt belongs to the use case (Python), but it changes both what the benchmark
measures and whether Gemma 4 E2B (Q4) calls tools at all:

| prompt (with get_time, set_timer declared) | tool questions call? | first sentences |
|---|---|---|
| "Antworte kurz, in ganzen Sätzen und auf Deutsch. Verwende keine Aufzählungen ..." (+ "Nutze die verfügbaren Werkzeuge, wenn sie helfen.") | no ("Ich kann dir die aktuelle Uhrzeit sagen.") | short; TTFA median 773 ms (`bench_v4_boost.tsv`) |
| "Antworte kurz auf Deutsch, ohne Aufzählungen, Markdown oder Emojis." (`bench/tools_system.txt`) | yes | long run-on sentences; TTFA median 1105 ms (`bench_v5.tsv`) |
| "... in kurzen Sätzen ..." (with or without the tools hint) | no | short |

So the TTFA benchmark keeps the first prompt (comparable across runs), and tool turns are
measured on their own with `bench/tools_system.txt` (`results/2026-11-24-bench-v5/bench_v5_tools.tsv`).

The LLM now writes a speculative reply's tool call while the user speaks and stops at its
closing token (llm decision 0012): at release the call runs at once instead of being generated
first. The two tool questions: TTFA 1335 ms before (call generated after release), 918 and 972 ms after in the kept run (`results/2026-11-24-bench-v5/bench_v5_tools.tsv`; a second run, not kept, gave as low as 745 ms)
(`bench_v5_tools.tsv`: STT final, the tool, the result's prefill, the first sentence).
