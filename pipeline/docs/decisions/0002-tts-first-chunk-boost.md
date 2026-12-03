# 0002: The first chunk of a reply is rendered on all four cores while the LLM waits

Date: 2026-11-24. Status: accepted.

Measured with the benchmark questions before decision 0008, whose speech ended about 0.85 s (not
300 ms) before the release; the comparisons here hold, the absolute times are those of 0008.

During a reply the LLM decodes on cores 0-2 and TTS runs on core 3. The first audio, though,
waits for TTS's first frame, which on one core next to the decoding LLM took 100-190 ms after
the first sentence was complete (32 ms on four idle cores). The LLM's next tokens are not
needed until that first chunk has played (seconds), so when the first sentence (or clause) is
complete, the LLM's text callback waits until TTS has written its first frame, with TTS on four
threads (`Synth::set_threads`; pool workers on cores 0-2, the TTS thread on core 3), then TTS
returns to one thread and the LLM goes on. A pre-rendered first chunk needs no boost.

Measured (`voiced bench --tools bench/audio/q*.wav`, 15 turns, clean machine):

| | first sentence -> first audio | TTFA median |
|---|---|---|
| v3, TTS on 1 core (`results/2026-11-24-bench-v3/bench_v3.tsv`) | ~100-190 ms | 856 ms |
| v3, TTS on 2 cores, LLM on 2 (`results/2026-11-24-bench-v3/bench_v3_tts2.tsv`) | ~80 ms | 922 ms (LLM slower) |
| boost (`results/2026-11-24-bench-v4/bench_v4_boost.tsv`) | 26-52 ms (median 35) | **773 ms** |
| v3 + first clause (`results/2026-11-24-bench-v3/bench_v3_clause4.tsv`) | | 653 ms |
| boost + first clause (`results/2026-11-24-bench-v4/bench_v4_boost_clause4.tsv`) | | 503 ms |

No underruns from the pause (0 in 15 replies). For reference, without speculation while the
button is held (`results/2026-11-24-bench-v3/bench_v3_nospec.tsv`) the median TTFA is 1504 ms.
