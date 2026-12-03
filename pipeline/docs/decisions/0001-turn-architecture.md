# 0001: One process, a pipeline thread and a TTS thread, a fixed core plan

Date: 2026-11-24. Status: accepted (numbers to be improved; see later records).

Measured with the benchmark questions before decision 0008, whose speech ended about 0.85 s (not
300 ms) before the release; the comparisons here hold, the absolute times are those of 0008.

## Design
- `voiced` links the three engine libraries (`libpk.a`, `libg4.a`, `libp40.a`). The
  pipeline thread runs STT and the LLM one after the other (they never compete for cores);
  a TTS thread turns sentences into 80 ms frames; the sink plays them.
- While the button is held: exact STT re-encodes every `partial_ms` of new audio; each new
  partial is prefilled into the LLM and answered speculatively until the next partial is due;
  the speculated first sentence is pre-rendered by TTS (first 4 frames). At the end of speech (until decision 0019)
  (energy VAD, `eos_ms` of silence) the transcript is computed at once and the speculation
  runs on through the silence.
- On release: the final transcript (exact), the LLM reply (a speculation for the same text
  is delivered at once), sentences to TTS as they complete (split at . ! ? and newlines,
  not after digits or abbreviations), the pre-rendered frames used if the first sentence
  matches.
- A press: the sink drops at once, generation and synthesis stop within a step, the heard
  part (whole sentences played + the played share of the current one's words) is kept and
  the rest cut from the LLM context (`truncate_last_reply`), STT starts with 300 ms pre-roll.
- Cores: STT on 0-3 while it runs (pipeline thread on 0); during a reply the LLM decodes on
  0-2 (GEMVs on 2 threads), TTS on core 3.

## Measured (`voiced bench --tools bench/audio/q*.wav`, 15 German questions in another
voice, 300 ms silence before release, null sink without device delay)

| run | STT final | first sentence | TTFA median | notes |
|---|---|---|---|---|
| v1 (`results/2026-11-24-bench-v1/bench_v1.tsv`) | 181 ms | 1124 ms | **1302 ms** | speculation hit 15/15 but only 1-6 tokens ready; 1 pre-render hit (TTFA 160 ms) |
| v2 + end-of-speech speculation (`results/2026-11-24-bench-v2/bench_v2_eos.tsv`) | 296 ms | 1157 ms | 1272 ms | memory pressure from paused evaluations (swap) - not a clean run |

Where the time goes (v1 median turn): STT final ~180 ms, LLM first sentence ~950 ms after
it, TTS first chunk ~110-200 ms (one core, next to the decoding LLM). With 300 ms between
the end of speech and the release, the speculation on the exact final text has no time to
finish a first sentence; when it does (or the first sentence is short), TTFA is the STT
final alone (160-181 ms in v1 turn 15 and the adapter test).
