# 0002: A quantized flow model, cached weights and voices: a sentence's first audio in 32 ms

Date: 2026-11-24. Status: accepted.

The reference runtime's best setting on this Pi (`results/2026-11-24-v0/v0_reference_xn-ptts.txt`, the sentence
"Hallo, ich bin Jette. Wie kann ich dir heute helfen?", voice Jette, 3.28 s of audio): q8_0 on
four threads, 115 ms to the first audio chunk, real-time factor 0.35.

The engine (`src/kernels.*`, `src/model.*`, `src/synth.*`):

- the flow LM in Q8_0 with interleaved `sdot` kernels (at the DRAM roofline, 2.4 ms a step),
  the LSD flow head in f16, Mimi in f32 with NEON GEMM, a thread pool (the kernels' speeds:
  `make bench-kernels`);
- a pre-converted weight file (`models/p40-q8-dd0.p40w`, `models/<lang>/p40-q8-dd0.p40w` since
  decision 0004): load 350 ms to about 140 ms;
- each voice's primed prefix (125 rows of K/V) cached on disk, keyed by the voice file: a known
  voice costs a read instead of a prefill (about 10 ms);
- a frame-by-frame utterance API with its own cache and Mimi state, so the pipeline can
  pre-render a sentence and cancel within one frame; its output is bit-identical to one call.

Result on the same sentence: **32 ms to the first audio, real-time factor 0.23 on four threads**
(about 0.45 on one thread, as the pipeline runs it after the first chunk).

Quality: a change to the flow LM, even its rounding or the order of a sum, changes the sampled
trajectory (the waveforms then differ at about -1 dB SNR while sounding alike), so the quantized
engine is judged by listening and by recognition of its output, not sample by sample. The output
for a given seed is reproducible on 1 and 4 threads (`pipeline/tests/engines_test.py`).
