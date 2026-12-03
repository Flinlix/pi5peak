# 0014. Mimi's 16-row layers with bf16 weights: an option, off, for the owner

Date: 2026-11-28. Status: removed (2026-11-28, the owner's decision).

The Mimi decoder runs in f32 with the checkpoint's f32 weights. Its layers that run on the 16
rows of a frame (the transformer, the first conv and the first transposed conv) read 38.8 MB of
weights a frame, about 40 % of all the bytes a frame reads. The reference runtime's shipped q8
checkpoint stores all of Mimi in bf16: the round-to-nearest-even bf16 of these f32 values
(checked: 0 of 10.3 M differ), so this is the quality floor's own precision.

`Synth(..., mimi_bf16 = true)` (`p40 say --mimi-bf16`; `bench_start` with `P40_MIMI_BF16=1`)
rounds those layers' packed weights to bf16 (19.4 MB) when the model loads. The GEMM widens
each panel's values in registers (a shift, exact) and keeps every output's FMA chain as in f32.
The flow LM and the latents are untouched, so only the waveform moves. The default is f32;
nothing changes unless a caller asks.

## Measured

`bench_start time`, German, the same binary with and without the option, alternating, two
pairs a condition, each run's median (`results/2026-11-28-0014-ab/`: `idle_*` and `load_*`, A f32, B bf16):

| | f32 | bf16 |
|---|---|---|
| 4 threads, `start_partial` on 4 words: frame 2 out | 50.0, 49.8 ms | 46.8, 46.7 ms |
| 4 threads, `start` of the sentence: frame 2 out | 60.4, 60.2 ms | 57.2, 56.6 ms |
| 1 thread, a steady frame | 31.4, 31.4 ms | 34.8, 34.6 ms |
| 1 thread, a steady frame beside a memory load on cores 1 to 3 | 93.4, 92.3 ms | 82.5, 84.4 ms |

The memory load (3 threads each streaming 200 MB, as a decode reads its weights) is harsher
than the language model's decode (the pipeline measured about 64 ms a frame beside it), so it
brackets the real case. A first form that widened each panel into a buffer before the GEMM was
slower in every case (a steady frame 34.2 ms alone, 101 ms beside the load) and was dropped.

So bf16 brings the first audio about 3 ms sooner on 4 threads and makes a frame about 10 %
cheaper when the DRAM is contended, but 10 % dearer on one idle core (the widening costs more
than the bytes it saves when the bandwidth is free).

## Quality

The 20 German (40m) and 20 English (31M) sentences of the benchmark replies, voice Jette, seed
1, f32 against bf16 (`research/reference/cmp_wav.py`; `results/2026-11-28-0014-ab/snr_*.txt`, `asr.tsv`): the same lengths, SNR 54.0 dB median for German
(49.6 to 55.7) and 54.8 dB for English (52.0 to 57.6). The speech recognizer (`pk`) gives the
same transcript for 39 of the 40; in one German sentence "Tomatensauce" became
"Tomatensause" (word errors against the text: German 3 with f32, 4 with bf16, of 231; English
11 and 11 of 317). The f32 engine agrees with the reference's f32 at about 80 dB (decisions
0001 and 0004); bf16 moves the waveform to about 54 dB. The reference's q8 runtime, the quality
floor, decodes with these same bf16 weights, so this is the floor's own Mimi precision, but it
is not bit for bit; the owner's listening would decide.

## Blind listening set (2026-11-28)

12 blind pairs in `engines/tts/build/listen_bf16/` (`pNN_x.wav`, `pNN_y.wav`; git-ignored, also as
`engines/tts/build/listen_bf16.zip`), the key apart in `engines/tts/build/listen_bf16_key.txt`: 8 German sentences
of `research/microbench/bench_sentences_de.txt` (40m) and 4 English of `research/microbench/bench_sentences_en.txt` (31M),
drawn at random, voice Jette, seed 1, `p40 say` with and without `--mimi-bf16`; which of x and y
is the f32 one was drawn at random for each pair. The two files of a pair have the same length
and differ in their bytes in all 12.

## Removed

The owner heard no difference in the 12 pairs nor in the pipeline's (pipeline decision 0029),
and in the pipeline the time to first audio was not shorter: the first audio waits for the flow
model and the LLM, not for Mimi. `--mimi-bf16`, the `Synth` argument, `Weights::mimi_to_bf16`
and the bf16 panels of `sgemm` are removed; the f32 path gives the same bytes as before.
