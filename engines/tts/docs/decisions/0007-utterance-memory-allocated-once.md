# 0007. An utterance's memory is allocated once, not per sentence

Date: 2026-11-28. Status: accepted (exact, faster).

Each utterance had its own flow-LM state and Mimi decoder. A partial utterance
(`start_partial`) reserved room for its text and 1024 frames, which `std::vector::resize`
filled with zeros: 18 vectors of 2.4 MB, 43 MB for a 40m (29 MB for the 31M), before the first
frame. It then copied the voice's 125 rows (4.6 MB). Its first `extend` grew the reservation,
which reallocated and copied all of it. The Mimi decoder (about 10 MB) was built and zeroed per
utterance, and reset twice.

## How

- `FlowState` is one block that is not initialized; growing it copies only the rows made.
  Attention reads only rows that were written.
- The Synth keeps the states (`UttState`: a `FlowState` and a `Mimi`) and lends one to each
  utterance until it ends. Several utterances can still exist at once (each gets its own). A
  state is made for 125 + 512 + 1024 rows (61 MB of address space for a 40m), and only the
  pages of the rows used become resident.
- The voice's rows stay in a state from the last utterance with the same voice (an utterance
  writes only the rows after them), so they are copied once per voice, not per sentence.
- `Mimi::reset` zeroes only what is read before it is written: the conv histories, the
  transposed convs' tails and the upsampler's tail. The attention ring and the rows that are
  staged before each conv are not zeroed.

## Exact

`research/microbench/bench_start.cpp` (`make build/bench_start`), `dump`: the samples (f32, not only the
WAV's 16 bits) of 10 German sentences (40m) and 10 English ones (31M) of the benchmark replies
(`research/microbench/bench_sentences_de.txt`, `_en.txt`), voice Jette, seed 1000 + i, on 1 and 4 threads,
each spoken whole (`start`) and as a partial utterance started on 2 words and extended by one
word every 2 frames: 80 outputs, all bit for bit as before. `tests/incremental_test` passes for
`models/de` and `models/en`.

## Measured

`bench_start time` (German, 40m; the 12 sentences of at least 11 words), the caller on core 0
and the workers on cores 1 to 3, the language model idle. Three runs of the old build and
three of the new, alternating (`results/2026-11-28-0007-ab/`: A the old build, B the new); each run's median
over the sentences:

| | before | after |
|---|---|---|
| 4 threads, `start_partial` on 4 words: frame 0 out | 28.9, 29.1, 28.5 ms | 21.6, 21.3, 21.3 ms |
| the same, frame 2 out | 63.1, 61.2, 61.0 ms | 54.2, 54.5, 54.1 ms |
| 4 threads, `start` of the sentence: frame 0 out | 37.7, 37.0, 39.3 ms | 33.7, 34.6, 35.1 ms |
| 1 thread, `start` of the sentence: frame 0 out | 75.2, 75.0, 74.9 ms | 70.7, 70.1, 74.7 ms |
| 1 thread, the first `extend` (by 3 words, after 10 frames) | 35.6, 36.6, 35.6 ms | 24.8, 24.8, 24.7 ms |
| 1 thread, an `extend` after 30 frames | 53.2, 53.2, 52.8 ms | 53.9, 52.9, 54.2 ms |
| 1 thread, a steady frame | 32.1, 32.1, 32.2 ms | 31.9, 31.8, 31.9 ms |

The first audio of a partial utterance comes 7 ms sooner, and its first extension costs 11 ms
less on the TTS core (it no longer reallocates). Later extensions and steady frames are
unchanged. The memory a state keeps between sentences is what its longest utterance touched:
for a sentence of 30 tokens and 100 frames, 255 rows, 9 MB for a 40m.
