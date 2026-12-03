# 0005: The encoder's work buffers are allocated once

Date: 2026-11-28. Status: accepted.

## Idea
Every conformer layer allocated its work vectors anew (about 1.8 MB, zeroed, for a 2.5 s
question), and the subsampling allocated its stage outputs (8.4 MB for the first stage alone).
glibc serves blocks this large from fresh mmaps, so each one costs page faults and a memset
before any work. The buffers now belong to the `Encoder`, grow when a longer utterance needs
more, and are not zeroed: every element is written before it is read. After an utterance over
30 s (375 frames) they are freed again, so a long utterance does not keep its memory.

## Measurement
`final_bench` (a scratch tool, not in the repo): the time of `Stream::finish()` for the 15
German and 15 French pipeline benchmark questions (1.7 to 2.9 s), each fed as the pipeline
feeds it (1280-sample pushes with `step(false)`), 5 releases per question, 4 threads, the
CPU lock held. Three rounds, the builds alternating in each. The sum over the 30 questions of
the fastest of 5 is stable to about 15 ms; the sum of the medians varies by about 120 ms (other
work on the machine between runs).

| build | sum of fastest (3 rounds) | per question | sum of medians |
|---|---|---|---|
| before | 4280, 4292, 4293 ms | 142.9 ms | 4553-4671 ms |
| buffers kept | 4224, 4227, 4232 ms | 141.0 ms | 4481-4542 ms |

About 1.9 ms per final (1.3 %).

## Exactness
The encoder output of 105 files (the 45 pipeline questions in German, English and French and
the first 30 de_de and 30 en_us FLEURS test utterances, 19 to 582 frames, every frame count
mod 8) is byte-identical to the build before, and so are the stream finals and offline
transcripts of the same files.
