# 0010: An utterance stops at 60 s; the release answers the first 60 s

Date: 2026-11-25. Status: accepted.

The speech recognizer encodes at most 60 s at once: 60 s of audio are 6001 log-mel frames and
751 encoder frames, the most its position table covers (stt decision 0003). The pipeline capped
only the audio waiting for the transcriber, not the utterance: every 20 ms the waiting audio went
into the STT stream, which kept all of it (the audio and its log-mel frames, about 115 KB/s, so
0.4 GB an hour for a stuck button or a client that never releases). At the release of an
utterance over 60 s the encoder refused it ("encoder: audio longer than 60 s"), the turn ended
as `no_speech` with an `stt:` error, and the web UI showed "Nothing heard."

## What the pipeline does

- **The utterance stops at 60 s, the pre-roll included** (`Pipeline::kMaxUtterance`). Audio of
  the press past it is not pushed into the stream: neither the memory nor the work grows while
  the button stays down.
- **One `error` says so** at the moment it happens, while the button is still held: `stt: the
  utterance is longer than the transcriber's 60 s: the audio past 60 s is dropped, and the
  transcript is of the first 60 s`. Audio a client sends faster than the pipeline takes it, past
  the 60 s backlog, lies past the utterance's 60 s too and is reported the same way.
- **The release answers the first 60 s** like any other utterance (`audio_s` 60 in the turn).
  Refusing the whole utterance was the other choice; but the user said something, and its first
  minute is more of an answer than none.

## Measured

97 s of the benchmark questions (`bench/audio/q*.wav` three times) in one press, through the
Python package without devices, once sent all at once and once at four times real time:

| | sent all at once | four times real time |
|---|---|---|
| `error` events about the limit | 1 | 1 |
| turn | `audio_s` 60.0, the transcript of the first 60 s, a reply | the same |
| release to transcript (the final of 60 s) | 6.5 s | 6.3 s |
| daemon RSS after the turn (2039 MiB after loading) | 2377 MiB | 2420 MiB |

The second turn needed no more memory than the first. The final of a full minute takes about
6 s on four cores. An utterance below 60 s takes the same path as before (the benchmark's
questions, about 2 s each: run medians 160 to 214 ms, `README.md`).

After this change and the other fixes of the second pre-publication review, the benchmark gave
1226 ms (`bench --tools bench/audio/q*.wav`, `results/2026-11-25-bench-v9/bench_v9_de.tsv`; no underruns, peak
2572 MiB), within the runs of decision 0008 (1133 to 1295 ms).
