# Performance

## The benchmark

`pipeline/bench/audio` holds 15 German questions of one conversation, spoken in another voice.
The benchmark feeds each in real time, releases 300 ms after the speech ends, and measures the
time from the release to the first sample of the answer (the null sink, so no device latency):

```bash
cd pipeline && ./build/pi5peak bench bench/audio/q*.wav
```

`--tools` adds the benchmark's two tools; under this prompt the model calls neither (pipeline
decision 0003). The row with the tool turns uses the prompt under which it does; `--system` comes first, because `--tools` adds a sentence to
the prompt:

```bash
./build/pi5peak bench --system bench/tools_system.txt --tools bench/audio/q*.wav
```

Time to speech is when the voice is heard: the time to the first audio sample plus the first
10 ms above -40 dBFS in the turn's audio (`bench --save DIR`). The speech model begins every
utterance with 120 to 200 ms of silence, the reference runtime too (its median 180 ms); pi5peak
does not play it (pipeline decision 0015).

| | median time to speech | to the first audio sample |
|---|---|---|
| the same models in their reference runtimes, each tuned, one after another (baseline v1, without tools) | 2872 ms | 2732 ms |
| the same untuned (baseline v0: llama.cpp Q4_K_M without a drafter, default threads) | | 2880 ms |
| pi5peak's engines with each sentence waiting until it is complete and the language model starting at the release (decision 0011) | | 1409 ms |
| pi5peak without tools, each sentence spoken only once it is complete (`--incremental 0`, before decision 0015) | | 1006 ms |
| pi5peak without tools, its language model starting only at the release (`--no-spec`, one run) | 604 ms | 534 ms |
| **pi5peak** without tools (`bench bench/audio/q*.wav`, five runs: 226, 244, 238, 236, 278 ms) | **239 ms** | 197 ms (196, 185, 194, 197, 220) |
| pi5peak with `--tools` (one run) | 305 ms | 205 ms |
| with the prompt under which the model calls tools (measured on 27 November 2026) | 582 ms | 552 ms (the tool turns: 840 and 759 ms) |

The baseline v1 (`pipeline/research/baseline_v1.py`, pipeline decision 0011) runs each stage at the
best of the settings tried on these questions: onnx-asr int8 on 2 threads (273 ms), llama-server
with the same QAT Q4_0 weights, Gemma 4's MTP drafter (3 tokens drafted), flash attention, the
full sliding-window cache and the prompt cache across turns (first sentence 2335 ms), and xn-ptts
q8 on 4 threads (121 ms to the first audio). With the same prompt and no tools pi5peak speaks 12
times sooner. Most of it is its engines (2732 to 1409 ms to the first sample), then speaking from
the answer's first words (pipeline decision 0014): the speech starts once the reply has four words
(since decision 0036 the last one may still be being written) and about a second of speech, and the speech model's state follows the text as it grows; the
reference runtime can only synthesize a complete sentence, so the baseline waits for one. The work
while the button is held gives the rest (534 to 197 ms to the first sample, 604 to 239 ms to the speech).

The bold row and the rows with `--no-spec` and `--tools` were measured in the night to 1 December 2026
(`pipeline/results/2026-12-01-final6`, the default voice), the other rows earlier. Over the 75 turns of the five runs the first sample comes 118 to 561 ms after the release (the
longest when the answer's first words are slow to come), and the playback never ran dry. The release comes 300 ms after the end of
speech; a draft is ready then in 13 to 14 of the 15 turns. How the benchmark was corrected to this condition: pipeline decision 0008. Over a
200-turn conversation with interruptions the time to first audio does not drift and the daemon
stays at 2.6 GiB (peaks of 2632 and 2641 MiB in two such runs; decisions 0005 and 0041).

### Over the project

![The time from the release to the first audio sample, per step from 25 to 30 November 2026, against the reference runtimes at 2732 ms](../images/ttfa_progress.png)

The time to the first audio sample on the German benchmark without tools, from the results in
`pipeline/results` (`pipeline/tools/ttfa_chart.py` draws the chart; it needs matplotlib). Runs of
one build differ, so each run's median is a dot of its own, beside the median and mean of all
turns. The last step is the build of 30 November (decision 0036), five runs in the night to
1 December (`results/2026-12-01-final6`, the bold row of the table above): a median of 197 ms over its 75 turns
(the runs: 185 to 220 ms), a mean of 249 ms and no underruns. The step before, five runs on
29 November (`results/2026-11-29-final5`), has a median of 213 ms (the runs: 205 to 265 ms) and a mean of
308 ms. These were not run in alternating order. What decision 0036 alone gains, it
measured that way. Besides what its label names, each step has all changes since the one before. The table's first column is the time
to speech, the chart's times are those to the first sample.

## In the other languages

The same benchmark in each language: the 15 questions translated and spoken by a voice of that
language (`pipeline/bench/audio_<lang>`), answered with the benchmark prompt translated
(`pipeline/bench/system_<lang>.txt`) by a voice of that language, with its own speech model, one
run each, without tools, measured on 27 November 2026 (before decisions 0030 and 0036). For
English with Zoey:

```bash
./build/pi5peak bench --lang en --voice ../engines/tts/models/voices/NbpkqMVS3CJeq2j8.safetensors \
    --system bench/system_en.txt bench/audio_en/q*.wav
```

| language | median time to speech | to the first audio sample | the first sample before speaking from the first words (pipeline decision 0009) |
|---|---|---|---|
| German (two runs) | 453 and 434 ms | 413 and 404 ms | 1044 to 1243 ms |
| English (Zoey) | 485 ms | 444 ms | 1465 ms |
| French (Noémie) | 628 ms | 598 ms | 1050 ms |
| Spanish (Noa) | 494 ms | 464 ms | 732 ms |
| Portuguese (Manuela-Lu) | 551 ms | 511 ms | 1015 ms |

The playback never ran dry, except in German's turn 3 (once, in one of the two runs), where the
language model writes the number "384.400" digit by digit and the speech waits for it
(`pipeline/results/2026-11-27-final2/`, pipeline decision 0014). Before, the time to first audio differed
with how long the language model took to finish the first sentence of its answer (English answers
open with long sentences); now it is the time to the answer's first four words and about a
second of speech, much the same in every language. Speech synthesis is as fast in every language (its first chunk after a whole sentence 30 to 40 ms). A switch to a voice of another language loads its model in well under 0.1 s; the
peak memory stays at 2.4 to 2.5 GiB (2471 to 2592 MiB; pipeline decision 0009).

## On a 4 GB Pi 5

Measured on 25 November 2026 on an 8 GB Pi with 3.6 GB available (what a 4 GB Pi 5 has after
booting), not on a 4 GB one: everything runs, including the weight
conversions; the median time to first audio was 752 ms against 424 ms on 8 GB in the same hour,
because the language model's weights are partly read again from the SD card during a reply
(12 544 pages against 241; pipeline decision 0007). These two runs had no underrun, an earlier
one with 3.6 GB had 3. On 27 November, with 3.5 GB, the median was 536 and 498 ms (one underrun in the
first run), without a run on 8 GB beside them; what was read from the card was mostly rows the
model needs rarely and had not read yet (pipeline decision 0017).

## Beside another program

The pipeline runs its threads at nice -10 (`nice`) and the speech at a real-time priority
(`tts_rt_priority`, 10), so another program on the Pi gets the cores the pipeline leaves; the
installer allows both (`/etc/security/limits.d/pi5peak.conf`, from the next login, and
`LimitNICE`, `LimitRTPRIO` in the web UI service). Without the limits the daemon says so on
stderr. Beside a program that keeps one core busy the first audio comes a median of 362 ms after
the release (285 ms alone), without an underrun (all measured on 28 November 2026); what a program costs that streams memory
(about 7 GB/s, half of what the Pi has) is the language model's share of the bandwidth: 557 ms
beside one such thread, 739 ms beside two and a busy core, with 2 underruns (pipeline decision 0033). `make -C
pipeline build/loadgen` builds the load the benchmark measured beside.

## The engines

| | measured |
|---|---|
| speech recognition, release to transcript (4 s FLEURS question, stt decision 0003) | 252 to 265 ms (onnx-asr int8: 435 to 503 ms), on 24 November 2026; on the benchmark's questions now a median of 111 to 135 ms (the five runs of `results/2026-12-01-final6`) |
| speech recognition, word errors on FLEURS | German 5.22 %, English 5.48 % (onnx-asr int8: 7.20 %, 7.40 %) |
| speech synthesis, a sentence's first audio | 32 ms on four cores (xn-ptts: 115 ms) |
| loading the engines | about 1 s once the weight files exist and are in memory; about 23 s when none of them is, as after a reboot (2.0 GB read from the SD card, decision 0017) |

How each number came about, and what was tried and dropped, is in the
[decision records](../decisions/index.md).
