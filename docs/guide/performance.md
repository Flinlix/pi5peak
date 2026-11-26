# Performance

## The benchmark

`pipeline/bench/audio` holds 15 German questions of one conversation, spoken in another voice.
The benchmark feeds each in real time, releases 300 ms after the speech ends, and measures the
time from the release to the first sample of the answer (the null sink, so no device latency):

```bash
cd pipeline && ./build/pi5peak bench --tools bench/audio/q*.wav
```

Under this prompt the model calls no tools (pipeline decision 0003). The row with the tool turns
uses the prompt under which it does; `--system` comes first, because `--tools` adds a sentence to
the prompt:

```bash
./build/pi5peak bench --system bench/tools_system.txt --tools bench/audio/q*.wav
```

| | median time to first audio |
|---|---|
| the same models in their reference runtimes, each tuned, one after another (baseline v1, without tools) | 2732 ms |
| the same untuned (baseline v0: llama.cpp Q4_K_M without a drafter, default threads) | 2880 ms |
| pi5peak without tools, its language model starting only at the release (`--no-spec --no-prerender`) | 1409 ms |
| pi5peak without tools (`bench bench/audio/q*.wav`, two runs: 1220, 1221 ms) | 1220 ms |
| pi5peak without the language model's work while the button is held, with `--tools` (STT partials still run) | 1303 ms |
| **pi5peak** with `--tools` (four runs: 1295, 1133, 1135, 1138 ms) | **1151 ms** over all 60 turns |
| with the prompt under which the model calls tools | 1149 ms (the tool turns: 872 and 934 ms) |
| a turn whose answer was already audio at the release (see below; 8 of the 60 turns) | 236 to 447 ms |

The baseline v1 (`pipeline/tools/baseline_v1.py`, pipeline decision 0011) runs each stage at the
best of the settings tried on these questions: onnx-asr int8 on 2 threads (273 ms), llama-server
with the same QAT Q4_0 weights, Gemma 4's MTP drafter (3 tokens drafted), flash attention, the
full sliding-window cache and the prompt cache across turns (first sentence 2335 ms), and xn-ptts
q8 on 4 threads (121 ms to the first audio). Like for like (the same prompt, no tools) pi5peak is
2.2 times sooner; most of it is its engines (2732 to 1409 ms), the rest the work while the button
is held.

The last row is a turn whose question was complete while the button was held: the model had
answered the partial transcript, the reply's first sentence was audio before the release, and it
played once the final transcript matched.

Over the 60 turns the time ranges from 236 to 1680 ms. With 300 ms between the end of speech and
the release the model has about 100 ms to draft before the release, so a draft is ready in 7 to
10 of the 15 turns; a turn without one waits for its first sentence (about 0.9 s for these
answers). How the benchmark was corrected to this condition: pipeline decision 0008. Over a
200-turn conversation with interruptions the time to first audio does not drift and the daemon
stays at 2.6 GiB (a peak of 2632 MiB; decision 0005).

## In the other languages

The same benchmark in each language: the 15 questions translated and spoken by a voice of that
language (`pipeline/bench/audio_<lang>`), answered with the benchmark prompt translated
(`pipeline/bench/system_<lang>.txt`) by a voice of that language, with its own speech model, one
run each, without tools. For English with Zoey:

```bash
./build/pi5peak bench --lang en --voice ../tts/models/voices/NbpkqMVS3CJeq2j8.safetensors \
    --system bench/system_en.txt bench/audio_en/q*.wav
```

| language | median time to first audio | speech synthesis: first chunk after its sentence |
|---|---|---|
| German (for comparison; four runs of the current build) | 1044, 1062, 1235 and 1215 ms | 31 to 32 ms |
| English (Zoey) | 1465 ms | 40 ms |
| French (Noémie) | 1050 ms | 34 ms |
| Spanish (Noa) | 732 ms | 30 ms |
| Portuguese (Manuela-Lu) | 1015 ms | 30 ms |

Runs of the same configuration vary by about 200 ms: the German ones range from 1044 to 1243 ms,
counting two runs of the build before (1243 and 1234 ms, in alternation with the last two). Each
other language is one run, so French and Portuguese are within German's range, English is slower
and Spanish faster. Speech synthesis is as fast in every language; the time to first audio
differs with how long the language model takes to finish the first sentence of its answer
(English answers open with long sentences). A switch to a voice of another language loads its model in well under 0.1 s; the
peak memory stays at 2.4 to 2.5 GiB (2471 to 2592 MiB; pipeline decision 0009).

## On a 4 GB Pi 5

With 3.6 GB available (what a 4 GB Pi 5 has after booting) everything runs, including the weight
conversions; the median time to first audio was 1254 ms against 865 ms on 8 GB in the same hour
(measured with the benchmark questions before decision 0008), because the language model's weights are partly read again from the SD card during a reply
(pipeline decision 0007).

## The engines

| | measured |
|---|---|
| speech recognition, release to transcript (4 s FLEURS question, stt decision 0003) | 252 to 265 ms (onnx-asr int8: 435 to 503 ms) |
| speech recognition, word errors on FLEURS | German 5.22 %, English 5.48 % (onnx-asr int8: 7.20 %, 7.40 %) |
| speech synthesis, a sentence's first audio | 32 ms on four cores (xn-ptts: 115 ms) |
| loading the engines | about 1 s once the weight files exist and are in memory; about 10 s after a reboot (read from the SD card) |

How each number came about, and what was tried and dropped, is in the
[decision records](../decisions/index.md).
