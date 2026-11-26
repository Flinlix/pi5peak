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

| | median time to first audio |
|---|---|
| the same models in their reference runtimes, each tuned, one after another (baseline v1, without tools) | 2732 ms |
| the same untuned (baseline v0: llama.cpp Q4_K_M without a drafter, default threads) | 2880 ms |
| pi5peak without tools, each sentence spoken only once it is complete (`--incremental 0`, two runs: 1003, 1009 ms) | 1006 ms |
| the same, its language model starting only at the release (`--no-spec --no-prerender`, pipeline decision 0011) | 1409 ms |
| pi5peak without tools, its language model starting only at the release (`--no-spec --no-prerender`) | 715 ms |
| **pi5peak** without tools (`bench bench/audio/q*.wav`, two runs: 434, 421 ms) | **428 ms** |
| pi5peak with `--tools` | 504 ms |
| with the prompt under which the model calls tools | 568 ms (the tool turns: 841 and 831 ms; before: 872 and 934 ms) |

The baseline v1 (`pipeline/tools/baseline_v1.py`, pipeline decision 0011) runs each stage at the
best of the settings tried on these questions: onnx-asr int8 on 2 threads (273 ms), llama-server
with the same QAT Q4_0 weights, Gemma 4's MTP drafter (3 tokens drafted), flash attention, the
full sliding-window cache and the prompt cache across turns (first sentence 2335 ms), and xn-ptts
q8 on 4 threads (121 ms to the first audio). With the same prompt and no tools pi5peak is 6.4
times sooner. Most of it is its engines (2732 to 1409 ms, with each sentence waiting until it is
complete and the language model starting at the release), then speaking from the answer's first
words (pipeline decision 0014): the speech starts once the reply has four words and about a
second of speech, and the speech model's state follows the text as it grows; the reference
runtime can only synthesize a complete sentence, so the baseline waits for one. The work while
the button is held gives the rest (715 to 428 ms).

Over the 30 turns of the two runs the time ranges from 155 to 1137 ms (the longest when the
answer's first words are slow to come). With 300 ms between the end of speech and the release the
model has about 100 ms to draft before the release, so a draft is ready in 7 to 10 of the 15
turns. How the benchmark was corrected to this condition: pipeline decision 0008. Over a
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

| language | median time to first audio | before speaking from the first words (pipeline decision 0009) |
|---|---|---|
| German (two runs) | 434 and 421 ms | 1044 to 1243 ms |
| English (Zoey) | 444 ms | 1465 ms |
| French (Noémie) | 581 ms | 1050 ms |
| Spanish (Noa) | 444 ms | 732 ms |
| Portuguese (Manuela-Lu) | 484 ms | 1015 ms |

No run had an underrun (`pipeline/results/incremental/`, pipeline decision 0014). Before, the
time to first audio differed with how long the language model took to finish the first sentence
of its answer (English answers open with long sentences); now it is the time to the answer's
first four words and about a second of speech, much the same in every language. Speech synthesis
is as fast in every language (its first chunk after a whole sentence 30 to 40 ms). A switch to a voice of another language loads its model in well under 0.1 s; the
peak memory stays at 2.4 to 2.5 GiB (2471 to 2592 MiB; pipeline decision 0009).

## On a 4 GB Pi 5

With 3.6 GB available (what a 4 GB Pi 5 has after booting) everything runs, including the weight
conversions; the median time to first audio was 1254 ms against 865 ms on 8 GB in the same hour
(measured with the benchmark questions before decision 0008, and before the speech started on the first words, decision 0014), because the language model's weights are partly read again from the SD card during a reply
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
