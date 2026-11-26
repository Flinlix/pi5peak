# pipeline: the daemon pi5peak, its protocol, the Python package and the web UI

A technical note on this part of [pi5peak](../README.md); how to install and use it is in the
[documentation](https://flinlix.github.io/pi5peak/). (Called `voiced` until 2026-11-24; older
results and decision records use that name.)

One C++ process links the three engines (`../stt`, `../llm`, `../tts`, each a library), owns the
sound devices and the push-to-talk button, and plans the four cores. The speech synthesis model
is the voice's language's (`../tts/models/<language>`: de, en, fr, es, pt); a voice of another
language loads its model between two sentences and frees the old one (decision 0009). The Python package
(`python/pi5peak`, standard library only) starts it, configures it over a Unix socket and
dispatches its events.

## How a turn runs

- **While the button is held:** exact STT partials every 500 ms; the LLM prefills each and
  speculates the reply; TTS pre-renders the speculated first sentence. 200 ms into a pause the
  transcript is computed at once and speculation runs through the pause. A speculated tool call
  is written but runs only after the release. An utterance stops at the recognizer's 60 s, the
  pre-roll included: the rest is dropped with one `error`, and the release answers the first
  60 s (decision 0010).
- **On release:** one exact STT encode (int8; run medians 143 to 180 ms on the benchmark), then
  the reply streams sentence by sentence. The first sentence is spoken from its first four words
  (and 24 bytes) on and extended as it grows, its first frames on all four cores while the LLM
  waits; a later sentence starts the same way if the audio before it runs short (decisions 0002,
  0014).
- **A press at any moment:** playback drops, generation and synthesis stop within a step, the
  heard part of the reply stays in the LLM context with a cut mark and the rest is cut
  (decision 0006), and STT starts with 300 ms of pre-roll.

## Threads and cores

| thread | runs | cores |
|---|---|---|
| pipeline | STT, then the LLM (prefill, speculation, the reply) | STT on all four; the LLM on 0 to 2 during a reply |
| TTS | sentence by sentence (growing while incomplete), the pre-render while the button is held | core 3; all four for the first frames |
| sink | the ALSA writer (drops on a press) | |
| capture, button | ALSA capture, the GPIO line's events | |

## Time to first audio

| | median |
|---|---|
| baseline v1: onnx-asr int8, llama.cpp with the MTP drafter (QAT Q4_0), xn-ptts q8, each tuned, one after another, no tools (`results/baseline_v1/`, decision 0011) | 2732 ms |
| baseline v0: onnx-asr int8, llama.cpp Q4_K_M, xn-ptts, one after another (`results/baseline_v0.tsv`) | 2880 ms |
| pi5peak without tools, before speaking from the first words, the LLM starting only at the release (`results/baseline_v1/pi5peak_notools_nospec.tsv`) | 1409 ms |
| pi5peak without tools, before speaking from the first words, two runs (`results/baseline_v1/pi5peak_notools_1.tsv`, `_2`) | 1220 ms |
| the same build as below with `--incremental 0`, two runs (`results/incremental/inc0_r1.tsv`, `_r2`) | 1006 ms |
| pi5peak without tools, the LLM starting only at the release (`results/incremental/final_de_nospec.tsv`) | 715 ms |
| **pi5peak** without tools, two runs (`results/incremental/final_de_r1.tsv`, `_r2`) | **428 ms** (434, 421) |
| pi5peak with `--tools` (`results/incremental/final_de_tools.tsv`) | 504 ms |

15 German questions spoken in real time (`bench/audio`, made by `tools/render_questions.py`),
released 300 ms after the end of speech, one conversation, null sink (decision 0008). The
records 0001 to 0007 compare variants with the earlier questions, whose speech ended about
0.85 s before the release (there: 773 ms, and 503 ms for the rejected first-clause start of
decision 0004).

## Build, test, measure

```bash
make engines && make                                     # ../stt, ../llm, ../tts libraries and build/pi5peak
make test                                                # splitter, engines, package, web UI (needs the models)
./build/pi5peak bench bench/audio/q*.wav                 # the benchmark
python3 tools/long_run.py 200                            # memory and TTFA over 200 turns
```

## Layout

| path | what |
|---|---|
| `src/pipeline.{h,cpp}` | the turn logic, the TTS thread, the heard text |
| `src/sentences.{h,cpp}` | the streaming sentence splitter |
| `src/sink.{h,cpp}`, `src/alsa.{h,cpp}`, `src/gpio.{h,cpp}` | the null sink, ALSA playback and capture, the GPIO button (v2 uAPI) |
| `src/server.cpp`, `src/main.cpp` | `pi5peak serve` (the socket protocol, `docs/protocol.md`) and `pi5peak bench` |
| `python/pi5peak/` | the Python package |
| `webui/` | the web UI: a standard-library server and one page |
| `bench/`, `tools/`, `results/` | the benchmark questions (the audio in `bench/audio*/` was synthesized with the Phonon 40m models and is CC BY-NC 4.0, non-commercial use only; see NOTICE), the measurement scripts and their results |
| `docs/decisions/` | the decisions of this part |
