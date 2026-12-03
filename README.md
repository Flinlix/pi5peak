# pi5peak: a push-to-talk voice assistant on custom C++ engines for the Raspberry Pi 5

[![checks](https://github.com/Flinlix/pi5peak/actions/workflows/checks.yml/badge.svg)](https://github.com/Flinlix/pi5peak/actions/workflows/checks.yml)

<!-- start: lead -->
A voice assistant that runs **entirely on a Raspberry Pi 5, in 2.6 GiB, so a 4 GB Pi is enough**,
and speaks German, English, French, Spanish and Portuguese, each with a native speech model.
Speech recognition (parakeet-tdt-0.6b-v3), the language model (Gemma 4 E2B) and speech synthesis
(Phonon, one model per language: 31M for English, 40m for the others) are engines written in C++ for the Pi 5's Cortex-A76 and run
in one process that owns the microphone, the loudspeaker and the button and plans the four cores
between them. It starts to speak **about 0.24 s after the push-to-talk button is released**
(median on the benchmark), 12 times sooner than the same models in their reference runtimes,
each tuned, run one after another: its speech starts on the first words of the answer and goes
on as the language model writes the rest. Python configures it and adds what is particular to a
use case: the system prompt, the tools, the devices and the voice.

While the button is held, everything that can be done is done: the speech is transcribed as it
comes, and the model reads each transcript and drafts its answer. After the release the answer is spoken from its first words on, and each
sentence grows as the model writes it, in one utterance without a seam. A press at any moment stops the answer at once and listens again; what
the listener did not hear of the answer is cut from the model's context.
<!-- end: lead -->

The [documentation](https://flinlix.github.io/pi5peak/) has the install guide, a guide per task
and the API reference. The reasons behind each design choice are in the decision records of
each part (`*/docs/decisions/`).

## Why

<!-- start: why -->
A voice assistant feels slow when it waits for each stage to finish before the next begins.
Run one after another on the Pi, each tuned and with the whole CPU (onnx-asr, llama.cpp with
Gemma 4's own drafter, xn-ptts), the same question waits 2.9 s for the first words. pi5peak
overlaps the stages, speaks before a sentence is complete and does the work before the button is
released, with engines written for this one machine:

| | median time to speech | to the first audio sample |
|---|---|---|
| the same models in their reference runtimes, each tuned, one after another: onnx-asr int8, llama.cpp with the MTP drafter (the same QAT Q4_0 weights, prompt cache), xn-ptts q8 | 2872 ms | 2732 ms |
| the same untuned (llama.cpp Q4_K_M without a drafter) | | 2880 ms |
| pi5peak with its language model starting only at the release | 604 ms | 534 ms |
| **pi5peak** (five runs: 226 to 278 ms) | **239 ms** | 197 ms |
| pi5peak with the benchmark's tools | 305 ms | 205 ms |

15 German questions of one conversation, spoken in real time and released 300 ms after the end
of speech, the same prompt for all, on an 8 GB Pi 5 (`pipeline/results/`, pipeline decisions
0008, 0011, 0014 to 0016, 0030 and 0036; on 4 GB the first audio comes about 0.3 s later, decision 0007).
Time to speech is when the voice is heard: the speech model begins every utterance with 120 to
200 ms of silence (the reference runtime too), of which pi5peak plays the last 30 ms (decision 0015). The
engines give the most (2.7 s to 1.4 s to the first sample with each stage waiting for the one
before, decision 0011), above all the language model: about 130 ms per token in llama.cpp with
its drafter on these answers, 60 to 70 ms in pi5peak's. Speaking from the first words of the
answer instead of its first complete sentence gives the next most (1.0 s to 0.43 s, decision
0014), and the work while the button is held the rest.

![The time from the release to the first audio sample, per step from 25 to 30 November 2026, against the reference runtimes at 2732 ms](docs/images/ttfa_progress.png)

The time to the first audio sample on the same benchmark, step by step over the project: each dot
is one run's median (the performance guide has the steps).

While the button is held, the assistant transcribes the question so far and the language model
starts to answer it (a speculative reply). At the release the final transcript decides: if it is
the same text, the reply is kept and goes on from the words drafted so far; if the user said
something else, the reply is dropped and the model answers the whole question. Either way the
speech starts once the reply has its first four words, the last of which may still be being
written (and about a second of speech; the open word itself is spoken only once it is complete,
pipeline decision 0036): the
speech model's state follows the text as it grows, exactly, so the sentence sounds as one spoken
whole (pipeline decision 0014, tts decision 0005); a later sentence starts the same way if the
one before it has nearly played.

Quality is kept, not traded:

- **Speech recognition** gets 5.22 % word errors in German and 5.48 % in English on FLEURS
  (onnx-asr int8: 7.20 % and 7.40 %), and gives the transcript of a 4 s question 252 to 265 ms
  after the release (onnx-asr int8: 435 to 503 ms; measured on 24 November 2026).
- **The language model** is Gemma 4 E2B as Google quantized it (QAT Q4_0). Its own MTP drafter
  guesses the next tokens and the model checks them in one step (speculative decoding), so the
  reply is the one the model alone gives, only sooner.
- **Speech synthesis** prepares the text exactly as Phonon's reference runtime does
  (normalization, tokens, chunks) and starts a sentence's audio in 32 ms on four cores (the
  reference runtime: 115 ms), then streams it chunk by chunk. Started on a sentence's first words
  and extended as the rest comes, it sounds the same as the whole sentence (a blind listening
  test of seven pairs).
- **Memory** stays at 2.6 GiB over a 200-turn conversation with interruptions (a peak of 2641 MiB;
  one of its turns called a tool).
<!-- end: why -->

## Install

<!-- start: install -->
On a Raspberry Pi 5 with 4 GB or more, Raspberry Pi OS (Debian trixie, 64-bit) and about 14 GB
of free disk:

1. Accept the terms of the speech synthesis models, one per language, on
   https://huggingface.co/gradium/phonon-40m-de, [-fr](https://huggingface.co/gradium/phonon-40m-fr),
   [-es](https://huggingface.co/gradium/phonon-40m-es) and [-pt](https://huggingface.co/gradium/phonon-40m-pt)
   (or only German and those you pass to `./install.sh --languages`), and create a read token on
   https://huggingface.co/settings/tokens. These models are CC BY-NC 4.0: the assistant may be
   used non-commercially only while it speaks with them. English is
   [Phonon 31M](https://huggingface.co/gradium/phonon-31m-en) (Apache 2.0), which is not gated.
2. Get the repository and run the installer:

```bash
git clone https://github.com/Flinlix/pi5peak.git ~/pi5peak
cd ~/pi5peak
./install.sh                    # asks for the token (or: HF_TOKEN=... ./install.sh)
```

The installer installs the packages, sets the CPU governor to `performance` at boot (no
overclocking), adds the user to the `audio` and `gpio` groups, downloads the models (a speech
model for each of the five languages) and all 102 voices, builds the engines, converts the weights, installs the Python package into `.venv` and
checks one spoken question end to end: about 4 minutes plus the downloads. Running it again skips
what is already in place. `--webui-service` also runs the [web UI](https://flinlix.github.io/pi5peak/guide/webui/) as a service,
`--dev` adds the development tools that `make test` needs, and `./install.sh --help` lists every option.
<!-- end: install -->

## Quick start

<!-- start: quick-start -->
```python
import time
from pi5peak import Pi5peak

assistant = Pi5peak({
    "system_prompt": "Du bist ein freundlicher Sprachassistent. Antworte auf Deutsch.",
    "voice": "Jette",                                        # any of the 102 catalog voices, in five languages
    "playback": {"device": "plughw:CARD=ArrayUAC10,DEV=0"},  # ALSA names: aplay -L
    "capture": {"device": "plughw:CARD=ArrayUAC10,DEV=0", "channels": 6, "speech_channel": 0},
    "button": {"chip": "/dev/gpiochip0", "line": 17},        # a button from GPIO17 to ground
})

@assistant.tool
def get_time() -> str:
    "Gibt die aktuelle Uhrzeit zurück."
    return time.strftime("%H:%M")

assistant.on("final", lambda e: print("you:", e["text"]))
assistant.on("sentence", lambda e: print("  ->", e["text"]))

with assistant:          # starts the engines (about 1 s; about 23 s after a reboot)
    assistant.wait()     # hold the button, speak, let go
```

A voice speaks its own language with that language's model: `assistant.set_voice("Zoey")`
switches to US English between two sentences. The language of the answer is the language model's,
as the system prompt and the question make it: for an English assistant, write the system prompt
in English.

Run it in the environment the installer made (`source .venv/bin/activate`). Without
`playback`, `capture` or `button`, the program itself is the device: it sends audio with
`send_audio()`, presses with `press()` and `release()`, and receives the answer's audio as
`audio_out` events. [`examples/`](https://github.com/Flinlix/pi5peak/tree/main/examples) has runnable scripts: on the device, without
devices, with tools, and switching voices.
<!-- end: quick-start -->

## Web UI

`python3 pipeline/webui/server.py --tls` serves a page on `https://<pi>:8080` where the browser
is the microphone, the push-to-talk button (hold it or the space bar) and the loudspeaker; the
assistant behind it is the same. The page shows the conversation as it is spoken, switches
between all installed voices and shows each answer's timings. A browser allows the microphone only on
https or on localhost; the certificate is self-signed, so the browser asks once. Served to the
network (`--tls`), it asks for an access key: open the address the server prints
(`https://<pi>:8080/?key=...`). Whoever has the key hears the conversation and can talk, so
share it only on a trusted network.

## Hardware

- **Raspberry Pi 5** with 4 GB or more. The engines are written for its Cortex-A76 (NEON and
  dot-product instructions); other boards are not supported. With 8 GB or more the times above
  hold (measured on 8 GB); on 4 GB everything runs, and the first audio comes about 0.3 s later
  (measured on 25 November 2026 on an 8 GB Pi with the free memory of a 4 GB one, as parts of the
  language model are read from the SD card during a reply; pipeline decisions 0007 and 0017).
- **Audio:** any ALSA capture and playback device; measured with the ReSpeaker 4-mic USB array.
- **Button:** any GPIO line (chip, line, pull, debounce, active level), or software push-to-talk.

## How it is built

| part | what it is |
|---|---|
| `engines/stt/` | parakeet-tdt-0.6b-v3 in C++: exact re-encodes of the growing utterance, int8 encoder |
| `engines/llm/` | Gemma 4 E2B in C++: KV cache kept across turns, partial prefill while the user speaks, replies drafted to the partial question while the user speaks, MTP speculative decoding, tool calls as in llama-cpp-conversation |
| `engines/tts/` | Phonon 40m and 31M in C++: one model per language (de, en, fr, es, pt), chunk-by-chunk synthesis, 102 voices, each language's text normalization exactly as the reference runtime's |
| `engines/common/` | what the engines share: a file written whole or not at all, a pinned thread pool (stt and tts), JSON |
| `pipeline/` | the daemon `pi5peak` that joins them, the socket protocol, the Python package, the web UI and the end-to-end benchmark |

The engines are independent libraries (sharing only `engines/common/`); only `pipeline/` uses them. `make` builds everything,
`make test` runs the static checks and every test that needs only the models (after
`./install.sh --dev`, about 8 minutes); the comparisons with the reference runtimes need each
engine's `research/setup-reference.sh`.

## Documentation

- [Install](https://flinlix.github.io/pi5peak/install/)
- Guides: [devices and the button](https://flinlix.github.io/pi5peak/guide/devices/),
  [the conversation and interruptions](https://flinlix.github.io/pi5peak/guide/conversation/),
  [tools](https://flinlix.github.io/pi5peak/guide/tools/),
  [voices](https://flinlix.github.io/pi5peak/guide/voices/),
  [events](https://flinlix.github.io/pi5peak/guide/events/),
  [the web UI](https://flinlix.github.io/pi5peak/guide/webui/),
  [performance](https://flinlix.github.io/pi5peak/guide/performance/),
  [limitations and troubleshooting](https://flinlix.github.io/pi5peak/guide/troubleshooting/),
  [development](https://flinlix.github.io/pi5peak/guide/development/)
- [API reference](https://flinlix.github.io/pi5peak/reference/) and the
  [socket protocol](https://flinlix.github.io/pi5peak/protocol/)
- [Decision records](https://flinlix.github.io/pi5peak/decisions/)

## License

<!-- start: license -->
The code is licensed under the [Apache License 2.0](https://github.com/Flinlix/pi5peak/blob/main/LICENSE), developed at LMU Munich; see
[NOTICE](https://github.com/Flinlix/pi5peak/blob/main/NOTICE) for the attribution and the third-party material, which keeps its own
licenses. The models are downloaded under their own licenses: parakeet CC BY 4.0, Gemma 4
Apache 2.0, the Phonon voices and Phonon 31M (English) Apache 2.0, and the four Phonon 40m models
(de, fr, es, pt) **CC BY-NC 4.0, which allows non-commercial use only**. The benchmark audio in
`pipeline/bench/audio*/` was synthesized with the 40m models (English too) and is CC BY-NC 4.0 as
well. If you use this
work, please cite it ([CITATION.cff](https://github.com/Flinlix/pi5peak/blob/main/CITATION.cff)).
<!-- end: license -->
