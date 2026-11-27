# pi5peak: the push-to-talk voice pipeline (STT -> LLM -> TTS) for the Raspberry Pi 5

One C++ process links the three engines (`../stt`, `../llm`, `../tts`, each its own library),
owns the audio devices and the push-to-talk button, and plans the 4 cores. A slim Python
adapter (standard library only) configures it and receives its events over a socket.
The full plan, as approved by the owner, is `docs/plan.md`.

## Goals (in priority order)

1. **Time to first audio (TTFA):** from push-to-talk release until the first sample of
   the reply is audible (ALSA write time plus the device delay). Every turn reports the
   breakdown: STT final, LLM first token, rest of the first sentence, TTS first chunk,
   and other.
2. **Interruption:** a press at any moment drops playback at once, stops generation and
   synthesis within one step, and starts recording (with pre-roll). The part of the reply
   that was not heard is cut from the LLM's context.
3. **Never run dry:** once speech starts, playback never underruns while the LLM keeps
   generating.
4. **Startup**, and a conversation that runs indefinitely (rolling eviction in the LLM).

## Generality (owner's decisions, 2026-11-24)

- **No fixed use case, language, sensors or devices.** Everything specific is
  configured from Python: ALSA capture and playback devices, channels, the speech channel
  (16 kHz in, 24 kHz out; a `plughw` device converts); the button (GPIO chip, line, pull, debounce, active level) or software
  push-to-talk; the system prompt, tools, injected context, and the voice.
- **Tools work as in llama-cpp-conversation:**
  - declared at `begin`;
  - policies `refuse`, `withhold`, `yield` and `registry`;
  - results go into the cache;
  - failures are told to the model.
  Text before a call is spoken; a call is never spoken.
- **Everything is C++** except the Python adapter.

## Rules

- **The engines stay independent.** They do not reference one another; only `pipeline/`
  depends on them, as libraries with their own public headers.
- **Process as little as possible after release.** Everything that can be done while
  the user speaks is done then: STT chunks, LLM partial prefill and speculation. (TTS
  pre-rendering of the speculated first sentence was done too until it cost more than it
  gained: decision 0016.)
- **Stream every chunk as soon as nothing can change it.**
- **What cannot be done is refused with its cause. Every loop ends.**
- **Decisions are recorded** in `docs/decisions/` with the measurement behind them.
- **Measuring:** a fixed spoken benchmark conversation is fed in real time, one
  benchmark at a time, with the governor set to `performance`. Results go in `results/`.
- **Commits** carry no Claude attribution.
