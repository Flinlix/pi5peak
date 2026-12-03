# pi5peak: the push-to-talk voice pipeline (STT -> LLM -> TTS) for the Raspberry Pi 5

One C++ process links the three engines (`../engines/stt`, `../engines/llm`, `../engines/tts`, each its own library),
owns the audio devices and the push-to-talk button, and plans the 4 cores. A slim Python
adapter (standard library only) configures it and receives its events over a socket.
The full plan, as approved by the owner, is `../docs/history/plan.md`.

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

1. **The engines stay independent.** They do not reference one another (what they share is the
   library `../engines/common`); only `pipeline/` depends on them, as libraries with their own
   public headers.
   Checked by: no automatic test.
2. **Process as little as possible after release.** Everything that can be done while
   the user speaks is done then: STT chunks, LLM partial prefill and speculation. (TTS
   pre-rendering of the speculated first sentence was done too until it cost more than it
   gained: decision 0016.)
   Checked by: no automatic test (measured, `results/`).
3. **Stream every chunk as soon as nothing can change it.**
   Checked by: no automatic test.
4. **What cannot be done is refused with its cause. Every loop ends.**
   Checked by: `tests/wake_word_test.py`, `tests/webui_test.py` (a wake word without a letter, a voice given as a path and the web UI's access; not that every loop ends).
5. **Decisions are recorded** in `docs/decisions/` with the measurement behind them.
   Checked by: no automatic test.
6. **Measuring:** a fixed spoken benchmark conversation is fed in real time, one
   benchmark at a time, with the governor set to `performance`. Results go in `results/`.
   Checked by: no automatic test.
7. **Commits** carry no Claude attribution.
   Checked by: no automatic test.

