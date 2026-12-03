# Plan: a push-to-talk voice pipeline on the Pi 5, all C++

Approved by the owner on 2026-11-24.

This is the plan as approved, kept as written. What was built differs where measurement decided
otherwise, recorded in the decision records: the STT final is an exact re-encode, not chunked
streaming with a cache (stt decision 0001); the four repositories became one, and the pipeline
was renamed pi5peak; the benchmark is 15 German questions of one conversation (`bench/questions.txt`, decision 0001). How it is
built now: `README.md` and the documentation.

## Goal and metric

- **Headline: time to first audio (TTFA).** It is measured from the push-to-talk release
  (end of the user's question) until the first sample of the reply is audible: the time
  the first chunk is written to ALSA plus the device's reported delay. Every turn prints a
  breakdown: STT finalisation, LLM first token, rest of the first sentence, TTS first
  chunk, and other.
- **Interruption.** A press at any moment drops playback at once (ALSA drop), stops
  generation and synthesis within one step, and starts STT immediately with a short
  pre-roll. The engine knows from the playback position how much of the reply was heard,
  and the rest is cut from the LLM's context.
- **Secondary:** startup time, and the conversation running indefinitely with rolling
  eviction.

## Generality

The C++ side is a general voice-pipeline engine. It fixes no use case and no language.
Audio capture, playback and the push-to-talk button are in the engine, for the lowest
latency: a press silences the speaker directly, playback position is known exactly, and
first-audible time includes the device delay. **All of it is configured from Python.**
That covers the ALSA capture and playback devices, rate, channels and which capture
channel holds speech, and the button (GPIO chip, line, pull, debounce, active level),
or software push-to-talk from Python. As an alternative, Python may also stream PCM in
and take PCM out itself. Python supplies the system prompt, tools, injected context and
the use case. Sensors and the like stay in Python.

(Owner update 2026-11-24: audio I/O and button control may be in the engine, but they
are configured through Python.)

## Repos in ~/inference

| Repo | Content |
|---|---|
| `engines/llm/` | The Gemma 4 E2B engine (existing). It gains tool calling and context injection without a reply. |
| `engines/stt/` | parakeet-tdt-0.6b-v3: a C++ library and CLI, with its own benchmarks and reference checks. |
| `engines/tts/` | Phonon 40m DE (default voice Jette, any voice file): a C++ library and CLI, with its own benchmarks and reference checks. |
| `pipeline/` | The C++ daemon `pi5peak`. It runs all three engines in one process with one plan for the 4 cores, holds the turn logic and the socket protocol, the end-to-end benchmark, and the slim Python adapter (standard library only). |

The engines do not reference one another; only `pipeline/` uses them. (All four were separate
repositories until 2026-11-24 and are now one, each part in its directory.)

## How the latency is hidden

1. **While the button is held:**
   - STT produces partials by exact re-encodes of the audio so far (chunked streaming with
     cached context was measured far outside the quality floor: stt decision 0001), and
     computes the transcript at once when the speaker stops (energy VAD).
   - The LLM prefills each partial and speculates the first sentence, as it does today.
   - TTS pre-renders the first audio frames of that speculated sentence (removed 2026-11-27: with
     speech from the first words it cost more than it gained, pipeline decision 0016).
2. **On release:** STT encodes the whole utterance once (int8, ~150-250 ms for a 3-4 s
   question; stt decisions 0002-0003).
   - If the final matches the last partial, the reply and its first audio are already
     there.
   - Otherwise the LLM answers, with the stale speculation as drafts, and TTS starts on
     the first sentence.
3. **Sentence by sentence:** TTS streams 80 ms frames, and playback starts after the
   first frame plus a small buffer that never runs dry. The cores are split between LLM
   decode (bandwidth-bound) and TTS (compute-bound), chosen from co-run measurements.
   Starting TTS at the first comma is an experiment, kept only if it sounds right.

## Engines

- **STT:**
  - Implementation: mel frontend, FastConformer encoder, TDT decoder, and chunked
    streaming with cache.
  - Reference: NeMo at fp32. Baselines: onnx-asr int8 and sherpa-onnx.
  - Quality: word error rate on FLEURS (German and English). Chunking is valid. The
    chunk and context sizes are chosen by measured word error rate against offline,
    within about 0.2 points absolute. fp16 or int8 is used only where the test-set
    transcripts are word-for-word identical to fp32; an int8 encoder is allowed as in the
    reference pipeline (owner, 2026-11-24): its WER must be no worse than onnx-asr int8.
- **TTS:**
  - Implementation: flow LM with the LSD flow head, Mimi decoder, unigram tokenizer, and
    a port of the German normaliser.
  - Caching: the voice prompt is primed once and cached.
  - Reference: xn-ptts, built in `engines/tts/third_party`.
  - Quality: comparison with the reference on fixed noise, an ASR round trip, and
    listening checks by the owner.
- **LLM:** see `engines/llm/`. It is already at the DRAM roofline. What it gains is tools and
  injection.

## Tools and injection

Tools follow llama-cpp-conversation:

- **Declaration:** tools are declared at `begin` in the system turn, so they are part of
  the KV snapshot. The model calls them in Gemma 4's native call format.
- **Policies:**
  - `refuse`: the default.
  - `withhold`: the token that opens a call is never drawn.
  - `yield`: each call goes to the adapter, which returns the result.
  - `registry`: the adapter runs the call itself, under `max_calls`.
- **Results and failures:** results go into the cache, and every failure is told to the
  model.
- **What reaches TTS:** the text before a call is spoken while the tool runs. A call
  never reaches TTS.
- **Injection:** `inject` adds a system message to the conversation without generating a
  reply.

## Benchmarks

- **End to end:** a fixed scripted conversation of about 15 German and English questions,
  stored as audio rendered in a different voice and played into the pipeline in real
  time. Real recordings follow once a microphone is attached.
- **Baseline v0:** onnx-asr, then llama.cpp, then xn-ptts, run one after another.
- **Per engine:**
  - STT: release to final, and word error rate.
  - TTS: text to first audio, and real-time factor.

## Order of work

0. Repos, `AGENTS.md` files, setup scripts, references and baselines, test data.
1. TTS engine: correct first, then fast at first audio.
2. STT engine: correct first, then chunked streaming.
3. Pipeline: one process, the core plan, interruption, pre-rendered first audio (later removed,
   decision 0016), tools
   and injection, the adapter.
4. Iterate end to end on TTFA.

## Working style

- **The loop:** an autonomous loop of research, compare, implement, measure, keep or drop,
  and repeat. All decisions are mine.
- **Git:** commit progress (one repository; the message names the part), with no Claude attribution, and revert what does
  not pay off. Be explorative, and use Pi-specific NEON.
- **Decisions:** each decision gets a record in that part's `docs/decisions/`, with the
  measurement, in the same commit as the code.
- **Rules:** the adopted llama-cpp-conversation rules apply wherever they fit:
  - process as little as possible;
  - work ahead;
  - stream as soon as nothing can change;
  - cancel within one step;
  - refuse with a cause;
  - every loop ends.
- **Measurement:** CPU governor `performance`, one benchmark at a time, and results kept
  in `results/`.
- **Constraints:** no overclocking. The quality floors are given above; since 2026-11-30
  (owner) no change may add errors over the current build in any part, so the 0.2 points
  above are no allowance for changes any more (decision 0035). For the spoken audio the
  owner's blind listening decides, over the errors of the replies transcribed again
  (decision 0036). Setup is
  reproducible by script.
- **Agents:** independent review and research agents at milestones.
- **Asking the owner:** only for hardware, permissions and listening checks.
