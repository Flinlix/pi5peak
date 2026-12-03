# The conversation and interruptions

## A turn

Hold the button and speak. While it is held, the speech is transcribed every 300 ms
(`partial` events), and the language model reads each transcript and drafts its answer. On
release, one last exact transcription (`final`), and the answer streams sentence by sentence
(`sentence` events). The first sentence is spoken from its first words on. A later one starts
the same way if the one before it has nearly played, and else once it is complete. A `turn` event closes the turn with its timings.

## Hands-free

With `mode` `"vad"` (or {meth}`~pi5peak.Pi5peak.set_mode` at run time; the web UI's
"Hands-free" switch) no button is needed: speech starts a turn, with the 300 ms before it, and a
pause of `vad_end_ms` (600 ms by default) ends it, as a release would. The pause adds to the wait
for the answer, but the model drafts on the transcript during it. While the answer plays, and
`vad_tail_ms` after it, the microphone is not listened to: without echo cancellation it would
hear the answer and take it for the user. A press (the button, {meth}`~pi5peak.Pi5peak.press`,
a tap in the web UI) still interrupts the answer at any moment and opens a turn, which the next
pause ends. `press` and `release` events with `source` `"vad"` mark the turns the VAD began and
ended; the voice activity detection is by energy (above -60 dBFS, and 10 dB above the room's noise
floor), so a loud room may start turns by itself, and very quiet speech may start none.

A turn also ends:

- when its transcript has stayed the same for `vad_unchanged_ms` of audio (by default `vad_end_ms`),
  although there still is sound (a steady noise). This can also end a turn while someone speaks
  slowly in a noisy room; a longer `vad_unchanged_ms` lets such a pause go on;
- 8 s after a press, if nobody has begun to speak (as `no_speech`);
- after 60 s of audio, which is all the transcriber takes;
- when the microphone fails (as `error`).

With `wake_word` (or {meth}`~pi5peak.Pi5peak.set_wake_word` at run time; the web UI's
settings), the hands-free mode answers only a question whose transcript has the word, anywhere
in it: "Jette, what time is it?" or "What time is it, Jette?". It matches whole words in any
capitals; several words ("hey Jette") must follow each other. Commas separate alternatives:
the transcriber decides how a name is spelled, so look at its transcripts and add the spellings
it gives (`"Jette, Yette"`). Everything else ends with the `stop` `"no_wake_word"`: no answer,
nothing in the conversation, and no drafting by the model. All speech is still transcribed on
the device, and its `partial`, `final` and `turn` events still carry the text. A turn that a
press began, or during which the button was pressed, needs no word, and in the push-to-talk
mode none is needed. Each question needs the word, also right after an answer.

## The system prompt and context

- `system_prompt` in the configuration starts the conversation;
  {meth}`~pi5peak.Pi5peak.new_conversation` starts a new one (the tools stay).
- {meth}`~pi5peak.Pi5peak.inject` adds a system message without an answer, between turns: what
  the assistant should know (the time, a sensor reading, what happened).
- The context holds 4096 tokens; above 3072 the oldest exchanges are dropped whole, the system
  prompt never. A conversation runs indefinitely in 2.6 GiB.

## Interrupting

A press at any moment stops the answer: playback drops at once, generation and synthesis stop
within one step, and listening starts with the 300 ms before the press. Only what the listener
heard of the answer stays in the model's context, followed by `cut_mark` (`" …"`, `""` for
none), so the model sees that it was interrupted. The `turn` event has `interrupted` true and, if the
reply had begun, the part that was heard in `heard`. Its `stop` says how the model's reply ended, so it is
`end` if the model had finished and only the playback was cut off.

## Tuning keys

| key | default | meaning |
|---|---|---|
| `max_reply_tokens` | `256` | the longest answer |
| `partial_ms` | `300` | a transcript while the button is held after this much new audio (`0`: none) |
| `partial_gap_ms` | `200` | and at least this long after the last one was computed, time for the model to draft on it (`0`: no such floor) |
| `speculate` | `true` | the model drafts its answer while the button is held |
| `trim_leading_silence` | `true` | the silence the speech model makes before the answer's first words (100 to 170 ms) is not played |
| `mode` | `"push_to_talk"` | `"vad"`: hands-free (above) |
| `vad_end_ms` | `600` | hands-free: the pause that ends a turn |
| `vad_unchanged_ms` | `0` (`vad_end_ms`) | hands-free: a turn also ends when its transcript has stayed the same this long, although there still is sound; longer lets a slow speaker's pause go on in a noisy room, shorter ends a noise sooner |
| `vad_start_ms` | `100` | hands-free: the speech that starts one |
| `vad_tail_ms` | `300` | hands-free: after the answer, the microphone is still not listened to this long |
| `wake_word` | `""` | hands-free: only questions with this word are answered (above; `""`: all) |
| `incremental_words` | `4` | the answer's first sentence is spoken once it has this many words (the last one may still be being written) and extended as the rest comes (`0`: once it is complete) |
| `start_lead_tokens` | `4` | and once their speech lasts as long as the model takes for this many more tokens at its speed in this turn (at most 24 bytes; `0`: always 24 bytes) |
| `preroll_ms` | `300` | audio before the press that belongs to the utterance |
| `cut_mark` | `" …"` | after the heard part of an interrupted answer |
| `mlock` | `false` | lock the weights in memory; needs a raised memlock limit (`ulimit -l`, or `LimitMEMLOCK=` in a systemd unit), without which the weights are not locked and no error says so |

The daemon checks the configuration before it loads anything: an unknown key (also inside
`playback`, `capture` and `button`), a value of the wrong type or out of range (for example
`preroll_ms` from 0 to 60000, `max_reply_tokens` from 1 to 3072) is refused with the key named, and
{meth}`~pi5peak.Pi5peak.open` raises that error.
