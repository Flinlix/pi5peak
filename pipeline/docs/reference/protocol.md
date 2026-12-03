# pi5peak socket protocol

`pi5peak serve --socket PATH` listens on a Unix socket for one client (the adapter, the
package `python/pi5peak`, which starts one daemon for each `Pi5peak` object). Once the client
connects, the socket file is removed, so a second client is refused. A socket file already at
`PATH` (left by an earlier daemon) is replaced; any other file there is not removed, and the
daemon refuses to start. The daemon ends when this connection closes: after a `shutdown`
message, when the client goes away or crashes, or when it takes none of the daemon's events
for 30 s (its full socket would hold up the button and the microphone). Each message is one JSON object per line,
UTF-8.

## Adapter -> daemon

| message | meaning |
|---|---|
| `{"type": "config", ...}` | first message: loads the engines, then `ready` |
| `{"type": "press"}` / `{"type": "release"}` | software push-to-talk (hands-free: a press interrupts and opens a turn, a release is ignored, unless the microphone has failed) |
| `{"type": "mode", "mode": M}` | `push_to_talk` or `vad` (hands-free), at once; a `mode` event confirms it. To `push_to_talk`, an open hands-free turn ends (a `release` event) |
| `{"type": "wake_word", "wake_word": W}` | as the config key `wake_word`, at once; a `wake_word` event confirms it |
| `{"type": "audio", "pcm": B64}` | 16 kHz mono s16le, when no capture device is configured (at most 60 s are kept for one press, see below) |
| `{"type": "inject", "text": T}` | a system message for the model, no reply (between turns) |
| `{"type": "begin", "system_prompt": T, "tools": [...]}` | a new conversation |
| `{"type": "voice", "voice": PATH, "language": L}` | switch the TTS voice (a catalog `.safetensors`) before the next sentence; `language` (optional: the current one) is the voice's language, `de`, `en`, `fr`, `es` or `pt`: another one loads its model first (refused at once when it has no model in `tts_models`) |
| `{"type": "tool_result", "id": ID, "result": R}` | the result of a `tool_call` (text, or JSON; an object with `error` is a failure); the first answer counts; one for a call that ended without it (`not_run` after a press, `tool_timeout`) is dropped quietly (under `registry` the function finishes and its result comes late), and one for an unknown id or a call answered already is dropped with an `error` |
| `{"type": "shutdown"}` | end the daemon (closing the connection does the same) |

Config keys (all optional; `null` counts as absent; paths are relative to the daemon's working
folder, `pipeline/` when the Python package starts it): `stt_model` (default `../engines/stt/models/nemo`),
`llm_model` (default `../engines/llm/models/gemma4-e2b.g4w`), `tts_models` (the
folder with one Phonon checkpoint per language, `<tts_models>/<language>`; default
`../engines/tts/models`), `voice` (default `../engines/tts/models/voices/4Mn9VfG2wsLLEzi5.safetensors`, Jette),
`language` (the voice's: `de` by default, `en`, `fr`, `es`, `pt`; its
model and its text normalization), `tts_normalize` (`auto`: as `language`, or `none`), `system_prompt`, `tools` (specs: name, description,
parameters JSON schema), `tool_policy` (`refuse`, `withhold`, `yield`, `registry`; default
`refuse`, so a call of a declared tool is refused unless another policy is given; the Python
package sends `registry` unless told otherwise),
`max_calls` (tool calls per reply, default 10; under `yield` the daemon answers a call past it
with the failure `tool_limit_reached` itself, without a `tool_call` event), `tool_timeout_s`
(above 0, default 60), `max_reply_tokens` (1 to 3072: the reply's room is kept free in the
4096-token context, next to the system prompt and the question), `cut_mark` (after the heard part of an
interrupted reply in the context; default `" …"`, `""` for none), `partial_ms` (default 300),
`partial_gap_ms` (default 200),
`speculate`, `incremental_words` (default 4, `0`: off), `start_lead_tokens` (default 4, 0 to 100,
`0`: the start waits for 24 bytes), `trim_leading_silence` (default true), `preroll_ms`
(0 to 60000), `mode` (`push_to_talk`, the default, or `vad`: hands-free), `vad_end_ms` (the
silence that ends a hands-free turn, default 600, 100 to 10000), `vad_unchanged_ms` (a hands-free
turn also ends when its transcript has stayed the same this long, although sound goes on;
default 0: `vad_end_ms`, else 100 to 60000), `vad_start_ms` (the speech that
starts one, default 100, 20 to 2000), `vad_tail_ms` (how long after a reply the microphone is
still not listened to, default 300, 0 to 10000), `wake_word` (a hands-free turn that speech began
is answered only if its transcript has this word, or these words in a row; commas separate
alternatives; default `""`: every turn; its `turn` event otherwise has the `stop`
`no_wake_word`), `nice` (the pipeline's threads, default -10,
-20 to 19; 0 leaves it), `tts_rt_priority` (the speech's threads at SCHED_RR, default 10, 0 to
99; 0: off; both need a limit, see the guide's performance page, and without it the daemon says
so on stderr), `mlock`, and the devices:

- `playback`: `{"device", "channels", "period_ms", "periods"}`; absent: the reply's audio
  comes as `audio_out` events.
- `capture`: `{"device", "channels", "speech_channel", "period_ms"}` (16 kHz; a plug device
  converts; `speech_channel` below `channels`); absent: the adapter sends `audio`.
- `button`: `{"chip", "line", "active_low", "bias", "debounce_ms"}` (`bias`: `pull-up`,
  `pull-down`, `disabled` or `as-is`); absent: software push-to-talk.

A config is checked before a device opens or a model loads: an unknown key (also inside
`playback`, `capture` and `button`), a value of the wrong type or out of range is refused with
an `error` that names the key, e.g. `config: unknown key "systme_prompt"`,
`config: max_reply_tokens must be an integer`, `config: preroll_ms must be 0..60000, not -1` or
`config: capture.speech_channel must be below channels (1), not 1`. The other messages are
checked the same way (an unknown key, e.g. `begin: unknown key "system_promt"`, is refused),
except `shutdown`, which is never refused.
The devices open before the engines load. A config that fails for any cause (also a model or device
that does not open) gets an `error` with `"request": "config"` and no `ready`, and leaves
nothing behind: a corrected config may follow on the same connection.

## Daemon -> adapter

| event | meaning |
|---|---|
| `ready` (`load_ms`) | engines loaded |
| `press` / `release` (`source: button` or `vad`) | the GPIO button changed, or hands-free the VAD began or ended a turn |
| `mode` (`mode`) | the mode now in use (after a `mode` message) |
| `wake_word` (`wake_word`) | the wake word now in use (after a `wake_word` message) |
| `partial` (`text`) | transcript while the button is held |
| `final` (`text`) | the user's utterance |
| `sentence` (`text`) | a reply sentence going to TTS |
| `tool_call` (`id`, `name`, `arguments`) | run the tool, answer with `tool_result` (policies `registry` and `yield` alike; a press answers it `not_run`, no result within `tool_timeout_s` answers it `tool_timeout`) |
| `audio_out` (`rate`, `pcm` B64 s16le mono) | reply audio, when no playback device is configured |
| `turn` (`turn`: its number since the daemon started, from 1; `transcript`, `reply`, `heard`, `interrupted`, `stop`, `ms_from_release`: stt, first_text, first_sentence, tts_first, audible, done; `audio_s`, `partials`, `spec_tokens`, `incremental_words`, `silence_trimmed_ms`, `tool_calls`, `underruns`, `speech_end_ms`: hands-free, the silence after the speech before the release, -1 for a release) | a turn ended |
| `voice` (`voice`, `language`) | the voice now in use and its language (after a `voice` message) |
| `error` (`message`, `request`) | something failed, with its cause; `request` (the type of the message that failed, e.g. `config`) is there when the error answers a message, and absent for an error of the running pipeline (STT, TTS, a device) |

One utterance is at most 60 s, the speech recognizer's limit, the pre-roll included: audio of
a press past it is dropped, one `error` (`stt: the utterance is longer than the transcriber's
60 s: ...`) says so, and the release answers the first 60 s (`audio_s` 60). A button held for
longer, or stuck, grows neither the memory nor the work.

`underruns` counts the times the reply's playback ran dry during the turn and then went on
(goal 3: never run dry): for a `playback` device, a period that had to be filled up with
silence before more of the reply came; without one, the same from the real-time estimate.

A playback or capture device that fails in a way ALSA does not recover from (e.g. an unplugged
USB device) sends one `error` and stops: playback refuses the rest, so turns still end.
