# Events

{meth}`~pi5peak.Pi5peak.on` calls a function for each event of a type (`"*"` for all), on the
adapter's reader thread, one event after the other: a handler that takes long belongs on a
thread of its own. Each event is a dict with its `type`. A handler that raises is logged (to
stderr, or to the `log` function given to {class}`~pi5peak.Pi5peak`), and the others still run.

| type | fields | when |
|---|---|---|
| `ready` | `load_ms` | the engines are loaded |
| `press`, `release` | `source` | the GPIO button changed (`button`), or hands-free the VAD began or ended a turn (`vad`) |
| `mode` | `mode` | the mode changed ({meth}`~pi5peak.Pi5peak.set_mode`) |
| `partial` | `text` | a transcript while the button is held |
| `final` | `text` | the user's utterance |
| `sentence` | `text` | a sentence of the answer goes to speech synthesis |
| `tool_call` | `id`, `name`, `arguments` | the model called a tool (under `yield`, answer it with {meth}`~pi5peak.Pi5peak.tool_result`) |
| `voice` | `voice`, `name`, `language` | the voice changed (`language`: the one it speaks now) |
| `wake_word` | `wake_word` | the wake word in use (after {meth}`~pi5peak.Pi5peak.set_wake_word`) |
| `audio_out` | `rate`, `pcm` | answer audio (base64 16-bit mono), when no `playback` is configured |
| `turn` | see below | a turn ended |
| `error` | `message`, `request` | a request failed, with its cause; `request` names the message it answers (`config`, `voice`, ...) and is absent for a failure while running, such as a sound device (before `ready`: `open()` raises it) |

The `turn` event: `turn` (its number since the daemon started, from 1), `transcript`, `reply`,
`heard` (what was heard of an interrupted reply), `interrupted` (a press ended the turn, also if only its
playback was left), `stop` (how the reply ended: `end`, `interrupted`, `token_limit`, `no_speech`, `no_wake_word`, `error` after a failure that an `error` event named, ...), `tool_calls`,
`audio_s`, `partials`, `spec_tokens` (answer tokens ready at the release),
`incremental_words` (the words of the first sentence its speech began on, a last one still being
written included; `0` if it began once the sentence was complete), `silence_trimmed_ms` (the silence before the first words that was
not played),
`underruns` (times the playback ran dry), and `ms_from_release` with `stt`, `first_text`,
`first_sentence`, `tts_first`, `audible` (the first audio) and `done`. Hands-free, the release
comes `speech_end_ms` after the speech ended (the pause that ends a turn), so the answer begins
`speech_end_ms` plus `audible` after the last word; `-1` for a release.
