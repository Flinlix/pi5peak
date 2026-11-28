# The conversation and interruptions

## A turn

Hold the button and speak. While it is held, the speech is transcribed every 500 ms
(`partial` events), the language model reads each transcript and drafts its answer, and the
first sentence of the draft is synthesized. 200 ms after the speech ends, the transcript is
computed at once. On release, one last exact transcription (`final`) and the answer streams
sentence by sentence (`sentence` events), each sentence spoken as soon as it is complete. A
`turn` event closes the turn with its timings.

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
none), so the model sees that it was interrupted. The `turn` event reports `interrupted` and
`heard`.

## Tuning keys

| key | default | meaning |
|---|---|---|
| `max_reply_tokens` | `256` | the longest answer |
| `partial_ms` | `300` | a transcript while the button is held after this much new audio (`0`: none) |
| `partial_gap_ms` | `200` | and at least this long after the last one was computed, time for the model to draft on it (`0`: no such floor) |
| `speculate` | `true` | the model drafts its answer while the button is held |
| `trim_leading_silence` | `true` | the silence the speech model makes before the answer's first words (100 to 170 ms) is not played |
| `incremental_words` | `4` | the answer's first sentence is spoken once it has this many words and extended as the rest comes (`0`: once it is complete) |
| `start_lead_tokens` | `4` | and once their speech lasts as long as the model takes for this many more tokens at its speed in this turn (at most 24 bytes; `0`: always 24 bytes) |
| `preroll_ms` | `300` | audio before the press that belongs to the utterance |
| `cut_mark` | `" …"` | after the heard part of an interrupted answer |
| `mlock` | `false` | lock the weights in memory; needs a raised memlock limit (`ulimit -l`, or `LimitMEMLOCK=` in a systemd unit), without which the weights are not locked and no error says so |

The daemon checks the configuration before it loads anything: an unknown key (also inside
`playback`, `capture` and `button`), a value of the wrong type or out of range (for example
`preroll_ms` from 0 to 60000, `max_reply_tokens` from 1 to 3072) is refused with the key named, and
{meth}`~pi5peak.Pi5peak.open` raises that error.
