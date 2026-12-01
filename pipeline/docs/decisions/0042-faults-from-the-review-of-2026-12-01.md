# 0042: Faults found by the review of 2026-12-01, and their fixes

Date: 2026-12-01. Status: accepted (the owner's decision).

Eight reviewers read the whole project, each with a part of it: the three engines, the daemon's
behaviour, threads and locks, the Python package and the web UI, tests and installation, and
the documentation against the code. Each finding was checked again before it was fixed. Where it could be
done safely, a fix has a test that fails without it. Transcripts, normal replies and the
speech stay the same.

## Hands-free turns
`tests/handsfree_turns_test.py` shows these with the real engines. With the code before, the first
five fail (the 0.6 s in two cases); with the fixes all its cases pass.
- **A press without speech ended its turn after 0.6 s, not 8 s** (decision 0031): the same empty
  transcript over `vad_end_ms` counted as the end of the speech. With a wake word set, the question
  after such a press needed the word. The rule counts only once there is speech. After
  a press that needs `vad_start_ms` of it, as to begin a turn, so that the sound of the tap is none.
- **A press in an open turn forgot the speech heard in it.** With partials the fault above hid this;
  without them (`partial_ms` 0) the turn ended 7.9 s after the press. The turn now goes on as it was.
- **A switch to hands-free in a gap between two words could end the turn:** the silence before the
  last switch counted. "Was ist die Hauptstadt von Australien?" became "Was ist die Hauptschätzung?".
- **A turn past the transcriber's 60 s ended only at a pause** (with a radio on, maybe never). It ends
  at the 60 s now, with a `speech_end_ms` of 0.
- **Blocks of audio longer than the pre-roll lost the beginning of the speech in them** ("Hauptstadt
  von Australien." in blocks of 1 s). Blocks over 80 ms are taken in parts of 80 ms. The web UI's
  blocks are 80 ms, so nothing changes for them.
- **A microphone that failed in a turn left it open** (`tests/failure_test.py`). The turn ends at once. Later
  ones, begun by a press, end at its release.

## Turns
- **A final transcript that failed** ended the turn as `no_speech`, although its `error` event had
  come; its `stop` is `error` now (`tests/failure_test.py`). A press before the reply begins gives
  `interrupted` as the `stop` and now also as true.
- **After a reply that failed**, the `turn` event has the times, the underruns and, if a press
  interrupted its speech, the heard text, as after any other.
- **Text before a tool call** without a full stop was said only after the tool had returned. It is said
  before the tool runs (by reading only: the model cannot be made to write such a text).
- **A `tool_timeout_s` above 9.2e9 s** overflowed and could end at once; it counts as 1e9 s.
- **A button whose chip goes away** (a USB expander) kept a core busy. It is released, with one
  `error` (by reading only, without such a chip).
