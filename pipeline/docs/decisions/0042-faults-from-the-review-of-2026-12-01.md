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

## The web UI and the Python package
`tests/webui_unit_test.py` (the real server, a stand-in for the package) and `tests/client_test.py` (the
real package, a small program in place of the daemon) need no models. The code before fails 11 of
the 12 cases and 5 of the 5. The other case, a browser that connects while events come, needs a rare order.
- **A browser whose network was cut kept the button or the hands-free mode**, for good if nothing was
  sent to it. Keepalive and `TCP_USER_TIMEOUT` end such a connection after about 20 s (a test checks the
  options; a real network loss was not tried). A browser too slow for its events is cut off, so
  that it connects again.
- **The server went on after its daemon had ended.** It ends with an error now, so that a service starts both again.
- **Two browsers' commands could reach the daemon in another order** than they were decided in, and a
  question was lost. One command is done at a time. A browser that connects gets each event once.
- **A new conversation during a reply** showed the rest of that reply. It is left out now.
- **`close()`, and an `open()` out of time, could wait forever** for a daemon that read nothing. After a
  second the connection ends. **The daemon** ends when its client takes nothing for 30 s: the
  button, the microphone and the commands had to wait for it (`tests/failure_test.py`; before, it
  still ran after 60 s).
- **A tool that returned after its daemon was closed** could answer the next daemon's call, as their ids
  are the same. **A result with a lone surrogate** was never sent, and the call waited for its
  timeout. The connection's temporary folder is removed at once, and nothing is loaded if the port is taken.
- **A switch from hands-free to push-to-talk in a turn** ended it without its `release` event.

The page was checked with a JavaScript engine and a small stand-in for a browser: the page before
fails 6 of 8 situations, and it passes all 8 now. **It was not tried in a real browser.** An interrupted
reply is shown once and struck through, and no "…" stays. A reply is heard after hands-free was
switched off in a turn, and after a press that another browser's press refused. "Nothing heard." comes only when that
is the cause. The space bar talks again after a setting was used, but not on other buttons. A
suspended microphone is started again at a press, and one that has stopped is asked for anew (that
one by reading only).

With these changes and those of the hands-free turns, `make failures` passes 26 of 26 cases, 82 new
random sequences of actions pass, and the pipeline's tests pass with the memory checks
(`tests/sanitize.py pipeline`: 424 s, no report). In its first run there the test of a hands-free turn
past 60 s failed, because it waited 20 s for the whole turn, and the final of 60 s of speech and the
reply take longer in that slow build. It waits 20 s for the release now, which is what it is about.
The code before still fails it.

## Security of the web UI
No way around the access key was found. The same tests show these:
- A system prompt that cannot be written as UTF-8 was kept, and no browser could connect after it. It is
  refused. It needed the key, or an account on the Pi when served only there.
- Connections whose key is not checked yet are limited to 64, and 16 from one address. Their
  headers may take 32 KB in all (6.5 MB each before), and a longer request is refused.
- With `--tls`, only an `https` origin may open the WebSocket.
- No other page may show the web UI in a frame.

One TLS connection is read and written by two threads. A test of 12 s in both directions found no fault, and it is
left as it is.
