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
(`tools/checks/sanitize.py pipeline`: 424 s, no report). In its first run there the test of a hands-free turn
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

## Files and start-up
`tests/files_test.cpp` needs no models. The code before fails 11 of its 16 cases, and it passes all now.
The weight files stay valid: none is converted again, and what is read from them is the same.
- **A full disk:** the LLM's converter checked none of its writes but the last, so a short weight file
  replaced the good one, without an error (a limit of 1 MB on the file in the test). `p40 say -o` and the
  bench's `--save` ended without an error, too.
- **Two processes that wrote the same file** (weights, voices, snapshots) used the same temporary name:
  about 20 of 50 writes failed in the test, and once a reader found a file that was neither's.
  Each engine has a `newfile.h` now: a name of its own for each write, every write checked, on
  the disk before it takes its name, and what a killed process left is removed after an hour. The files
  have the permissions they had before, as the umask says.
- **Damaged weight files of the STT and TTS:** a length in the file was trusted up to some GB, and the sizes
  of the parts were not looked at, so that work could read beyond them. A length is limited by the file, and a
  hash of all sizes must be that of the model (the STT's int8 file, the TTS's two). The TTS converts
  its checkpoint again, as it did for other damage; the STT's error says to delete the file. `tools/checks/fuzz.py` has
  both formats (`pkw`, `p40w`). It found at once that the STT's loader used a convolution before
  the sizes were known. With the fix, 71,200 and 142,200 inputs passed in 60 s each.
- **The STT's vocabulary** must have 8192 tokens, as each token is looked up in it, and
  `fetch-models.sh` unpacks one again that is not whole.
- **The voice cache** was checked by its size only: a file of zeros was used as the voice
  (`engines/tts/tests/voice_cache_test.cpp`; the code before fails 2 of 3). It ends with a checksum now. Its key has the
  checkpoint's size and hash, where it had only 4 numbers of the weights (they differ in all five models, so
  no voice was used under another one). Each voice is primed once more, and the old files in
  `~/.cache/p40` are not used any more. For all 20 cached voices whose voice and model are
  installed, freshly primed data was bit for bit that of the cache, with 1 and with 4 threads: the speech is the same.
- **A voice that cannot be prepared** leaves the one in use as it was (by reading only).
- **A thread that cannot start** ended the process in all three pools. It is an error now. So is
  one in the LLM's conversion of a GGUF file, and one for a damaged weight file while the
  weights are still read ahead (these two by reading only).
- **The LLM's own server:** a socket path over 107 bytes was cut, and it listened on another path than it said
  (tried with both builds). It is refused. A client that left just as its question began no longer leaves a
  reply running, and a first pass that fails leaves no reply marked as running (both by reading only).
- `p40 say` refuses a second text and an empty list of noise, and an error in a JSON file names the file.

Every model was converted again from its checkpoint, in a folder of its own: the STT's and the LLM's file and
the TTS's five are byte for byte those made before. `make test` (15 transcripts and the speech as
recorded) and `make failures` (26 of 26) pass, and the memory checks of all four parts give no report.
The models and caches in use are unchanged but for five new files of voices.

## The language model: tools, injected texts and the context
`engines/llm/tests/turns_test.cpp` runs the real session, tools and JSON with a stand-in for the model, which answers
from a script, so it needs no weights. Where it can be, the context must be that of the same
conversation without the fault. The code before (with the fixes above) fails 20 of its 22 cases, and it
passes all now. Of the other two, one shows what stays as it was, and the other (a first pass that
fails) fails on the code before the fixes above. These faults needed a rare case, and most need tools.
- **A text to inject that did not fit, failed or was cancelled** left the context without the opening of the user's
  turn, and the next question was read in another role. Whether it can fit, with a question and its reply, is
  looked at before anything is changed, and after a failure or a cancel the opening is written again. In the
  pipeline, the texts queued behind it are no longer lost.
- **A tool's failure that cannot be written** (with NaN in it) lost the call that waited for it; trying again could
  crash. It is told to the model as a failure, as under `registry`. A result whose decode fails can be given again.
- **A press while a long tool result was decoded** waited for all of it (5 passes for 600 tokens in the test).
  It waits for one pass now. The rest of the result is decoded with the work ahead.
- **A new question while a call waited, in a nearly full context:** 77 of 475 sizes in the test blocked every question
  after it, until a new conversation. The turn now ends before the call if there is no room to answer it.
- **A question after a result without its reply** (`yield`) dropped the whole turn before it. A
  result that did not fit ended as a normal turn; its reply says `context_full` now.
- **With a temperature above 0** (not the pipeline) a call could be drawn where none may be, and its tool could
  run. Now none is drawn, and none runs.
- **Calls that end oddly:** a turn's end inside a call gave another context with drafts than without; a press just
  before a speculated call kept it open; a call in a thought that was not closed, and a thought's
  tag inside a call, ran to the reply's limit; the name of a tool that does not exist could
  write the template's tags (no tool ran).
- **Whole numbers from 2^53 on** changed in a tool's arguments and results. They keep their digits.

The replies are the same: 14 and 39 questions (`engines/llm/bench/conversation.txt` and `conversation_long.txt`), each plain,
without the drafter, and word by word with speculation, give byte for byte the replies of the code before.

These are by reading only, as they need a rare moment:
- The speech of an old turn could end the new turn's boost, and only speed was lost.
- A cancel at the daemon's end could be lost, so that it waited for the final transcript or a reply.
- The bench's callbacks used data that was gone before the pipeline ended.

For text that is still growing, the TTS adds no full stop. It left the one for Hindi and the one for Chinese and
Japanese. They are removed now (tried with both builds). The five languages have neither, and their text and speech stay the same.

With these, `make test` (15 transcripts and the speech as recorded), `make failures` (26 of 26) and 83 new random
sequences of actions pass, and the memory checks of all four parts give no report. In 60 s each, 102,000
inputs of JSON, 114,200 of the tokenizer and 19,900 of text showed no failure. The models and caches are unchanged.

## Documentation
The numbers were recalculated from the recorded results, and the other claims compared with the code.
- **A cold start takes about 23 s**, not 10 s (eight loads of 23.2 to 23.5 s with the page cache dropped,
  decision 0017; a real restart of the Pi was not timed).
- **Medians:** `tools/long_run.py` took the upper of the two middle values. 0041 has 196.5 ms
  (186.5 at the start, 204.5 at the end) instead of 198 (188, 214), and 0005 has 326.5 ms (394.5, 326) instead of 328 (421, 332).
- **The 4 GB numbers** say that they come from an 8 GB Pi with less free memory, and when. "No run had an underrun"
  was true of the two runs compared only. An earlier run had 3, and a later one 1.
- **The LLM's results with 0 ms** used a match that was removed since (llm decision 0020), and say so now.
- **Hands-free:** the guide has every way a turn ends and the limit of -60 dBFS, which 0031 denied.
- **`stop`, `interrupted` and `heard`:** a turn can be interrupted and its `stop` still be `end`.
- **Beside another program:** the date and the 2 underruns of one run are given.
- **Records of the engines:** the weights of the STT and TTS are read into memory, only the LLM's are mapped (0007 and both
  `AGENTS.md`). The compiler does use FMA with `-std=c++17` (tts 0010), and its outputs were the same.
- The rest: `CITATION.cff` (0.24 s and 12 times), the speech recognizer's time now, the silence before a reply (its last 30 ms are
  played), later sentences that start early, the transcript at the end of speech (removed by 0019), the
  priorities that the installer allows, and the messages for missing and damaged models.

onnx-asr drops the space before a pound sign ("kostet£5"), and the STT keeps it. The transcripts stay as they are.

## Tests, build and installer
**New tests** (they pass, and check what had no test):
- `engines/llm/tests/replies_test.py`: the greedy replies to 14 questions are those recorded (as they were before all of these
  fixes), also without the drafter, and word by word with speculation and stale drafts.
- `engines/stt/tests/mel_check.cpp`: the final of a stream with partials is the offline transcript, on three recordings.
- `tests/conversions_test.py`: new conversions are byte for byte the recorded files, which are also the
  installed ones (all seven, 179 s). `make test` makes the German TTS model's, and `make conversions` all.
- `engines/llm/tests/turns_test.cpp`: after 40 turns in a small context, the context is that of a conversation
  with only the turns that stay. After an interrupted reply, it has exactly what was heard, and the cut mark.
- `pipeline/tests/interrupt_test.py`: a press 2.5 s into a spoken reply ended its turn after 12 ms, and none of its
  audio came after 150 ms. `heard` was the beginning of the reply, 5 words. It first waited 60 s for the
  whole playback of the next answer, which failed with the sanitizers, where a long answer took 99 s. It
  now checks the answer's text and first audio, and `close()` comes in the middle of that answer.
- 16 more texts for the sentence splitter (no line of the output before changed): `make mutation` notices 208
  of 232 mistakes in it, up from 187. The other 24 change nothing that can be seen (checked by reading).

**Faults in the tests and tools:**
- The test of the recorded speech used the voice cache, so a change in how a voice is prepared did not show. It
  prepares it anew now. Lines beyond the recorded transcripts count as a difference.
- Five tests did not look at how the daemon ended, so a crash or a leak at its end passed. Four check its
  exit status now. `webui_test.py` checks the server's, and what the daemon says as it ends. It also takes a free port,
  and the first two tests check that there was no `error` event.
- In `failure_test.py`, an exception in one of the later cases ended the rest, and two checks were too weak.
- `make check` and `make test` failed while the STT's weight file was missing: its conversion had no time limit.
- `prose_check.py` did not see a dash after an apostrophe in a comment ("it's").
- A library kept the objects of sources that were renamed, and changed flags or a changed Makefile compiled
  nothing again. `tools/checks/sanitize.py` starts with an empty home folder, and needs the TTS's weight files, too.
  `tools/checks/fuzz.py` replaces its program in one step, and one file may take 60 s only where models are loaded.

**The installer:**
- It asked for 14 GB of free disk also when most of the models were there. What is there is counted now.
- In a folder with a space or a `%` in its name, the web UI's service did not work: systemd read another path
  (`systemd-analyze verify` on the old and the new unit; no service was installed).
- `--help` was cut off before its end.

With these, `make test` passes in 505 s, which is why the documentation says about 8 minutes now (it said 2, and
the time before this review was 3 min 18 s). `make failures` (26 of 26) and the memory checks of all four parts
pass without a report, and the models and caches are unchanged.

While a push runs these tests, its connection to GitHub is idle, and GitHub closed it once. `git push` with
`GIT_SSH_COMMAND="ssh -o ServerAliveInterval=20"` then went through.

## Unused code
Removed, with the same results (below):
- **STT:** `dot()`, the stream's `down()`, the row stride of `sgemm` and `sgemm_f16`, and what was left of caches that
  are gone: the frame range of `subsample` (always all frames), the first frame of `Decoder::run` (always 0) and the
  parameter of `Stream::step` (a step without partials did nothing). `mel_check` checked that such steps
  change nothing, and that check is gone with them.
- **TTS:** `FlowLM::prefill_text`. **LLM:** `rope_q`, `sc_` and `G4_DOT4`.
- **Pipeline:** the `boost` of `put_audio` (it did something only with `ends_first`, and the two were never set
  together), `SentenceSplitter::reset()`, and the second value of the Python package's `_schema()`.
- **Scripts:** four scripts each had the systemd unit of the CPU governor, now `scripts/cpu-governor.sh` has it. The
  installer started the web UI's service and then started it again. Now it does so once.

The parameter of `Stream::step` was also a name that `make failures` wraps (`tests/fail_wrap.flags`), whose daemon
then could not be built. `make test` did not build it, so only `make failures` showed it. It builds it now.

Two branches of the LLM that the review found unreachable stay. In `gen_start`, the one for a paused or complete call among
accepted stale drafts (they have no call's end). In `truncate_last_reply`, the one for a reply that is not in the cache
yet. They cost nothing, and without them a later change could damage the context and nobody would notice.

With these removals, the encoder's output for 100 FLEURS recordings (50 German, 50 English) and the speech for seven
texts in the five languages, on 1 and 4 threads, are bit for bit those of the code before. `make test` (in 565 s), the
replies to the 53 questions of both conversations in all three ways, the seven conversions, the memory checks of all four
parts, `make failures` (26 of 26) and 81 new random sequences pass, and the models and caches are unchanged.

## The time to the first audio

The fixes do not change it (measured on 2 December 2026, rules written before the runs,
`~/.cache/pi5peak-research/2026-12-02-ttfa/` on the Pi): 0308eb9 (before the fixes) against c7ddf9e,
the German benchmark, three pairs in alternating order for each condition, all runs undisturbed.
With the defaults the median over 45 turns is 234 ms before and 225 ms after, the median of the
paired differences -3 ms (faster in 29 turns, slower in 11); with the language model starting only
at the release (`--no-spec`) 520 and 519 ms, the paired median 0 ms. The 90 transcripts and replies
are the same. Both builds ran beside an idle web UI daemon, which holds its own models: the times
of that day are about 35 ms above those of the same code on 30 November (197 ms), and with the web
UI stopped on 3 December the median was 196 ms again (decision 0043).
