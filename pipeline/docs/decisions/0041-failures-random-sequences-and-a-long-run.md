# 0041: Failures on demand, random sequences of actions, and limits for a long run

Date: 2026-12-01. Status: accepted (the owner's decision); the two faults found are fixed.

None of the tests is in the normal daemon. Its code changed only for the two faults below.

## Failures on demand: `make failures`
`pi5peak_fail` is the daemon's own objects and libraries. The linker (`--wrap`) sends 16 of their calls to
`tests/fail_wrap.cpp`, which fails one of them, once, when the test says so. One more point fails
inside a reply, after a piece of its text. The normal daemon was the same file before and after it was built. `tests/failure_test.py` has 24 cases: 18 in
the speech recognition, the LLM and the speech output, two on how a failed reply ends, a tool that raises, one that takes too long, a
sound device that fails while a reply plays (ALSA's "null" device), and a client that goes away. A case
counts only if its failure was reached. Then there must be an error that names it (for the tools, a
reply instead; after the client, a daemon that ended by itself), the turn must end, and a voice change without another press and
the next question must work. A failing microphone or button, and failures while the engines load, are not covered.

The turns that ended must be 1, 2, 3, ... once each.

The first run had 22 cases, and 20 passed. The other two showed two faults, the same in three runs each. Both
need a failure of an engine, which was made on purpose; neither was seen in use. Both are fixed (the owner's decision):
- **The stream of the speech recognition failed at the press:** its error came, but at the release
  no `turn` event, so a client that waited for one waited forever. The turn is opened before its stream
  now, and ends at the release with the stop `error`.
- **The LLM failed in mid-reply, after the speech began:** the turn ended with the stop `error`, but
  the speech output waited for the rest of the sentence until the next press, and so did a voice change.
  Now it is told that no more text comes, and it speaks the complete words it has. The turn ends
  once its audio is played, as after any reply. Before, it ended 0.13 s after its first audio, which lasts 0.49 s: hands-free, the
  microphone could have heard the rest. A press still ends it at once.

All 24 cases pass. With the code before the fixes, the two cases that showed the faults and the two new ones fail.
Nothing else in a turn without a failure changed, except that its number is given before its stream is made.

## Random sequences of actions
`tests/sequence_test.py` does random actions on a daemon: presses and releases in any order, speech,
silence and noise sent faster than real time, the modes, the wake word, voices (also of another language), new
conversations, system messages, and 21 messages that must be refused. Whatever came before, the turns' numbers must be 1, 2,
3, ... without a gap (with the button alone, one for each press with its release), only refused messages may
get an error, and a spoken question at the end must get its spoken answer without an underrun.
- **`make test`** runs four fixed sequences (the first two seeds with the button alone, the first two
  with the hands-free mode; about 35 s) and those that failed before (none so far).
- **`make sequences`** adds new ones for 30 minutes: 237 sequences passed (233 new, seeds
  from 2000000). In the run before it, 59 passed (55 new, seeds from 1000000).
- The first run's one failure (seed 1000018) was the test's: it took an interrupted reply to a part of the
  same question for the answer. The test was corrected, and the sequence passes.
- The test does notice a turn without its event: with the first fault above, before its fix, it reported the turn and the error.

After the fixes of the two faults, another 30 minutes passed (236 sequences, 232 new, seeds from 3000000).
`make sanitize` (0040) reported nothing with the fixed code, but there the question at the end of each fixed sequence had
26 underruns. They are the build's: it takes 5.80 s to make 2.80 s of speech (the normal build 1.08 s), and
the question alone, with no actions before it, has the same 26 (the normal build none). In that build only the check for underruns
is left out.

The same seed gives the same actions, but not the same timing. It does not replace a check for data races (0040).

## A long run with limits: `make longrun`
`tools/long_run.py` (decision 0005) now fails if a limit does not hold. They were set before the run:
- every turn ends with `end`, `token_limit` or `interrupted`, with no error event, no underrun, and the
  daemon ends with status 0;
- the daemon's own memory (RssAnon and swap, without the files it maps), the highest of the last 30
  turns, is at most 40 MiB above the highest of turns 31 to 60. In the two runs of 24 November, the whole RSS
  grew by 20.3 and 18.3 MiB between these, so 40 MiB is about twice as much.

200 turns (25.4 min, `results/2026-11-24-long-run/long_run_limits.tsv`) passed:

| | |
|---|---|
| own memory, highest of turns 31 to 60 | 980.5 MiB |
| own memory, highest of the last 30 turns | 988.4 MiB (**+8.0 MiB**; the same from turn 120 on) |
| RSS at the end, which is its peak | 2641 MiB, no swap |
| stops | 196 `end` (39 of them interrupted as they were played), 4 `interrupted`: 43 turns interrupted in all |
| errors, underruns | none |
| first audio, median (turns 1 to 30, the last 30) | 196.5 ms (186.5, 204.5); corrected: the script gave the upper of the two middle values, 198 (188, 214) |

Only one turn called a tool, so a long run with many tool calls is not covered.
The run's default output is `build/long_run.tsv` now, so that it does not replace a recorded result.
