# 0041: Failures on demand, random sequences of actions, and limits for a long run

Date: 2026-12-01. Status: accepted (the owner's decision); two faults found are open.

None of this is in the normal daemon, and nothing in its code changed.

## Failures on demand: `make failures`
`pi5peak_fail` is the daemon's own objects and libraries. The linker (`--wrap`) sends 16 of their calls to
`tests/fail_wrap.cpp`, which fails one of them, once, when the test says so. One more point fails
inside a reply, after a piece of its text. The normal daemon was the same file before and after it was built. `tests/failure_test.py` has 22 cases: 18 in
the speech recognition, the LLM and the speech output, a tool that raises, one that takes too long, a
sound device that fails while a reply plays (ALSA's "null" device), and a client that goes away. A case
counts only if its failure was reached. Then there must be an error that names it (for the tools, a
reply instead; after the client, a daemon that ended by itself), the turn must end, and a voice change without another press and
the next question must work. A failing microphone or button, and failures while the engines load, are not covered.

**20 of 22 pass. Two faults are open, as a fix changes what the daemon does** (each
the same in three runs). Both need a failure of an engine, which was made on purpose; neither was seen in use:
- **The stream of the speech recognition fails at the press:** its error comes, but at the release
  no `turn` event, so a client that waits for one waits forever. The next question works.
- **The LLM fails in mid-reply, after the speech began:** the turn ends with the stop `error`, but
  the speech output waits for the rest of the sentence until the next press, and so does a voice change.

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
- The test does notice a turn without its event: with the first fault above, it reports the turn and the error.

The same seed gives the same actions, but not the same timing. It does not replace a check for data races (0040).

## A long run with limits: `make longrun`
`tools/long_run.py` (decision 0005) now fails if a limit does not hold. They were set before the run:
- every turn ends with `end`, `token_limit` or `interrupted`, with no error event, no underrun, and the
  daemon ends with status 0;
- the daemon's own memory (RssAnon and swap, without the files it maps), the highest of the last 30
  turns, is at most 40 MiB above the highest of turns 31 to 60. In the two runs of 24 November, the whole RSS
  grew by 20.3 and 18.3 MiB between these, so 40 MiB is about twice as much.

200 turns (25.4 min, `results/long_run_limits.tsv`) passed:

| | |
|---|---|
| own memory, highest of turns 31 to 60 | 980.5 MiB |
| own memory, highest of the last 30 turns | 988.4 MiB (**+8.0 MiB**; the same from turn 120 on) |
| RSS at the end, which is its peak | 2641 MiB, no swap |
| stops | 196 `end`, 4 `interrupted` |
| errors, underruns | none |
| first audio, median (turns 1 to 30, the last 30) | 198 ms (188, 214) |

Only one turn called a tool, so a long run with many tool calls is not covered.
The run's default output is `build/long_run.tsv` now, so that it does not replace a recorded result.
