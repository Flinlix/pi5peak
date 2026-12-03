# Development

```bash
./install.sh --dev      # the models, the build, and in .venv: ruff, mypy, Sphinx; the pre-push hook
make                    # the engines (with the STT and TTS command lines) and the daemon
make check              # prose, version, ruff, mypy (the C++ is built with -Werror)
make test               # make check and every test that needs only the models, about 8 minutes
make docs               # this site, into build/site, with warnings as errors
```

The pre-push hook runs `make test` and then `make docs`, so a warning in the site also stops a
push (`git push --no-verify` skips it once). The comparisons with the reference runtimes
(`llm`: `make tok-check`; `tts`: `tests/compare_norm.py`, `tests/compare_chunks.py`) are not
part of `make test`: they need each engine's `research/setup-reference.sh` first. Neither is
`stt`'s `make i8-check`, which also times the int8 kernel (one benchmark at a time).

Every step of `make check` and `make test` except the builds runs with a time limit
(`tools/checks/limited.py`). A step past its limit is named, the threads of every process it started
are shown (Python by its stacks, C++ by gdb if it is installed), and they are ended.

## What the tests check

| test | what |
|---|---|
| `tools/checks/prose_check.py` | no em dash in prose (Markdown outside code, comments) |
| `tools/checks/version_check.py` | `CITATION.cff` states the version of `pyproject.toml` |
| `tools/checks/rules_check.py` | every rule in the parts' `AGENTS.md` names existing tests or says that it has none; this table names the tests |
| `tools/checks/links_check.py` | every link between the repository's Markdown files names a file that exists; each part's `results/` holds only folders named `YYYY-MM-DD-topic`, each in its `README.md` |
| `tools/checks/limits_check.py` | every step of `make check` and `make test` has a time limit |
| `tests/limited_test.py` | the time limit: a step that hangs is named, its threads are shown and what it started is ended |
| `tools/checks/api_check.py` | the Python package's public names and signatures and the socket's messages, keys and events are those in `tools/checks/public_api.txt` ([compatibility](compatibility.md)) |
| ruff, mypy (strict) | the Python package, the web UI server and the examples |
| `engines/common`: `make test` | the shared thread pool of stt and tts (a late worker must not hang) |
| `stt`: `make test` | the incremental mel spectrogram and the streamed transcript (with partials) equal the offline ones, on a sweep and three recordings |
| `tts`: `make test` | an utterance extended to a longer text goes on bit for bit as the text and its frames give step by step (`tests/incremental_test.cpp`); the text normalization of each language equals the reference's (`tests/data/norm_expected_<lang>.txt`) |
| `llm`: `make test tools-check tool-test` | the thread pool (jobs on every thread count; a worker left out of the jobs sleeps); turns that go wrong, with a stand-in for the model (`tests/turns_test.cpp`: injected texts and tool results that fail, do not fit or are cancelled, odd calls, turns that are dropped when the context fills); the greedy replies to 14 questions are those recorded, also without the drafter and with speculation (`tests/replies_test.py`); the cache equals the chat template's render after every kind of turn; tool declarations and calls as the template writes them; tool turns with the real model |
| `tools/checks/fuzz.py --replay` | every broken input found by `make fuzz` is read or refused with an error, by a build with sanitizers |
| `pipeline/tests/split_test` | the sentence splitter, against `tests/data/split_expected.txt` |
| `pipeline/tests/wake_test` | the wake word's matching: whole words, capitals, accents, punctuation |
| `pipeline/tests/tool_spec_test.py` | the specs of tools from their Python functions, what is refused, and how a call's arguments are converted |
| `pipeline/tests/client_test.py` | the package with a small program as its daemon: one that reads nothing, late and unsendable tool results |
| `pipeline/tests/webui_unit_test.py` | the web UI's server without the models: browsers that come, go, stall or press at once, what must be refused, a daemon that ends |
| `pipeline/tests/engines_test.py` | speech recognition gives the recorded transcripts of the 15 questions; speech synthesis the recorded samples on 1 and 4 threads |
| `pipeline/tests/adapter_test.py` | the package end to end: a tool turn, a voice switch |
| `pipeline/tests/webui_test.py` | the web UI's server as a browser drives it |
| `pipeline/tests/interrupt_test.py` | a press in mid-reply: its audio stops, and `heard` is what was played |
| `tests/conversions_test.py tts-de` | a weight file made anew is byte for byte the recorded one |
| `pipeline/tests/handsfree_test.py` | the hands-free mode: speech starts a turn and a pause ends it, no turn while a reply plays, steady noise |
| `tests/files_test.cpp` (in `pipeline`'s) | a full disk, two writers of one file, leftovers of a killed one, and a thread that cannot start, in all three engines |
| `pipeline/tests/handsfree_turns_test.py` | how hands-free turns begin and end: a press and 8 s to speak, a press in the pause, a switch of the mode, 60 s of speech, large blocks |
| `pipeline/tests/wake_word_test.py` | the wake word: what is answered, what is not, and a press that needs none |
| `pipeline/tests/sequence_test.py` | random sequences of actions (four fixed ones, and those that failed before): turns, errors and a question at the end |
| `tests/docs_examples_test.py` | the Python examples of the README and the guides; those with devices up to opening them, their settings checked by the daemon |
| `tests/examples_test.py` | the examples without hardware |

## Longer checks, by hand

Run these before a release, and after larger changes to the code they cover. Stop the web UI
first: they use all cores.

- **`make sanitize`** runs each part's `make test` in a separate build with AddressSanitizer and
  UndefinedBehaviorSanitizer, which find memory errors, leaks and undefined behavior. The build is
  slower and rounds a little differently, so the recorded audio, one check that a draft is
  ready in time and the sequences' check for underruns are left out. ThreadSanitizer, which would look for data races, does not start on
  the Pi 5's standard kernel (it does not support its 47 bits of address space).
- **`make fuzz`** changes small valid files at random (WAV, the model files' formats, JSON, text)
  and reads them with the sanitizers, a minute for each kind. Every failure's shortest input is
  kept in `tools/checks/found_inputs/`. Commit it with the fix: `make test` reads it from then on.
- **`make mutation`** makes one small mistake at a time in the sentence splitter, the wake word's
  matching and the tool specs, and lists those that their tests do not notice. Some of them change
  nothing that can be seen, so read the list before adding a test.
- **`make conversions`** makes every model's weight file anew from its checkpoint and compares it with
  its recorded hash (about 3 minutes; about 4 GB of disk while it runs).
- **`make failures`** (`pipeline/tests/failure_test.py`) makes one call after another fail in a daemon
  of its own: in the speech recognition, the LLM, the speech output and the sound device. Then a tool
  fails or hangs, and a client goes away. Each time there must be an error that names the failure,
  the turn must end, and a voice change and the next question must work. The linker puts the failures in
  (`tests/fail_wrap.cpp`), so the normal daemon has none of it. A button whose chip
  goes away and failures while the engines load are not covered.
- **`make sequences`** (`pipeline/tests/sequence_test.py`) does random actions for 30 minutes: presses and
  releases in any order, audio, the modes, the wake word, voices, new conversations and messages that must
  be refused. The turns must end once each, and a question at the end must get its spoken
  answer. A sequence that fails is kept in `pipeline/tests/found_sequences/`. Commit it with
  the fix: `make test` runs it from then on.
- **`make longrun`** (`pipeline/tools/long_run.py`, about 30 minutes) holds a conversation of 200 turns. It
  fails on an error, an underrun, a turn that does not end as it should, or if the daemon's own
  memory grows by more than 40 MiB after turn 60.

## Decisions and releases

A change that makes or revises a design decision comes with its record in the part's
`docs/decisions/`, in the same commit, with the measurement behind it. The version is stated
once, in `pyproject.toml`; a tag `vX.Y.Z` of that version makes a GitHub release.

Every push to `main` builds this site and publishes it on GitHub Pages
(`.github/workflows/docs.yml`). On a new repository, set Settings > Pages > Source to
"GitHub Actions" once before the first push; the workflow's token cannot do it.
