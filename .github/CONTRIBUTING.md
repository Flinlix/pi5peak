# Contributing

Bug reports, ideas and pull requests are welcome. Please report security problems as
[SECURITY.md](SECURITY.md) says, not in an issue. For a larger change, please open an issue
first: speed and quality are weighed against each other here, and an idea may already have been
measured. The [decision records](https://flinlix.github.io/pi5peak/decisions/) also hold
what was tried and left out.

## Setting up

Building and testing need a Raspberry Pi 5 and the models:

```bash
./install.sh --dev
make check      # the static checks
make test       # the static checks and every test that needs only the models
make docs       # the documentation, with warnings as errors
```

`--dev` also switches on the hook that runs `make test` and `make docs` before a push. The
[development guide](../docs/guide/development.md) lists what each test checks. Stop the web UI and
other programs that use the processor before the tests.

## What a change needs

- **Quality stays.** A change for speed must not add recognition errors, change transcripts or
  replies, or add gaps in the speech. If it changes the spoken audio, a blind listening test
  decides. Say clearly whether a change is meant to give exactly the same output.
- **Measurements.** A claim about speed needs runs of the old and the new build in alternating
  order, one at a time, on an otherwise idle Pi that does not throttle, and without
  overclocking. Decide what counts as success before the runs, and report the results that are
  worse, too. One run says little: the same build differs from run to run.
- **A decision record** in the part's `docs/decisions/`, with the measurement, in the same commit as
  the change, if it makes or revises a design decision. A measured idea that was left out gets one too.
- **The parts stay separate.** `engines/stt/`, `engines/llm/` and `engines/tts/` do not use one another, only
  `pipeline/` uses all three; what they share is in `engines/common/`. Each part's `AGENTS.md` has its goals and rules.
- **No new dependency at run time.** The C++ uses the standard library, POSIX, NEON and what is
  linked already; the Python package uses only its standard library.
- **Your own work.** Only contribute what you may publish under the Apache License 2.0. Name the
  source and the license of anything that is not yours.

Start a commit's message with the part it changes, for example `tts: ...` or `pipeline: ...`.
Write no em dashes in prose; `make check` looks for them. The version is stated
only in `pyproject.toml` (`CITATION.cff` repeats it, and is checked) and changes with a release, not with a pull request.
