# Install

```{include} ../README.md
:start-after: <!-- start: install -->
:end-before: <!-- end: install -->
```

## What the installer does

| step | what happens |
|---|---|
| system | checks the 64-bit OS, the board, the memory and the free disk |
| packages | `build-essential`, `git`, `curl`, `ca-certificates`, `python3`, `python3-venv`, `python3-jinja2`, `libasound2-dev`, `alsa-utils`, `openssl` |
| CPU governor | a systemd unit sets `performance` at boot; the clock is not raised |
| groups | adds the user to `audio` (sound devices) and `gpio` (the button); they apply at the next login |
| priorities | allows the user nice -10 and real-time priority 20 (`/etc/security/limits.d/pi5peak.conf`), so that other programs do not slow the assistant down; from the next login |
| token | checks access to each gated speech synthesis model (the 40m of German, French, Spanish and Portuguese) before any download (only while one is not downloaded); `HF_TOKEN` wins over a stored token and is used for that run only; a token entered is stored once it is checked |
| models | parakeet-tdt-0.6b-v3 (2.4 GB), Gemma 4 E2B QAT Q4_0 and its drafter (2.9 GB), Phonon 40m for de, fr, es and pt and Phonon 31M for en (or those of `--languages`; 100 to 120 MB each) and the 102 voices, each from a fixed revision of its repository and checked by its SHA-256 |
| Python | the package `pi5peak` in `.venv`, installed editable so it finds the daemon in the checkout |
| build | the three engines and the daemon `pipeline/build/pi5peak` |
| weights | converts the language model's weights once (1 to 2 minutes) and each speech synthesis model's (a few seconds each); the speech recognizer writes its own on first use |
| check | speaks one recorded question into the assistant and checks the answer |

## Options

| option | what it adds |
|---|---|
| `--webui-service` | a systemd service `pi5peak-webui` that serves the web UI on `https://<pi>:8080`; as it listens on the network, it may write only `~/.cache` (its certificate and key, the voice cache) and the model folders (the weight files) |
| `--no-voices` | only the default voice (Jette) instead of the whole catalog (26 MB); not with `--dev`, as the tests switch between voices |
| `--languages LIST` | the languages to speak, e.g. `de,en` (default all five: `de,en,fr,es,pt`; German is always included): one speech model each, about 220 MB on disk once converted; with `--dev` it must include `en`, as the tests switch to an English voice. A run without it takes the list of the last run that had it |
| `--no-check` | skips the end-to-end check |
| `--dev` | the development tools in `.venv` (ruff, mypy, Sphinx) that `make check`, `make test` and `make docs` need, and the pre-push hook that runs `make test` and `make docs` |

Running the installer again skips the packages, downloads, Python install and weight
conversion already in place, so it needs no network then; the end-to-end check runs again
unless `--no-check` is given. A download that is interrupted or does not match its checksum is
not kept, and the next run starts it again.

## Using the package elsewhere

The package finds the daemon and the voices in the checkout it is installed from. Installed
another way, it reads the checkout's location from `PI5PEAK_HOME`:

```bash
export PI5PEAK_HOME=~/pi5peak
python -c "import pi5peak; print(pi5peak.home())"
```
