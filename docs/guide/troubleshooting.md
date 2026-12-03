# Limitations and troubleshooting

## What the assistant does not do

- **It speaks five languages:** German, English, French, Spanish and Portuguese, each with its
  own speech model, chosen by the voice. Speech recognition also understands 20 more European
  languages, and the language model can answer in them, but the answer is spoken by a model of
  one of the five. The voice does not choose the language of the answer: the system prompt and
  the question do ([voices](voices.md)).
- **Tools in French, Spanish and Portuguese** are called less reliably than in German and
  English (Gemma 4 E2B; pipeline decision 0009).
- **Non-commercial use only** while it speaks with the Phonon 40m models, German, French,
  Spanish and Portuguese (CC BY-NC 4.0, see NOTICE); English (Phonon 31M) is Apache 2.0.
- **Raspberry Pi 5 only.** The engines are written for its Cortex-A76. 8 GB or more gives the
  measured times; 4 GB works, with the first audio about 0.3 s later (measured on an 8 GB Pi
  with the free memory of a 4 GB one).
- **One utterance is at most 60 s** (the speech recognizer's limit, the 300 ms pre-roll included):
  the audio past it is dropped with one `error` (`stt: the utterance is longer than the
  transcriber's 60 s: ...`), and the release answers the first 60 s.
- **The context holds 4096 tokens.** From 3072 the oldest exchanges are dropped whole; the
  system prompt stays.
- **One program per assistant:** a daemon serves the one Python object that started it and ends
  with it.
- **The web UI has no accounts.** On localhost it needs nothing; served to the network (`--tls`)
  it asks for an access key, and whoever has the key hears and talks.

## When something fails

{meth}`~pi5peak.Pi5peak.open` raises the daemon's own message when the configuration or a device
is refused. Errors while running (a sound device that fails, a refused voice switch, a speech
engine's error) arrive only as `error` events, so register a handler to see them:
`assistant.on("error", ...)` ([events](events.md)). The `log` argument of
{class}`~pi5peak.Pi5peak` (default: standard error) receives only the package's own warnings: an
event handler or a tool that raised, a tool result JSON cannot write, a line of the daemon it
could not read.

| message | cause and fix |
|---|---|
| `pi5peak: config: unknown key ...` | a typo in the configuration; the [socket protocol](../protocol.md) lists every key (the guides the ones to tune) |
| `pi5peak: ...` naming a sound device | the ALSA name is wrong or the device is in use: `aplay -L`, `arecord -L`; `fuser -v /dev/snd/*` shows who holds it |
| `pi5peak: ...` naming `/dev/gpiochip0` | the user is not in the `gpio` group yet: log out and in again after the installer added it |
| `no voice named ...` | not a catalog name or id: `list_voices()` lists them |
| `no TTS model for en in ...` | that language's speech model is not downloaded: `engines/tts/scripts/fetch-models.sh en` (accept its terms on its model page first) |
| `voice ... is not downloaded` | `engines/tts/scripts/fetch-voices.sh VOICE_ID` downloads it (the installer gets all of them unless `--no-voices`) |
| `no pi5peak binary at ...` | the daemon is not built: `make` in the repository |
| `cannot find the pi5peak binary: this package is not inside a pi5peak checkout` | the package was installed elsewhere: set `PI5PEAK_HOME` to the repository |
| `pi5peak: cannot open ...` naming a model's file | the model is missing: run `./install.sh` again |
| `...: its parts have other sizes than the model's`, `weight file: truncated` (speech recognition) | the weight file is damaged: delete the file the message names, and it is made again from the checkpoint |
| `pi5peak exited with code ... while loading` | it ended without a message, for example because the memory ran out |
| `pi5peak did not become ready within ... s` | loading took longer than `open(timeout=...)`: the first start after a reboot reads the weights from the SD card (about 23 s); on a 4 GB Pi it can take longer |

The first start after a reboot is slower than later ones (about 23 s instead of 1 s), because
the weights are read from the SD card into memory.

## Logs and services

- The daemon writes its log to the standard error of the Python program that started it.
- The web UI service: `journalctl -u pi5peak-webui` (also the address with the access key);
  `sudo systemctl disable --now pi5peak-webui` stops it for good.
- `pi5peak: note: nice -10 not set` or `real-time priority 10 for the speech not set`: the
  priority limits are missing (log in again after the installer wrote them, or a systemd unit of
  your own needs `LimitNICE=-10` and `LimitRTPRIO=20`); the pipeline runs, but another program on
  the Pi can then make its speech stop and go on.
- The installer's CPU governor unit is `cpu-performance.service`; `sudo systemctl disable
  cpu-performance` returns to the default governor after the next boot.
