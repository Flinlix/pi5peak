# Devices and the button

The daemon owns the sound devices and the button; Python names them. Each of the three keys
of the configuration is optional: without it, the program takes that device's place.

## Loudspeaker: `playback`

| key | default | meaning |
|---|---|---|
| `device` | `"default"` | the ALSA device (`aplay -L` lists them); a `plughw:` name converts rate and format |
| `channels` | `1` | the mono reply is copied to every channel |
| `period_ms` | `10` | the device's period |
| `periods` | `3` | the buffer is `periods` x `period_ms`, the floor of the output latency |

Without `playback`, the reply's audio arrives as `audio_out` events (24 kHz mono 16-bit, base64).

## Microphone: `capture`

| key | default | meaning |
|---|---|---|
| `device` | `"default"` | the ALSA device (`arecord -L`) |
| `channels` | `1` | channels the device delivers |
| `speech_channel` | `0` | the channel that holds the speech; on a microphone array, its processed (beamformed) channel |
| `period_ms` | `20` | the capture period |

The pipeline needs 16 kHz; a `plughw:` device converts. Without `capture`, send the audio with
{meth}`~pi5peak.Pi5peak.send_audio`, continuously: the 300 ms before a press go into the
utterance.

## Push-to-talk: `button`

| key | default | meaning |
|---|---|---|
| `chip` | `"/dev/gpiochip0"` | the GPIO chip (`gpioinfo` lists the lines) |
| `line` | `17` | the line |
| `active_low` | `true` | pressed means low: a button from the line to ground |
| `bias` | `"pull-up"` | `"pull-up"`, `"pull-down"`, `"disabled"` or `"as-is"` |
| `debounce_ms` | `10` | the kernel's debounce |

Without `button`, call {meth}`~pi5peak.Pi5peak.press` and {meth}`~pi5peak.Pi5peak.release`.
With it, `press` and `release` events report the button (`source: "button"`).

## The ReSpeaker 4-mic USB array

```python
DEVICE = "plughw:CARD=ArrayUAC10,DEV=0"
config = {
    "playback": {"device": DEVICE},
    "capture": {"device": DEVICE, "channels": 6, "speech_channel": 0},   # 0: processed, 1-4: raw
    "button": {"chip": "/dev/gpiochip0", "line": 17},
}
```

The whole program is `examples/device_assistant.py`. The user needs the groups `audio` and
`gpio` (the installer adds them; they apply after the next login).
