# The web UI

```bash
python3 pipeline/webui/server.py            # http://localhost:8080
python3 pipeline/webui/server.py --tls      # https://<pi>:8080 from another machine
```

The browser is the microphone, the push-to-talk button and the loudspeaker; the server drives
the same daemon through the Python package, with no devices configured. Hold the button or the
space bar to talk; the button shows whether the assistant listens, thinks or speaks. The page
shows the conversation as it is spoken (the unheard part of an interrupted answer struck
through), switches between all installed voices (those of the languages `./install.sh --languages` chose), and shows each answer's timings (from the release, or in hands-free from your last word, the pause included; the settings switch them off, for this browser). A voice
chooses the speech model of its language; the language of the answers is the system prompt's
(German by default), so for another language write the system prompt in it
([voices](voices.md)).

- A browser allows the microphone only on https or localhost. `--tls` makes a self-signed
  certificate (`~/.cache/pi5peak-webui`), so the browser asks once. The server prints the
  certificate's SHA-256 fingerprint next to its address: compare it with the one the browser's
  certificate view shows before you accept the certificate, or someone in between on the network
  could take the access key.
- On localhost the page needs no key: every account and program on the Pi can open it, hear the
  conversation and talk (the daemon's own socket is for its user only).
- Served beyond localhost (`--tls`, or `--host` with another address), the page needs an access
  key: the server makes one (`~/.cache/pi5peak-webui/key`) and prints its address with it
  (`https://<pi>:8080/?key=...`; for the service: `journalctl -u pi5peak-webui`). A browser that
  opened that address once keeps the key in a cookie (for ten years). Whoever has the key hears
  the conversation and can talk, so serve it on a trusted network and share the key only there;
  the service's journal, which the groups `adm` and `systemd-journal` can read, holds it too.
  To revoke the key, delete `~/.cache/pi5peak-webui/key` and restart the server: it makes a new
  one, and browsers with the old cookie are refused until they open the new address.
- `--host` with another address and no `--tls` works, with a warning: the key, its cookie and
  the conversation then cross the network in clear text, and the browser keeps the microphone
  off.
- Only a page from the server itself may open its WebSocket, so another website open in the
  same browser cannot reach the assistant.
- A browser whose connection is lost is noticed after about 20 s, and the button or the hands-free
  mode is free again. Before their key is checked, at most 64 connections may be open, and 16
  from one address. No other page may show this one in a frame.
- If the daemon ends on its own, the server ends with an error, and the service starts both again.
- Several browsers can be open at once and see the same conversation. The browser that holds
  the button is the microphone for that question; the others' microphones are not used.
- "Hands-free" under the button: just speak, and a pause ends the question (the daemon's
  hands-free mode); the button then interrupts the answer. The browser that switched it on is the
  microphone until it switches it off or leaves.
- "Wake word" in the settings (or `--wake-word`): hands-free, only questions with this word are
  answered. It applies to every browser; what is not answered is not kept in the history.
- Options: `--port`, `--host`, `--voice`, `--system` (the system prompt), `--max-tokens`.
- `./install.sh --webui-service` runs it as the systemd service `pi5peak-webui`.
