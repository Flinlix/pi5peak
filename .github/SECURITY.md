# Security

## Reporting a problem

Please report a security problem privately: open the **Security** tab of the
[repository](https://github.com/Flinlix/pi5peak) and press **Report a vulnerability**. Please do
not write about it in a public issue first.

Useful in a report: the version or commit, how pi5peak was started (the Python package, the web
UI and its options, or the service), and the steps or the input that show the problem. Remove
access keys, tokens and private conversations from logs.

Only the newest release gets security fixes. There is one maintainer, so no reply time is promised.

## What protects what

- **The daemon's socket** takes one client and belongs to the user who started the daemon (mode
  0600). The socket file is removed once the client is connected. That client is trusted: it
  chooses the files, the devices and the tools. A message that crashes the daemon is still a bug
  worth reporting.
- **The web UI on localhost** asks for no key. Every account and program on the Pi can open it,
  hear the conversation and talk.
- **The web UI on the network** (`--tls`, or `--host` with another address) asks for an access
  key. Whoever has the key can hear the conversation and talk, change the voice, the system
  prompt and the wake word, and start a new conversation. A way around the key, or a way for
  another website to use an open session, is a vulnerability.
- **The certificate** of `--tls` is made on the Pi, so a browser cannot check it by itself.
  Compare its fingerprint as the [web UI guide](https://flinlix.github.io/pi5peak/guide/webui/)
  says before you accept it. Without `--tls`, the key and the conversation cross the network
  unencrypted. Neither mode is meant for the open internet.
- **Tools** are functions of your own program and run with its rights. The model chooses when to
  call them and with which arguments, and what it hears can influence that. The arguments are
  checked against the tool's declaration, but that does not make a dangerous action safe: a tool
  should allow only what anyone who can talk to the assistant may do.
- **Text from outside** (what was said, tool results, the system prompt) is written into the
  model's context as plain text. Text that becomes one of the model's control tokens, and so
  could forge a turn or a tool call, is a vulnerability. Text that merely talks the model into
  something is a limit of language models, which the choice of tools has to allow for.
- **Model and voice files**: the install scripts take them from fixed revisions and compare
  their SHA-256 checksums. Use other files only if you trust where they come from. A damaged file should give
  an error; if it crashes pi5peak or makes it read outside the file, please report it.
- **The microphone**: in the hands-free mode, what is said near it is transcribed on the Pi, also
  when it was not meant for the assistant. A wake word decides what is answered, not who may
  speak, so it is not a protection.

The engines run on the Pi and need no network once the models are installed. What your own tools
send elsewhere is up to them.
