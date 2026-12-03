# Compatibility

What your program can rely on when you update pi5peak, and what the version number says.

## What is public

- **The Python package:** the names `pi5peak` exports and their signatures, as the
  [API reference](../reference.md) describes them.
- **The socket:** the messages, the config keys and the events with their fields, as the
  [socket protocol](../protocol.md) describes them.

Not public, so it can change in any release:
- Python names that begin with an underscore, the C++ libraries and their headers, and the
  command line apart from `pi5peak serve --socket PATH` and `pi5peak --version`;
- the web UI's page, its own messages, and its default system prompt;
- the wording of errors and logs (match on an event's `type` and `request`, not on its text);
- what the assistant answers, how it sounds and how long it takes, and the models;
- default values that tune the speed, the hands-free mode or the length of replies;
- the files it writes itself, such as caches and converted weights. They are made again when needed.

## What a version number says

A version is `MAJOR.MINOR.PATCH`:

| release | what it may do to the public interface |
|---|---|
| major | change or remove anything; the release notes say what |
| minor | add to it, such as a new method, an optional config key, a message, an event, or a field of an event |
| patch | nothing: it only fixes faults |

So a program should ignore events and fields it does not know. If something does not do what its
documentation says, a patch release may correct it, even if a program had come to rely on it.

Use the Python package and the daemon of the same version: the daemon refuses config keys it
does not know, so a newer package does not always work with an older daemon.

Between releases, `main` can hold additions that are not in any release yet.

## How it is checked

`make check` compares the interface with the list in `tools/checks/public_api.txt` (`tools/checks/api_check.py`)
and looks for every socket name in the protocol's page. After a deliberate change,
`python3 tools/checks/api_check.py --update` writes the list anew. Commit it with the change, so that the difference
shows which kind of release it needs. The check compares names and
signatures, not what they do: the tests and a review have to find a changed meaning.
