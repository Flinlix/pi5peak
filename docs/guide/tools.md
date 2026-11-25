# Tools

A tool is a Python function the model may call while it answers. Its description is its
docstring; its parameters are its typed arguments.

```python
from typing import Annotated, Literal

@assistant.tool
def set_light(room: Literal["Küche", "Wohnzimmer"], on: bool) -> str:
    "Schaltet das Licht in einem Raum ein oder aus."
    return f"Licht im {room} ist {'an' if on else 'aus'}."

@assistant.tool
def set_timer(minutes: Annotated[int, "Dauer in Minuten"], label: str = "Timer") -> dict:
    "Stellt einen Timer."
    ...
```

Types: `str`, `int`, `float`, `bool`, `list[...]`, `tuple[X, ...]`, `dict`, `Literal[...]`
and an `Enum` (their values all of one type), `X | None`, and `Annotated[X, "description"]`;
a parameter with a default is optional. An `Enum` parameter receives the member, a `tuple` a
tuple. The daemon learns the tools at {meth}`~pi5peak.Pi5peak.open` and {meth}`~pi5peak.Pi5peak.new_conversation`: a tool
declared while running is offered from the next `new_conversation()`.

## What happens to a call

- The text before a call is spoken; the call itself never is.
- A str result goes into the model's context as it is, anything else as JSON. A dict with an
  `"error"` key is a failure, and its `"message"` is what the model is told. An exception
  (also logged), an unknown tool or wrong arguments are told to the model as a failure, which
  it can explain.
- While the button is held, a drafted call is written but runs only after the release: no
  tool runs on words the user may still take back.
- A press while a tool runs answers it as not run; a result that does not come within
  `tool_timeout_s` is answered as timed out. Under `registry` the function still runs to its
  end (a thread cannot be stopped), so its effect happens, but the model never sees its result.

## Policies

`tool_policy` (an argument of {class}`~pi5peak.Pi5peak`) decides what a call does:

| policy | a call |
|---|---|
| `registry` | runs the declared function (the default) |
| `yield` | is a `tool_call` event that the program answers with {meth}`~pi5peak.Pi5peak.tool_result`; no function runs |
| `withhold` | is never written: the model answers without tools |
| `refuse` | is answered as refused, and the model says so |

`max_calls` limits the calls in one answer (under `yield`, a call past it is answered
`tool_limit_reached` by the daemon, without a `tool_call` event); `tool_timeout_s` is how long a
result may take (under `registry` and `yield`).

A tool's result and injected text are context for the model: a tool tag written in them stays
plain text, so they cannot forge a call. The model may still act on what they say, as on
anything in its context: text from the web or a calendar can steer it.

Under `registry` a function runs as soon as the model calls it, and what the model calls follows
what it hears: anyone the microphone hears, or who can use the web UI, chooses the calls and
their arguments (a `str` parameter is free text). A tool with an effect in the world (a door, a
command, a purchase) should check its arguments, or run under `yield` and ask first.

Under `yield`, the program decides what a call does: it may ask first, run it elsewhere, or
answer it from a tool declared by its spec alone ({meth}`~pi5peak.Pi5peak.declare`). The answer
follows the rules of a result above, and may come from any thread; a handler that takes long
holds up the events after it, so slow work belongs on a thread of its own.

```python
assistant = Pi5peak({...}, tool_policy="yield")
assistant.declare({"name": "get_weather", "description": "Das Wetter in einer Stadt.",
                   "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                  "required": ["city"]}})

@assistant.on("tool_call")
def answer(e):
    if e["name"] == "get_weather":
        assistant.tool_result(e["id"], {"city": e["arguments"]["city"], "sky": "sonnig"})
    else:
        assistant.tool_result(e["id"], {"error": "unknown_tool", "message": "kein solches Werkzeug"})
```

Whether a model calls a tool depends on the system prompt: Gemma E2B calls its tools under
"Antworte kurz auf Deutsch", not under "Antworte in ganzen Sätzen". `examples/tools.py` has
three tools.
