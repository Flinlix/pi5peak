# Tool semantics of llama-cpp-conversation (the reference this engine follows)

Read from [Flinlix/llama-cpp-conversation](https://github.com/Flinlix/llama-cpp-conversation)
(then named Flinlix/faster-llama-chat; `llama_cpp_conversation/`, docs/decisions, tests) on
2026-11-24. File references are to that repository. The Gemma 4 wire format is in
`gemma4-tool-calling.md`.

## Declaration and policy
- Tools are declared at `begin(messages, tools=specs)`; each spec is
  `{name, description, parameters (JSON schema object)}`. Duplicate names and names or
  parameters containing tags are refused (wrapper.py:156, tools.py:177-231).
- The policy is chosen per request: `reply(text, tool_call_policy=None|"withhold"|"refuse"|"yield"|registry, max_calls)`.
  `None` keeps the open turn's policy, else `"refuse"`. `max_calls` only with a registry
  (default 10); tool timeout 60 s (wrapper.py:1080-1122, config.py:172-173).

## Policies
- **withhold**: the call-opening token is never drawn (logit bias). Nothing is written.
- **refuse**: a call is read, kept in the cache, never shown, and answered with
  `{"error":"tools_not_run","message":"no tool can be run for this request"}` (through the
  failure wording, "do not call again"); later rounds withhold the opening token.
- **yield**: text streams; when generation ends each readable call is handed to the caller as
  `ToolCall(name, arguments, id, status, text)`. The turn stays open; the caller injects the
  results in call order (`inject_tool_result(id, result)`; out of order ->
  "results are owed in the order the model asked for them"), then `reply()` with no text.
- **registry**: each readable call is reported just before it runs, then run (own thread,
  timeout); the result is written and generation continues until the model answers. Every
  call handed over (and every unreadable call) spends one of `max_calls`. Past the budget a
  call gets `{"error":"tool_limit_reached","message":"no tool calls left in this turn; the limit is N"}`;
  at budget 0 the next round withholds the opening token.
- Too little context room for the shortest call: the opening token is withheld under every
  policy.

## Failures (all written into the cache, told to the model)
- Wording: `message` becomes `"the tool call failed: {message}. try again"` (calls left, or
  yield) or `"... do not call again"` (refuse, no calls left); other keys kept.
- `unknown_tool`: `no tool named 'X' is registered`.
- `wrong_arguments`: `missing a required argument: 'x'`, `got an unexpected keyword argument 'x'`,
  `{param} must be text|an integer|a number|true or false|a list|an object, not {value!r}`,
  `{param} must be one of [...], not ...`, `the arguments must be an object of named values, not ...`.
- `tool_raised`: `{ExcType}: {msg}`. `tool_timeout`: `the tool did not return within {s} s`.
- `unwritable_result`: `a tool result must be text or what JSON can write: {Exc}: {msg}`.
- A tool's own dict with `error` is a failure too.
- `unreadable_call`: `the call could not be read`, under the name `unknown`; strict parse
  (leftover text, duplicate key, unclosed value, depth > 100, non-object arguments). At most 3
  unreadable calls in a row, then the opening token is withheld; the third says "do not call again".
- `not_run` (raw, no prefix): `{"error":"not_run","message":"the call was not run: the user asked something new"}`,
  when a new question closes a turn with owed calls.

## Rendering and streaming
- A str result is written as is, anything else as `json.dumps(result)` (ensure_ascii,
  `", "`/`": "` separators). On Gemma 4 every result is written
  `<|tool_response>response:NAME{value:<|"|>TEXT<|"|>}<tool_response|>`.
- Generation stops at `<tool_call|>` (decoded without logits); a turn-end inside a call
  closes the call and reads it.
- Text before a call streams and stays the reply's content; no part of a call is shown.
  Only a possible prefix of the call opening is held back (none for a single token).
  Text after a result begins with "\n\n" if it would otherwise join without whitespace.
- An oversized result: evict old exchanges, then cut with `\n(cut: {kept} of {total} characters kept)`,
  then close the turn (`token_limit`, `result_dropped`).

## Cancellation and truncation
- Cancel stops within one token (`interrupted`); a call cut mid-way is `unfinished` and its
  tokens are not kept as a call; results already written stay, the rest stay owed.
- A new question answers owed calls with `not_run`.
- `truncate_last_reply(keep_text)` is refused if the newest message holds a call; a reply
  that called tools keeps its tokens verbatim (never re-rendered); truncated to nothing, the
  turn keeps its tokens up to its last call.
- Call ids: the model's id if new, else `call` + 5 base-36 digits.
