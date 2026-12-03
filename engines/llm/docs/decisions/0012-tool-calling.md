# 0012: Tool calling and injection (llama-cpp-conversation semantics, Gemma 4 format)

Date: 2026-11-24. Status: accepted.

## What
- `begin(system, tools)`: declarations are written into the system turn exactly as the chat
  template renders them (`make tools-check`: byte-identical with jinja2 on enum, array, nested
  object, nullable and parameterless tools), so they are part of the system-prompt snapshot.
- `set_tool_options({policy, max_calls, runner})` applies to the following replies and to
  speculation. Policies as the reference (`docs/reference/tool-semantics-reference.md`):
  refuse (default), withhold (the call-opening token is never drawn, also in drafts and
  verification), yield (`reply` returns `StopReason::ToolCall`; `inject_tool_result(id, r)`,
  then `continue_reply`), registry (the runner is called and generation goes on, under
  max_calls).
- Every call is answered in the cache with the reference's failure wording (unreadable,
  unknown tool, wrong arguments, refused, limit, tool raised, not run); three unreadable
  calls in a row or a spent budget withhold further calls.
- Results are written `<|tool_response>response:NAME{value:<|"|>TEXT<|"|>}<tool_response|>`;
  a result too long for the context is cut with the reference's note; a call cut by a cancel
  or the token limit is dropped (`unfinished`). TEXT, like every text from outside (system
  prompt, transcripts, inject, cut mark), is encoded without matching the tool and channel
  tags (`Tokenizer::encode_text`), so a tag inside it stays text and cannot forge a call or a
  response; text without tags gives the same tokens as before.
- No part of a call is delivered; text after a result begins with a blank line if it would
  join the text before. Thought-channel tokens (`<|channel>` .. `<channel|>`, and a stray
  `<channel|>`) are kept as generated but never delivered (the model sometimes opens one
  although thinking is off; seen under withhold).
- Speculation (while the user speaks) may write a call but stops at its closing token: no
  tool runs before the final transcript. The live reply goes on from that token and runs the
  call at once (the call's tokens were already generated while the user spoke).
- A new question, partial, speculation or inject while a yielded call is owed answers it
  `not_run` and closes the turn. `truncate_last_reply` keeps a reply's tokens up to its last
  tool result and is refused while a result is owed.
- `inject(text)`: a system turn between turns (`<|turn>system\n..<turn|>\n`), no reply; it
  belongs to the open exchange (evicted with it).

## Deviations from the reference
- Unknown tools and wrong arguments are answered by the engine under every policy (the
  engine has the schemas), not handed to a yield caller.
- One call per round (the reference also stops at `<tool_call|>`).
- An oversized result is cut, without evicting first (eviction mid-reply would move the
  reply being generated).
- Later (0013): `max_calls` applies to yield too, worded and withheld as under registry.

## Measured
- `make tool-test` (real model, greedy): registry (get_time, set_timer{minutes:5}), yield +
  inject + continue, yield owed + new question (not_run), inject, truncation after a tool
  reply, refuse, withhold, speculation stopping before a call: every cache equals the
  template's render of the conversation (withhold: up to a thought channel kept as
  generated). `results/2026-11-24-tool-test/tool_test.jsonl`.
- `make test` (session_test): all 9 scenarios pass; a truncation no longer keeps a trailing
  whitespace-only token (the template trims a reply).
- No cost without tools: `g4 bench` alternated with the previous commit, mean TTFS
  729/728 ms vs 725/752 ms, identical replies and drafts (132/243 accepted).
