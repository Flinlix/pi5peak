# 0013. Yielded calls spend max_calls, as registry calls do

Date: 2026-11-25 (from an independent review)

## Context

The reference (`docs/reference/tool-semantics-reference.md`) applies `max_calls` only to a registry, and
0012 followed it: under yield every failure was worded "try again", and the caller had to keep
its own limit. The pipeline did, answering a yielded call past `max_calls` with
`{"error": "tool_limit_reached", ...}` through `inject_tool_result()`. That path worded it
"... the limit is N. try again" and never withheld the call-opening token, so a model that kept
calling got the same answer each round until `max_reply_tokens`. Under registry the same
limit says "do not call again" and no call follows.

## Decision

- Under yield, as under registry, each call (readable or not) spends one of `max_calls`
  (default 10). The engine answers a call past the budget with `tool_limit_reached` ("do not
  call again") itself, without handing it to the caller, and once the budget is spent the
  call-opening token is withheld: after the last allowed call the caller injects its result,
  and the model answers in text.
- The failure wording follows the budget: a failed result of the last allowed call, an unknown
  tool or wrong arguments say "do not call again" when no call is left, else "try again".
- One path for both policies; a caller that kept its own limit (the pipeline) never sees a
  call past it.

## Deviation from the reference

The reference leaves yield without a limit. A limit per reply is what a voice turn needs (the
reply's tokens are bounded anyway) and what the pipeline already promised for yield
(`pipeline/docs/reference/protocol.md`: `max_calls` applies to yield too).

## Measured

- `make tool-test`, scenario "yield limit" (real model, greedy): with `max_calls` 1 a failed
  result of the one call is written "... do not call again" and the model answers in text
  without a second call; with `max_calls` 0 the call is answered `tool_limit_reached` by the
  engine and not handed over. The cache equals the template's render. The seven scenarios of
  0012 give the same caches as before (`results/2026-11-24-tool-test/tool_test.jsonl`).
- No cost: the change is a counter and a flag per call.
