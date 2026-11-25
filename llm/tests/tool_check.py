#!/usr/bin/env python3
"""Compare each scenario's cache (stdin, lines of build/tool_test) with the chat template's render
of its messages (+ the open user turn). Control tokens appear in the cache as <id>. Every
scenario of tests/tool_test.cpp must be there: a missing line means the producer stopped early."""

import json
import re
import sys
import jinja2

SCENARIOS = [
    "registry",
    "yield",
    "inject",
    "truncate after tool",
    "refuse",
    "withhold",
    "speculation",
    "yield limit",
]

tpl = jinja2.Environment().from_string(open(sys.argv[1]).read())
ctrl = {"<bos>": "<2>", "<|turn>": "<105>", "<turn|>": "<106>"}
fails = 0
seen = []
for line in sys.stdin:
    d = json.loads(line)
    seen.append(d["name"])
    tools = [
        x if "function" in x else {"type": "function", "function": x}
        for x in d["tools"]
    ]
    want = (
        "<bos>"
        + tpl.render(
            messages=d["messages"],
            tools=tools,
            bos_token="",
            add_generation_prompt=False,
        )
        + "<|turn>user\n"
    )
    for a, b in ctrl.items():
        want = want.replace(a, b)
    got = d["cache"]
    # the tool tags as text, whether the cache holds them as control tokens or not
    got = got.replace("<46>", "<|tool>").replace("<47>", "<tool|>")
    # a reply that opened a thought channel is kept as generated (rule 6); the template strips
    # it (strip_thinking). Accept exactly that difference.
    stripped = re.sub(r"<\|channel>.*?<channel\|>", "", got, flags=re.S).replace(
        "<channel|>", ""
    )
    if want == got:
        print("PASS", d["name"])
    elif want == stripped:
        print("PASS", d["name"], "(a thought channel kept as generated)")
    else:
        fails += 1
        i = next(
            (k for k in range(min(len(want), len(got))) if want[k] != got[k]),
            min(len(want), len(got)),
        )
        print(
            "FAIL",
            d["name"],
            "at",
            i,
            "\n want ...",
            repr(want[max(0, i - 120) : i + 120]),
            "\n got  ...",
            repr(got[max(0, i - 120) : i + 120]),
        )
if seen != SCENARIOS:
    fails += 1
    print("FAIL scenarios: got", seen, "want", SCENARIOS)
sys.exit(1 if fails else 0)
