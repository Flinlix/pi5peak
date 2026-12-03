#!/usr/bin/env python3
"""Reference renders from the GGUF chat template (jinja2): the system block with tool
declarations, and each call as the template writes it. Output: one line per item, JSON strings."""

import json
import sys
import jinja2

tpl = open(sys.argv[1]).read()
tools = json.load(open(sys.argv[2]))
calls = json.load(open(sys.argv[3]))
env = jinja2.Environment()
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
t = env.from_string(tpl)
norm = [x if "function" in x else {"type": "function", "function": x} for x in tools]
s = t.render(
    messages=[{"role": "system", "content": "SYS"}],
    tools=norm,
    bos_token="",
    add_generation_prompt=False,
)
print(json.dumps(s, ensure_ascii=False))
for c in calls:
    m = [
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": c}]},
    ]
    r = t.render(messages=m, bos_token="", add_generation_prompt=False)
    a = r.index("<|tool_call>") + len("<|tool_call>")
    b = r.index("<tool_call|>")
    print(json.dumps(r[a:b], ensure_ascii=False))
