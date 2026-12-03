# Gemma 4 tool calling (from the GGUF chat template, docs/reference/gemma4-chat-template.jinja)

Special tokens, all single tokens:

| Token | Id |
|---|---|
| `<\|tool>` | 46 |
| `<tool\|>` | 47 |
| `<\|tool_call>` | 48 |
| `<tool_call\|>` | 49 |
| `<\|tool_response>` | 50 |
| `<tool_response\|>` | 51 |
| `<\|"\|>` (string quote) | 52 |

Ids 48–52 are user-defined (type 4), so llama.cpp matches them in text. The engine writes them
only where it builds the frame itself (declarations, response blocks). Text from outside (the
system prompt, transcripts, injected text, tool results, a cut mark) is encoded with
`Tokenizer::encode_text`, so a tag written in it stays plain text: a tool result that holds
`<tool_response|>` or `<|tool_call>` cannot close its block early or forge a call. A result is
model context like any other text.

- **Declarations** go at the end of the system turn, one per tool:
  `<|tool>declaration:NAME{description:<|"|>…<|"|>,parameters:{properties:{ARG:{description:<|"|>…<|"|>,type:<|"|>STRING<|"|>},…},required:[<|"|>ARG<|"|>],type:<|"|>OBJECT<|"|>}}<tool|>`
  - Keys are sorted (dictsort).
  - Types are upper-case.
  - Strings are quoted with `<|"|>`.
- **Call:** inside the model turn, the model writes `<|tool_call>call:NAME{ARG:VALUE,…}<tool_call|>`.
  - Argument keys are not quoted.
  - A string value is quoted as `<|"|>…<|"|>`.
  - Numbers, true, false and null are bare.
  - Lists are written `[…]` and maps `{…}`.
- **Result:** the next token the model writes is `<|tool_response>` (already a stop token). The runtime appends `response:NAME{KEY:VALUE,…}<tool_response|>`. A result that is not a mapping is written `response:NAME{value:…}`. The model then continues the same turn and ends it with `<turn|>`.
- **History render:** a past model turn renders its calls first, then the responses, then its text. A reply generated as "text, call, text" is kept in the cache as generated (rule 6).
