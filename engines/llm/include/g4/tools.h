// Tool calling in Gemma 4's native format, with the semantics of llama-cpp-conversation
// (docs/reference/tool-semantics-reference.md, docs/reference/gemma4-tool-calling.md, docs/decisions/0012).
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "common/json.h"

namespace g4 {

// A declared tool: {"name", "description", "parameters": JSON schema object}, or the same
// wrapped as {"type": "function", "function": {...}}.
struct ToolSpec {
    std::string name, description;
    common::Json parameters;   // Null: no parameters
    static ToolSpec from_json(const common::Json &j);
};

// Per reply: refuse (default) reads a call and answers that no tool runs; withhold never lets
// the model open a call; yield hands each call to the caller and leaves the turn open for
// inject_tool_result(); registry calls the runner and goes on. Yield and registry allow
// max_calls calls per reply: a call past it is answered tool_limit_reached by the engine (not
// handed to the caller), and once they are spent no further call is drawn.
enum class ToolPolicy { Refuse, Withhold, Yield, Registry };

struct ToolCall {
    std::string id, name;
    common::Json arguments;            // an object
    // "ok" (handed over / run), "unreadable", "unknown_tool", "wrong_arguments", "refused",
    // "limit", "unfinished" (cut by a cancel or the token limit), "not_run"
    std::string status;
    std::string text;          // the call as the model wrote it (between the call tags)
    std::string result;        // what was written back (after the call ran / was answered)
};

// registry policy: run a call, return its result: text, or a JSON document. A JSON object with
// an "error" key is a failure (its "message" is reworded for the model). Exceptions are caught
// and written as {"error": "tool_raised", "message": "<what>"}.
using ToolRunner = std::function<std::string(const ToolCall &)>;

struct ToolOptions {
    ToolPolicy policy = ToolPolicy::Refuse;
    int max_calls = 10;        // calls per reply, yield and registry
    ToolRunner runner;         // registry only
};

namespace tools {
// "declaration:NAME{...}" as the chat template's format_function_declaration writes it.
std::string render_declaration(const ToolSpec &t);
// The text between <|tool_call> and <tool_call|> ("call:NAME{k:v,...}", strings quoted with
// <|"|>). Strict: leftover text, duplicate keys, unclosed values, depth > 100 or non-object
// arguments are unreadable. A bare word is read as text where the schema says string.
bool parse_call(const std::string &text, const std::vector<ToolSpec> &specs, std::string &name, common::Json &args);
// "" if the arguments fit the schema, else the reason (as the reference words it).
std::string check_arguments(const ToolSpec &t, const common::Json &args);
// {"error": kind, "message": "the tool call failed: <message>. try again|do not call again"}
std::string failure(const std::string &kind, const std::string &message, bool may_call_again);
// A result from a runner or the caller: reworded if it is a failure object; "" if it is fine.
// Sets failed. Text that is not JSON is a plain text result.
std::string normalize_result(const std::string &result, bool may_call_again, bool &failed);
// The cache text after <|tool_response>: "response:NAME{value:<|"|>TEXT<|"|>}<tool_response|>",
// that is response_open(name) + TEXT + response_close(). TEXT is model context like any other
// text: the session encodes it with Tokenizer::encode_text, so tags written in a result stay text.
std::string response_block(const std::string &name, const std::string &text);
std::string response_open(const std::string &name);
std::string response_close();
std::string new_call_id(uint64_t &state);   // "call" + 5 base-36 digits
}  // namespace tools

}  // namespace g4
