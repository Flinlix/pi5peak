// What the three sources of the session share (session.cpp, session_reply.cpp, session_tools.cpp):
// the chat format's tokens and small helpers. Not part of the public header.
#pragma once

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

#include "g4/session.h"
#include "gguf.h"
#include "mtp.h"
#include "common/newfile.h"
#include "threadpool.h"
#include "tokenizer.h"
#include "weightfile.h"

namespace g4 {

constexpr int32_t BOS = 2, TURN = 105, END_TURN = 106, NL = 107, USER = 2364, MODEL = 4368, SYSTEM = 9731, EOS = 1;
// tool tags (docs/reference/gemma4-tool-calling.md)
constexpr int32_t TOOL_DECL = 46, TOOL_DECL_END = 47, CALL = 48, CALL_END = 49, TOOL_RESP = 50;
constexpr int32_t CHANNEL = 100, CHANNEL_END = 101;   // a thought channel (thinking is off; the model may still open one)
inline double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline std::string trim(const std::string &s) {
    size_t a = s.find_first_not_of(" \t\n\r"), b = s.find_last_not_of(" \t\n\r");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}
inline bool cancelled(const std::atomic<bool> *c) { return c && c->load(std::memory_order_relaxed); }
inline const std::vector<int32_t> kCloseAndOpenUser = {END_TURN, NL, TURN, USER, NL};
inline const std::vector<int32_t> kGenPrompt = {END_TURN, NL, TURN, MODEL, NL};
// A tool response block: the frame with its tags, the result as plain text (a tag inside a
// result must not close the block early or forge a call; docs/reference/gemma4-tool-calling.md), and neither
// must the name of a tool that does not exist, which the model wrote
inline std::vector<int32_t> response_tokens(const Tokenizer &tok, const std::string &name, const std::string &text) {
    std::vector<int32_t> o = tok.encode(tools::response_open(name.find('<') == std::string::npos ? name : "unknown"));
    const auto body = tok.encode_text(text), end = tok.encode(tools::response_close());
    o.insert(o.end(), body.begin(), body.end());
    o.insert(o.end(), end.begin(), end.end());
    return o;
}

}  // namespace g4
