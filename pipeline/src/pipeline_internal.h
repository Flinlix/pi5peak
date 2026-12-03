// What the three sources of the pipeline share (pipeline.cpp, pipeline_reply.cpp,
// pipeline_speech.cpp): constants of the turn and small helpers. Not part of the public header.
#pragma once

#include <pthread.h>
#include <sys/resource.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include "pipeline.h"

namespace vp {

// The reply's first frames are made on all cores while the LLM waits (decision 0002) until
// kBoostLead of audio is queued, at most kBoostFrames frames: a lead for the frames that follow on
// one core (65 ms each while the LLM decodes) and a growing sentence's extensions; counted in
// audio, because the silence before the first words is not played (decision 0015)
constexpr int64_t kBoostLead = Sink::kRate / 4;
constexpr int kBoostFrames = 8;
// the incremental speech's position in its text (speak_growing): kBytesPerFrame bytes of the
// normalized text a frame (fast speech: 1.15 to 1.67 were measured); extended when it comes
// within kMarginBytes of the text's end, waits for text within kLastBytes of it
constexpr double kBytesPerFrame = 1.7;
constexpr int kMarginBytes = 20, kLastBytes = 6;
// start_lead_tokens (decision 0030): the speech a start on b bytes gives before it waits for text,
// from the start on: (b - kLastBytes) / kBytesPerFrame frames of 80 ms, less the leading silence
// (about 150 ms, not played), and about 75 ms from the start to the first audio; the boost slows
// the LLM by about kBoostSlowMs; pieces closer than kBurstMs come from the speculation at once
constexpr double kLeadSilenceMs = 150, kStartToAudioMs = 75, kBoostSlowMs = 110, kBurstMs = 30;
constexpr size_t kMinStartBytes = 12;
inline double start_speech_ms(size_t bytes) {
    return bytes <= (size_t)kLastBytes ? 0 : (double)(bytes - kLastBytes) / kBytesPerFrame * 80.0 - kLeadSilenceMs + kStartToAudioMs;
}
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
inline void pin_self(int cpu) {
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}
inline std::string trim(const std::string &s) {
    size_t a = s.find_first_not_of(" \t\n\r"), b = s.find_last_not_of(" \t\n\r");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

// The text up to its last complete word: a word is complete when a space or a line break follows it.
inline std::string complete_words(const std::string &p) {
    const size_t cut = p.find_last_of(" \n");
    return cut == std::string::npos ? "" : trim(p.substr(0, cut));
}

// The word still being written: what follows the last space or line break, if it is letters only
// (ASCII, and the two-byte Latin letters) and whole characters; otherwise empty.
inline std::string open_word(const std::string &p) {
    const size_t cut = p.find_last_of(" \n");
    if (cut == std::string::npos || cut + 1 == p.size()) return "";
    const std::string w = p.substr(cut + 1);
    for (size_t i = 0; i < w.size(); i++) {
        const unsigned char c = (unsigned char)w[i];
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) continue;
        if (c < 0xC3 || c > 0xC9 || i + 1 == w.size()) return "";
        const unsigned char d = (unsigned char)w[++i];
        if ((d & 0xC0) != 0x80 || (c == 0xC3 && (d == 0x97 || d == 0xB7))) return "";   // U+00D7, U+00F7
    }
    return w;
}

inline int count_words(const std::string &g) {
    int words = 0;
    for (size_t i = 0; i < g.size(); i++) words += (i == 0 || g[i - 1] == ' ' || g[i - 1] == '\n') && g[i] != ' ' && g[i] != '\n';
    return words;
}
inline const char *stop_name(g4::StopReason r) {
    switch (r) {
        case g4::StopReason::EndOfTurn: return "end";
        case g4::StopReason::TokenLimit: return "token_limit";
        case g4::StopReason::Interrupted: return "interrupted";
        case g4::StopReason::ContextFull: return "context_full";
        case g4::StopReason::ToolCall: return "tool_call";
    }
    return "?";
}

// in pipeline.cpp
void set_nice(int nice);
bool set_realtime(int prio);
std::string model_dir(const Config &c, const std::string &language);

}  // namespace vp
