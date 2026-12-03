// Failures on demand, for build/pi5peak_fail only (tests/failure_test.py). That program is the daemon's
// own objects and libraries, linked with --wrap (tests/fail_wrap.flags): the linker sends the pipeline's calls of the
// functions below here, and the sources and the normal daemon stay as they are.
//
// The file named by PI5PEAK_FAIL_FILE holds "POINT N": the N-th call of POINT from then on fails
// (an exception, or an error code for the sound device), once. The file is taken when a point is next
// reached, and FILE.hit is written when it fails, so that the test knows that it did.
#include <errno.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include "../../engines/llm/src/session.h"
#include "../../engines/stt/src/recognizer.h"
#include "../../engines/stt/src/stream.h"
#include "../../engines/tts/src/synth.h"

using Str = std::string;
using Cancel = const std::atomic<bool> *;

// Whether this call of the point is the one to fail.
static bool fails(const char *point) {
    static std::mutex m;
    static Str wanted;
    static int left = 0;
    const char *path = getenv("PI5PEAK_FAIL_FILE");
    if (!path) return false;
    std::lock_guard<std::mutex> l(m);
    if (access(path, R_OK) == 0) {
        std::ifstream(path) >> wanted >> left;
        unlink(path);
    }
    if (wanted != point || --left > 0) return false;
    wanted.clear();
    std::ofstream(Str(path) + ".hit") << point;
    return true;
}
static void fail(const char *point) {
    if (fails(point)) throw std::runtime_error(Str("made to fail: ") + point);
}

// A member function is called as a function whose first parameter is the object (the AArch64 C++ ABI).
#define WRAP0(point, ret, symbol, self) \
    extern "C" ret __real_##symbol(self *); \
    extern "C" ret __wrap_##symbol(self *s) { fail(point); return __real_##symbol(s); }
#define WRAP1(point, ret, symbol, self, A) \
    extern "C" ret __real_##symbol(self *, A); \
    extern "C" ret __wrap_##symbol(self *s, A a) { fail(point); return __real_##symbol(s, a); }
#define WRAP2(point, ret, symbol, self, A, B) \
    extern "C" ret __real_##symbol(self *, A, B); \
    extern "C" ret __wrap_##symbol(self *s, A a, B b) { fail(point); return __real_##symbol(s, a, b); }

WRAP1("stt.stream", std::unique_ptr<stt::Stream>, _ZNK3stt10Recognizer6streamENS_12StreamConfigE, const stt::Recognizer, stt::StreamConfig)
WRAP0("stt.step", bool, _ZN3stt6Stream4stepEv, stt::Stream)
WRAP0("stt.finish", Str, _ZN3stt6Stream6finishB5cxx11Ev, stt::Stream)

WRAP2("llm.user_partial", void, _ZN2g47Session12user_partialERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEPKSt6atomicIbE, g4::Session, const Str &, Cancel)
WRAP2("llm.truncate", void, _ZN2g47Session19truncate_last_replyERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEES8_, g4::Session, const Str &, const Str &)
WRAP2("llm.begin", void, _ZN2g47Session5beginERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKSt6vectorINS_8ToolSpecESaISA_EE, g4::Session, const Str &, const std::vector<g4::ToolSpec> &)
WRAP2("llm.inject", void, _ZN2g47Session6injectERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEPKSt6atomicIbE, g4::Session, const Str &, Cancel)
WRAP1("llm.idle", bool, _ZN2g47Session9idle_workEPKSt6atomicIbE, g4::Session, Cancel)
using Stop = std::function<bool()>;
extern "C" bool __real__ZN2g47Session9speculateERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEiRKSt8functionIFbvEE(g4::Session *, const Str &, int, const Stop &);
extern "C" bool __wrap__ZN2g47Session9speculateERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEiRKSt8functionIFbvEE(g4::Session *s, const Str &t, int n, const Stop &stop) {
    fail("llm.speculate");
    return __real__ZN2g47Session9speculateERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEiRKSt8functionIFbvEE(s, t, n, stop);
}
// llm.reply fails before the reply; llm.piece inside it, after the pipeline got its N-th piece of text
extern "C" g4::ReplyStats __real__ZN2g47Session5replyERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKSt8functionIFvS8_EEPKSt6atomicIbE(g4::Session *, const Str &, const g4::TextCallback &, Cancel);
extern "C" g4::ReplyStats __wrap__ZN2g47Session5replyERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKSt8functionIFvS8_EEPKSt6atomicIbE(g4::Session *s, const Str &t, const g4::TextCallback &cb, Cancel c) {
    fail("llm.reply");
    const g4::TextCallback piece = [&](const Str &p) { cb(p); fail("llm.piece"); };
    return __real__ZN2g47Session5replyERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKSt8functionIFvS8_EEPKSt6atomicIbE(s, t, piece, c);
}

WRAP1("tts.set_voice", void, _ZN3p405Synth9set_voiceERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE, p40::Synth, const Str &)
WRAP1("tts.next", int, _ZN3p409Utterance4nextEPf, p40::Utterance, float *)
WRAP2("tts.extend", void, _ZN3p409Utterance6extendERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEb, p40::Utterance, const Str &, bool)
WRAP2("tts.start_partial", std::unique_ptr<p40::Utterance>, _ZNK3p405Synth13start_partialERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERNS_5NoiseE, const p40::Synth, const Str &, p40::Noise &)
WRAP2("tts.start", std::unique_ptr<p40::Utterance>, _ZNK3p405Synth5startERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERNS_5NoiseE, const p40::Synth, const Str &, p40::Noise &)

// ALSA's "null" microphone gives silence at once; here it gives it at the real rate
extern "C" long __real_snd_pcm_readi(void *, void *, unsigned long);
extern "C" long __wrap_snd_pcm_readi(void *pcm, void *data, unsigned long frames) {
    if (fails("alsa.read")) return -ENODEV;
    std::this_thread::sleep_for(std::chrono::microseconds(frames * 1000000 / 16000));
    return __real_snd_pcm_readi(pcm, data, frames);
}

// ALSA's "null" device takes everything at once; here it takes it at the real rate, as a speaker
extern "C" long __real_snd_pcm_writei(void *, const void *, unsigned long);
extern "C" long __wrap_snd_pcm_writei(void *pcm, const void *data, unsigned long frames) {
    if (fails("alsa.write")) return -ENODEV;   // as when a USB device is unplugged
    std::this_thread::sleep_for(std::chrono::microseconds(frames * 1000000 / 24000));
    return __real_snd_pcm_writei(pcm, data, frames);
}
