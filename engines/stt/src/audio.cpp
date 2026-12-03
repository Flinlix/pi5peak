#include "pk/audio.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace stt {

int read_wav(const std::string &path, std::vector<float> &out) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<uint8_t> d;
    uint8_t buf[1 << 16]; size_t r;
    while ((r = fread(buf, 1, sizeof buf, f)) > 0) d.insert(d.end(), buf, buf + r);
    fclose(f);
    auto u16 = [&](size_t o) { uint16_t v; memcpy(&v, &d[o], 2); return v; };
    auto u32 = [&](size_t o) { uint32_t v; memcpy(&v, &d[o], 4); return v; };
    if (d.size() < 12 || memcmp(&d[0], "RIFF", 4) || memcmp(&d[8], "WAVE", 4)) throw std::runtime_error(path + ": not a WAV file");
    int fmt = 0, ch = 0, rate = 0, bits = 0;
    size_t o = 12;
    while (o + 8 <= d.size()) {
        uint32_t n = u32(o + 4);
        if (o + 8 + n > d.size()) n = (uint32_t)(d.size() - o - 8);
        if (!memcmp(&d[o], "fmt ", 4) && n >= 16) {
            fmt = u16(o + 8); ch = u16(o + 10); rate = (int)u32(o + 12); bits = u16(o + 22);
            if (fmt == 0xFFFE && n >= 26) fmt = u16(o + 32);  // WAVE_FORMAT_EXTENSIBLE: sub-format
        } else if (!memcmp(&d[o], "data", 4)) {
            if (!ch) throw std::runtime_error(path + ": data before fmt");
            // checked before the frame size is used, so a bad fmt chunk cannot divide by zero
            if (!((fmt == 1 && bits == 16) || (fmt == 3 && bits == 32) || (fmt == 1 && bits == 32)))
                throw std::runtime_error(path + ": unsupported WAV format " + std::to_string(fmt) + "/" + std::to_string(bits));
            const size_t frame = (size_t)ch * (bits / 8);
            const size_t frames = n / frame;
            out.resize(frames);
            const uint8_t *p = &d[o + 8];
            for (size_t i = 0; i < frames; i++) {
                const uint8_t *s = p + i * frame;
                if (fmt == 1 && bits == 16) { int16_t v; memcpy(&v, s, 2); out[i] = v / 32768.f; }
                else if (fmt == 3) { float v; memcpy(&v, s, 4); out[i] = v; }
                else { int32_t v; memcpy(&v, s, 4); out[i] = (float)(v / 2147483648.0); }
            }
            return rate;
        }
        o += 8 + n + (n & 1);
    }
    throw std::runtime_error(path + ": no data chunk");
}

Vocab::Vocab(const std::string &path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::string line;
    while (std::getline(in, line)) {
        size_t t = line.find('\t');
        pieces_.push_back(t == std::string::npos ? line : line.substr(0, t));
    }
}

}  // namespace stt
