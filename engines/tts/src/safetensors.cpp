#include "safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <stdexcept>

#include "common/json.h"

namespace p40 {

SafeTensors::SafeTensors(const std::string &path) : path_(path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat st;
    fstat(fd, &st);
    size_ = (size_t)st.st_size;
    map_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map_ == MAP_FAILED) { map_ = nullptr; throw std::runtime_error("cannot map " + path); }
    // a constructor that throws runs no destructor: unmap here before the error goes on
    try { parse(); } catch (...) { munmap(map_, size_); map_ = nullptr; throw; }
}

// A size or an offset: a whole number that a double holds exactly (so not negative, infinite or NaN).
static int64_t whole(const common::Json &j, const std::string &where) {
    const double v = j.number();
    if (!(v >= 0 && v <= 9007199254740992.0) || v != std::floor(v)) throw std::runtime_error(where + ": a size that is no whole number from 0 to 2^53");
    return (int64_t)v;
}

void SafeTensors::parse() {
    const std::string &path = path_;
    const uint8_t *p = (const uint8_t *)map_;
    if (size_ < 8) throw std::runtime_error(path + ": too short for safetensors");
    uint64_t hn; memcpy(&hn, p, 8);
    if (hn > size_ - 8) throw std::runtime_error(path + ": header length out of range");
    common::Json h;
    try { h = common::Json::parse((const char *)p + 8, hn); } catch (const std::exception &e) { throw std::runtime_error(path + ": " + e.what()); }
    const uint8_t *base = p + 8 + hn;
    size_t data_size = size_ - 8 - hn;
    for (auto &kv : h.obj) {
        if (kv.first == "__metadata__") continue;
        StTensor t;
        t.dtype = kv.second.at("dtype").string();
        for (auto &d : kv.second.at("shape").arr) t.shape.push_back(whole(d, path + ": " + kv.first));
        const common::Json &off = kv.second.at("data_offsets");
        const size_t a = (size_t)whole(off[0], path + ": " + kv.first), b = (size_t)whole(off[1], path + ": " + kv.first);
        if (a > b || b > data_size) throw std::runtime_error(path + ": bad offsets for " + kv.first);
        t.data = base + a; t.nbytes = b - a;
        size_t es = t.dtype == "F32" ? 4 : (t.dtype == "BF16" || t.dtype == "F16") ? 2 : 0;
        if (!es) throw std::runtime_error(path + ": unsupported dtype " + t.dtype + " for " + kv.first);
        size_t bytes = es;
        bool too_big = false;
        for (int64_t d : t.shape) too_big = __builtin_mul_overflow(bytes, (size_t)d, &bytes) || too_big;
        if (too_big || bytes != t.nbytes) throw std::runtime_error(path + ": size mismatch for " + kv.first);
        t_[kv.first] = t;
    }
}

SafeTensors::~SafeTensors() { if (map_) munmap(map_, size_); }

const StTensor &SafeTensors::get(const std::string &name) const {
    auto it = t_.find(name);
    if (it == t_.end()) throw std::runtime_error(path_ + ": no tensor " + name);
    return it->second;
}

static float f16_to_f32(uint16_t h) {
    _Float16 x; memcpy(&x, &h, 2); return (float)x;
}

std::vector<float> SafeTensors::f32(const std::string &name, size_t expect) const {
    const StTensor &t = get(name);
    size_t n = t.numel();
    if (expect && n != expect)
        throw std::runtime_error(path_ + ": " + name + " has " + std::to_string(n) + " elements, expected " + std::to_string(expect));
    std::vector<float> o(n);
    if (t.dtype == "F32") memcpy(o.data(), t.data, n * 4);
    else {
        // copied: after a header of an odd length the values are not aligned
        auto at = [&](size_t i) { uint16_t h; memcpy(&h, t.data + 2 * i, 2); return h; };
        if (t.dtype == "BF16") for (size_t i = 0; i < n; i++) o[i] = bf16_to_f32(at(i));
        else for (size_t i = 0; i < n; i++) o[i] = f16_to_f32(at(i));
    }
    return o;
}

}  // namespace p40
