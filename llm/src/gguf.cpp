#include "gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <stdexcept>

namespace g4 {

namespace {
enum : uint32_t { T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 };

size_t scalar_size(uint32_t t) {
    switch (t) {
        case T_U8: case T_I8: case T_BOOL: return 1;
        case T_U16: case T_I16: return 2;
        case T_U32: case T_I32: case T_F32: return 4;
        case T_U64: case T_I64: case T_F64: return 8;
    }
    return 0;
}

// Every size and offset comes from the file, so each read is checked against the bytes left
// (as a count, never as a pointer sum that could wrap).
struct Cursor {
    const uint8_t *p, *end;
    size_t left() const { return (size_t)(end - p); }
    void need(uint64_t n, const char *what) const { if (n > left()) throw std::runtime_error(std::string("gguf: truncated ") + what); }
    template <class T> T rd() {
        need(sizeof(T), "file");
        T v; std::memcpy(&v, p, sizeof(T)); p += sizeof(T); return v;
    }
    std::string str() {
        uint64_t n = rd<uint64_t>();
        need(n, "string");
        std::string s((const char *)p, n); p += n; return s;
    }
    void skip_value(uint32_t t) {
        if (t == T_STR) { str(); return; }
        if (t == T_ARR) {
            uint32_t at = rd<uint32_t>(); uint64_t n = rd<uint64_t>();
            if (at == T_STR) { for (uint64_t i = 0; i < n; i++) str(); return; }
            const size_t es = scalar_size(at);
            if (es == 0) throw std::runtime_error("gguf: bad array type " + std::to_string(at));
            if (n > left() / es) throw std::runtime_error("gguf: truncated array");
            p += es * n;
            return;
        }
        const size_t es = scalar_size(t);
        if (es == 0) throw std::runtime_error("gguf: bad value type " + std::to_string(t));
        need(es, "value");
        p += es;
    }
};

size_t type_nbytes(uint32_t type, uint64_t n) {
    switch (type) {
        case GGML_F32: return 4 * n;
        case GGML_F16: case GGML_BF16: return 2 * n;
        case GGML_Q4_0: if (n % 32) break; return n / 32 * 18;
        case GGML_Q8_0: if (n % 32) break; return n / 32 * 34;
    }
    throw std::runtime_error("gguf: unsupported tensor type " + std::to_string(type));
}
}  // namespace

Gguf::Gguf(const std::string &path) {
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open " + path);
    struct stat st;
    if (fstat(fd_, &st) != 0 || st.st_size <= 0) { close(fd_); throw std::runtime_error("cannot read " + path); }
    size_ = st.st_size;
    map_ = (uint8_t *)mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (map_ == MAP_FAILED) { close(fd_); throw std::runtime_error("mmap failed"); }
    try {
        parse();
    } catch (...) {   // the destructor does not run for a constructor that throws
        munmap(map_, size_);
        close(fd_);
        throw;
    }
}

void Gguf::parse() {
    Cursor c{map_, map_ + size_};
    if (c.rd<uint32_t>() != 0x46554747) throw std::runtime_error("not a gguf file");
    if (c.rd<uint32_t>() != 3) throw std::runtime_error("gguf: only v3 supported");
    uint64_t n_t = c.rd<uint64_t>(), n_kv = c.rd<uint64_t>();
    for (uint64_t i = 0; i < n_kv; i++) {
        std::string key = c.str();
        GgufValue v; v.type = c.rd<uint32_t>();
        if (v.type == T_ARR) {
            const uint8_t *save = c.p;
            v.arr_type = c.rd<uint32_t>(); v.arr_n = c.rd<uint64_t>(); v.p = c.p;
            c.p = save; c.skip_value(T_ARR);
        } else { v.p = c.p; c.skip_value(v.type); }
        kv_[key] = v;
    }
    const int64_t align = has("general.alignment") ? get_int("general.alignment") : 32;
    if (align <= 0 || align > 65536) throw std::runtime_error("gguf: bad alignment");
    if (n_t > c.left() / 24) throw std::runtime_error("gguf: truncated tensor table");   // name, dims, type, offset: >= 24 bytes each
    tensors_.resize(n_t);
    std::vector<uint64_t> offs(n_t);
    for (uint64_t i = 0; i < n_t; i++) {
        GgufTensor &t = tensors_[i];
        t.name = c.str();
        const uint32_t nd = c.rd<uint32_t>();
        if (nd > 4) throw std::runtime_error("gguf: " + t.name + " has " + std::to_string(nd) + " dimensions (at most 4)");
        t.n_dims = (int)nd;
        uint64_t n = 1;
        for (int d = 0; d < t.n_dims; d++) {
            const uint64_t e = c.rd<uint64_t>();
            if (e == 0 || e > ((uint64_t)1 << 40) || n > ((uint64_t)1 << 40) / e) throw std::runtime_error("gguf: " + t.name + ": bad shape");
            t.ne[d] = (int64_t)e; n *= e;
        }
        t.type = c.rd<uint32_t>();
        offs[i] = c.rd<uint64_t>();
        t.nbytes = type_nbytes(t.type, n);
        tindex_[t.name] = i;
    }
    const size_t data_off = ((size_t)(c.p - map_) + align - 1) / align * align;
    for (uint64_t i = 0; i < n_t; i++) {
        GgufTensor &t = tensors_[i];
        if (data_off > size_ || offs[i] > size_ - data_off || t.nbytes > size_ - data_off - offs[i])
            throw std::runtime_error("gguf: " + t.name + " lies outside the file");
        t.data = map_ + data_off + offs[i];
    }
}

Gguf::~Gguf() {
    if (map_ && map_ != MAP_FAILED) munmap(map_, size_);
    if (fd_ >= 0) close(fd_);
}

const GgufTensor *Gguf::tensor(const std::string &name) const {
    auto it = tindex_.find(name);
    return it == tindex_.end() ? nullptr : &tensors_[it->second];
}
const GgufTensor &Gguf::need(const std::string &name) const {
    auto *t = tensor(name);
    if (!t) throw std::runtime_error("gguf: missing tensor " + name);
    return *t;
}
const GgufValue &Gguf::kv(const std::string &key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) throw std::runtime_error("gguf: missing key " + key);
    return it->second;
}

static int64_t read_int(uint32_t t, const uint8_t *p) {
    switch (t) {
        case T_U8: return *(const uint8_t *)p;
        case T_I8: return *(const int8_t *)p;
        case T_BOOL: return *(const uint8_t *)p;
        case T_U16: { uint16_t v; memcpy(&v, p, 2); return v; }
        case T_I16: { int16_t v; memcpy(&v, p, 2); return v; }
        case T_U32: { uint32_t v; memcpy(&v, p, 4); return v; }
        case T_I32: { int32_t v; memcpy(&v, p, 4); return v; }
        case T_U64: { uint64_t v; memcpy(&v, p, 8); return (int64_t)v; }
        case T_I64: { int64_t v; memcpy(&v, p, 8); return v; }
    }
    throw std::runtime_error("gguf: not an int");
}
static double read_float(uint32_t t, const uint8_t *p) {
    if (t == T_F32) { float v; memcpy(&v, p, 4); return v; }
    if (t == T_F64) { double v; memcpy(&v, p, 8); return v; }
    return (double)read_int(t, p);
}

int64_t Gguf::get_int(const std::string &key) const { auto &v = kv(key); return read_int(v.type, v.p); }
float Gguf::get_float(const std::string &key) const { auto &v = kv(key); return (float)read_float(v.type, v.p); }
std::string Gguf::get_str(const std::string &key) const {
    auto &v = kv(key);
    if (v.type != T_STR) throw std::runtime_error("gguf: " + key + " is not a string");
    Cursor c{v.p, map_ + size_};
    return c.str();
}
std::vector<std::string> Gguf::get_str_arr(const std::string &key) const {
    auto &v = kv(key);
    if (v.type != T_ARR || v.arr_type != T_STR) throw std::runtime_error("gguf: " + key + " is not a string array");
    std::vector<std::string> out; out.reserve(v.arr_n);   // bounded: the parse walked every element
    Cursor c{v.p, map_ + size_};
    for (uint64_t i = 0; i < v.arr_n; i++) out.push_back(c.str());
    return out;
}
std::vector<int64_t> Gguf::get_int_arr(const std::string &key) const {
    auto &v = kv(key);
    if (v.type != T_ARR || v.arr_type == T_STR) throw std::runtime_error("gguf: " + key + " is not a number array");
    std::vector<int64_t> out(v.arr_n);
    size_t s = scalar_size(v.arr_type);
    for (uint64_t i = 0; i < v.arr_n; i++) out[i] = read_int(v.arr_type, v.p + i * s);
    return out;
}
std::vector<float> Gguf::get_float_arr(const std::string &key) const {
    auto &v = kv(key);
    if (v.type != T_ARR || v.arr_type == T_STR) throw std::runtime_error("gguf: " + key + " is not a number array");
    std::vector<float> out(v.arr_n);
    size_t s = scalar_size(v.arr_type);
    for (uint64_t i = 0; i < v.arr_n; i++) out[i] = (float)read_float(v.arr_type, v.p + i * s);
    return out;
}

}  // namespace g4
