// mmap reader for .safetensors files (F32 / BF16 / F16 tensors).
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace p40 {

struct StTensor {
    std::string dtype;            // "F32", "BF16", "F16"
    std::vector<int64_t> shape;
    const uint8_t *data = nullptr;
    size_t nbytes = 0;
    size_t numel() const { size_t n = 1; for (auto d : shape) n *= (size_t)d; return n; }
};

class SafeTensors {
public:
    explicit SafeTensors(const std::string &path);
    ~SafeTensors();
    SafeTensors(const SafeTensors &) = delete;
    SafeTensors &operator=(const SafeTensors &) = delete;
    bool has(const std::string &name) const { return t_.count(name) != 0; }
    const StTensor &get(const std::string &name) const;
    // The tensor converted to f32; the shape must have `expect` elements in total.
    std::vector<float> f32(const std::string &name, size_t expect) const;
    const std::map<std::string, StTensor> &all() const { return t_; }

private:
    void parse();   // the header and the tensor table (the constructor unmaps if it throws)
    std::string path_;
    void *map_ = nullptr;
    size_t size_ = 0;
    std::map<std::string, StTensor> t_;
};

inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16; float f; __builtin_memcpy(&f, &u, 4); return f;
}

}  // namespace p40
