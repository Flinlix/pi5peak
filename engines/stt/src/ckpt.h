// Reader for a PyTorch checkpoint (.ckpt / .pt zip format): mmaps the zip, runs the pickle of
// the state dict with a minimal pickle machine, and exposes each tensor's dtype, shape and data.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace stt {

struct TTensor {
    std::string dtype;            // "F32", "F16", "BF16", "I64", ...
    std::vector<int64_t> shape, stride;
    const uint8_t *data = nullptr; // first element
    size_t elem = 4;
    size_t numel() const { size_t n = 1; for (auto d : shape) n *= (size_t)d; return n; }
    bool contiguous() const;
};

class TorchCkpt {
public:
    explicit TorchCkpt(const std::string &path);
    ~TorchCkpt();
    TorchCkpt(const TorchCkpt &) = delete;
    TorchCkpt &operator=(const TorchCkpt &) = delete;
    const std::map<std::string, TTensor> &tensors() const { return t_; }
    bool has(const std::string &n) const { return t_.count(n) != 0; }
    const TTensor &get(const std::string &n) const;
    // Contiguous f32 copy; `expect` = number of elements (0: any).
    std::vector<float> f32(const std::string &n, size_t expect = 0) const;

private:
    void *map_ = nullptr;
    size_t size_ = 0;
    std::string path_;
    std::map<std::string, std::pair<const uint8_t *, size_t>> files_;  // zip entry -> data
    std::map<std::string, TTensor> t_;
};

}  // namespace stt
