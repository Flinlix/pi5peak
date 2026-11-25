// Minimal GGUF v3 reader: memory-maps the file and indexes metadata and tensors.
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <unordered_map>

namespace g4 {

enum GgmlType : uint32_t { GGML_F32 = 0, GGML_F16 = 1, GGML_Q4_0 = 2, GGML_Q8_0 = 8, GGML_BF16 = 30 };

struct GgufTensor {
    std::string name;
    uint32_t type = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    int n_dims = 0;
    const uint8_t *data = nullptr;
    size_t nbytes = 0;
};

struct GgufValue {
    uint32_t type = 0;            // gguf value type
    uint32_t arr_type = 0;        // element type for arrays
    uint64_t arr_n = 0;
    const uint8_t *p = nullptr;   // raw pointer to the payload (array: first element)
};

class Gguf {
public:
    explicit Gguf(const std::string &path);
    ~Gguf();
    Gguf(const Gguf &) = delete;
    Gguf &operator=(const Gguf &) = delete;

    const GgufTensor *tensor(const std::string &name) const;   // nullptr if absent
    const GgufTensor &need(const std::string &name) const;     // throws if absent
    bool has(const std::string &key) const { return kv_.count(key) != 0; }
    int64_t get_int(const std::string &key) const;
    float get_float(const std::string &key) const;
    std::string get_str(const std::string &key) const;
    std::vector<std::string> get_str_arr(const std::string &key) const;
    std::vector<int64_t> get_int_arr(const std::string &key) const;
    std::vector<float> get_float_arr(const std::string &key) const;
    const std::vector<GgufTensor> &tensors() const { return tensors_; }

private:
    void parse();   // the header, metadata and tensor table, each size checked against the file
    const GgufValue &kv(const std::string &key) const;
    int fd_ = -1;
    uint8_t *map_ = nullptr;
    size_t size_ = 0;
    std::unordered_map<std::string, GgufValue> kv_;
    std::vector<GgufTensor> tensors_;
    std::unordered_map<std::string, size_t> tindex_;
};

}  // namespace g4
