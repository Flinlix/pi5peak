// The engine's own weight file (.g4w): every tensor already in the layout the kernels use,
// so loading is a single mmap with no conversion. Layout:
//   "G4W1" u32 version, u32 n_entries, then n_entries x {char name[56], u64 offset, u64 size,
//   i32 meta[4]}, then the blobs, each aligned to 64 bytes.
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace g4 {

struct Blob {
    const uint8_t *data = nullptr;
    size_t size = 0;
    int32_t meta[4] = {0, 0, 0, 0};
};

class WeightWriter {
public:
    void add(const std::string &name, const void *data, size_t size, int32_t m0 = 0, int32_t m1 = 0, int32_t m2 = 0, int32_t m3 = 0);
    void write(const std::string &path) const;  // writes to path.tmp then renames

private:
    struct E { std::string name; const uint8_t *p; size_t n; int32_t meta[4]; };  // not owned: keep sources alive until write()
    std::vector<E> entries_;
};

class WeightFile {
public:
    explicit WeightFile(const std::string &path);
    ~WeightFile();
    WeightFile(const WeightFile &) = delete;
    WeightFile &operator=(const WeightFile &) = delete;
    bool has(const std::string &name) const { return index_.count(name) != 0; }
    const Blob &get(const std::string &name) const;  // throws if absent
    // Ask the kernel to read the named blobs ahead and touch their pages (background use).
    // lock=true also mlock()s them (needs RLIMIT_MEMLOCK); returns false if locking failed.
    bool prefault(const std::vector<std::string> &names, bool lock = false) const;
    size_t size() const { return size_; }

private:
    void index(const std::string &path);   // the table, each entry checked against the file
    uint8_t *map_ = nullptr;
    size_t size_ = 0;
    std::unordered_map<std::string, Blob> index_;
};

}  // namespace g4
