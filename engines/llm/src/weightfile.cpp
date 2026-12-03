#include "weightfile.h"

#include "common/newfile.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace g4 {

namespace {
constexpr uint32_t kMagic = 0x31573447;  // "G4W1"
constexpr uint32_t kVersion = 1;
struct Entry { char name[56]; uint64_t offset, size; int32_t meta[4]; };
static_assert(sizeof(Entry) == 88, "entry layout");
}  // namespace

void WeightWriter::add(const std::string &name, const void *data, size_t size, int32_t m0, int32_t m1, int32_t m2, int32_t m3) {
    if (name.size() >= 56) throw std::runtime_error("weight name too long: " + name);
    E e;
    e.name = name;
    e.p = (const uint8_t *)data; e.n = size;
    e.meta[0] = m0; e.meta[1] = m1; e.meta[2] = m2; e.meta[3] = m3;
    entries_.push_back(std::move(e));
}

void WeightWriter::write(const std::string &path) const {
    common::NewFile file(path);
    FILE *f = file.f;   // (commit() checks every write below)
    uint32_t hdr[3] = {kMagic, kVersion, (uint32_t)entries_.size()};
    std::vector<Entry> table(entries_.size());
    uint64_t off = sizeof(hdr) + sizeof(Entry) * entries_.size();
    for (size_t i = 0; i < entries_.size(); i++) {
        off = (off + 63) / 64 * 64;
        memset(&table[i], 0, sizeof(Entry));
        strncpy(table[i].name, entries_[i].name.c_str(), 55);
        table[i].offset = off;
        table[i].size = entries_[i].n;
        memcpy(table[i].meta, entries_[i].meta, sizeof(table[i].meta));
        off += entries_[i].n;
    }
    fwrite(hdr, sizeof(hdr), 1, f);
    fwrite(table.data(), sizeof(Entry), table.size(), f);
    uint64_t pos = sizeof(hdr) + sizeof(Entry) * entries_.size();
    static const uint8_t zeros[64] = {0};
    for (size_t i = 0; i < entries_.size(); i++) {
        if (table[i].offset > pos) fwrite(zeros, 1, table[i].offset - pos, f);
        fwrite(entries_[i].p, 1, entries_[i].n, f);
        pos = table[i].offset + entries_[i].n;
    }
    file.commit();
}

WeightFile::WeightFile(const std::string &path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat st; fstat(fd, &st); size_ = st.st_size;
    map_ = (uint8_t *)mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (map_ == MAP_FAILED) { map_ = nullptr; throw std::runtime_error("mmap failed: " + path); }
    // a constructor that throws runs no destructor: unmap here before the error goes on
    try { index(path); } catch (...) { munmap(map_, size_); map_ = nullptr; throw; }
}

void WeightFile::index(const std::string &path) {
    uint32_t hdr[3];
    if (size_ < sizeof(hdr)) throw std::runtime_error(path + ": too small for a g4w file");
    memcpy(hdr, map_, sizeof(hdr));
    if (hdr[0] != kMagic || hdr[1] != kVersion) throw std::runtime_error(path + ": not a g4w v1 file (convert again)");
    if ((uint64_t)hdr[2] * sizeof(Entry) > size_ - sizeof(hdr)) throw std::runtime_error(path + ": truncated table");
    for (uint32_t i = 0; i < hdr[2]; i++) {
        Entry e;   // a copy: the table begins after the 12-byte header, so its entries are not aligned
        memcpy(&e, map_ + sizeof(hdr) + (size_t)i * sizeof(Entry), sizeof(e));
        if (memchr(e.name, 0, sizeof(e.name)) == nullptr) throw std::runtime_error(path + ": corrupt entry name");
        if (e.offset > size_ || e.size > size_ - e.offset) throw std::runtime_error(path + ": truncated (" + e.name + ")");
        Blob b; b.data = map_ + e.offset; b.size = e.size;
        memcpy(b.meta, e.meta, sizeof(b.meta));
        index_[e.name] = b;
    }
}

WeightFile::~WeightFile() {
    if (map_) munmap(map_, size_);
}

const Blob &WeightFile::get(const std::string &name) const {
    auto it = index_.find(name);
    if (it == index_.end()) throw std::runtime_error("weight file: missing " + name);
    return it->second;
}

bool WeightFile::prefault(const std::vector<std::string> &names, bool lock) const {
    volatile uint8_t sink = 0;
    bool locked = true;
    for (auto &n : names) {
        auto it = index_.find(n);
        if (it == index_.end()) continue;
        const Blob &b = it->second;
        uintptr_t a = (uintptr_t)b.data & ~(uintptr_t)16383;
        size_t len = b.size + ((uintptr_t)b.data - a);
        madvise((void *)a, len, MADV_WILLNEED);
        for (size_t o = 0; o < b.size; o += 4096) sink += b.data[o];
        if (lock && mlock((void *)a, len) != 0) locked = false;
    }
    (void)sink;
    return locked;
}

}  // namespace g4
