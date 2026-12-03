#include "ckpt.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <algorithm>
#include <memory>
#include <stdexcept>

namespace stt {

bool TTensor::contiguous() const {
    int64_t s = 1;
    for (int i = (int)shape.size() - 1; i >= 0; i--) {
        if (shape[i] != 1 && stride[i] != s) return false;
        s *= shape[i];
    }
    return true;
}

// ---------------------------------------------------------------- zip

static uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

// ---------------------------------------------------------------- pickle machine

namespace {
struct Obj;
using P = std::shared_ptr<Obj>;
struct Obj {
    enum K { None, Bool, Int, Float, Str, Tuple, List, Dict, Global, Storage, Tensor, Mark, Other } k = None;
    int64_t i = 0; double f = 0; std::string s, s2;      // Global: module s, name s2
    std::vector<P> items;                                // tuple / list
    std::vector<std::pair<P, P>> dict;
    // Storage (persistent id): dtype in s, key in s2
    // Tensor:
    std::string st_key, st_dtype; int64_t offset = 0; std::vector<int64_t> shape, stride;
};
P mk(Obj::K k) { auto o = std::make_shared<Obj>(); o->k = k; return o; }

struct Machine {
    const uint8_t *p, *e;
    std::vector<P> stack;
    std::map<uint32_t, P> memo;
    [[noreturn]] void fail(const std::string &w) { throw std::runtime_error("pickle: " + w); }
    uint8_t u8() { if (p >= e) fail("truncated"); return *p++; }
    uint32_t u32() { if (p + 4 > e) fail("truncated"); uint32_t v = rd32(p); p += 4; return v; }
    std::string bytes(size_t n) { if (p + n > e) fail("truncated"); std::string s((const char *)p, n); p += n; return s; }
    std::string line() { const uint8_t *q = p; while (q < e && *q != '\n') q++; if (q >= e) fail("truncated"); std::string s((const char *)p, q - p); p = q + 1; return s; }
    P pop() { if (stack.empty()) fail("stack underflow"); P v = stack.back(); stack.pop_back(); return v; }
    P &top() { if (stack.empty()) fail("stack underflow"); return stack.back(); }
    std::vector<P> pop_mark() {
        std::vector<P> v;
        while (!stack.empty() && stack.back()->k != Obj::Mark) { v.push_back(stack.back()); stack.pop_back(); }
        if (stack.empty()) fail("no mark");
        stack.pop_back();
        std::reverse(v.begin(), v.end());
        return v;
    }
    static std::string storage_dtype(const std::string &name) {
        if (name == "FloatStorage") return "F32";
        if (name == "HalfStorage") return "F16";
        if (name == "BFloat16Storage") return "BF16";
        if (name == "LongStorage") return "I64";
        if (name == "IntStorage") return "I32";
        if (name == "DoubleStorage") return "F64";
        if (name == "BoolStorage") return "BOOL";
        return "?" + name;
    }
    P reduce(P fn, P args) {
        if (fn->k == Obj::Global) {
            const std::string &n = fn->s2;
            if (n == "_rebuild_tensor_v2" || n == "_rebuild_tensor") {
                auto &a = args->items;
                if (a.size() < 4 || a[0]->k != Obj::Storage) fail("bad tensor args");
                P t = mk(Obj::Tensor);
                t->st_key = a[0]->s2; t->st_dtype = a[0]->s;
                t->offset = a[1]->i;
                for (auto &x : a[2]->items) t->shape.push_back(x->i);
                for (auto &x : a[3]->items) t->stride.push_back(x->i);
                return t;
            }
            if (n == "OrderedDict") return mk(Obj::Dict);
        }
        return mk(Obj::Other);
    }
    P run() {
        for (;;) {
            uint8_t op = u8();
            switch (op) {
                case 0x80: u8(); break;                                       // PROTO
                case 0x95: p += 8; break;                                     // FRAME
                case '}': stack.push_back(mk(Obj::Dict)); break;              // EMPTY_DICT
                case ']': stack.push_back(mk(Obj::List)); break;              // EMPTY_LIST
                case ')': stack.push_back(mk(Obj::Tuple)); break;             // EMPTY_TUPLE
                case '(': stack.push_back(mk(Obj::Mark)); break;              // MARK
                case 'N': stack.push_back(mk(Obj::None)); break;
                case 0x88: { P b = mk(Obj::Bool); b->i = 1; stack.push_back(b); break; }
                case 0x89: { P b = mk(Obj::Bool); stack.push_back(b); break; }
                case 'q': memo[u8()] = top(); break;                   // BINPUT
                case 'r': memo[u32()] = top(); break;                  // LONG_BINPUT
                case 0x94: memo[(uint32_t)memo.size()] = top(); break; // MEMOIZE
                case 'h': stack.push_back(memo.at(u8())); break;              // BINGET
                case 'j': stack.push_back(memo.at(u32())); break;             // LONG_BINGET
                case 'K': { P v = mk(Obj::Int); v->i = u8(); stack.push_back(v); break; }
                case 'M': { P v = mk(Obj::Int); uint8_t a = u8(), b = u8(); v->i = a | (b << 8); stack.push_back(v); break; }
                case 'J': { P v = mk(Obj::Int); v->i = (int32_t)u32(); stack.push_back(v); break; }
                case 0x8a: {                                                  // LONG1
                    const int n = u8();
                    if (n > 8) fail("an integer of more than 8 bytes");
                    uint64_t v = 0;
                    for (int k = 0; k < n; k++) v |= (uint64_t)u8() << (8 * k);
                    if (n > 0 && n < 8 && (v >> (8 * n - 1)) & 1) v -= (uint64_t)1 << (8 * n);
                    P o = mk(Obj::Int); o->i = (int64_t)v; stack.push_back(o); break;
                }
                case 'G': {                                                   // BINFLOAT (big endian)
                    uint64_t b = 0; for (int k = 0; k < 8; k++) b = (b << 8) | u8();
                    P o = mk(Obj::Float); memcpy(&o->f, &b, 8); stack.push_back(o); break;
                }
                case 'X': { P o = mk(Obj::Str); o->s = bytes(u32()); stack.push_back(o); break; }   // BINUNICODE
                case 0x8c: { P o = mk(Obj::Str); o->s = bytes(u8()); stack.push_back(o); break; }   // SHORT_BINUNICODE
                case 'U': { P o = mk(Obj::Str); o->s = bytes(u8()); stack.push_back(o); break; }    // SHORT_BINSTRING
                case 'T': { P o = mk(Obj::Str); o->s = bytes(u32()); stack.push_back(o); break; }   // BINSTRING
                case 'C': { P o = mk(Obj::Str); o->s = bytes(u8()); stack.push_back(o); break; }    // SHORT_BINBYTES
                case 'c': { P g = mk(Obj::Global); g->s = line(); g->s2 = line(); stack.push_back(g); break; }  // GLOBAL
                case 0x93: { P n = pop(), m = pop(); P g = mk(Obj::Global); g->s = m->s; g->s2 = n->s; stack.push_back(g); break; }
                case 't': { P t = mk(Obj::Tuple); t->items = pop_mark(); stack.push_back(t); break; }
                case 0x85: { P t = mk(Obj::Tuple); t->items = {pop()}; stack.push_back(t); break; }
                case 0x86: { P t = mk(Obj::Tuple); P b = pop(), a = pop(); t->items = {a, b}; stack.push_back(t); break; }
                case 0x87: { P t = mk(Obj::Tuple); P c = pop(), b = pop(), a = pop(); t->items = {a, b, c}; stack.push_back(t); break; }
                case 'Q': {                                                   // BINPERSID
                    P pid = pop();
                    auto &a = pid->items;
                    if (a.size() < 5 || a[1]->k != Obj::Global) fail("bad persistent id");
                    P s = mk(Obj::Storage); s->s = storage_dtype(a[1]->s2); s->s2 = a[2]->s;
                    stack.push_back(s); break;
                }
                case 'R': { P args = pop(), fn = pop(); stack.push_back(reduce(fn, args)); break; }
                case 0x81: { P args = pop(), cls = pop(); stack.push_back(reduce(cls, args)); break; }  // NEWOBJ
                case 'b': pop(); break;                                       // BUILD: state ignored
                case 's': { P v = pop(), k = pop(); top()->dict.emplace_back(k, v); break; }
                case 'u': { auto kv = pop_mark(); P d = top(); for (size_t i = 0; i + 1 < kv.size(); i += 2) d->dict.emplace_back(kv[i], kv[i + 1]); break; }
                case 'a': { P v = pop(); top()->items.push_back(v); break; }
                case 'e': { auto v = pop_mark(); auto &l = top()->items; l.insert(l.end(), v.begin(), v.end()); break; }
                case '.': return pop();                                       // STOP
                default: fail("unsupported opcode 0x" + std::to_string(op));
            }
        }
    }
};
}  // namespace

TorchCkpt::TorchCkpt(const std::string &path) : path_(path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat st; fstat(fd, &st);
    size_ = (size_t)st.st_size;
    map_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map_ == MAP_FAILED) { map_ = nullptr; throw std::runtime_error("cannot map " + path); }
    const uint8_t *b = (const uint8_t *)map_;
    // end of central directory (search back over the comment)
    long eocd = -1;
    for (long i = (long)size_ - 22; i >= 0 && i >= (long)size_ - 22 - 65536; i--)
        if (rd32(b + i) == 0x06054b50) { eocd = i; break; }
    if (eocd < 0) throw std::runtime_error(path + ": not a zip file");
    uint64_t n_entries = rd16(b + eocd + 10), cd_off = rd32(b + eocd + 16);
    if (cd_off == 0xFFFFFFFFu || n_entries == 0xFFFF) {  // zip64
        long loc = eocd - 20;
        if (loc < 0 || rd32(b + loc) != 0x07064b50) throw std::runtime_error(path + ": bad zip64 locator");
        uint64_t z = rd64(b + loc + 8);
        if (z > size_ || size_ - z < 56 || rd32(b + z) != 0x06064b50) throw std::runtime_error(path + ": bad zip64 eocd");
        n_entries = rd64(b + z + 32); cd_off = rd64(b + z + 48);
    }
    auto fits = [&](uint64_t off, uint64_t len) { return off <= size_ && len <= size_ - off; };
    uint64_t co = cd_off;   // offset of the current central-directory entry
    for (uint64_t k = 0; k < n_entries; k++) {
        if (!fits(co, 46) || rd32(b + co) != 0x02014b50) throw std::runtime_error(path + ": bad central directory");
        const uint8_t *c = b + co;
        uint16_t method = rd16(c + 10);
        uint64_t csize = rd32(c + 20), usize = rd32(c + 24), loff = rd32(c + 42);
        uint16_t nl = rd16(c + 28), xl = rd16(c + 30), cl = rd16(c + 32);
        if (!fits(co + 46, (uint64_t)nl + xl + cl)) throw std::runtime_error(path + ": central directory entry out of range");
        std::string name((const char *)c + 46, nl);
        // zip64 extra field
        const uint8_t *x = c + 46 + nl, *xe = x + xl;
        while (x + 4 <= xe) {
            uint16_t id = rd16(x), sz = rd16(x + 2);
            if (x + 4 + sz > xe) throw std::runtime_error(path + ": bad zip extra field in " + name);
            if (id == 1) {
                const uint8_t *q = x + 4, *qe = x + 4 + sz;
                auto next64 = [&]() { if (q + 8 > qe) throw std::runtime_error(path + ": short zip64 field in " + name); uint64_t v = rd64(q); q += 8; return v; };
                if (usize == 0xFFFFFFFFu) usize = next64();
                if (csize == 0xFFFFFFFFu) csize = next64();
                if (loff == 0xFFFFFFFFu) loff = next64();
            }
            x += 4 + sz;
        }
        if (method != 0) throw std::runtime_error(path + ": compressed zip entry " + name + " (only stored entries are supported)");
        if (!fits(loff, 30) || rd32(b + loff) != 0x04034b50) throw std::runtime_error(path + ": bad local header for " + name);
        const uint64_t data_off = loff + 30 + rd16(b + loff + 26) + rd16(b + loff + 28);
        if (!fits(data_off, usize)) throw std::runtime_error(path + ": entry " + name + " out of range");
        files_[name] = {b + data_off, (size_t)usize};
        co += 46 + (uint64_t)nl + xl + cl;
    }
    // locate data.pkl (prefix is the archive folder name)
    std::string pkl, prefix;
    for (auto &f : files_)
        if (f.first.size() >= 8 && f.first.compare(f.first.size() - 8, 8, "data.pkl") == 0) { pkl = f.first; prefix = f.first.substr(0, f.first.size() - 8); }
    if (pkl.empty()) throw std::runtime_error(path + ": no data.pkl");
    Machine m{files_[pkl].first, files_[pkl].first + files_[pkl].second, {}, {}};
    P root = m.run();
    if (root->k != Obj::Dict) throw std::runtime_error(path + ": state dict is not a dict");
    for (auto &kv : root->dict) {
        if (kv.first->k != Obj::Str || kv.second->k != Obj::Tensor) continue;
        const Obj &o = *kv.second;
        TTensor t;
        t.dtype = o.st_dtype;
        t.elem = (t.dtype == "F32" || t.dtype == "I32") ? 4 : (t.dtype == "I64" || t.dtype == "F64") ? 8 : (t.dtype == "BOOL") ? 1 : 2;
        t.shape = o.shape; t.stride = o.stride;
        auto it = files_.find(prefix + "data/" + o.st_key);
        if (it == files_.end()) throw std::runtime_error(path + ": missing storage " + o.st_key);
        // the elements the tensor reaches, in checked arithmetic (the sizes come from the file)
        const std::string &tn = kv.first->s;
        if (o.offset < 0 || t.shape.size() != t.stride.size()) throw std::runtime_error(path + ": bad tensor layout: " + tn);
        size_t span = 1, bytes = 0, off_bytes = 0, count = 1;
        bool bad = __builtin_mul_overflow((size_t)o.offset, t.elem, &off_bytes);
        // with strides of 0 a small storage can be any number of elements: not more than the file's bytes
        for (int64_t d : t.shape) if (d < 0 || __builtin_mul_overflow(count, (size_t)d, &count)) { bad = true; break; }
        bad = bad || count > size_;
        for (size_t i = 0; i < t.shape.size() && !bad; i++) {
            if (t.shape[i] < 0 || t.stride[i] < 0) { bad = true; break; }
            size_t step = 0;
            if (t.shape[i] > 0) bad = __builtin_mul_overflow((size_t)(t.shape[i] - 1), (size_t)t.stride[i], &step) || __builtin_add_overflow(span, step, &span);
        }
        if (!bad && t.numel() == 0) span = 0;
        if (bad || __builtin_mul_overflow(span, t.elem, &bytes) || off_bytes > it->second.second || bytes > it->second.second - off_bytes)
            throw std::runtime_error(path + ": tensor out of storage range: " + tn);
        t.data = it->second.first + off_bytes;
        t_[kv.first->s] = t;
    }
}

TorchCkpt::~TorchCkpt() { if (map_) munmap(map_, size_); }

const TTensor &TorchCkpt::get(const std::string &n) const {
    auto it = t_.find(n);
    if (it == t_.end()) throw std::runtime_error(path_ + ": no tensor " + n);
    return it->second;
}

std::vector<float> TorchCkpt::f32(const std::string &n, size_t expect) const {
    const TTensor &t = get(n);
    size_t N = t.numel();
    if (expect && N != expect) throw std::runtime_error(n + ": " + std::to_string(N) + " elements, expected " + std::to_string(expect));
    if (t.dtype != "F32") throw std::runtime_error(n + ": dtype " + t.dtype + ", expected F32");
    std::vector<float> o(N);
    if (N == 0) return o;
    if (t.contiguous()) { memcpy(o.data(), t.data, N * 4); return o; }
    // general strided copy
    std::vector<int64_t> idx(t.shape.size(), 0);
    for (size_t k = 0; k < N; k++) {
        int64_t off = 0;
        for (size_t d = 0; d < idx.size(); d++) off += idx[d] * t.stride[d];
        memcpy(&o[k], t.data + 4 * off, 4);   // the storage of a file made elsewhere may not be aligned
        for (int d = (int)idx.size() - 1; d >= 0; d--) { if (++idx[d] < t.shape[d]) break; idx[d] = 0; }
    }
    return o;
}

}  // namespace stt
