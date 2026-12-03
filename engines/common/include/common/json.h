// Minimal JSON reader and writer: the checkpoints' own files (config, tokenizer, safetensors headers),
// and tool schemas, arguments and results.
// Parses the whole document into a tree; refuses malformed input with the byte offset.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace common {

struct Json {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    double num = 0;
    bool integer = false;   // a number written without fraction or exponent
    std::string str;        // a string; or the digits of an integer a double may not hold (2^53 and more)
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;  // insertion order kept

    const Json *find(const std::string &k) const {
        for (auto &kv : obj) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    const Json &at(const std::string &k) const {
        const Json *j = find(k);
        if (!j) throw std::runtime_error("json: missing key \"" + k + "\"");
        return *j;
    }
    const Json &operator[](size_t i) const {
        if (kind != Arr || i >= arr.size()) throw std::runtime_error("json: index out of range");
        return arr[i];
    }
    size_t size() const { return kind == Arr ? arr.size() : obj.size(); }
    double number() const { if (kind != Num) throw std::runtime_error("json: not a number"); return num; }
    const std::string &string() const { if (kind != Str) throw std::runtime_error("json: not a string"); return str; }

    // As Python's json.dumps(x) with its defaults: ", " and ": " separators, ensure_ascii.
    std::string dump() const;
    static Json str_of(const std::string &v) { Json j; j.kind = Str; j.str = v; return j; }
    static Json parse(const char *s, size_t n);
    static Json parse(const std::string &s) { return parse(s.data(), s.size()); }
};

std::string read_file(const std::string &path);

}  // namespace common
