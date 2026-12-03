#include "json.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace p40 {

namespace {
struct Parser {
    const char *s; size_t n; size_t i = 0;
    [[noreturn]] void fail(const char *what) {
        throw std::runtime_error(std::string("json: ") + what + " at byte " + std::to_string(i));
    }
    void ws() { while (i < n && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) i++; }
    bool lit(const char *w) {
        size_t m = strlen(w);
        if (i + m <= n && memcmp(s + i, w, m) == 0) { i += m; return true; }
        return false;
    }
    static void put_utf8(std::string &o, uint32_t c) {
        if (c < 0x80) o += (char)c;
        else if (c < 0x800) { o += (char)(0xC0 | (c >> 6)); o += (char)(0x80 | (c & 63)); }
        else if (c < 0x10000) { o += (char)(0xE0 | (c >> 12)); o += (char)(0x80 | ((c >> 6) & 63)); o += (char)(0x80 | (c & 63)); }
        else { o += (char)(0xF0 | (c >> 18)); o += (char)(0x80 | ((c >> 12) & 63)); o += (char)(0x80 | ((c >> 6) & 63)); o += (char)(0x80 | (c & 63)); }
    }
    uint32_t hex4() {
        if (i + 4 > n) fail("short \\u escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; k++) {
            char c = s[i++]; v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else fail("bad \\u escape");
        }
        return v;
    }
    std::string string() {
        if (i >= n || s[i] != '"') fail("expected string");
        i++;
        std::string o;
        for (;;) {
            if (i >= n) fail("unterminated string");
            char c = s[i++];
            if (c == '"') break;
            if (c != '\\') { o += c; continue; }
            if (i >= n) fail("unterminated escape");
            char e = s[i++];
            switch (e) {
                case '"': o += '"'; break; case '\\': o += '\\'; break; case '/': o += '/'; break;
                case 'b': o += '\b'; break; case 'f': o += '\f'; break; case 'n': o += '\n'; break;
                case 'r': o += '\r'; break; case 't': o += '\t'; break;
                case 'u': {
                    uint32_t c1 = hex4();
                    if (c1 >= 0xD800 && c1 < 0xDC00) {
                        if (!(i + 2 <= n && s[i] == '\\' && s[i + 1] == 'u')) fail("lone surrogate");
                        i += 2;
                        uint32_t c2 = hex4();
                        if (c2 < 0xDC00 || c2 >= 0xE000) fail("bad surrogate pair");
                        c1 = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00);
                    }
                    put_utf8(o, c1);
                    break;
                }
                default: fail("bad escape");
            }
        }
        return o;
    }
    Json value(int depth) {
        if (depth > 200) fail("nesting too deep");
        ws();
        if (i >= n) fail("unexpected end");
        Json j;
        char c = s[i];
        if (c == '{') {
            j.kind = Json::Obj; i++; ws();
            if (i < n && s[i] == '}') { i++; return j; }
            for (;;) {
                ws(); std::string k = string(); ws();
                if (i >= n || s[i] != ':') fail("expected ':'");
                i++;
                j.obj.emplace_back(std::move(k), value(depth + 1));
                ws();
                if (i < n && s[i] == ',') { i++; continue; }
                if (i < n && s[i] == '}') { i++; break; }
                fail("expected ',' or '}'");
            }
        } else if (c == '[') {
            j.kind = Json::Arr; i++; ws();
            if (i < n && s[i] == ']') { i++; return j; }
            for (;;) {
                j.arr.push_back(value(depth + 1));
                ws();
                if (i < n && s[i] == ',') { i++; continue; }
                if (i < n && s[i] == ']') { i++; break; }
                fail("expected ',' or ']'");
            }
        } else if (c == '"') {
            j.kind = Json::Str; j.str = string();
        } else if (lit("true")) { j.kind = Json::Bool; j.b = true; }
        else if (lit("false")) { j.kind = Json::Bool; }
        else if (lit("null")) { j.kind = Json::Null; }
        else if (lit("NaN")) { j.kind = Json::Num; j.num = __builtin_nan(""); }
        else if (c == '-' || (c >= '0' && c <= '9')) {
            size_t st = i;
            while (i < n && (strchr("+-0123456789.eE", s[i]) && s[i])) i++;
            std::string t(s + st, i - st);
            char *end = nullptr;
            j.kind = Json::Num; j.num = strtod(t.c_str(), &end);
            if (!end || *end) fail("bad number");
        } else fail("unexpected character");
        return j;
    }
};
}  // namespace

Json Json::parse(const char *s, size_t n) {
    Parser p{s, n};
    Json j = p.value(0);
    p.ws();
    if (p.i != n) p.fail("trailing data");
    return j;
}

std::string read_file(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::string s;
    char buf[1 << 16];
    size_t r;
    while ((r = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, r);
    fclose(f);
    return s;
}

}  // namespace p40
