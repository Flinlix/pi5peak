#include "g4/tools.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace g4 {

namespace {
const std::string Q = "<|\"|>";   // Gemma 4's string quote token (id 52)

bool truthy(const common::Json *j) {
    if (!j) return false;
    switch (j->kind) {
        case common::Json::Null: return false;
        case common::Json::Bool: return j->b;
        case common::Json::Num: return j->num != 0;
        case common::Json::Str: return !j->str.empty();
        case common::Json::Arr: return !j->arr.empty();
        case common::Json::Obj: return !j->obj.empty();
    }
    return false;
}
std::string upper(const common::Json *j) {
    if (!j || j->kind != common::Json::Str) return "";
    std::string s = j->str;
    for (auto &c : s) c = (char)std::toupper((unsigned char)c);
    return s;
}
std::string num_text(const common::Json &j) {
    if (j.integer && !j.str.empty()) return j.str;
    char b[32];
    if (j.integer && std::fabs(j.num) < 9.007199254740992e15) snprintf(b, sizeof b, "%lld", (long long)j.num);
    else {
        for (int prec = 1; prec <= 17; prec++) { snprintf(b, sizeof b, "%.*g", prec, j.num); if (strtod(b, nullptr) == j.num) break; }
        if (!strpbrk(b, ".eEn")) strcat(b, ".0");
    }
    return b;
}
// Jinja's dictsort: by key, case-insensitive
std::vector<const std::pair<std::string, common::Json> *> dictsort(const common::Json &o) {
    std::vector<const std::pair<std::string, common::Json> *> v;
    for (auto &kv : o.obj) v.push_back(&kv);
    auto low = [](std::string s) { for (auto &c : s) c = (char)std::tolower((unsigned char)c); return s; };
    std::stable_sort(v.begin(), v.end(), [&](auto *a, auto *b) { return low(a->first) < low(b->first); });
    return v;
}
// format_argument(argument, escape_keys)
std::string fmt_arg(const common::Json &a, bool escape_keys = true) {
    switch (a.kind) {
        case common::Json::Null: return "null";
        case common::Json::Str: return Q + a.str + Q;
        case common::Json::Bool: return a.b ? "true" : "false";
        case common::Json::Num: return num_text(a);
        case common::Json::Obj: {
            std::string o = "{";
            bool first = true;
            for (auto *kv : dictsort(a)) {
                if (!first) o += ",";
                first = false;
                o += escape_keys ? Q + kv->first + Q : kv->first;
                o += ":" + fmt_arg(kv->second, escape_keys);
            }
            return o + "}";
        }
        case common::Json::Arr: {
            std::string o = "[";
            for (size_t i = 0; i < a.arr.size(); i++) { if (i) o += ","; o += fmt_arg(a.arr[i], escape_keys); }
            return o + "]";
        }
    }
    return "";
}
std::string req_list(const common::Json &r) {
    std::string o = "[";
    if (r.kind == common::Json::Arr)
        for (size_t i = 0; i < r.arr.size(); i++) { if (i) o += ","; o += Q + (r.arr[i].kind == common::Json::Str ? r.arr[i].str : fmt_arg(r.arr[i])) + Q; }
    return o + "]";
}
// format_parameters(properties, required, filter_keys)
std::string fmt_params(const common::Json &props, bool filter_keys = false) {
    static const char *standard[] = {"description", "type", "properties", "required", "nullable"};
    std::string o;
    bool found = false;
    if (props.kind != common::Json::Obj) return o;
    for (auto *kv : dictsort(props)) {
        const std::string &key = kv->first;
        const common::Json &v = kv->second;
        if (filter_keys && std::find_if(std::begin(standard), std::end(standard), [&](const char *s) { return key == s; }) != std::end(standard)) continue;
        if (found) o += ",";
        found = true;
        o += key + ":{";
        bool comma = false;
        auto sep = [&]() { if (comma) o += ","; else comma = true; };
        if (v.kind == common::Json::Obj && truthy(v.find("description"))) { o += "description:" + Q + v.find("description")->str + Q; comma = true; }
        const std::string T = v.kind == common::Json::Obj ? upper(v.find("type")) : "";
        if (T == "STRING") {
            if (truthy(v.find("enum"))) { sep(); o += "enum:" + fmt_arg(*v.find("enum")); }
        } else if (T == "ARRAY") {
            const common::Json *items = v.find("items");
            if (items && items->kind == common::Json::Obj && !items->obj.empty()) {
                sep();
                o += "items:{";
                bool f2 = false;
                for (auto *ikv : dictsort(*items)) {
                    if (ikv->second.kind == common::Json::Null) continue;
                    if (f2) o += ",";
                    f2 = true;
                    if (ikv->first == "properties") o += "properties:{" + (ikv->second.kind == common::Json::Obj ? fmt_params(ikv->second) : std::string()) + "}";
                    else if (ikv->first == "required") o += "required:" + req_list(ikv->second);
                    else if (ikv->first == "type") {
                        if (ikv->second.kind == common::Json::Str) o += "type:" + fmt_arg(common::Json::str_of(upper(&ikv->second)));
                        else {
                            common::Json l = ikv->second;
                            for (auto &e : l.arr) e = common::Json::str_of(upper(&e));
                            o += "type:" + fmt_arg(l);
                        }
                    } else o += ikv->first + ":" + fmt_arg(ikv->second);
                }
                o += "}";
            }
        }
        if (v.kind == common::Json::Obj && truthy(v.find("nullable"))) { sep(); o += "nullable:true"; }
        if (T == "OBJECT") {
            const common::Json *p = v.find("properties");
            if (p && p->kind == common::Json::Obj) { sep(); o += "properties:{" + fmt_params(*p) + "}"; }
            else { sep(); o += "properties:{" + fmt_params(v, true) + "}"; }
            if (truthy(v.find("required"))) { sep(); o += "required:" + req_list(*v.find("required")); }
        }
        sep();
        o += "type:" + Q + T + Q + "}";
    }
    return o;
}

std::string trim(const std::string &s) {
    size_t a = s.find_first_not_of(" \t\n\r"), b = s.find_last_not_of(" \t\n\r");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

// Python repr of a JSON value (for the argument messages)
std::string py_repr(const common::Json &j) {
    switch (j.kind) {
        case common::Json::Null: return "None";
        case common::Json::Bool: return j.b ? "True" : "False";
        case common::Json::Num: return num_text(j);
        case common::Json::Str: {
            const bool dq = j.str.find('\'') != std::string::npos && j.str.find('"') == std::string::npos;
            const char q = dq ? '"' : '\'';
            std::string o(1, q);
            for (char c : j.str) {
                if (c == '\\') o += "\\\\";
                else if (c == q) { o += '\\'; o += c; }
                else if (c == '\n') o += "\\n";
                else if (c == '\t') o += "\\t";
                else o += c;
            }
            return o + q;
        }
        case common::Json::Arr: {
            std::string o = "[";
            for (size_t i = 0; i < j.arr.size(); i++) { if (i) o += ", "; o += py_repr(j.arr[i]); }
            return o + "]";
        }
        case common::Json::Obj: {
            std::string o = "{";
            for (size_t i = 0; i < j.obj.size(); i++) { if (i) o += ", "; o += py_repr(common::Json::str_of(j.obj[i].first)) + ": " + py_repr(j.obj[i].second); }
            return o + "}";
        }
    }
    return "";
}

// ---- call parsing
struct CallParser {
    const std::string &s;
    size_t i = 0;
    bool ok = true;
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) i++; }
    bool at(const std::string &w) const { return s.compare(i, w.size(), w) == 0; }
    bool quoted(std::string &out) {
        if (!at(Q)) return false;
        size_t e = s.find(Q, i + Q.size());
        if (e == std::string::npos) { ok = false; return false; }
        out = s.substr(i + Q.size(), e - i - Q.size());
        i = e + Q.size();
        return true;
    }
    // a bare token up to , } ] or the end
    std::string bare() {
        size_t a = i;
        while (i < s.size() && !strchr(",}]", s[i]) && !at(Q)) i++;
        return trim(s.substr(a, i - a));
    }
    bool value(common::Json &v, int depth, bool bare_is_text) {
        if (depth > 100) return ok = false;
        ws();
        if (i >= s.size()) return ok = false;
        std::string q;
        if (at(Q)) { if (!quoted(q)) return ok = false; v = common::Json::str_of(q); return true; }
        if (s[i] == '{') return object(v, depth + 1, nullptr);
        if (s[i] == '[') {
            i++;
            v = common::Json(); v.kind = common::Json::Arr;
            ws();
            if (i < s.size() && s[i] == ']') { i++; return true; }
            for (;;) {
                common::Json e;
                if (!value(e, depth + 1, false)) return ok = false;
                v.arr.push_back(std::move(e));
                ws();
                if (i < s.size() && s[i] == ',') { i++; continue; }
                if (i < s.size() && s[i] == ']') { i++; return true; }
                return ok = false;
            }
        }
        std::string b = bare();
        if (b.empty()) return ok = false;
        if (b == "true" || b == "false") { v = common::Json(); v.kind = common::Json::Bool; v.b = b == "true"; return true; }
        if (b == "null") { v = common::Json(); return true; }
        try {
            common::Json n = common::Json::parse(b);
            if (n.kind == common::Json::Num) { v = n; return true; }
        } catch (const std::exception &) {}
        if (bare_is_text) { v = common::Json::str_of(b); return true; }
        return ok = false;
    }
    // {key:value,...} with bare (or quoted) keys; spec: top-level schema properties (types)
    bool object(common::Json &v, int depth, const common::Json *props) {
        if (depth > 100 || i >= s.size() || s[i] != '{') return ok = false;
        i++;
        v = common::Json(); v.kind = common::Json::Obj;
        ws();
        if (i < s.size() && s[i] == '}') { i++; return true; }
        for (;;) {
            ws();
            std::string k;
            if (at(Q)) { if (!quoted(k)) return ok = false; }
            else {
                size_t a = i;
                while (i < s.size() && s[i] != ':' && !strchr(",{}[]", s[i])) i++;
                k = trim(s.substr(a, i - a));
            }
            ws();
            if (k.empty() || i >= s.size() || s[i] != ':') return ok = false;
            i++;
            if (v.find(k)) return ok = false;   // duplicate key
            bool text = false;
            if (props && props->kind == common::Json::Obj)
                if (const common::Json *p = props->find(k)) text = p->kind == common::Json::Obj && upper(p->find("type")) == "STRING";
            common::Json e;
            if (!value(e, depth, text)) return ok = false;
            v.obj.emplace_back(k, std::move(e));
            ws();
            if (i < s.size() && s[i] == ',') { i++; continue; }
            if (i < s.size() && s[i] == '}') { i++; return true; }
            return ok = false;
        }
    }
};

const char *type_words(const std::string &T) {
    if (T == "STRING") return "text";
    if (T == "INTEGER") return "an integer";
    if (T == "NUMBER") return "a number";
    if (T == "BOOLEAN") return "true or false";
    if (T == "ARRAY") return "a list";
    if (T == "OBJECT") return "an object";
    return nullptr;
}
bool type_fits(const std::string &T, const common::Json &v) {
    if (T == "STRING") return v.kind == common::Json::Str;
    if (T == "INTEGER") return v.kind == common::Json::Num && v.integer;
    if (T == "NUMBER") return v.kind == common::Json::Num;
    if (T == "BOOLEAN") return v.kind == common::Json::Bool;
    if (T == "ARRAY") return v.kind == common::Json::Arr;
    if (T == "OBJECT") return v.kind == common::Json::Obj;
    return true;
}
// "" or the reason why v does not fit the schema s, naming it `path`
std::string check_value(const std::string &path, const common::Json &s, const common::Json &v) {
    if (s.kind != common::Json::Obj) return "";
    if (v.kind == common::Json::Null && truthy(s.find("nullable"))) return "";
    const std::string T = upper(s.find("type"));
    if (const char *w = type_words(T))
        if (!type_fits(T, v)) return path + " must be " + w + ", not " + py_repr(v);
    if (const common::Json *e = s.find("enum"); e && e->kind == common::Json::Arr) {
        bool in = false;
        for (auto &x : e->arr) if (x.kind == v.kind && x.str == v.str && x.num == v.num && x.b == v.b) in = true;
        if (!in) return path + " must be one of " + py_repr(*e) + ", not " + py_repr(v);
    }
    if (T == "ARRAY")
        if (const common::Json *it = s.find("items"))
            for (size_t k = 0; k < v.arr.size(); k++) {
                std::string r = check_value(path + "[" + std::to_string(k) + "]", *it, v.arr[k]);
                if (!r.empty()) return r;
            }
    return "";
}
}  // namespace

ToolSpec ToolSpec::from_json(const common::Json &j0) {
    const common::Json *j = &j0;
    if (const common::Json *f = j0.find("function"); f && f->kind == common::Json::Obj) j = f;
    if (j->kind != common::Json::Obj) throw std::runtime_error("tool: a tool must be an object with name, description and parameters");
    ToolSpec t;
    const common::Json *n = j->find("name"), *d = j->find("description");
    if (!n || n->kind != common::Json::Str || n->str.empty()) throw std::runtime_error("tool: missing name");
    for (unsigned char c : n->str)
        if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) throw std::runtime_error("tool " + n->str + ": a name may only hold letters, digits, _ - .");
    if (!d || d->kind != common::Json::Str || trim(d->str).empty()) throw std::runtime_error("tool " + n->str + ": missing description");
    t.name = n->str;
    t.description = d->str;
    if (const common::Json *p = j->find("parameters")) {
        if (p->kind != common::Json::Obj && p->kind != common::Json::Null) throw std::runtime_error("tool " + t.name + ": parameters must be a JSON schema object");
        t.parameters = *p;
    }
    // tags inside the text would break the render
    const std::string all = t.description + t.parameters.dump();
    for (const char *tag : {"<|", "|>", "<turn|>", "<tool|>"})
        if (all.find(tag) != std::string::npos) throw std::runtime_error("tool " + t.name + ": description or parameters hold a tag (" + tag + ")");
    return t;
}

namespace tools {

std::string render_declaration(const ToolSpec &t) {
    std::string o = "declaration:" + t.name + "{description:" + Q + t.description + Q;
    const common::Json &p = t.parameters;
    if (truthy(&p)) {
        o += ",parameters:{";
        if (truthy(p.find("properties"))) o += "properties:{" + fmt_params(*p.find("properties")) + "},";
        if (truthy(p.find("required"))) o += "required:" + req_list(*p.find("required")) + ",";
        if (truthy(p.find("type"))) o += "type:" + Q + upper(p.find("type")) + Q + "}";
    }
    o += "}";
    return trim(o);
}

bool parse_call(const std::string &text, const std::vector<ToolSpec> &specs, std::string &name, common::Json &args) {
    std::string s = trim(text);
    if (s.compare(0, 5, "call:") != 0) return false;
    size_t b = s.find('{', 5);
    if (b == std::string::npos) return false;
    name = trim(s.substr(5, b - 5));
    if (name.empty()) return false;
    const common::Json *props = nullptr;
    for (auto &t : specs) if (t.name == name) props = t.parameters.find("properties");
    CallParser p{s};
    p.i = b;
    if (!p.object(args, 0, props) || !p.ok) return false;
    p.ws();
    return p.i == s.size();
}

std::string check_arguments(const ToolSpec &t, const common::Json &args) {
    if (args.kind != common::Json::Obj) return "the arguments must be an object of named values, not " + py_repr(args);
    const common::Json *props = t.parameters.find("properties");
    if (const common::Json *req = t.parameters.find("required"); req && req->kind == common::Json::Arr)
        for (auto &r : req->arr)
            if (r.kind == common::Json::Str && !args.find(r.str)) return "missing a required argument: '" + r.str + "'";
    for (auto &kv : args.obj)
        if (!props || props->kind != common::Json::Obj || !props->find(kv.first)) return "got an unexpected keyword argument '" + kv.first + "'";
    for (auto &kv : args.obj) {
        std::string r = check_value(kv.first, *props->find(kv.first), kv.second);
        if (!r.empty()) return r;
    }
    return "";
}

std::string failure(const std::string &kind, const std::string &message, bool again) {
    common::Json o; o.kind = common::Json::Obj;
    o.obj.emplace_back("error", common::Json::str_of(kind));
    o.obj.emplace_back("message", common::Json::str_of("the tool call failed: " + (message.empty() ? kind : message) + (again ? ". try again" : ". do not call again")));
    return o.dump();
}

std::string normalize_result(const std::string &result, bool again, bool &failed) {
    failed = false;
    common::Json j;
    try { j = common::Json::parse(result); } catch (const std::exception &) { return result; }   // plain text
    if (j.kind != common::Json::Obj || !j.find("error")) return result;
    failed = true;
    const common::Json *e = j.find("error");
    const common::Json *m = j.find("message");
    std::string msg = m && m->kind == common::Json::Str && !m->str.empty() ? m->str : e->kind == common::Json::Str ? e->str : e->dump();
    common::Json o; o.kind = common::Json::Obj;
    for (auto &kv : j.obj) {
        if (kv.first == "message") continue;
        o.obj.push_back(kv);
        if (kv.first == "error") o.obj.emplace_back("message", common::Json::str_of("the tool call failed: " + msg + (again ? ". try again" : ". do not call again")));
    }
    return o.dump();
}

std::string response_open(const std::string &name) { return "response:" + name + "{value:" + Q; }
std::string response_close() { return Q + "}<tool_response|>"; }
std::string response_block(const std::string &name, const std::string &text) { return response_open(name) + text + response_close(); }

std::string new_call_id(uint64_t &st) {
    st ^= st << 13; st ^= st >> 7; st ^= st << 17;
    std::string id = "call";
    uint64_t v = st;
    for (int k = 0; k < 5; k++) { int d = (int)(v % 36); v /= 36; id += (char)(d < 10 ? '0' + d : 'a' + d - 10); }
    return id;
}

}  // namespace tools
}  // namespace g4
