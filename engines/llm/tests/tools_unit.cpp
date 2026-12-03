// tools.cpp against the chat template: prints the system block and parses each reference call
// (stdin: the lines of tests/tools_render_ref.py), checks the failure wording, exits 1 on any
// difference or on missing reference lines.
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include "common/json.h"
#include "g4/tools.h"
using namespace g4;
int main(int argc, char **argv) {
    common::Json tj = common::Json::parse(common::read_file(argv[1])), cj = common::Json::parse(common::read_file(argv[2]));
    std::vector<ToolSpec> specs;
    for (auto &t : tj.arr) specs.push_back(ToolSpec::from_json(t));
    std::string sys = "<|turn>system\nSYS";
    for (auto &t : specs) sys += "<|tool>" + tools::render_declaration(t) + "<tool|>";
    sys += "<turn|>\n";
    std::string line; int bad = 0, k = -1;
    while (std::getline(std::cin, line)) {
        std::string ref = common::Json::parse(line).str;
        if (k < 0) {
            if (ref != sys) { printf("SYSTEM BLOCK DIFFERS\n ref: %s\n own: %s\n", ref.c_str(), sys.c_str()); bad++; }
            else printf("system block identical (%zu bytes)\n", sys.size());
        } else if (k >= (int)cj.arr.size()) {
            printf("BAD: more reference lines than calls\n"); bad++;
        } else {
            std::string name; common::Json args;
            const common::Json &c = cj.arr[k];
            bool ok = tools::parse_call(ref, specs, name, args);
            std::string want = c.at("arguments").dump(), got = ok ? args.dump() : "(unreadable)";
            // the parser keeps the written (sorted) key order; compare as sorted dumps
            common::Json w = c.at("arguments");
            auto sorted = [](common::Json j) { std::sort(j.obj.begin(), j.obj.end(), [](auto &a, auto &b) { return a.first < b.first; }); return j.dump(); };
            bool same = ok && name == c.at("name").str && sorted(w) == sorted(args);
            std::string chk = ok ? tools::check_arguments(*std::find_if(specs.begin(), specs.end(), [&](auto &s) { return s.name == name; }), args) : "";
            printf("%s call %d: %s -> %s %s%s\n", same ? "ok  " : "BAD ", k, ref.c_str(), got.c_str(), chk.empty() ? "" : "check: ", chk.c_str());
            if (!same || !chk.empty()) bad++;
        }
        k++;
    }
    // one line for the system block and one per reference call: fewer means the reference
    // render failed (for example, jinja2 missing)
    if (k != (int)cj.arr.size()) { printf("BAD: %d reference calls read, %zu expected\n", k < 0 ? 0 : k, cj.arr.size()); bad++; }
    // failure wording and argument checks, against the wording of docs/reference/tool-semantics-reference.md
    auto expect = [&](const std::string &what, const std::string &got, const std::string &want) {
        printf("%s %s: %s\n", got == want ? "ok  " : "BAD ", what.c_str(), got.c_str());
        if (got != want) { printf("     want: %s\n", want.c_str()); bad++; }
    };
    const ToolSpec &timer = specs[1];
    const std::pair<const char *, const char *> checks[] = {
        {"{}", "missing a required argument: 'minutes'"},
        {"{\"minutes\": 2.5}", "minutes must be an integer, not 2.5"},
        {"{\"minutes\": 1, \"nope\": 2}", "got an unexpected keyword argument 'nope'"},
        {"{\"minutes\": 1, \"Unit\": \"h\"}", "Unit must be one of ['s', 'min'], not 'h'"},
        {"{\"minutes\": \"5\"}", "minutes must be an integer, not '5'"},
    };
    for (auto &c : checks) expect(std::string("check ") + c.first, tools::check_arguments(timer, common::Json::parse(c.first)), c.second);
    expect("failure", tools::failure("unknown_tool", "no tool named 'x' is registered", true),
           "{\"error\": \"unknown_tool\", \"message\": \"the tool call failed: no tool named 'x' is registered. try again\"}");
    bool f;
    expect("normalize", tools::normalize_result("{\"error\": \"tool_raised\", \"message\": \"ValueError: bad\", \"code\": 3}", false, f),
           "{\"error\": \"tool_raised\", \"message\": \"the tool call failed: ValueError: bad. do not call again\", \"code\": 3}");
    const std::pair<const char *, const char *> parses[] = {
        {"call:set_timer{minutes:5", "unreadable"},
        {"call:set_timer{minutes:5}x", "unreadable"},
        {"call:set_timer{minutes:5,minutes:6}", "unreadable"},
        {"set_timer{}", "unreadable"},
        {"call:set_timer{label:Tee ist fertig}", "{\"label\": \"Tee ist fertig\"}"},
    };
    for (auto &c : parses) {
        std::string n; common::Json a;
        expect(std::string("parse ") + c.first, tools::parse_call(c.first, specs, n, a) ? a.dump() : "unreadable", c.second);
    }
    return bad ? 1 : 0;
}
