// The voice cache (decision 0042): a damaged file of the right size is not used but made again,
// with the same bytes as before. The cache is a folder of its own.
//     build/voice_cache_test MODEL_DIR VOICE
#include <dirent.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

#include "../src/synth.h"

static std::string content(const std::string &p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); }

int main(int n, char **v) {
    if (n != 3) { fprintf(stderr, "usage: voice_cache_test MODEL_DIR VOICE\n"); return 2; }
    char name[] = "/tmp/pi5peak-voice-XXXXXX";
    const std::string home = mkdtemp(name), dir = home + "/p40";
    setenv("XDG_CACHE_HOME", home.c_str(), 1);
    p40::Synth s(v[1], 4, true, 0.f, 0);
    s.set_voice(v[2]);
    std::string file;
    int files = 0;
    if (DIR *d = opendir(dir.c_str())) {
        while (dirent *e = readdir(d)) if (e->d_name[0] != '.') { file = dir + "/" + e->d_name; files++; }
        closedir(d);
    }
    int fails = 0;
    auto check = [&](bool ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); fails += !ok; };
    check(files == 1, "a voice writes one cache file");
    const std::string before = content(file);
    for (const bool zeros : {true, false}) {   // all zeros, as after a power cut, and one changed byte
        std::string bad = zeros ? std::string(before.size(), '\0') : before;
        if (!zeros) bad[bad.size() / 2] ^= 1;
        std::ofstream(file, std::ios::binary) << bad;
        s.set_voice(v[2]);
        check(content(file) == before, zeros ? "a file of zeros is made again" : "a file with one changed bit is made again");
    }
    unlink(file.c_str());
    rmdir(dir.c_str());
    rmdir(home.c_str());
    printf(fails ? "%d FAILED\n" : "PASS voice cache\n", fails);
    return fails != 0;
}
