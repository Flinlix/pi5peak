// What the engines write and how they fail (decision 0042), without the models: weight files and
// WAV files on a full disk, two writers of one file, what a killed writer left, and a thread pool
// whose second worker cannot start. Prints each case; exit status 1 if one fails.
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../engines/llm/src/threadpool.h"
#include "../engines/llm/src/weightfile.h"
#include "../engines/stt/src/model.h"
#include "../engines/stt/src/threadpool.h"
#include "../engines/tts/src/model.h"
#include "../engines/tts/src/synth.h"
#include "../engines/tts/src/threadpool.h"

static std::string dir;
static int fails = 0;
static void report(const char *name, const std::string &why) {
    printf("%s %s%s%s\n", why.empty() ? "ok  " : "FAIL", name, why.empty() ? "" : ": ", why.c_str());
    fflush(stdout);
    fails += !why.empty();
}
static std::string content(const std::string &p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); }
static int entries() {
    int n = 0;
    DIR *d = opendir(dir.c_str());
    while (dirent *e = readdir(d)) n += e->d_name[0] != '.';
    closedir(d);
    return n;
}
static void touch(const std::string &p, long age_s) {
    std::ofstream(p) << "x";
    timespec t[2] = {{time(nullptr) - age_s, 0}, {time(nullptr) - age_s, 0}};
    utimensat(AT_FDCWD, p.c_str(), t, 0);
}

// Each writer writes to a path; its weights differ by the number it is given.
static const std::vector<std::pair<const char *, std::function<void(const std::string &, int)>>> kWriters = {
    {"llm", [](const std::string &p, int v) { std::vector<uint8_t> x(3 << 20, (uint8_t)v); g4::WeightWriter w; w.add("a", x.data(), x.size()); w.write(p); }},
    {"stt", [](const std::string &p, int v) { stt::Weights w; w.embed.assign(800000, (float)v); w.save(p); }},
    {"tts", [](const std::string &p, int v) { p40::Weights w; w.flow_layers = 1; w.text_emb.assign(800000, (float)v); w.save(p); }},
};

// The process's files may have 1 MB at most from here on, as on a full disk.
template <class F> static std::string in_child(F f) {
    int fd[2];
    if (pipe(fd)) return "pipe";
    fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
        std::string why;
        try { why = f(); } catch (const std::exception &e) { why = std::string("exception: ") + e.what(); }
        if (write(fd[1], why.data(), why.size()) < 0) _exit(3);
        _exit(0);
    }
    close(fd[1]);
    std::string why;
    char b[512];
    for (ssize_t n; (n = read(fd[0], b, sizeof b)) > 0;) why.append(b, (size_t)n);
    close(fd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    if (WIFSIGNALED(st)) why += " ended by signal " + std::to_string(WTERMSIG(st));
    return why;
}

// pthread_create fails from the fail_from-th call on (0: never)
static std::atomic<int> fail_from{0};
extern "C" int pthread_create(pthread_t *t, const pthread_attr_t *a, void *(*f)(void *), void *x) {
    static auto real = (int (*)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *))dlsym(RTLD_NEXT, "pthread_create");
    if (fail_from > 0 && --fail_from == 0) return EAGAIN;
    return real(t, a, f, x);
}
template <class Pool> static std::string pool_case() {
    return in_child([]() -> std::string {
        fail_from = 3;   // two workers start, the third does not
        try { Pool p(4, 0); } catch (const std::exception &) { return ""; }
        return "no exception";
    });
}

int main() {
    char name[] = "/tmp/pi5peak-files-XXXXXX";
    dir = mkdtemp(name);
    umask(027);
    for (auto &w : kWriters) {
        const std::string path = dir + "/weights-" + w.first, label = std::string(w.first) + ": ";
        w.second(path, 1);
        const std::string before = content(path);

        report((label + "a full disk leaves the file before, and nothing else").c_str(), in_child([&]() -> std::string {
            signal(SIGXFSZ, SIG_IGN);
            rlimit r{1 << 20, 1 << 20};
            setrlimit(RLIMIT_FSIZE, &r);
            const int n = entries();
            try { w.second(path, 2); } catch (const std::exception &) {
                return content(path) != before ? "the file has changed" : entries() != n ? "a partial file is left" : "";
            }
            return "no error (" + std::to_string(content(path).size()) + " of " + std::to_string(before.size()) + " bytes)";
        }));

        // two writers at once, and a reader that must always find one of the two files, whole
        w.second(path, 2);
        const std::string other = content(path);
        std::atomic<bool> stop{false};
        std::atomic<int> errors{0};
        auto writer = [&](int v) { for (int i = 0; i < 25; i++) try { w.second(path, v); } catch (const std::exception &) { errors++; } };
        int bad = 0, reads = 0;
        std::thread a(writer, 1), b(writer, 2), done;
        std::thread reader([&] { while (!stop) { const std::string c = content(path); reads++; bad += c != before && c != other; } });
        a.join(); b.join(); stop = true; reader.join();
        const std::string last = content(path);
        report((label + "two writers and a reader").c_str(), errors || bad || (last != before && last != other)
               ? std::to_string(errors) + " writes failed, " + std::to_string(bad) + " of " + std::to_string(reads) + " reads found neither file whole" : "");

        touch(path + ".tmp", 7200);            // the fixed name of earlier versions, from a killed writer
        touch(path + ".new-abcdef", 7200);     // a killed writer's
        touch(path + ".new-ABCDEF", 10);       // another process may be writing this one
        touch(path + ".new-old-notes", 7200);  // not a writer's
        w.second(path, 1);
        struct stat st;
        auto there = [&](const char *s) { return stat((path + s).c_str(), &st) == 0; };
        report((label + "what a killed writer left is removed after an hour").c_str(),
               there(".tmp") || there(".new-abcdef") ? "it is still there" : !there(".new-ABCDEF") || !there(".new-old-notes") ? "another file is gone" : "");
        stat(path.c_str(), &st);
        char mode[8];
        snprintf(mode, sizeof mode, "%o", (unsigned)(st.st_mode & 0777));
        report((label + "the file's mode is as the umask says").c_str(), (st.st_mode & 0777) == 0640 ? "" : std::string("it is ") + mode);
    }
    {
        std::string why = "no error";
        try { p40::write_wav("/dev/full", std::vector<float>(10000), 24000); } catch (const std::exception &) { why.clear(); }
        report("a WAV file on a full disk", why);
    }
    report("stt: a pool whose third worker cannot start", pool_case<stt::ThreadPool>());
    report("tts: a pool whose third worker cannot start", pool_case<p40::ThreadPool>());
    report("llm: a pool whose third worker cannot start", pool_case<g4::ThreadPool>());

    DIR *d = opendir(dir.c_str());
    while (dirent *e = readdir(d)) if (e->d_name[0] != '.') unlink((dir + "/" + e->d_name).c_str());
    closedir(d);
    rmdir(dir.c_str());
    printf(fails ? "%d FAILED\n" : "PASS files\n", fails);
    return fails != 0;
}
