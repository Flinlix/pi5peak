// Page faults and time per turn of bench/conversation.txt with the pipeline's threads.
// usage: faults model.g4w conversation.txt [MS] (MS: a pause after the warm wait, as a first question takes)
#include <sys/resource.h>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "../src/session.h"
using namespace g4;
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void flt(long &mi, long &ma) { rusage r; getrusage(RUSAGE_SELF, &r); mi = r.ru_minflt; ma = r.ru_majflt; }
int main(int argc, char **argv) {
    SessionConfig cfg; cfg.model_path = argv[1]; cfg.kv_cache_dir = "-"; cfg.max_reply_tokens = 48;
    cfg.threads_batch = 4; cfg.threads_decode = 3; cfg.gemv_threads = 2; cfg.threads_verify = 3; cfg.threads_draft = 3;
    long mi0, ma0, mi1, ma1;
    flt(mi0, ma0);
    Session s(cfg);
    std::ifstream f(argv[2]); std::string line, sys; std::vector<std::string> qs;
    while (std::getline(f, line)) { if (line.rfind("#system ", 0) == 0) sys = line.substr(8); else if (!line.empty()) qs.push_back(line); }
    s.begin(sys);
    double w = s.wait_warm();
    if (argc > 3) usleep(atoi(argv[3]) * 1000);   // the time a first question takes to be spoken
    flt(mi1, ma1);
    printf("startup: minflt %ld majflt %ld (warm wait %.0f ms)\n", mi1 - mi0, ma1 - ma0, w);
    for (size_t i = 0; i < qs.size(); i++) {
        flt(mi0, ma0);
        double t0 = now_ms();
        int nt = 0; double tf = -1;
        ReplyStats st = s.reply(qs[i], [&](const std::string &) { if (++nt == 1) tf = now_ms() - t0; }, nullptr);
        double tt = now_ms() - t0;
        flt(mi1, ma1);
        long rmi = mi1 - mi0, rma = ma1 - ma0;
        flt(mi0, ma0);
        s.idle_work();
        flt(mi1, ma1);
        printf("turn %2zu: reply minflt %5ld majflt %ld  first text %.0f ms, %d tokens in %.0f ms | idle minflt %ld\n", i, rmi, rma, tf, st.n_generated, tt, mi1 - mi0);
    }
}
