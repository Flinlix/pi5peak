// Incremental text (Synth::start_partial, Utterance::extend; decision 0005): extend() rebuilds the
// flow state in one batched pass, which must leave exactly the state that the text and the frames
// made so far give step by step. An utterance extended to another text and back to its own (all
// rows after the voice made again) must go on bit for bit as one never extended; so must one
// extended to its own text (only the frames made again), on 1 and on 4 threads. Then an utterance
// extended word by word to a whole sentence ends (the final text's end-of-speech policy).
//
// usage: incremental_test model_dir voice.safetensors
#include <cstdio>
#include <cstring>
#include <vector>
#include "p40/normalize.h"
#include "p40/synth.h"
using namespace p40;

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: incremental_test model_dir voice.safetensors\n"); return 2; }
    int fails = 0;
    for (int threads : {1, 4}) {
        Synth s(argv[1], threads, true);
        s.set_voice(argv[2]);
        const std::string t = normalize_text("Heute scheint in Berlin die Sonne und es", Lang::De);
        const std::string other = normalize_text("Morgen regnet es vielleicht", Lang::De);
        auto run = [&](int mode, std::vector<float> &pcm) {
            Noise nz(0.3f, 7);
            auto u = s.start_partial(t, nz);
            std::vector<float> buf(kFrameSamples);
            for (int f = 0; f < 24; f++) {
                if (f == 9 && mode == 1) u->extend(t, false);
                if (f == 9 && mode == 2) { u->extend(other, false); u->extend(t, false); }
                if (u->next(buf.data()) == 0) break;
                pcm.insert(pcm.end(), buf.begin(), buf.end());
            }
        };
        std::vector<float> ref, same, back;
        run(0, ref); run(1, same); run(2, back);
        const bool ok1 = same.size() == ref.size() && memcmp(same.data(), ref.data(), ref.size() * 4) == 0;
        const bool ok2 = back.size() == ref.size() && memcmp(back.data(), ref.data(), ref.size() * 4) == 0;
        printf("%d thread(s): extend to the same text %s, to another and back %s (%zu frames)\n", threads,
               ok1 ? "exact" : "DIFFERS", ok2 ? "exact" : "DIFFERS", ref.size() / kFrameSamples);
        fails += !ok1 + !ok2;
    }
    {   // word by word to the whole sentence: it ends, within its frame budget
        Synth s(argv[1], 4, true);
        s.set_voice(argv[2]);
        const std::string full = normalize_text("Heute scheint in Berlin die Sonne und es bleibt den ganzen Tag warm.", Lang::De);
        std::vector<std::string> w;
        for (size_t i = 0, j; i < full.size(); i = j + 1) { j = full.find(' ', i); if (j == std::string::npos) j = full.size(); w.push_back(full.substr(i, j - i)); }
        Noise nz(0.3f, 7);
        std::string have = w[0] + " " + w[1] + " " + w[2] + " " + w[3];
        auto u = s.start_partial(have, nz);
        std::vector<float> buf(kFrameSamples);
        size_t next_word = 4;
        int frames = 0;
        for (; frames < 400; frames++) {
            if (next_word < w.size() && frames % 2 == 0) {
                have += " " + w[next_word++];
                u->extend(have, next_word == w.size());
            }
            if (u->next(buf.data()) == 0) break;
        }
        const bool ended = frames < 400 && frames > 20;
        printf("word by word to the whole sentence: %d frames (%.2f s), %s\n", frames, frames * 0.08, ended ? "ended" : "DID NOT END");
        fails += !ended;
    }
    return fails ? 1 : 0;
}
