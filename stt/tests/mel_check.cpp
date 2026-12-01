// Stream's incremental mel vs the offline mel_frames on the same audio, through a real
// stt::Stream fed as the pipeline feeds it (1280-sample pushes, step(false) after each, then
// finish()): the complete frames while held and every frame after finish() (the last ones
// recomputed with the end padding) must agree to 1e-5, pushes without steps must give the same
// frames bit for bit, and the final transcript must equal the
// offline Recognizer::transcribe(), a partial of all the audio (decision 0001), and the final of
// a stream with partials every 300 ms, as the pipeline makes them. Exit 1
// otherwise. Usage: mel_check AUDIO.wav [MODEL_DIR] (16 kHz mono; default models/nemo, the
// pipeline's int8 weight file), from the stt folder.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "recognizer.h"

using namespace stt;

// Largest |a - b| over frames [0, M); worst gets the frame.
static double max_diff(const std::vector<float> &a, const std::vector<float> &b, int M, int &worst) {
    double mx = 0; worst = -1;
    for (int m = 0; m < M; m++)
        for (int k = 0; k < kMel; k++) {
            const double d = std::fabs(a[(size_t)m * kMel + k] - b[(size_t)m * kMel + k]);
            if (d > mx) { mx = d; worst = m; }
        }
    return mx;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: mel_check AUDIO.wav [MODEL_DIR]\n"); return 2; }
    try {
        RecognizerConfig rc;
        rc.warmup = false;
        Recognizer r(argc > 2 ? argv[2] : "models/nemo", rc);
        std::vector<float> a;
        if (read_wav(argv[1], a) != 16000) { fprintf(stderr, "%s: expected 16 kHz\n", argv[1]); return 2; }
        const int N = (int)a.size();
        std::vector<float> full; mel_frames(r.weights(), a.data(), N, full);
        const int M = (int)(full.size() / kMel), Mc = N >= 200 ? (N - 200) / kHop + 1 : 0;
        auto s = r.stream();
        for (int i = 0; i < N; i += 1280) { s->push(a.data() + i, std::min(1280, N - i)); s->step(false); }
        bool ok = true;
        int worst = -1;
        const double d_held = (int)(s->mel().size() / kMel) == Mc ? max_diff(s->mel(), full, Mc, worst) : 1e9;
        printf("held: %d complete frames of %d: max abs diff %.6f at frame %d\n", (int)(s->mel().size() / kMel), M, d_held, worst);
        if (d_held > 1e-5) { printf("FAIL the incremental mel differs from the offline one\n"); ok = false; }
        {   // pushes without a step (the pipeline while it speculates): the same frames, bit for bit
            auto s2 = r.stream();
            for (int i = 0; i < N; i += 1280) s2->push(a.data() + i, std::min(1280, N - i));
            if (s2->mel().size() != s->mel().size() || memcmp(s2->mel().data(), s->mel().data(), s->mel().size() * 4) != 0) { printf("FAIL the mel of pushes alone differs from that of pushes with steps\n"); ok = false; }
        }
        s->partial_now();
        const std::string partial = s->partial(), final = s->finish(), offline = r.transcribe(a);
        const double d_final = (int)(s->mel().size() / kMel) == M ? max_diff(s->mel(), full, M, worst) : 1e9;
        printf("final: %d frames: max abs diff %.6f at frame %d\n", (int)(s->mel().size() / kMel), d_final, worst);
        if (d_final > 1e-5) { printf("FAIL the final mel differs from the offline one\n"); ok = false; }
        printf("final \"%s\", offline \"%s\", partial \"%s\"\n", final.c_str(), offline.c_str(), partial.c_str());
        if (final != offline || partial != offline) { printf("FAIL the stream's transcripts differ from the offline one\n"); ok = false; }
        {   // as the pipeline does: partials while held (each ends where it may), then the same final
            auto s3 = r.stream(StreamConfig{300});
            int partials = 0;
            for (int i = 0; i < N; i += 1280) { s3->push(a.data() + i, std::min(1280, N - i)); partials += s3->step(); }
            const std::string f3 = s3->finish();
            printf("with %d partials that changed the text: final \"%s\"\n", partials, f3.c_str());
            if (f3 != offline) { printf("FAIL the final after partials differs from the offline transcript\n"); ok = false; }
        }
        if (!ok) return 1;
        printf("PASS\n");
        return 0;
    } catch (const std::exception &ex) {
        fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
