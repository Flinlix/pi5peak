// List the tensors of a torch checkpoint: name dtype shape.
#include <cstdio>
#include "ckpt.h"
int main(int argc, char **argv) {
    stt::TorchCkpt c(argv[1]);
    size_t total = 0;
    for (auto &kv : c.tensors()) {
        printf("%s %s [", kv.first.c_str(), kv.second.dtype.c_str());
        for (size_t i = 0; i < kv.second.shape.size(); i++) printf("%s%ld", i ? "," : "", (long)kv.second.shape[i]);
        printf("]%s\n", kv.second.contiguous() ? "" : " (strided)");
        total += kv.second.numel();
    }
    printf("%zu tensors, %zu elements\n", c.tensors().size(), total);
}
