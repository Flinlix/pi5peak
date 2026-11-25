# Recall of cheap LM-head screens: is the exact top-1 / top-k inside the screen's top-K?
import sys
import numpy as np
sys.path.insert(0, 'third_party/llama.cpp/gguf-py')
from gguf import GGUFReader
r = GGUFReader('models/gemma-4-E2B-it-Q4_0.gguf')
t = [t for t in r.tensors if t.name == 'token_embd.weight'][0]
raw = np.frombuffer(t.data, dtype=np.uint8).reshape(262144, 48, 34)
d = raw[:, :, :2].copy().view(np.float16).astype(np.float32)          # [V,48,1]
q = raw[:, :, 2:].view(np.int8).astype(np.float32)                     # [V,48,32]
E = (q * d).reshape(262144, 1536)
del q, raw
H = np.fromfile(sys.argv[1], dtype=np.float32).reshape(-1, 1536)
print('vectors', H.shape[0])
exact = H @ E.T                                                          # [n, V]
top_exact = np.argsort(-exact, axis=1)[:, :64]

def evaluate(name, screen, Ks=(64, 256, 1024)):
    order = np.argsort(-screen, axis=1)
    out = []
    for K in Ks:
        cand = order[:, :K]
        r1 = np.mean([top_exact[i, 0] in set(cand[i]) for i in range(len(H))])
        r16 = np.mean([len(set(top_exact[i, :16]) & set(cand[i])) / 16 for i in range(len(H))])
        out.append(f'K={K}: top1 {r1:.4f} top16 {r16:.4f}')
    print(f'{name:28s}', ' | '.join(out), flush=True)

def quant_blocks(E, bits, block=32):
    Eb = E.reshape(E.shape[0], -1, block)
    if bits == 1:
        s = np.abs(Eb).mean(axis=2, keepdims=True)
        return (np.sign(Eb) * s).reshape(E.shape)
    m = np.abs(Eb).max(axis=2, keepdims=True) + 1e-12
    L = 2 ** (bits - 1)
    qq = np.clip(np.round(Eb / m * (L - 0.5) - 0.5), -L, L - 1)
    return ((qq + 0.5) / (L - 0.5) * m).reshape(E.shape)

for bits in (4, 3, 2, 1):
    evaluate(f'blockwise {bits}-bit', H @ quant_blocks(E, bits).T)
# per-row sign with row scale
evaluate('1-bit per-row scale', H @ (np.sign(E) * np.abs(E).mean(1, keepdims=True)).T)
# low rank via Gram matrix
G = E.T @ E
w, Vv = np.linalg.eigh(G)
for rnk in (128, 256, 384, 512):
    P = Vv[:, -rnk:]
    evaluate(f'low-rank r={rnk}', (H @ P) @ (E @ P).T)
