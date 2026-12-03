# parakeet-tdt-0.6b-v3: exact inference specification

The audio to text inference path of NVIDIA parakeet-tdt-0.6b-v3 (a FastConformer encoder with a TDT transducer
decoder), written so that a from-scratch C++ engine can be built from it. Where the reference I match
(onnx-asr 0.12 running the istupakov ONNX export) differs from NeMo, both are given and the reference wins.

Status: written 2026-11-24 from the sources listed below. Nothing here was measured on the Pi. The cost figures
in section 6 are arithmetic, not benchmarks.

## 0. Sources and citation keys

| Key | Path (relative to `engines/stt/`) |
|---|---|
| `cfg` | `models/nemo/model_config.yaml` (from the .nemo archive, `nemo_version: 2.3.0rc5`, cfg:16577) |
| `ckpt` | `models/nemo/model_weights.ckpt` (a torch zip with `data.pkl` and `data/N`). It is listed by `research/list_ckpt.py` |
| `spm` | `models/nemo/902810505b78491d95378fa3000d1bc6_tokenizer.model` (the SentencePiece model) |
| `onnxdir` | `models/hf/hub/models--istupakov--parakeet-tdt-0.6b-v3-onnx/snapshots/8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce/` |
| `OA/` | `third_party/venv/lib/python3.13/site-packages/onnx_asr/` (onnx-asr 0.12) |
| `N/` | `third_party/nemo-src/` (NeMo 3.1.0, `nemo/package_info.py`: https://github.com/NVIDIA/NeMo at commit eb2fa69aa5ed13697372758c43c7181a38b7fb4a, a shallow clone made by hand; no script fetches it) |
| `feat` | `N/nemo/collections/asr/parts/preprocessing/features.py` |
| `sub` | `N/nemo/collections/asr/parts/submodules/subsampling.py` |
| `enc` | `N/nemo/collections/asr/modules/conformer_encoder.py` |
| `cm` | `N/nemo/collections/asr/parts/submodules/conformer_modules.py` |
| `mha` | `N/nemo/collections/asr/parts/submodules/multi_head_attention.py` |
| `rnnt` | `N/nemo/collections/asr/modules/rnnt.py` |
| `rnn` | `N/nemo/collections/common/parts/rnn.py` |
| `greedy` | `N/nemo/collections/asr/parts/submodules/rnnt_greedy_decoding.py` |
| `tdtll` | `N/nemo/collections/asr/parts/submodules/transducer_decoding/tdt_label_looping.py` |

ONNX graph facts were read with a stdlib protobuf walker (no `onnx` package is installed). They cite node
names such as `/layers.0/conv/depthwise_conv/Conv`. Checkpoint facts cite the tensor names that
`research/list_ckpt.py` prints.

**Code version caveat.** The NeMo tree is 3.1.0, but the checkpoint was saved by NeMo 2.3.0rc5 (cfg:16577) and the
ONNX export was made by some other NeMo version with PyTorch 2.8.0 (the ONNX `producer_version`). Where NeMo 3.1
code clearly differs from the ONNX graph, this document says so (see 2.4).

## 1. Model at a glance

| Item | Value | Source |
|---|---|---|
| Sample rate | 16 kHz mono float in [-1, 1) | cfg:1, `OA/utils.py:129-146` (int PCM / 2^(bits-1)) |
| Features | 128 log-mel, hop 10 ms, window 25 ms, n_fft 512 | cfg `preprocessor` block |
| Subsampling | `dw_striding`, factor 8, 256 conv channels | cfg `encoder.subsampling*` |
| Encoder | 24 Conformer layers, d_model 1024, 8 heads (d_k 128), FF 4096, conv kernel 9, no biases in the layers | cfg `encoder` block |
| Encoder frame | **80 ms** (10 ms x 8). Timestamps are `t * 0.08` s | `OA/asr.py:110,148-150` |
| Prediction net | Embedding 8193 x 640 (the blank row is zero), 2-layer LSTM with 640 units | ckpt, cfg `decoder` |
| Joint | enc 1024->640, pred 640->640, ReLU, 640->8198 | ckpt, cfg `joint` |
| Output layout | `[0..8191]` tokens, `8192` blank, `[8193..8197]` durations {0,1,2,3,4} | `rnnt:1421`, cfg `model_defaults.tdt_durations` |
| Decoding | TDT greedy, max 10 symbols per frame | cfg `decoding` (`greedy_batch`, `max_symbols: 10`) |
| Parameters | 627,090,582 float32 values (2.51 GB) | `research/list_ckpt.py` |

There is **no** encoder-level final norm and no `out_proj`: `feat_out: -1` (enc:584-590), and the checkpoint has
no such tensor. The "final norm" is the per-layer `norm_out`, so the output of layer 23's `norm_out` is the encoder
output. `aux_ctc` is in the config, but the checkpoint contains **no CTC decoder weights**.

## 2. Audio front end (the onnx-asr reference)

### 2.1 Which implementation is the reference

onnx-asr picks the NumPy preprocessor whenever the first ONNX Runtime provider is the CPU provider
(`OA/loader.py:203-204`, `use_numpy_preprocessors = not providers or providers[0] == "CPUExecutionProvider"`).
On the Pi that is always the case, so **`NemoPreprocessorNumpy` (`OA/preprocessors/numpy_preprocessor.py:139-182`)
is the reference.** The `nemo128.onnx` / `nemo128_conv.onnx` graphs in `OA/preprocessors/data/` are used only
with GPU providers and were not inspected.

### 2.2 Exact algorithm

Input: `x[n]`, `n = 0..N-1`, float32. A WAV file is converted as `int16 / 32768` (`OA/utils.py:143-146`).

1. **Pre-emphasis, coefficient 0.97** (numpy_preprocessor.py:145,156-158):
   `y[0] = x[0]` and `y[n] = x[n] - 0.97*x[n-1]`. The computation is float32. Samples at or beyond the length are
   set to 0, which only matters for batches.
2. **No dither.** onnx-asr has none. NeMo applies `dither=1e-5` only when `self.training` is set (feat:641-643),
   so neither applies dither at inference.
3. **Center padding**: 256 zeros (`n_fft//2`) on each side, giving `z` of length `N+512` (numpy_preprocessor.py:160).
   This is the same as `torch.stft(center=True, pad_mode="constant")` in NeMo (feat:452-464).
4. **Framing**: `M = N//160 + 1` frames, where `frame_m[k] = z[160*m + k]` for `k = 0..511` (numpy_preprocessor.py:161).
   Frame `m` is centered on input sample `160*m`.
5. **Window**: a symmetric Hann of length 400, `w[i] = 0.5 - 0.5*cos(2*pi*i/399)` for `i = 0..399`
   (`np.hanning(400)`). It is zero-padded by 56 on each side to 512, so `w512[56+i] = w[i]` and the other
   entries are 0 (numpy_preprocessor.py:162-164). NeMo uses `torch.hann_window(400, periodic=False)` (feat:349-358,
   `periodic_window=False` by default at feat:305) and `torch.stft`, which centers the 400 window in the 512 frame in
   the same way. The checkpoint buffer `preprocessor.featurizer.window` (400,) equals `np.hanning(400)` to 1.9e-7,
   and differs from the periodic form by 6e-3 (checked). In effect frame `m` reads input samples
   `160m-200 .. 160m+199`, and the two end taps are zero.
6. **Power spectrum**: `P[m][f] = |RFFT_512(frame_m * w512)[f]|^2` for `f = 0..256`. onnx-asr computes the FFT in
   **float64** (`np.hanning` is float64), takes `abs`, casts to float32 and squares in float32
   (numpy_preprocessor.py:165). NeMo computes `sqrt(re^2+im^2)` from a float32 STFT and then `pow(2.0)`
   (feat:664-675, `mag_power=2.0`). The two differ only by rounding. The output is power, not magnitude.
7. **Mel filterbank**: `E[m][b] = sum_f P[m][f] * FB[f][b]` (numpy_preprocessor.py:166). `FB` is
   `fbanks.npz["nemo128"]`, of shape (257, 128). It equals the transpose of the checkpoint buffer
   `preprocessor.featurizer.fb` (1, 128, 257) to 2.8e-8. NeMo builds it as
   `librosa.filters.mel(sr=16000, n_fft=512, n_mels=128, fmin=0, fmax=8000, htk=False, norm="slaney")`
   (feat:367-382, `highfreq = sample_rate/2` at feat:367, `mel_norm="slaney"` at feat:302). The construction is the
   Slaney mel scale: `mel(f) = f/(200/3)` below 1000 Hz and `15 + ln(f/1000)/(ln(6.4)/27)` above. There are 130 mel
   points, equally spaced between `mel(0)` and `mel(8000)` and mapped back to Hz as `fm[0..129]`. The FFT bin
   frequencies are `31.25*k`. The weight is `max(0, min((f-fm[b])/(fm[b+1]-fm[b]), (fm[b+2]-f)/(fm[b+2]-fm[b+1]))) * 2/(fm[b+2]-fm[b])`.
   My reimplementation of this matches the checkpoint `fb` to 2.9e-9 abs (6.7e-8 relative). Bins 0 (DC) and 256
   (Nyquist) have zero weight in every filter. **Recommendation: load `preprocessor.featurizer.fb` from the
   checkpoint instead of recomputing it.**
8. **Log**: `Lg = ln(E + 2^-24)`, the "add" guard (numpy_preprocessor.py:146,167). NeMo does the same:
   `log_zero_guard_type="add"` and `log_zero_guard_value=2**-24` (feat:289-290,688-689). The log is natural; no
   `log_base` is set.
9. **Valid length**: `L = N // 160` (numpy_preprocessor.py:169). This is the same as NeMo's
   `floor((N + 2*256 - 512)/160)` (feat:481-490). The STFT produces `M = L+1` frames, so **the last frame
   (`m = L`) is not valid**. It is excluded from the statistics and zeroed.
10. **Per-feature normalization over time** (numpy_preprocessor.py:170-181). For each mel bin `b`, over the valid
    frames `m < L`:
    `mean_b = (1/L) * sum Lg[m][b]`, `var_b = (1/(L-1)) * sum (Lg[m][b] - mean_b)^2` (**unbiased**),
    `out[m][b] = (Lg[m][b] - mean_b) / (sqrt(var_b) + 1e-5)` for `m < L`, and `out[m][b] = 0` for `m >= L`.
    **The epsilon is added to the std, not to the variance.** NeMo is identical in math (feat:52 `CONSTANT = 1e-5`,
    feat:56-96). NeMo computes the mean with "reference centering", `x0 + sum(x - x0)/n` (feat:79-84), which differs
    only by rounding. Edge cases: with `L = 1`, NeMo maps the NaN std to 0 (feat:91) and so divides by 1e-5, while
    onnx-asr produces NaN (0/0). With `L = 0` both are degenerate. The engine should refuse audio under 2 hops
    (320 samples) and name the cause.
11. **Output**: `features` of shape (1, 128, M = L+1), channel-major, which is the `audio_signal` input of the
    encoder (`OA/models/nemo.py:32-35,98-100`), and `length = L`. `pad_to: 0` in cfg, so NeMo adds no further padding
    (feat:713-721).

### 2.3 Notes for an engine and for streaming

- The normalization in step 10 uses **statistics of the whole utterance**. It is the only non-local operation in the
  front end and it makes the exact features non-causal. A streaming engine must approximate it (see section 5)
  or buffer the whole utterance, which is what the reference does.
- Precision: the reference FFT is float64. A float32 FFT is expected to agree to about 1e-6 relative in `P`.
  That has not been measured, and it should be checked against onnx-asr's features on real audio.
- Steps 1 to 8 are causal per frame: frame `m` needs input samples up to `160m+199` (plus `x[n-1]` for
  pre-emphasis), so they can be computed incrementally.

### 2.4 Encoder input as the reference actually feeds it

onnx-asr passes all `M = L+1` frames, the last one zeroed, with `length = L` (`OA/models/nemo.py:95-103`). The
encoder output is `(1, 1024, T_all)` with `encoded_lengths = L'`. onnx-asr decodes only `t < L'`
(`OA/asr.py:199-208`).

## 3. Encoder

### 3.1 Subsampling (`encoder.pre_encode`, ConvSubsampling `dw_striding`)

Built at sub:296-371 (non-causal branch, since `causal_downsampling: false` in cfg). Every convolution has a bias.
The activation is `nn.ReLU(True)` (enc:476). The input is the features transposed to `(1, 1, T, 128)`, laid out as
`(batch, channel, time, freq)` (enc:744, sub:1076).

| # | Module (ckpt name) | Op | Weight shape | Stride (t,f) | Padding (t,f) | Groups | Output (C, T, F) |
|---|---|---|---|---|---|---|---|
| 0 | `pre_encode.conv.0` | Conv2d 1->256, 3x3 | (256,1,3,3) + bias | 2,2 | 1,1 | 1 | 256, T1, 64 |
| 1 | `conv.1` | ReLU | | | | | |
| 2 | `pre_encode.conv.2` | depthwise Conv2d 3x3 | (256,1,3,3) + bias | 2,2 | 1,1 | 256 | 256, T2, 32 |
| 3 | `pre_encode.conv.3` | pointwise Conv2d 1x1 | (256,256,1,1) + bias | 1 | 0 | 1 | 256, T2, 32 |
| 4 | `conv.4` | ReLU | | | | | |
| 5 | `pre_encode.conv.5` | depthwise Conv2d 3x3 | (256,1,3,3) + bias | 2,2 | 1,1 | 256 | 256, T3, 16 |
| 6 | `pre_encode.conv.6` | pointwise Conv2d 1x1 | (256,256,1,1) + bias | 1 | 0 | 1 | 256, T3, 16 |
| 7 | `conv.7` | ReLU | | | | | |
| out | `pre_encode.out` | Linear 4096->1024 | (1024,4096) + bias (1024) | | | | T3 x 1024 |

The sources for this table are sub:315-371 for the layers and sub:542-553 for `out` (`conv_channels * calc_length(128) = 256*16`).

- Conv2d is a standard cross-correlation, `y[o,t,f] = b[o] + sum_{i,dt,df} W[o,i,dt,df] * x[i, s*t+dt-1, s*f+df-1]`,
  with zeros outside the input. The depthwise layers use `W[c,0,dt,df]` on channel `c` only.
- **Flatten order** (sub:838-840): `x (b, c, t, f) -> transpose(1,2) -> (b, t, c, f) -> reshape(b, t, 256*16)`.
  The input index of `out` is therefore **`c*16 + f`**, channel-major.
- `pre_encode.out` is followed directly by the conformer layers. `xscaling: false` (enc:449-452), so there is no
  `sqrt(d_model)` scaling. With `rel_pos`, `RelPositionalEncoding.forward` adds nothing to `x` (mha:1263-1287), and
  dropout is the identity at inference.
- **Lengths** (sub:797-804, `calc_length` at sub:991-1001): `L1 = floor((L + 2 - 3)/2 + 1)`, which is computed in
  float and repeated 3 times. For integer `L >= 0` this is `L' = ceil(ceil(ceil(L/2)/2)/2) = ceil(L/8)`. The ONNX graph
  computes the same with `Add`/`Div`/`Floor` (`/pre_encode/Floor`, `_1`, `_2`). The frame counts are the same
  function: from `T_all = L+1` input frames the output has `T3 = ceil((L+1)/8)` frames, which is `L'+1` when
  `L % 8 == 0` and `L'` otherwise.

**Masking difference (NeMo 3.1 vs the ONNX reference).** NeMo 3.1 wraps the stack in `MaskedConvSequential`
(sub:1069-1172). Before every layer it multiplies by a time mask built from the running valid length
(sub:1096-1114, `apply_channel_mask` at sub:1055-1061). The **ONNX encoder graph has no masking ops in
`/pre_encode/`** (its nodes are only the three length computations, `conv.0`, `Relu`, `conv.2`, `conv.3`, `Relu`,
`conv.5`, `conv.6`, `Relu`, `Transpose`, `Reshape` and `out/MatMul`+`Add`). The unmasked convolutions let the
partially-padded intermediate frame beyond each stage's valid length leak into the last valid output. By
dependency analysis, **the last valid encoder frame `L'-1` differs between the two whenever `L % 8 != 0`**, and
through attention it slightly perturbs every frame. **To match onnx-asr, run the convolutions unmasked over all
`L+1` frames (the last frame being all zeros) and keep the first `L'` outputs.** Which behaviour NeMo 2.3 (the
training version) had cannot be checked from this tree, so that remains ambiguous.

**Receptive field.** Each stage is k=3, s=2, p=1, so output `j` of stage s reads inputs `2j-1..2j+1`. Composed
over the three stages, encoder frame `j` depends on mel frames **`8j-7 .. 8j+7`** (15 frames; zero padding is
applied at each layer's own input, not at the mel input). In samples that is `1280j-1320 .. 1280j+1319`, so the
subsampling alone needs **7 mel frames (70 ms plus half a window) of right context** past the frame centered at
`80j` ms.

**Chunk-wise causal computation of the subsampling is exactly possible** because it is a pure convolution stack:

- Keep per-stage streaming state. Stage 1 needs the last 1 row of its input (mel) plus stride alignment, and
  likewise stages 2 and 3. An exact streaming form keeps, at each stage, the input rows not yet consumed by a
  stride-2 window (at most 2 rows of 256x64, 256x32 or 1x128 values).
- The left edge has to reproduce the zero padding of every layer. Treat row -1 of each stage's input as zeros,
  not as the conv output of a zero mel frame.
- Output frame `j` can be emitted once mel frame `8j+7` exists. In practice, emit after each 8 new mel frames with
  a 7-frame lookahead.
- The right edge at the end of the utterance has to reproduce the unmasked ONNX behaviour above.
- NeMo also has a causal variant (`causal_downsampling: true`, `CausalConv2D`, sub:301-327), but this checkpoint
  was not trained with it. Switching to it is not lossless.

### 3.2 Relative positional encoding (shared by all layers)

`RelPositionalEncoding` (mha:1242-1287, `create_pe` at mha:1201-1214, `INF_VAL = 10000.0` at mha:61):

- For a sequence of length `T`, relative positions `r_j = T-1-j` for `j = 0..2T-2` (from `+(T-1)` down to
  `-(T-1)`, mha:1259-1261, 1281-1285).
- `PE[j][2i] = sin(r_j * w_i)` and `PE[j][2i+1] = cos(r_j * w_i)`, with `w_i = exp(2i * (-ln(10000)/1024))` for
  `i = 0..511`. All of this is float32 in torch: `div_term` is float32, `positions * div_term` is float32, then
  `sin`/`cos` are applied (mha:1204-1209).
- The values depend only on `r`, not on `T`. The table is built once for `max_len = 5000` (enc:591 and
  `set_max_audio_length` at enc:1262-1273, giving 9999 rows) and sliced as `pe[center-T : center+T-1]` with
  `center = 9999//2 + 1` (mha:1281-1285). It is extended if `T > 5000` (enc:1242-1260). The ONNX graph stores it as
  a constant and slices it (`/pos_enc/Slice`).
- No dropout at inference (`dropout_emb: 0.0`, cfg).

### 3.3 Conformer layer (x24, `encoder.layers.{0..23}`)

All Linear and Conv1d layers here have **no bias** (`use_bias: false` in cfg). Every LayerNorm has a weight and a
bias, `eps = 1e-5` (the torch default; `from torch.nn import LayerNorm` at cm:19, built at cm:197-243). The block
order is cm:246-321, with `fc_factor = 0.5` at cm:196:

```
x : (T, 1024)
x = x + 0.5 * FF1(LN_ff1(x))          # norm_feed_forward1, feed_forward1      cm:260-263
x = x + MHSA(LN_att(x))               # norm_self_att, self_attn              cm:265-276
x = x + CONV(LN_conv(x))              # norm_conv, conv                       cm:293-297
x = x + 0.5 * FF2(LN_ff2(x))          # norm_feed_forward2, feed_forward2     cm:299-301
x = LN_out(x)                         # norm_out                              cm:303
```

All dropouts are the identity (eval). Stochastic depth is off (`stochastic_depth_drop_prob: 0.0`) and only
active in training (enc:837-847). No adapters are present.

**Feed-forward** (cm:600-628). `FF(h) = W2 * silu(W1 * h)`, with `W1 = feed_forward{1,2}.linear1.weight`
(4096,1024) and `W2 = ...linear2.weight` (1024,4096). `silu(z) = z*sigmoid(z)` (`Swish` is `nn.SiLU`,
`N/nemo/collections/asr/parts/utils/activations.py:47`).

**LayerNorm**: `LN(x) = (x - mean(x)) / sqrt(var_biased(x) + 1e-5) * gamma + beta`, taken over the 1024 channels.
The ONNX graph uses `LayerNormalization` nodes.

**Relative-position multi-head self-attention** (`RelPositionMultiHeadAttention.forward`, mha:337-419; base class at
mha:64-213). The weights are `self_attn.linear_{q,k,v,out,pos}.weight`, each (1024,1024) with no bias, plus
`self_attn.pos_bias_u` and `pos_bias_v` (8,128). These are **separate per layer** (`untie_biases: true`, so the
encoder passes `None` at enc:493-501 and each layer creates its own at mha:313-322; I checked that the layer-0 and
layer-5 values differ).

```
h      : (T, 1024)           input after LN_att
q = Wq h, k = Wk h, v = Wv h                     # (T, 1024) each, mha:113-132
split heads: channel c = head*128 + d            # view(.., 8, 128), mha:125-127
p = Wpos PE                                      # (2T-1, 1024) -> (2T-1, 8, 128), mha:363-366
for head n, query i, key k (0 <= i,k < T):
  ac[i,k] = (q[i,n] + u[n]) . k[k,n]                                  # matrix_ac, mha:409
  bd[i,k] = (q[i,n] + v[n]) . p[(T-1) - (i-k), n]                     # matrix_bd + rel_shift, mha:377-378
  s[i,k]  = (ac[i,k] + bd[i,k]) / sqrt(128)                           # mha:411
  masked: s = -10000 where query i or key k is padding (>= L')         # mha:144-147
  a[i,:]  = softmax_k(s[i,:]); a = 0 at masked entries                 # mha:146-147
  o[i,n]  = sum_k a[i,k] * v[k,n]
out = Wout concat_n(o[:,n])                                            # mha:150-153
```

- **rel_shift** (mha:324-335) pads one zero column on the left, reshapes `(T, 2T)` to `(2T, T)`, drops the first
  row and reshapes back, then keeps the first `T` columns (mha:410). I checked numerically that this is
  `bd[i,k] = raw[i, (T-1)-(i-k)]`: score `(i,k)` uses the embedding of **relative position `i-k`** (positive
  means the key is to the left). `_packed_rel_pos_terms` (mha:421-437) states the same.
- Only `T` of the `2T-1` positions are used per query row. An engine can compute just `bd[i,k]` for
  `k = 0..T-1`, which removes the shift.
- The mask comes from `_create_masks` (enc:1275-1356). With `att_context_size [-1,-1]` and style `regular` there is
  no context restriction; only padding is masked, for queries and keys (enc:1340-1348). For a single
  utterance processed at its own length there is no padding, and the mask can be dropped entirely.
- `use_pytorch_sdpa` defaults to False (enc:384), so the manual path above is the one that applies. The SDPA
  path gives the same math.
- Masked scores are set to -10000, not -inf. `exp(-10000 - max)` underflows to exactly 0 in float32, so for
  valid query rows the result equals hard masking. Padded query rows produce garbage that is never used.

**Convolution module** (`ConformerConvolution.forward`, cm:476-506). `pointwise_activation='glu_'` is not in
the activation registry, so `dw_conv_input_dim = d_model = 1024` (cm:420-427). This is confirmed by
`depthwise_conv.weight` being (1024,1,9).

```
h  : (T, 1024)                             input after LN_conv
a  = W_pw1 h               (T, 2048)       conv.pointwise_conv1.weight (2048,1024,1), no bias   cm:478
g  = a[:, :1024] * sigmoid(a[:, 1024:])    GLU, dim=-1: first half * sigmoid(second half)       cm:481
g[t] = 0 for t >= L'                       pad mask before the depthwise conv                   cm:487-488
d[t,c] = sum_{j=0..8} Wdw[c,0,j] * g[t+j-4, c]   (zeros outside 0..T-1)                         cm:490
         conv.depthwise_conv.weight (1024,1,9), CausalConv1D with padding [4,4]
         (conv_context_size = [(9-1)//2, 9//2] = [4,4], enc:1415-1419, cm:400-401;
          F.pad(4,4) then conv with padding 0, N/.../causal_convs.py:132-148)
b  = (d - running_mean) / sqrt(running_var + 1e-5) * bn.weight + bn.bias
         BatchNorm1d, eps 1e-5 (cm:384-393,445), eval mode = running stats                      cm:497-499
s  = silu(b)                                                                                     cm:501
out= W_pw2 s               (T, 1024)       conv.pointwise_conv2.weight (1024,1024,1), no bias   cm:502
```

`batch_norm.num_batches_tracked` is unused at inference.

### 3.4 Constant folding at conversion (all exact in real arithmetic)

| Fold | How | Notes |
|---|---|---|
| BatchNorm into the depthwise conv | `s_c = gamma_c / sqrt(rv_c + 1e-5)`, `Wdw'[c,:] = Wdw[c,:] * s_c`, `bias'_c = beta_c - rm_c * s_c` | The ONNX export already did this: it has no BatchNormalization op, and `/layers.N/conv/depthwise_conv/Conv` is followed directly by SiLU. Running variances range from 0.008 to 1160 (layer 0), which is fine in fp32 |
| FF half-step | `W2_ff *= 0.5` | Exact: a power of two |
| LayerNorm affine into the next linear | `W' = W * diag(gamma)`, new bias `W * beta` | Applies to ff1/ff2 linear1, q/k/v and pw1. It adds biases (the layers have none now). Not possible for `norm_out` (a LayerNorm follows) |
| `1/sqrt(128)` into Wq, u and v | scale `Wq`, `u`, `v` by `1/sqrt(128)` | Not a power of two, so it adds rounding at the ulp level |
| `pos_bias_u` into a Wq bias | `q_u = Wq h + u` and `q_v = q_u + (v - u)` | |
| `linear_pos` precomputed | `p = Wpos * PE` depends only on the relative position `r` and the layer, not on the input | Precompute `P_layer[r]` for the `r` range in use. For a window of +-256 that is 513 x 1024 x 24 values (25 MB fp16). For unlimited context, compute per call (`(2T-1) x 1024^2` MACs per layer) or cache for the maximum `T` |

## 4. TDT decoder (prediction network + joint + greedy loop)

### 4.1 Prediction network (`decoder.prediction`)

- **Embedding** `decoder.prediction.embed.weight` (8193, 640). `blank_as_pad: true`, so the embedding is
  `nn.Embedding(8193, 640, padding_idx=8192)` (rnnt:836-837, `blank_idx = vocab_size = 8192` at rnnt:658). Row 8192
  is **all zeros** in the checkpoint (checked).
- **LSTM**: `torch.nn.LSTM(640, 640, num_layers=2, dropout=0.2)` (rnn:153-200 via `rnn.rnn` with `norm=None`,
  rnnt:839-850). Dropout is training only. `proj_size = 0`. The weights are `dec_rnn.lstm.weight_ih_l{0,1}`
  (2560,640), `weight_hh_l{0,1}` (2560,640), `bias_ih_l{0,1}` (2560) and `bias_hh_l{0,1}` (2560). **All eight
  share one storage (`data/711`) at different element offsets**: ih_l0 at 0, hh_l0 at 1638400, ih_l1 at 3276800,
  hh_l1 at 4915200, b_ih_l0 at 6553600, b_hh_l0 at 6556160, b_ih_l1 at 6558720 and b_hh_l1 at 6561280. A loader
  must honour the per-tensor offset.
- Torch LSTM gate order is **i, f, g, o** (row blocks of 640). For layer `l` with input `x` and state `(h, c)`:

```
z = W_ih x + b_ih + W_hh h + b_hh          # (2560)
i = sigmoid(z[0:640]); f = sigmoid(z[640:1280]); g = tanh(z[1280:1920]); o = sigmoid(z[1920:2560])
c' = f*c + i*g ;  h' = o*tanh(c')
```

  Layer 0 takes `x = embed[token]` and layer 1 takes `x = h'_layer0`. The prediction output is `g_out = h'_layer1`.
  (The ONNX graph uses two ONNX `LSTM` nodes. The ONNX gate order is iofc, which only concerns the ONNX file; the
  checkpoint is in torch order.)
- **Initial state**: `h = c = 0` for both layers (rnnt:867-896; `OA/models/nemo.py:105-110` uses zeros of
  shape [2,1,640]). The first input is the blank/SOS token (`_SOS = blank_index`, greedy:190). With
  `blank_as_pad` that is the zero embedding, which matches NeMo's `predict(None)` zero vector (rnnt:762-777) and
  label-looping's `predict(blank)` (tdtll, init around line 408-414).

### 4.2 Joint (`joint`)

`RNNTJoint` (rnnt:1403-1478, 1654-1782):

```
f_t   = joint.enc.weight (640,1024) @ enc_out[t] + joint.enc.bias        # once per encoder frame
g_u   = joint.pred.weight (640,640) @ g_out + joint.pred.bias            # once per prediction-net step
z     = joint.joint_net.2.weight (8198,640) @ relu(f_t + g_u) + joint.joint_net.2.bias   # (8198)
```

- `num_classes_with_blank = 8192 + 1 + 5 = 8198` (rnnt:1421). Layout: `z[0..8191]` are the SentencePiece tokens,
  **`z[8192]` is blank**, and `z[8193..8197]` are the duration logits for durations `[0,1,2,3,4]` (cfg
  `model_defaults.tdt_durations`).
- `joint_net.0` is ReLU and `joint_net.1` is Dropout(0.2), training only (rnnt:1761-1780).
- **No log-softmax is needed for greedy decoding.** The ONNX export sets `log_softmax=False` (rnnt:1382-1385) and
  outputs raw logits (the last node is `/joint/joint_net/joint_net.2/Add`). NeMo on CPU would apply log_softmax over
  all 8198 values (rnnt:1724-1736), but that does not change either argmax.
- `f_t` can be computed for all frames as one GEMM right after the encoder (label-looping does this:
  `encoder_output_projected`, tdtll:443-446).

### 4.3 Greedy TDT loop exactly as onnx-asr runs it

The sources are `OA/asr.py:192-229` and `OA/models/nemo.py:112-138`. `vocab_size = 8193` (the lines of
`vocab.txt`, including `<blk> 8192`) and `blank_idx = 8192` (`OA/asr.py:120-127`).
`max_tokens_per_step = 10` (`OA/models/nemo.py:91-93`; `config.json` does not override it).

```
state = zeros (h[2][640], c[2][640]);  last = 8192 (blank);  tokens = [];  t = 0;  emitted = 0
(g_out, state_next) = LSTM2(embed[last], state)            # cache; recompute only when `last` changes
while t < L':                                              # L' = encoded length
    z     = joint(f_t, g_out)
    tok   = argmax(z[0:8193])                              # includes blank
    dur   = argmax(z[8193:8198])                           # an INDEX, used directly as the duration
    if tok != 8192:                                        # token emitted
        state = state_next;  last = tok;  tokens.append(tok);  timestamps.append(t);  emitted += 1
        (g_out, state_next) = LSTM2(embed[last], state)
    if dur > 0:              t += dur; emitted = 0         # time advances by the duration, token or not
    elif tok == 8192 or emitted == 10:  t += 1; emitted = 0
    # else (token with duration 0 and fewer than 10 emitted): stay on frame t
```

- onnx-asr re-runs the LSTM inside every `decoder_joint` call, from the last emitted token and the state before it
  (`targets=[[prev_tokens[-1] or blank]]`, `input_states = prev_state`, `OA/models/nemo.py:115-124`). The
  output `state` is adopted only when a non-blank is emitted (`OA/asr.py:214-216`). The caching above is exactly
  equivalent and saves 6.5 M MACs per blank step.
- `int(output[vocab:].argmax())` is the duration index (`OA/models/nemo.py:138`). It equals the duration only
  because `durations = [0,1,2,3,4]`. Generalize it as `durations[idx]`.
- Ties: `np.argmax` returns the first maximal index. Use the same rule.
- **Equivalence with NeMo.** `GreedyTDTInfer._greedy_decode` (greedy:2630-2762) loops on the same frame while
  `skip == 0`, counting blanks too. A blank with duration 0 repeats identically (same state, same frame) until
  `max_symbols` runs out and then advances by 1 (greedy:2731-2736). That is the same result as onnx-asr's
  immediate `t += 1`. The configured `greedy_batch` strategy uses label looping (`loop_labels=True` by default,
  greedy:616), which explicitly **forces duration 1 for a blank predicted with duration 0** (tdtll:474-477, 568-570).
  After `max_symbols` consecutive non-blank emissions on the same frame it advances by 1 (tdtll:626-645). All three
  give the same tokens.
- The loop ends when `t >= L'`. A token can be emitted on the last frame with `dur > 0`, which carries `t` past
  the end, and that is fine.
- Logprobs, if wanted, are `log_softmax(z[0:8193])[tok]` (`OA/asr.py:219-220`).

### 4.4 Detokenization

- The vocabulary is SentencePiece BPE with 8192 pieces (`spm` trainer_spec: `model_type` = 2 (BPE), vocab 8192,
  normalizer `nmt_nfkc`, `remove_extra_whitespaces = false`, `add_dummy_prefix` = default true). Piece types:
  id 0 `<unk>` is UNKNOWN, **ids 1..273 are USER_DEFINED** (`<|nospeech|>`, `<pad>`, `<|endoftext|>`, language
  tags, `<|spk*|>`, `<|spltoken*|>`, and the single digits `'0'..'9'`), and ids 274..8191 are normal pieces. There
  are no byte pieces. Digits are always single tokens. `▁` (U+2581) appears only as a piece prefix. The lone
  piece `▁` is id 7863.
- `onnxdir/vocab.txt` is `"<piece> <id>"` for ids 0..8191 (identical to the `tokenizer.vocab` pieces; I diffed
  them) plus `<blk> 8192`. The `models/nemo/*_vocab.txt` (7918 lines, `##` WordPiece style) is **not** used.
- **onnx-asr** (`OA/asr.py:109,120-124,143-151`) replaces `▁` with a space in every piece, concatenates them, and
  then applies `re.sub(r"\A\s|\s\B|(\s)\b", lambda m: " " if m.group(1) else "", text)`. This deletes one leading
  whitespace character and every whitespace that is **not followed by a word character** (before punctuation,
  another space, or the end of the string), and it keeps a space before a word character. Examples (run):
  `" hello , world" -> "hello, world"`, `" x - y" -> "x- y"`, `" a  b" -> "a b"`, `" ¿ qué" -> "¿ qué"`.
  **No special tokens are filtered for TDT.** Only the AED model skips `<|...|>` (`OA/models/nemo.py:263`).
- **NeMo** decodes with SentencePiece `decode_pieces` / `decode_ids` (`RNNTBPEDecoding.decode_tokens_to_str` ->
  `tokenizer.tokens_to_text`, rnnt_decoding.py:1801-1812 region; `ids_to_text` in
  `N/nemo/collections/common/tokenizers/sentencepiece_tokenizer.py:380-405`). It drops the blank and any id >= blank
  (rnnt_decoding.py:832-838). SentencePiece maps `▁` to a space and strips the leading dummy-prefix space, but it
  does **not** remove spaces before punctuation. The two outputs differ for text such as `" - "`. They agree on
  ordinary text, because punctuation pieces like `,` `.` `?` (ids 7877, 7883, 7956) carry no `▁`.
- **Recommendation for the engine:** concatenate the pieces, map `▁` to a space, and strip the leading space. That
  is SentencePiece semantics. Add the onnx-asr regex only when matching onnx-asr text output byte for byte. The
  model is not expected to emit user-defined tags in TDT mode, but if one appears both references print it
  literally. Filtering ids 1..263 (the non-digit user-defined tags) is a deliberate deviation and should be logged.
- For streaming text, a token's text is final once emitted. The only cross-token rule is the leading-space and
  space-before-punctuation handling, which needs a one-token lookahead under the onnx-asr regex and none under
  SentencePiece semantics.

## 5. Long audio and limited-context options

This section was researched by reading code; nothing was run. Paths are relative to `N/`.

### 5.1 What the checkpoint is

It was trained with full attention: `att_context_size [-1,-1]`, style `regular`, non-causal subsampling, and
symmetric conv padding [4,4] (cfg). The encoder's right receptive field is therefore effectively unbounded through
attention. **Even with right attention context R = 0, the convolutions alone give 24 x 4 = 96 encoder frames
(7.68 s) of right receptive field**, plus 7 mel frames from the subsampling. No limited-context mode can be exact
against the offline model. Every chunked mode is an approximation, to be chosen by measured WER (AGENTS.md goal 2).

### 5.2 Limited attention context in NeMo

- **`change_attention_model`** (`nemo/collections/asr/modules/conformer_encoder.py:1589-1740`, model mixin
  `nemo/collections/asr/parts/mixins/mixins.py:526-604`) accepts `rel_pos`, `rel_pos_local_attn`, `abs_pos` and
  `rope` (enc:1666-1699).
  - For `rel_pos_local_attn` it builds `LocalAttRelPositionalEncoding` (enc:1674-1682), rebuilds every
    `self_attn` as `RelPositionMultiHeadAttentionLongformer`, and **copies the weights**
    (`load_state_dict(..., strict=False)`, enc:1709-1727).
  - The FFN, conv, subsampling and norms are untouched.
  - `global_tokens` stays at 0.
- **Documented long-audio recipe**: `change_attention_model("rel_pos_local_attn", [128, 128])` plus
  `change_subsampling_conv_chunking_factor(1)` (`docs/source/asr/inference.rst:212-241`,
  `docs/source/asr/results.rst:146-173`, "recommended for Fast Conformer", "audio >1 hour"). results.rst:146 says
  a full-context model "can" be converted, "though this may result in lower WER in some cases". No parakeet-tdt-v3
  specific values, no `[256,256]`, and no maximum length for full attention are stated anywhere in the repo.
  `change_subsampling_conv_chunking_factor` only splits the work for memory and does not change the math
  (sub:811-835, 981-988).
- **Semantics of local attention**:
  - **For symmetric windows `[w, w]`**, `RelPositionMultiHeadAttentionLongformer` (mha:439-715) equals full rel_pos
    attention (3.3) with a band mask `|i-k| <= w`. The relative-position term uses positions `w..-w`
    (mha:1312-1315, 591-605), which is the same convention as `rel_shift`.
  - Out-of-band scores are set to -10000 (mha:610-611).
  - The internal padding to a multiple of `2w` (mha:576-580) is masked or cropped and does not change the result.
  - **So a C++ engine implements local attention as the full formula restricted to the band**, at a cost of
    `O(T*(2w+1))` instead of `O(T^2)`.
- **Asymmetric windows `[L, R]` with L != R do not match a band mask in NeMo.** The position term is added at the
  wrong offsets (mha:600-605). NeMo itself notes "with different sides the padded forward adds the position term to
  other relative positions than the ones it attends to" (mha:541-546). Avoid them, or treat NeMo's output as
  meaningless for them.
- **Band mask on the full class**: calling `change_attention_model(att_context_size=[L,R])` while keeping `rel_pos`
  makes `_create_masks` apply `triu(-L)` and `tril(R)` (enc:1279-1283), which is a correct band mask with O(T^2) cost.
  This is the clean way to measure asymmetric contexts (for example R small for streaming) against the reference.

### 5.3 Cache-aware streaming: not applicable

`setup_streaming_params` (enc:1439-1547) and `cache_last_channel` / `cache_last_time` (enc:1549-1587) support
models trained with `chunked_limited` attention and causal convolutions. For this checkpoint the derived
parameters are degenerate (lookahead `(-1+4)*24`). The conv cache zero-pads the right side at every chunk end
(`causal_convs.py:132-144`). The example script says such models "need to get trained in streaming mode" and that
accuracy at chunk borders "would not be very good" for full-context models
(`examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py:16,74-78`). **Do not use
it.**

### 5.4 Buffered / chunked inference (the NeMo-recommended route for this model)

**A. `examples/asr/asr_chunked_inference/rnnt/speech_to_text_streaming_infer_rnnt.py`**: the current script. It
works with TDT through the model's label-looping computer (lines 291-294, 336-337).

- **Defaults**: `chunk_secs=2`, `left_context_secs=10`, `right_context_secs=2` (lines 148-154). The sizes are
  rounded to 80 ms encoder frames, `int(secs*100/8)` (lines 361-370), so 10-2-2 is 125/25/25 frames.
- **Recommendations** (lines 38-43): "long file transcription: in most cases 10-10-5 ... similar to offline", and
  "streaming with 4s latency: 10-2-2 is usually similar or better than 10-0.16-3.84 and significantly faster". The
  theoretical latency is chunk + right.
- **Algorithm**: raw samples are buffered as `[left | chunk | right]`. The left context is not zero-padded at the
  start, so the first windows are shorter (`nemo/collections/asr/parts/utils/streaming_utils.py:2388-2425,
  2483-2535`). The window advances by `chunk` (script line 587).
- **Encoder and normalization**: **each window is re-encoded from scratch** through the model's own preprocessor
  (script lines 519-526). The **per-feature normalization is recomputed over that window** (the script requires
  `per_feature`, lines 247-248). Dither is 0 and `pad_to` is 0 (lines 331-332).
- **Frames kept**: of the encoder output, the left-context frames are dropped, and only the `chunk` frames are
  decoded (the whole remainder on the last window) (lines 530-538).
- **Decoder carry-over**: `decoding_computer(x, out_len, prev_batched_state=state)` carries a
  `BatchedLabelLoopingState` across windows (lines 554-565; `transducer_decoding/label_looping_base.py:42-50`). The
  state holds the predictor `(h, c)`, the predictor output, the last label, `decoded_lengths` and **`time_jumps`**.
  `time_jumps` is a TDT duration that overshot the chunk end; decoding of the next chunk starts that many frames in
  (tdtll:395-397, 668). Timestamps are offset by `decoded_lengths` (tdtll:649-666).

**B. `examples/asr/asr_streaming_inference`** (README:3 "buffered (CTC/RNNT/TDT)"; the pipeline is
`nemo/collections/asr/inference/pipelines/buffered_rnnt_pipeline.py`; the config is
`examples/asr/conf/asr_streaming_inference/buffered_rnnt.yaml:103-112`).

- **Defaults**: left 1.6 s, chunk 4.8 s, right 1.6 s, `stateful: true`, in an 8 s ring buffer that is zero-padded
  at the start.
- **Normalization**: raw log-mel, normalized `per_feature` over each buffer (pipeline 265-267,
  `nemo/collections/asr/inference/utils/pipeline_utils.py:49-57,141-160`).
- **Decoding**: the chunk frames are decoded with the carried label-looping state (pipeline 497-519, 618-664). The
  right-context frames are also decoded from the post-chunk state **without saving it**, as a speculative tail for
  partials (pipeline 521-541). That pattern fits goal 3 (partials).

**C. `speech_to_text_buffered_infer_rnnt.py`** is deprecated (lines 160-163). It uses 1.6 s chunks in a 4 s buffer,
alignment merging, and stateless decoding by default.

### 5.5 Implications for a push-to-talk chunked engine (design inputs, not decisions)

- **Normalization** is the first approximation. Options: (a) per-window statistics, as NeMo's buffered pipelines do;
  (b) running statistics over all audio so far (causal, and converging to the offline statistics); (c) at release,
  recompute the exact utterance statistics and re-encode only the tail. Each must be measured by WER. Note that
  the features of already-encoded frames change whenever the statistics change.
- **Encoder**: NeMo's route re-encodes `left + chunk + right` per step. The cost per step is about
  `(Tl+Tc+Tr) x 0.63 GMAC + attention`. For 10-2-2 that is 175 frames, about 110 GMAC per 2 s of audio, which is 7x
  the offline cost. Below about 25 frames per pass it is memory-bound (6.3). Cheaper variants such as smaller left
  context, or caching the K/V of left-context frames (not exact, because those frames would have changed with more
  right context) are approximations to measure.
- **At release** only the last chunk plus its (truncated) right context remains, with no future audio. NeMo
  decodes "everything on the last chunk" (script lines 530-538).
- **Decoder state** across chunks is just `(h, c)` of both LSTM layers, the cached `g_out`, the last token and the
  TDT overshoot `time_jumps`. The loop in 4.3 resumes with `t = time_jumps` in the next chunk's frame numbering.
- **Local attention `[w, w]`** bounds attention cost for very long holds, and it is the documented long-audio mode.
  For turns under 30 s full attention is cheap (under 6% of the MACs, 6.1), so it is not needed for cost.

## 6. Compute cost and memory

### 6.1 MACs per encoder frame (T = number of encoder frames in one forward pass)

Per conformer layer and frame (no biases):

| Part | MACs per frame | Notes |
|---|---|---|
| FF1 + FF2 | 2 x (1024x4096 + 4096x1024) = **16,777,216** | 64% of the layer |
| q, k, v, out projections | 4 x 1024^2 = 4,194,304 | |
| linear_pos | (2T-1)/T x 1024^2, about 2,097,152 | Removable by precomputing (3.4) |
| Conv module: pw1, dw, pw2 | 2,097,152 + 9,216 + 1,048,576 = 3,154,944 | |
| Attention core | 1024 x (T + (2T-1) + T), about **4096 T** | ac, bd, av over 8 heads x 128. 3072 T if bd is computed only for the used T positions |
| **Layer total** | **about 26.22 M + 4096 T** | |

- **24 layers: about 629.4 M MACs per frame + 98,304 T MACs per frame.** Over a whole pass that is
  `T * 629.4M + 98,304 T^2`.
- Subsampling per encoder frame: conv0 about 0.59 M, conv2 0.15 M, conv3 4.19 M, conv5 0.04 M, conv6 1.05 M,
  out 4.19 M, so **about 10.2 M**.
- The attention share equals the linear share only at `T` of about 6,400 frames (512 s). For 10 s (`T = 125`):
  linear 78.7 G, attention 1.5 G, subsampling 1.3 G, **about 81.5 GMAC in total**. For 30 s (`T = 375`): linear
  236 G, attention 13.8 G. Attention memory per layer and head is `T^2` floats (`T = 375` gives 0.56 MB).
- Decoder per emitted token: LSTM 2 x 4 x 640 x 1280 = 6.55 M plus `joint.pred` 0.41 M. Per joint evaluation:
  640 x 8198 = **5.25 M**. Per encoder frame: `joint.enc` 0.66 M (batched). The number of joint evaluations is at
  most (frames visited + tokens), which is about 12.5 + about 4 per second of speech, so roughly 0.1 GMAC per
  second of audio. That is negligible next to the encoder's about 8 GMAC per second, but these are memory-bound
  GEMVs (see 6.3).

### 6.2 Weight bytes

| Group | Values | fp32 | fp16 | Q8_0 (8.5 b/w) | Q4_0 / Q4_K (4.5 b/w) |
|---|---|---|---|---|---|
| Encoder GEMM matrices (FF 402.65M, attention 5x 25.17M = 125.83M, conv pw 75.50M) | 603,979,776 | 2.416 GB | 1.208 GB | 642 MB | 340 MB |
| Encoder small values (dw 221,184, LN, BN, pos_bias) | 1,079,808 incl. pre_encode convs | 4.3 MB | | keep fp32/fp16 | |
| pre_encode.out (4096x1024) | 4,194,304 | 16.8 MB | 8.4 MB | 4.5 MB | 2.4 MB |
| Prediction net (embed 5.24M + LSTM 6.55M) | 11,807,360 | 47 MB | 23.6 MB | 12.5 MB | 6.6 MB |
| Joint (enc 0.66M, pred 0.41M, out 5.25M) | 6,321,158 | 25 MB | 12.6 MB | 6.7 MB | 3.6 MB |
| **Total** | 627,090,582 | **2.508 GB** | **1.254 GB** | about 0.67 GB | about 0.36 GB |

For comparison, the published `encoder-model.int8.onnx` is 652 MB, and the fp32 `encoder-model.onnx` plus `.data`
is 2.48 GB.

### 6.3 What that implies on the Pi 5 (nominal, not measured)

- Nominal peak for 4 x A76 at 2.4 GHz, with 2 NEON FMA pipes per core: fp32 about 77 GMAC/s, fp16 about
  154 GMAC/s, int8 SDOT (16 MACs per instruction, 2 per cycle) about 307 GMAC/s.
- One pass over the encoder weights at 14 GB/s (single thread) takes about 86 ms in fp16, 46 ms in Q8_0 and 24 ms
  in Q4_0. The 2 MB L3 cannot hold them, so every encoder invocation pays this regardless of how few frames it
  processes.
- Compute equals the weight-streaming time when a GEMM covers about 23 frames in int8 (307e9 x 1.06 B / 14e9).
  **Chunks of fewer than about 2 s (25 frames) are memory-bound, and larger chunks are compute-bound.** At
  realistic GEMM efficiency (50-70%), a 10 s utterance needs roughly 0.4-0.6 s with int8 SDOT and 1.5-2 s in fp32.
  These numbers are arithmetic; measure them.
- The joint output matrix (5.25 M values) is read in full for every joint evaluation: 10.5 MB in fp16, which is
  about 0.75 ms at 14 GB/s. Over 150 to 200 evaluations per 10 s that is about 0.1 to 0.15 s, so quantize it
  (Q8_0) or check whether it can stay resident in L2/L3 across consecutive evaluations (it cannot, at 5+ MB).

### 6.4 Time resolution

- Mel hop: 10 ms. Encoder frame: **80 ms**. TDT durations cover 0 to 4 frames (0 to 320 ms) per step.
- Timestamps (onnx-asr): `0.01 * 8 * t` seconds (`OA/asr.py:148-150`).
- Encoder frame `j` is centered on mel frame `8j`, that is sample `1280j` (time `80j` ms). Its subsampling
  receptive field spans mel frames `8j-7..8j+7`.
