# Gemma 4 E2B-it (text path): an implementation-level spec

Sources (fetched 2026-11-24; line numbers refer to these exact revisions):

- HF config: `google/gemma-4-E2B-it/config.json` (transformers_version 5.5.0.dev0). `google/gemma-4-E2B-it-qat-q4_0-unquantized/config.json` has an **identical** `text_config`, and the Q4_0 GGUF is built from that QAT checkpoint.
- transformers `main` @ `d8f10a82` (2026-11-23):
  - `src/transformers/models/gemma4/modeling_gemma4.py` (M)
  - `configuration_gemma4.py` (C)
  - `src/transformers/modeling_rope_utils.py` (R)
  - `masking_utils.py`
  - `models/gemma4_assistant/{modeling,configuration}_gemma4_assistant.py` (A)
  - `generation/candidate_generator.py` (G)
  - `utils/output_capturing.py`
- llama.cpp `master` @ `c74c71a6` (2026-11-23):
  - `src/models/gemma4.cpp` (L)
  - `src/models/gemma4-assistant.cpp` (LA)
  - `src/llama-model.cpp`, `src/llama-hparams.{h,cpp}`, `src/llama-arch.cpp`, `src/llama-quant.cpp`
  - `conversion/gemma.py` (CV). The Gemma4 converter classes now live here, not in `convert_hf_to_gguf.py`.
  - `common/speculative.cpp` (S), `common/common.h`, `tools/server/server-context.cpp`
- GGUF headers of `ggml-org/gemma-4-E2B-it-GGUF/{gemma-4-E2B-it-Q4_0.gguf, mtp-gemma-4-E2B-it-Q4_0.gguf}` were parsed directly from HTTP range requests. I also read `convert.log` from that repo.
- Chat template: `google/gemma-4-E2B-it/chat_template.jinja` ("Gemma 4 Canonical Chat Template, Published 2026-07-09"). It is the same template embedded as `tokenizer.chat_template` in the GGUF.

---

## 1. Hyperparameters (text model)

| Item | Value | Source |
|---|---|---|
| hidden_size (n_embd) | **1536** | config |
| num_hidden_layers | **35** | config |
| num_attention_heads | **8** (all layers) | config |
| num_key_value_heads | **1** (MQA, all layers; `num_global_key_value_heads=null`) | config |
| head_dim, sliding layers | **256** (Q = 8×256 = 2048, K = V = 256) | config `head_dim` |
| head_dim, full/global layers | **512** (Q = 8×512 = 4096, K = V = 512) | config `global_head_dim` |
| intermediate_size | **6144** for layers 0–14, **12288** for layers 15–34 | `use_double_wide_mlp=true` doubles the MLP on KV-shared layers: M:1051-1067 (`use_double_wide_mlp and is_kv_shared_layer`), CV:708-713. GGUF `feed_forward_length` array confirms it. |
| vocab_size | **262144**. `vocab_size_per_layer_input` is also 262144. | config |
| hidden_size_per_layer_input (PLE dim) | **256** | config |
| sliding_window | **512**. The window includes the current token: key j is visible to query i iff `i-511 <= j <= i`. | HF `masking_utils.sliding_window_overlay`: `kv_idx > q_idx - sliding_window`. llama.cpp `is_masked_swa` masks when `p1-p0 >= n_swa` (llama-hparams.h ~570). |
| Layer pattern | Full attention at layers **4, 9, 14, 19, 24, 29, 34**. Every 5th layer (`(i+1)%5==0`) is full. The other 28 layers are sliding. The last layer is always full. | config `layer_types`, GGUF `sliding_window_pattern` |
| RoPE, sliding | `rope_type=default`, theta **10000**, rotates all 256 dims, NeoX (rotate-half) layout | config, R, llama-model.cpp (GEMMA4 → `LLAMA_ROPE_TYPE_NEOX`) |
| RoPE, full | `rope_type=proportional`, theta **1e6**, partial_rotary_factor **0.25** (see the RoPE section below) | config, R:194-260 |
| rms_norm_eps | **1e-6** | config |
| final_logit_softcapping | **30.0**: `logits = 30*tanh(logits/30)` | M:1920-1923, L:502-506 |
| Attention logit softcap | none | CV `assert attn_logit_softcapping is None` |
| Attention scaling | **1.0**. There is no 1/sqrt(d); q_norm and k_norm do the scaling job. | M:1156 `self.scaling = 1.0`; L:12 `f_attention_scale = 1.0f` |
| q_norm | RMSNorm over head_dim **with** a learned weight (256 or 512), applied per head | M:1162,1214 |
| k_norm | RMSNorm over head_dim with a learned weight. Only on layers that own KV. | M:1172 |
| v_norm | RMSNorm over head_dim **without** a weight (`with_scale=False`). Only on layers that own KV. | M:1173; L:333 `ggml_rms_norm(Vcur)` |
| attention_k_eq_v | false, so there is a separate `v_proj` | config |
| attention_bias | false (no biases anywhere) | config |
| Activation | `gelu_pytorch_tanh` (tanh approximation). Used in the gated MLP and in the PLE gate. | config; L uses `LLM_FFN_GELU` + `ggml_gelu` |
| MLP form | `down( gelu(gate(x)) * up(x) )` | M:1066 |
| Tied embeddings | **yes**: `lm_head = embed_tokens` | config `tie_word_embeddings=true`; the GGUF has no `output.weight` |
| Embedding scale | `embed_tokens(x) * sqrt(1536)`. HF casts the scale to the weight dtype: in bf16 that is **39.25**, while llama.cpp uses fp32 `sqrtf(1536)=39.1918`. | M:1421-1433 and M:1551; L:198 |
| RMSNorm form | `y = x * (mean(x^2)+eps)^-0.5 * w`. Computed in fp32, with **no `1+w` shift** (unlike Gemma 2/3). | M:196-214; CV `Gemma4Model.norm_shift` returns 0.0 |
| MoE / AltUp / Laurel / activation sparsity | **none**. `enable_moe_block=false`, and no altup, laurel or activation_sparsity appears anywhere in the Gemma 4 code (grep count 0). | none |
| max_position_embeddings | 131072 | config |
| BOS / EOS / PAD | bos=2 `<bos>`, eos=1 `<eos>`, pad=0. The generation stop set is `[1, 106, 50]`. | config, generation_config |

### Rotary embedding details (both are NeoX/rotate-half: dim i pairs with i + d/2)

- **Sliding layers** (d=256): `inv_freq[i] = 10000^(-2i/256)` for i = 0..127. The angle is `pos*inv_freq[i]`, with `cos/sin = cat(freqs, freqs)`, and `x*cos + rotate_half(x)*sin` where `rotate_half(x) = cat(-x2, x1)` (M:761-788, M:1120-1138).
- **Full layers** (d=512, "proportional"): `rope_angles = int(0.25*512//2) = 64`. Then `inv_freq[i] = 1e6^(-2i/512)` for i = 0..63. Note that the exponent denominator is the **full head_dim 512**, not 128. For i = 64..255, `inv_freq = 0`, so cos=1 and sin=0 (R:247-260). The rotate-half pairing is still over all 512 dims, so only dims **0..63 paired with 256..319** are actually rotated and the other 384 dims pass through unchanged.
  - llama.cpp implements this as NeoX RoPE with `n_rot=512` plus a `rope_freqs` tensor of 256 freq factors: 64 values of 1.0 followed by 192 values of 1e30. That turns the angle into roughly 0 for the unrotated pairs (CV:735-761). I checked the GGUF: `rope_freqs.weight` is F32 [256], 64 ones then 1e30.
  - Positions start at 0 for the first token (BOS).
- `attention_scaling` (the cos/sin multiplier) is 1.0 for both types.

---

## 2. Per-Layer Embeddings (PLE)

Tensors (HF name → GGUF name, GGUF shape listed as ne0, ne1):

- `model.embed_tokens_per_layer` → `per_layer_token_embd.weight` [8960, 262144], where 8960 = 35×256. Each token row is **layer-major**: layer l occupies columns `[l*256, (l+1)*256)`.
- `model.per_layer_model_projection` → `per_layer_model_proj.weight` [1536, 8960], i.e. a Linear 1536→8960.
- `model.per_layer_projection_norm` → `per_layer_proj_norm.weight` [256]. A single RMSNorm weight shared by all 35 layers.
- Per layer i:
  - `per_layer_input_gate` → `blk.i.inp_gate.weight` [1536, 256] (Linear 1536→256)
  - `per_layer_projection` → `blk.i.proj.weight` [256, 1536] (Linear 256→1536)
  - `post_per_layer_input_norm` → `blk.i.post_norm.weight` [1536]

Computation, done once per token before layer 0 (M:1705-1785, `get_per_layer_inputs` + `project_per_layer_inputs`):

```
E      = embed_tokens[tok] * sqrt(1536)                      # main input embedding, [1536]
tokple = embed_tokens_per_layer[tok] * sqrt(256)  (=16)      # [8960] -> reshape [35, 256]
proj   = (W_plmp @ E) * 1536^-0.5                            # [8960] -> reshape [35, 256]
proj   = RMSNorm_256(proj[l], w = per_layer_proj_norm)       # independently for each l, eps 1e-6
ple[l] = (proj[l] + tokple[l]) * 2^-0.5                      # [35, 256]
```

llama.cpp computes the same thing with the scalars folded (L:209-218, L:582-605):

- `tokple * (16/sqrt2)`
- `rms_norm(W@E, eps' = eps*1536)`, which works because `rms_norm(s·x, eps) = rms_norm(x, eps/s²)`
- `* (proj_norm_w/sqrt2)`
- then the sum.

Note that `E` here is the already-scaled embedding.

Injection happens at the **end of every decoder layer**, after the FFN residual add and before `layer_scalar` (M:1408-1415, L:439-462):

```
r = x
g = gelu_tanh(W_inp_gate @ x)          # [256]
g = g * ple[l]                         # elementwise
p = W_proj @ g                         # [1536]
p = RMSNorm_1536(p, w = post_norm[l])
x = r + p
```

For image/audio soft tokens, HF uses `pad_token_id` (0) as the PLE token id; llama.cpp does the same (L:561-571). This does not matter for text-only use.

---

## 3. KV sharing (no AltUp, no Laurel)

From `num_kv_shared_layers = 20`, `first_kv_shared_layer_idx = 35-20 = 15` (C:223-248, M:1560):

- **Layers 0–14 compute and own their K/V.** Within them, the sliding layers are 0-3, 5-8 and 10-13 (12 layers, K/V dim 256 each) and the full layers are 4, 9 and 14 (3 layers, K/V dim 512 each).
- **Layers 15–34 have no k_proj, v_proj, k_norm or v_norm** (those weights are absent from the GGUF). They reuse already-normed and already-RoPE'd K/V:
  - every **sliding** layer in 15–34 reads **layer 13**'s KV (the last sliding producer)
  - every **full** layer in 15–34 (19, 24, 29, 34) reads **layer 14**'s KV
  - HF marks layers 13 and 14 as `"store"` (C:236-246). In llama.cpp the formula is `kv_source[il] = 15 - (is_swa(il) ? 2 : 1)` (L:14-18), and the KV cache is created with a `reuse` callback (llama-model.cpp:3616-3620).
- Shared layers still compute their own Q, using their own `q_norm` and RoPE at the same positions, and still have their own `o_proj`.
- Consequence: the KV cache holds only 15 layers. Per token in f16 that is 12×(256+256)×2 B for sliding plus 3×(512+512)×2 B for full, so 12 KiB + 6 KiB. The sliding part needs only a 512-entry ring buffer.
- Prefill optimisation in both implementations: layers 15–34 do not write KV, so you only need to run them for the rows whose logits you need, usually the last token (M:1802-1845 `_maybe_slice_kv_shared_inputs`; L:223-271 `prune_shared`). The PLE rows must be sliced the same way.
- AltUp, Laurel and activation sparsity, all present in Gemma 3n, are **gone** in Gemma 4.

---

## 4. Exact op order

```
x = embed_tokens[tok] * sqrt(1536)                 # fp32 in llama.cpp
ple = PLE(tok, x)                                  # section 2, [35,256]
for l in 0..34:
    hd = 512 if full(l) else 256
    h  = RMSNorm(x, attn_norm[l])                              # input_layernorm
    q  = (Wq[l] @ h).view(8, hd);  q = RMSNorm_hd(q, q_norm[l]);  q = rope(q, pos, l)
    if l < 15:
        k = (Wk[l] @ h).view(1, hd);  v = (Wv[l] @ h).view(1, hd)
        k = RMSNorm_hd(k, k_norm[l]); k = rope(k, pos, l)
        v = RMSNorm_hd(v)  # no weight
        cache[l].append(k, v)
        K, V = cache[l]
    else:
        K, V = cache[13] if sliding(l) else cache[14]
    s  = (q @ K^T) * 1.0 + mask(causal; sliding window 512 if sliding)
    o  = softmax(s, fp32) @ V                                   # 8 q-heads share the 1 kv-head
    a  = Wo[l] @ o.flatten()                                    # [8*hd] -> [1536]
    a  = RMSNorm(a, post_attention_norm[l])
    x  = x + a
    f  = RMSNorm(x, ffn_norm[l])                                # pre_feedforward_layernorm
    f  = Wdown[l] @ (gelu_tanh(Wgate[l] @ f) * (Wup[l] @ f))    # 6144 or 12288 wide
    f  = RMSNorm(f, post_ffw_norm[l])                           # post_feedforward_layernorm
    x  = x + f
    g  = gelu_tanh(Winp_gate[l] @ x) * ple[l]                   # PLE
    x  = x + RMSNorm(Wproj[l] @ g, post_norm[l])
    x  = x * layer_output_scale[l]                              # scalar; multiplies the WHOLE residual
h_final = RMSNorm(x, output_norm)                               # model.norm
logits  = tok_embd @ h_final                                    # tied
logits  = 30 * tanh(logits / 30)
```

Sources: M:1386-1418 (decoder layer), M:1697, M:1907-1923; L:279-509.

- `layer_scalar` is a real learned value, not 1.0. Values in the Q4_0 GGUF (`blk.N.layer_output_scale.weight`, F32 [1]), in order for N = 0–34:
  - .0209, .2354, .7891, .3105, .5039, .6289, .5039, .6133, .4199, .4590, .4492, .375, .3262, .0869, .0342
  - .2578, .5820, .6484, .6094, .5430, .5117, .6445, .6406, .4434, .4375, .7734, .8203, .8242, .8281, .8203, .8789, .8438, .8789, .7188, .1650
- `h_final`, the post-final-norm hidden state, is exactly what the MTP drafter consumes (section 5).

---

## 5. MTP drafter (`google/gemma-4-E2B-it-assistant` → `mtp-gemma-4-E2B-it-*.gguf`, arch `gemma4-assistant`)

### Architecture

Source: the assistant `config.json`, A, LA, and the safetensors header.

- `Gemma4AssistantForCausalLM` wraps a 4-layer `Gemma4TextModel`:
  - hidden **256**, 4 q-heads, **no K/V projections at all** (all 4 layers are "reuse")
  - layer types `[sliding, sliding, sliding, full]`, head_dim 256 for sliding and 512 for full
  - FFN 2048 (gated gelu-tanh, not double-wide)
  - same norms per layer: input/post-attn/pre-ffn/post-ffn RMSNorm, q_norm, `layer_scalar`
  - no PLE, no final softcap (`final_logit_softcapping=null`)
  - same RoPE configuration as the target (theta 1e4 for sliding, 1e6 proportional 0.25 for full)
- Extra tensors:
  - `pre_projection` Linear 3072→256 (GGUF `nextn.pre_projection.weight` [3072, 256])
  - `post_projection` Linear 256→1536 (`nextn.post_projection.weight` [256, 1536])
  - its own tied `embed_tokens` [262144, 256], used **only as the LM head** (GGUF `token_embd.weight` [256, 262144])
  - `masked_embedding.centroids` [2048, 256] and `token_ordering` I64 [262144]
- MTP layer scalars in the GGUF: .3418, .3594, .5039, .1338.

### Inputs

Each draft step takes the **target's** hidden state:

```
x  = target.embed_tokens[t] * sqrt(1536)          # uses the TARGET's embedding table (1536-d)
in = concat([x, h])                                # [3072]; order = (embedding, hidden)
z  = pre_projection @ in                           # [256]
for each of 4 layers: same block as section 4 WITHOUT PLE, with
    K,V = target KV of layer 13 (sliding layers) or layer 14 (full layer)
    q at position pos0 (see below), q_norm + RoPE
z  = RMSNorm(z, norm)
logits = embed_tokens_asst @ z                     # dense [262144] in llama.cpp, no softcap
h_next = post_projection @ z                       # [1536], fed back as h for the next draft step
```

Sources: G:1213-1360 (`SinglePositionMultiTokenCandidateGenerator`), A:134-200, LA:84-197.

- `h` for the first draft step is the target's **post-final-norm** hidden state (`hidden_states[-1]`, which `capture_outputs` ties to `last_hidden_state`; see `output_capturing.py:310-379`). It is the hidden state **of the position that produced the last sampled token `t`**. `t` itself has not been through the target yet.
- `h` for later steps is the drafter's own `post_projection` output.
- In llama.cpp the target exposes this as `t_h_nextn` (L:481-490), and `S` keeps it in `pending_h`. After verification, `accept(n)` selects verify row `min(n, n_rows-1)` (S:2283-2300).

### Positions and attention

- **All draft steps use the same position `pos0`**: the position of the last sampled token (= number of tokens already in the target KV). HF uses `position_ids = len(input_ids)-1` (G:1328). llama.cpp uses `pos0 = slot.prompt.tokens.pos_next()` (server-context.cpp:3856), and the shared-memory path keeps `dp.pos0` for every step (S:2241-2248).
- The drafter appends **no KV of its own**. It cross-attends to the target's cache: target layer 13 for its 3 sliding layers and layer 14 for its full layer. In llama.cpp this is the `share` callback, which returns `n_layer_other-2` (33, which itself aliases 13) for SWA and `n_layer_other-1` (34 → 14) for full (llama-model.cpp:3639-3650).
- In HF the mask is "bidirectional", i.e. it attends every provided KV entry (A:203-245). In llama.cpp it is causal at `pos0`, so it attends every target cell with pos < pos0. The SWA layers see the last 511 cells. A possible off-by-one versus HF's flipped SWA mask is unverified and negligible.

### LM head

- HF with `use_ordered_embeddings=true` (A:42-87) computes 2048 centroid logits, keeps the top-32 clusters (each cluster is 128 token ids from `token_ordering`), and computes the dot product only for those 32×128 = 4096 tokens. All other tokens get `min-1`.
- llama.cpp **drops** `masked_embedding.*` at conversion (CV:964-966; PR #24282) and computes **dense** logits over all 262144 tokens.
- The gather index and the scatter index are the same canonical token ids, so the embedding rows are in canonical vocab order and the dense head is exact. To implement the centroid head you would need `model.safetensors` from the HF assistant repo, because the GGUF does not contain those tensors.

### Draft length, sampling and the loop

- HF: `num_assistant_tokens = 6`, schedule `constant` (assistant `generation_config.json`). Drafting is greedy argmax.
- llama.cpp:
  - Pass `--spec-type draft-mtp -md mtp-gemma-4-E2B-it-Q4_0.gguf`. Type auto-detection looks for `nextn.eh_proj`, which this file does not have (S:2849-2875), so the flag is required.
  - Defaults: `--spec-draft-n-max` = **3**, n_min 0, p_min 0.0 (common.h:345-353).
  - The drafter uses a top-k=10 sampler and takes the top-1 candidate unless `--spec-draft-sampling probabilistic` is set (S:1862-1869, S:2210-2230).
  - The draft context is created with `ctx_other = ctx_tgt` (S:3115-3120). Because the KV is shared (`is_mem_shared`), there is **no catch-up decode** of the drafter on accepted tokens (S:1997).
- Each round:
  1. Run the drafter k times, one token at a time at the same pos0.
  2. The target verifies `[t, d1..dk]` at pos0..pos0+k in one batch and accepts the longest matching prefix plus 1 bonus token.
  3. Remove the rejected KV cells.
  4. The new `h` is the target's post-norm hidden at row n_accepted.

### Reported acceptance rates

I found **no E2B-specific number**.

- PR #23398 ("llama : add Gemma4 MTP", merged 2026-06-07): 31B, n-max 4, DGX Spark. Aggregate acceptance **58.8%**, per task 40–81%, about 2.4× tok/s. The PR said it did not yet work for E2B/E4B.
- PR #24282 ("mtp: support for gemma-4 E2B and E4B assistants", merged 2026-06-08): E4B Q4_0 with n-max 3 on a Galaxy S26+ gave **47.9%** (125/261). For E2B it reports only "about 1–2 TPS bump on S26+ … with n-draft 3", and the author notes that acceptance "isn't amazing".
- Issue #32324: 26B-A4B on Arc A770 reached 40.1% acceptance and was a net loss.

---

## 6. Chat template

The tokenizer is BPE with byte-fallback. Spaces are replaced by `▁`, with no prefix space. llama.cpp's tokenizer model is `gemma4`, with `add_bos_token=true`. The template itself emits `bos_token`, so do not add BOS twice.

Special token ids, from `tokenizer.json`:

| Token | ID | Role |
|---|---|---|
| `<pad>` | 0 | padding |
| `<eos>` | 1 | end of sequence |
| `<bos>` | 2 | beginning of sequence |
| `<|turn>` | 105 | start of turn |
| `<turn|>` | **106** | end of turn |
| `\n` | 107 | newline |
| `<|think|>` | 98 | enables thinking |
| `<|channel>` | 100 | opens a channel |
| `<channel|>` | 101 | closes a channel |
| `<|tool>` / `<tool|>` | 46 / 47 | tool declaration |
| `<|tool_call>` / `<tool_call|>` | 48 / 49 | tool call |
| `<|tool_response>` / `<tool_response|>` | 50 / 51 | tool response |
| `<|"|>` | 52 | string escape |
| `user` | 2364 | plain vocab token |
| `model` | 4368 | plain vocab token |
| `system` | 9731 | plain vocab token |

**Stop tokens** (generation_config): `<eos>`=1, `<turn|>`=106 and `<|tool_response>`=50.

**Turn formats** (chat_template.jinja:183-386):

- BOS: `<bos>` at the very start (line 188).
- System turn: emitted only if `enable_thinking`, tools, or a system/developer message is present. It is `<|turn>system\n` + [`<|think|>\n` if enable_thinking] + system content (trimmed) + tool declarations + `<turn|>\n`.
- User turn: `<|turn>user\n{content|trim}<turn|>\n`.
- Model turn in history: `<|turn>model\n{content with thinking stripped}<turn|>\n`. The role `assistant` is mapped to `model`.
- Generation prompt: `<|turn>model\n` (line 382).
- **Thinking is disabled by default** (`enable_thinking` defaults to false), which means the `<|think|>` token is simply not emitted.
  - The model card says E2B/E4B do **not** emit an empty `<|channel>thought\n<channel|>` block when thinking is off. Larger models do.
  - With thinking on, the output is `<|channel>thought\n…<channel|>answer`.
- Example (no system prompt, thinking off):
  - text: `<bos><|turn>user\nHello<turn|>\n<|turn>model\n`
  - ids: `[2, 105, 2364, 107, 9259, 106, 107, 105, 4368, 107]`
  - The model ends its reply with `<turn|>` (106).
- Recommended sampling: temp 1.0, top_p 0.95, top_k 64 (model card; also stored as GGUF `general.sampling.*`).

---

## 7. GGUF Q4_0 file: tensors, shapes and types

GGUF shapes are listed as ne0 = inner/input dim first. A matrix `[in, out]` is stored row-major as out rows of `in` elements, the same as PyTorch `weight[out][in]`.

- Q4_0 block: 32 weights in 18 bytes = fp16 `d` + 16 bytes. Weight j (0–15) is `(qs[j]&0xF)-8`, weight j+16 is `(qs[j]>>4)-8`, each times `d`.
- Q8_0 block: fp16 `d` + 32 int8 = 34 bytes.

`gemma-4-E2B-it-Q4_0.gguf`:

- Header: GGUF v3, 541 tensors, 49 KV, alignment 32, data section at byte **15815552**.
- Type counts: F32 263, Q4_0 276, Q8_0 1, BF16 1.
- Origin: the QAT checkpoint `gemma-4-E2B-it-qat-q4_0-unquantized`, converted to BF16 and then `llama-quantize --pure --tensor-type '^token_embd=q8_0' … Q4_0` (convert.log:6355). Quantized size is 2694.76 MiB.

| GGUF tensor | Shape | Type | HF source |
|---|---|---|---|
| token_embd.weight | [1536, 262144] | **Q8_0** (also the tied LM head) | model.language_model.embed_tokens |
| per_layer_token_embd.weight | [8960, 262144] | Q4_0 (1260 MiB) | embed_tokens_per_layer |
| per_layer_model_proj.weight | [1536, 8960] | **BF16** | per_layer_model_projection |
| per_layer_proj_norm.weight | [256] | F32 | per_layer_projection_norm |
| rope_freqs.weight | [256] | F32 | generated by the converter |
| output_norm.weight | [1536] | F32 | norm |
| blk.N.attn_norm.weight | [1536] | F32 | input_layernorm |
| blk.N.attn_q.weight | [1536, 2048] for sliding / [1536, 4096] for full | Q4_0 | self_attn.q_proj |
| blk.N.attn_k.weight (N ≤ 14 only) | [1536, 256] / [1536, 512] | Q4_0 | self_attn.k_proj |
| blk.N.attn_v.weight (N ≤ 14 only) | [1536, 256] / [1536, 512] | Q4_0 | self_attn.v_proj |
| blk.N.attn_q_norm.weight | [256] / [512] | F32 | self_attn.q_norm |
| blk.N.attn_k_norm.weight (N ≤ 14 only) | [256] / [512] | F32 | self_attn.k_norm |
| blk.N.attn_output.weight | [2048, 1536] / [4096, 1536] | Q4_0 | self_attn.o_proj |
| blk.N.post_attention_norm.weight | [1536] | F32 | post_attention_layernorm |
| blk.N.ffn_norm.weight | [1536] | F32 | pre_feedforward_layernorm |
| blk.N.ffn_gate.weight | [1536, 6144] (N ≤ 14) / [1536, 12288] (N ≥ 15) | Q4_0 | mlp.gate_proj |
| blk.N.ffn_up.weight | [1536, 6144] / [1536, 12288] | Q4_0 | mlp.up_proj |
| blk.N.ffn_down.weight | [6144, 1536] / [12288, 1536] | Q4_0 | mlp.down_proj |
| blk.N.post_ffw_norm.weight | [1536] | F32 | post_feedforward_layernorm |
| blk.N.inp_gate.weight | [1536, 256] | Q4_0 | per_layer_input_gate |
| blk.N.proj.weight | [256, 1536] | Q4_0 | per_layer_projection |
| blk.N.post_norm.weight | [1536] | F32 | post_per_layer_input_norm |
| blk.N.layer_output_scale.weight | [1] | F32 | layer_scalar |

Layers 0–14 have 17 tensors each and layers 15–34 have 14 each (no attn_k, attn_v or attn_k_norm). With the 6 global tensors that adds up to 541.

**Tensors that are not Q4_0 in the Q4_0 file:**

- all 1-D tensors (every norm, `layer_output_scale`, `rope_freqs`): F32, because llama-quant only quantizes 2-D+ tensors and skips `*_norm.weight` (llama-quant.cpp:290-300)
- `per_layer_model_proj.weight`: kept **BF16**, hard-coded at llama-quant.cpp:318 ("these are not too big so keep them as it is")
- `token_embd.weight`: **Q8_0**, set by the explicit `--tensor-type` override

`per_layer_token_embd` **is** Q4_0, as are all other matrices.

GGUF KV values worth reading:

- head_count = 8, head_count_kv = 1
- key_length = value_length = 512, and the `_swa` variants = 256
- rope.dimension_count = 512, rope.dimension_count_swa = 256
- rope.freq_base = 1e6, rope.freq_base_swa = 1e4
- sliding_window = 512, sliding_window_pattern = bool[35]
- shared_kv_layers = 20, embedding_length_per_layer_input = 256
- final_logit_softcapping = 30, layer_norm_rms_epsilon = 1e-6
- feed_forward_length = i32[35]

`mtp-gemma-4-E2B-it-Q4_0.gguf` (arch `gemma4-assistant`):

- Header: 49 tensors, data section at 15786400. Built with `--pure` Q4_0 from the QAT assistant.
- Global tensors:
  - `nextn.pre_projection.weight` [3072, 256] Q4_0
  - `nextn.post_projection.weight` [256, 1536] Q4_0
  - `token_embd.weight` [256, 262144] Q4_0 (LM head)
  - `output_norm.weight` [256] F32
  - `rope_freqs.weight` [256] F32
- Per layer 0–3: attn_norm [256], attn_q [256, 1024] (layer 3: [256, 2048]), attn_q_norm [256] (layer 3: [512]), attn_output [1024, 256] (layer 3: [2048, 256]), post_attention_norm, ffn_norm, ffn_gate/up [256, 2048], ffn_down [2048, 256], post_ffw_norm, layer_output_scale. All 2-D tensors are Q4_0 and all 1-D tensors F32.
- KV: embedding_length = 256, embedding_length_out = 1536, nextn_predict_layers = 4, shared_kv_layers = 4.

---

## Unverified or caveats

- HF uses a bf16 embedding scale of 39.25, while llama.cpp uses fp32 39.1918. Small numeric difference; it is your choice which to match.
- The drafter's SWA window edge: llama.cpp gives 511 visible past cells at pos0. I did not verify HF's exact count in the flipped-mask construction.
- I found no E2B-specific published acceptance rate.
- The Q4_0 GGUF weights come from the QAT checkpoint, not from the BF16 `google/gemma-4-E2B-it` weights. The architecture and config are identical.
