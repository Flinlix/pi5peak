# Phonon 40m (German) inference path: implementation spec

This document specifies exactly what the reference runtime does to turn text into 24 kHz audio with the
checkpoint in `engines/tts/models/de/` (Phonon 40m, German, `model_id.sig 14a92014@100`). It is written so a
from-scratch C++ engine can be built without reading the Rust code.

Phonon 31M (`gradium/phonon-31m-en`, English, `model_id.sig 5f0a2aab@200`) is the same path with
6 flow-LM layers instead of 9 (`flow_lm.num_layers`; everything else in `config.json` is the
same, the Mimi decoder included); the engine counts the layers in the checkpoint (decision 0006).

Sources (all read-only):

- Rust reference runtime (`ptts` crate 0.7.1, https://github.com/gradium-ai/xn-ptts at commit
  45432e010d37f3d8aede95022718d7b0c3da4aca, fetched by `engines/tts/research/setup-reference.sh`):
  `engines/tts/third_party/xn-ptts/ptts/src/`. File references
  below of the form `synth.rs:1594` are relative to that directory unless they say otherwise.
- Python original (Pocket TTS, https://github.com/kyutai-labs/pocket-tts at commit
  bc4d640c925a3782092a841e9bc7ba442a65a838, cloned by hand; no script fetches it):
  `engines/tts/third_party/pocket-tts/pocket_tts/`, prefixed `py:` below.
- The checkpoint: `engines/tts/models/de/` (the English, French, Spanish and Portuguese checkpoints in `engines/tts/models/<lang>/` have the same architecture and shapes; only their tokenizer and weights differ). All shapes and dtypes below were read from the safetensors/GGUF
  headers with a stdlib-only parser.

The `xn` tensor crate 0.2.15 that the Rust code runs on, and the `rand`/`rand_distr`/`tokenizers`
crates, are in `~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/` (read-only); references
like `xn:cpu_backend.rs:686` point there (`xn-0.2.15/src/`).

Conventions: `B` = batch (always 1), `T` = time steps, `C` = channels, `D` = 512 (model width).
Linear layers are `y = x W^T (+ b)` with `W` stored `[out, in]` (PyTorch convention). "MAC" =
multiply-accumulate (1 MAC = 2 FLOP).

---

## 0. The whole pipeline at a glance

```
text ──normalize(de)──► text' ──split into ≤50-token sentence groups──► chunks
for each chunk (independently, from the same primed voice state):
    prepare_text_prompt(chunk) ─► tokenizer (SentencePiece unigram, tokenizer.json) ─► ids[N]
    KV cache := copy of primed voice prefix (125 voice rows, computed once per voice)
    prefill N text rows (LUT embedding, no latent input)
    frame loop (≤ frame_budget):
        x = input_linear(prev_latent or bos_emb) + cond      (cond = num_speakers + duration_delta)
        h = out_norm(transformer(x))                           (9 layers, causal, RoPE)
        eos = out_eos(h) > 4.0
        z ~ N(0, 0.3·I_32)                                     (temperature 0.3)
        latent = z + flow_net(h, t_emb(0,1), z)                (1 LSD step, 6 AdaLN res-blocks)
        Mimi decoder: latent·std+mean → 1x1 proj 32→512 → depthwise convtr ×16 (12.5→200 Hz)
                      → 2-layer transformer (ctx 250) → SEANet decoder ×6×5×4 → 1920 samples
        after EOS: emit the EOS frame + frames_after_eos (1, or 3 for ≤4 words), then stop
    Mimi state reset, 20 ms raised-cosine fade-in on each chunk's first samples
output: concatenated f32 PCM @ 24 kHz mono (WAV: clamp to [-1,1] · 32767, truncate to i16)
```

---

## 1. Text path

### 1.1 Normalization (`--lang de`)

See section 1.8 (paths there are relative to `ptts/src/`).
Normalization runs on the whole input text before sentence splitting (`plan.rs:173-189`:
`normalize.apply(text)` then `split_into_best_sentences`).

### 1.2 Sentence splitting and chunking

`plan::chunks` (`plan.rs:173-189`) -> `split_into_best_sentences` (`tts_model.rs:525-601`), then
`plan::fit_or_error(chunks, 200)` (`synth.rs:801-808`, `plan.rs:263-277`, `MAX_FIT_TOKENS = 200`
at `plan.rs:33`).

`split_into_best_sentences(tokenizer, text, max_tokens = 50)` (`MAX_TOKENS_PER_CHUNK = 50`,
`tts_model.rs:518`; default in `SynthBuilder::new`, `synth.rs:1599`):

1. `prepared = prepare_text_prompt(text).0.trim()` (see 1.3), then `tokens = encode(prepared)`.
2. A token "is EOS" when `decode([token]).trim()` is one of
   `SENTENCE_ENDS = [".", "!", "...", "?", "。", "！", "？", "।", "؟"]` (`tts_model.rs:605`). For this
   tokenizer those pieces are ids 662 `.`, 1539 `!`, 697 `?`, 1166 `...` (from `tokenizer.json`).
   A piece such as `▁.` would decode to " ." and trim to "." too, but this vocab has no such piece.
3. Boundaries: index 0, every index where a non-EOS token follows one or more EOS tokens, and
   `len(tokens)` (`tts_model.rs:550-563`). So `"a. b"` splits before `▁b`; runs like `?!` stay
   attached to their sentence.
4. Each sentence's text is `decode(tokens[start..end])` (special tokens skipped, Metaspace decoder
   strips the leading `▁`).
5. Greedy grouping: start a chunk with the first sentence; append the next sentence (joined with a
   single space) while `count + n_tokens <= 50`, else close the chunk (`trim()`) and start a new
   one (`tts_model.rs:574-598`). A single sentence longer than 50 tokens stays one chunk.
6. Each chunk string is then re-prepared and re-tokenized on its own (`Chunk::new`,
   `plan.rs:154-159`), giving `tokens`, `frames_after_eos`, and
   `frame_budget = ceil((N/3 + 2) * 12.5)` (`plan.rs:43-45`).
7. `fit_or_error(…, 200)`: a chunk with more than 200 tokens is cut recursively (`plan.rs:219-257`,
   `cut` at `plan.rs:283-309`): at the sentence end nearest the token-middle that leaves ≥ max/4
   tokens per side, else after the clause mark (`, ; :` and CJK/Arabic equivalents) nearest the
   middle, else at the word nearest the middle; a single over-long word is cut between characters.
   A piece cut after a comma keeps it (so no full stop is appended). Rare for TTS input; can be
   ported later.

Chunks are synthesized strictly one after another; every chunk starts from the primed voice state
(not from the previous chunk's state), and the Mimi decoder is reset between chunks
(`synth.rs:1347-1375`, `1022-1027`).

### 1.3 `prepare_text_prompt` (`tts_model.rs:623-646`)

Input: one (normalized) chunk. Output: `(text, frames_after_eos)`.

1. `trim()`. If empty: return `("", 3)`.
2. Replace `\n` and `\r` by space; collapse all whitespace runs to one space (split on Unicode
   whitespace, join with `" "`).
3. `frames_after_eos = 3 if word_count <= 4 else 1` (words = whitespace-separated pieces of the
   collapsed text; this equals `processor_config.json` `short_text_max_words: 4`,
   `frames_after_eos_short_text: 3`, `frames_after_eos: 1`, but the Rust code hardcodes the numbers).
   Note: words are counted after normalization ("42" has already become "zweiundvierzig").
4. Uppercase the first character with Unicode `to_uppercase` (a leading `ß` becomes `SS` in Rust;
   edge case).
5. If the last character is alphanumeric (Unicode `is_alphanumeric`), append the script's full stop
   (`.` for Latin, `full_stop` at `tts_model.rs:609-619`). Any other final character (`?`, `!`,
   `,`, `"`, `)` …) is left alone.
6. No space padding: Pocket TTS prepended 8 spaces to short texts; Phonon does not
   (`tts_model.rs:653-661`).

### 1.4 Tokenizer

- Runtime file: `tokenizer.json` (Hugging Face `tokenizers` 0.23.1), loaded by `Tok::open`
  (`tok.rs:12-17`), located as `<model dir>/tokenizer.json` (`checkpoint.rs:113`). `config.json`'s
  `tokenizer_name: "tokenizer.model"` is not used by the Rust runtime. `tokenizer.5.0.0.json` is
  the transformers-v5 variant (it adds a big quote/dash/accent `Replace` normalizer); also unused.
- `encode(text, add_special_tokens = false)` (`tok.rs:29-32`): no BOS/EOS/special ids are added.
  `decode(ids, skip_special_tokens = true)` (`tok.rs:34-36`).
- Model: **Unigram** (SentencePiece-style Viterbi), `unk_id 0`, `byte_fallback: true`, 4000 pieces.
  The scores in `tokenizer.json` equal the `tokenizer.model` protobuf scores exactly (checked
  piece-by-piece: 0 differences besides the control-token renaming below).
- Pipeline: normalizer `Prepend("▁")`; pre-tokenizer `Metaspace(replacement "▁", prepend_scheme
  "always", split true)`: spaces become `▁`, and the text is split into words *before* each `▁`
  (each word keeps its leading `▁`). Metaspace does not add a second `▁` when the string already
  starts with one (`tokenizers-0.23.1/src/pre_tokenizers/metaspace.rs:123-130`), so the effective
  input is `"▁" + text.replace(' ', '▁')`. Then Unigram Viterbi
  per word; characters not covered by any piece fall back to `<0xNN>` byte pieces (ids 404..659 =
  bytes 0x00..0xFF, so id = 404 + byte). No Unicode normalization (the SentencePiece normalizer spec
  is `identity`, `add_dummy_prefix 1`, `remove_extra_whitespaces 0`).
- Id layout (from `tokenizer.model` piece types): 0 `<unk>` (unknown), 1 `<s>`, 2 `</s>`, 3 `<pad>`,
  4..203 `<|c000|>`..`<|c199|>` (control), 204..403 `<|u000|>`..`<|u199|>` (user-defined, score 0),
  404..659 byte pieces, 660..3999 normal pieces (660 = `▁`, 661 = `,`, 662 = `.`). In
  `tokenizer.json` the 204 control tokens are renamed with a leading `\x00` (e.g. `"\u0000<unk>"`),
  so they can never be matched from text. The `<|uNNN|>` pieces are ordinary vocab entries with
  score 0; normal German text never contains them.
- HF transformers config ids `audio_bos_token_id 4`, `audio_prompt_token_id 5`,
  `audio_latent_token_id 6`, `pad_token_id 3` (`config.json`) are only used by the transformers
  integration's chat template (`<|audio_prompt|>` + text + `<|audio_bos|>`, `chat_template.jinja`).
  The Rust runtime never puts these ids in the sequence: voice rows, text rows and the BOS latent are
  fed as embeddings directly (1.5).
- Porting: a Unigram Viterbi with byte fallback over 4000 pieces is ~200 lines of C++. Tie-breaking
  between equal-score paths should be checked against HF output on a test corpus.

### 1.5 Exact prompt layout in the flow-LM sequence

The flow LM is a decoder-only transformer over one sequence of 512-d rows (positions are RoPE
positions, starting at 0 per chunk):

| positions | rows | how each row is made | conditions added? |
|---|---|---|---|
| 0 .. 124 | 125 voice rows | `speaker_wavs[0,:,t] @ W_spk^T` (2.) | no |
| 125 .. 125+N-1 | N text rows | `E_text[id]` (LUT row, 512-d) | no |
| 125+N | BOS frame | `bos_emb @ W_in^T + cond` | yes |
| 125+N+k | frame k | `latent_{k-1} @ W_in^T + cond` | yes |

- Voice prefill: `prompt_audio` (`tts_model.rs:344-360`) concatenates `[empty_text (0 rows), voice]`
  and runs the transformer on 125 rows (output discarded). No prefix sink in this checkpoint
  (`prefix_sinks` absent from `config.json`), so `voice_prompt_len = 125` (`tts_model.rs:331-333`).
- Text prefill: `prompt_text` (`tts_model.rs:297-307`) embeds the chunk's ids
  (`LUTConditioner::embed_tokens`, `conditioners.rs:239-262`) and runs the transformer on N rows.
  Both prefills go through `run_backbone_and_increment` (`tts_model.rs:455-466`), which does
  *not* add the condition vector and does not apply `out_norm`.
- Generation steps: `sample_next_latent_parts` (`flow_lm.rs:415-432`): `input_linear` on the 1-row
  latent, `backbone` adds the condition vector (`flow_lm.rs:304-307`), runs the transformer,
  `out_norm`, takes the last row.
- Order matches the transformers chat template: voice, then text, then `<|audio_bos|>`
  (`chat_template.jinja`). The config's fuser `prepend: [transcript_in_segment, speaker_wavs]` list
  is not read by the Rust code (`FuserConfig` only has `sum`, `conditioners.rs:43-47`).
- No padding of any kind: no pad rows, no attention mask beyond causal.
- The voice prefix is computed once per voice and cached (`synth.rs:453-513`, `prime` at
  `synth.rs:537-580`, LRU of 16 at `synth.rs:360`); each generation copies it into a fresh KV buffer
  of the generation's budget (`grow`, `synth.rs:850-854`, `transformer.rs:350-392`). Within one
  generation, every chunk restarts from that copied prefix and overwrites rows ≥ 125
  (`Flow::start`, `synth.rs:1249-1267`).

KV budget (`synth.rs:813-819`): `seq_budget = max_over_chunks(N + frame_budget) + max(125, 512)`.
With the 512 headroom (`plan.rs:25`) the flow-LM cache is allocated at ≥ 512 + N + frame_budget rows.

### 1.6 Conditioners (`num_speakers`, `duration_delta`) and their fusion

Both conditioners are in the fuser's `sum` list; their outputs are summed into one `[1,1,512]`
vector `cond` that is added to the input row of every generated frame (BOS included), never to
prompt rows (`flow_lm.rs:304-307`; computed once at load, `conditioners.rs:100-140`,
`synth.rs:731-753`).

- `num_speakers` (LUT, `n_bins 31`, `dim 16`, `possible_values ["0","1","2"]`, default value `"1"`,
  `conditioners.rs:49-55`): the value's index in `possible_values` (here `"1"` → index 1) selects a
  row of `flow_lm.condition_provider.conditioners.num_speakers.embed.weight` `[32,16]`; the whole
  table is projected at load by `…num_speakers.output_proj.weight` `[512,16]` (no bias,
  `conditioners.rs:209-214`). So `c1 = W_ns @ E_ns[1]`.
- `duration_delta` (continuous, `scale_factor 1000`, `dim 128`, `max_period 10000`, default
  `"0.0"`): `p = 1000 * value`; `phase_i = p / 10000^(i/63)` for `i = 0..63`;
  `e = [cos(phase_0..63), sin(phase_0..63)]` (128) (`conditioners.rs:176-184`; note the `half-1 = 63`
  denominator); `c2 = W_dd @ e` with `…duration_delta.output_proj.weight` `[512,128]`, no bias.
  At the default 0.0, `e = [1]*64 + [0]*64`. The value controls speaking rate (CLI
  `--condition duration_delta=0.5`, `main.rs:95-100`).
- `cond = c1 + c2`. The `learnt_padding` tensors of both conditioners are loaded/validated but not
  used for generation.

### 1.7 Short-text handling

The only short-text special case is `frames_after_eos = 3` for ≤ 4 words (1.3). The frame budget
for N tokens is `ceil((N/3 + 2)·12.5)` frames (`plan.rs:43-45`); e.g. N = 0 → 25, N = 50 → 234.

### 1.8 German text normalization (`Normalize::for_lang(Lang::De)`, `Rules::DEFAULT`)

Key fact: **German numbers are not spelled out.** Digits below 1000 stay as digits and only scale
words are inserted ("1234" → "ein Tausend 234", `preprocess/rewrite.rs:426`; module doc
`preprocess/rewrite/numbers.rs:1-7`: the model reads digits < 1000 itself). There are no ordinals,
no German letter names, no abbreviation expansion; dates, times and phone numbers are opt-in (off).

Entry: `Normalize::apply` (`preprocess.rs:748-753`) → `normalize_text(text, De, DEFAULT)`
(`preprocess.rs:1090-1314`): (A) character pass into a `StringAppender`, (B) `rewrite::rewrite_text`
(`preprocess/rewrite.rs:292-364`) with `spell_symbols` (`preprocess.rs:1388-1408`) as fallback for
unclaimed words, (C) `strip_closing_quote` (`preprocess.rs:1376-1382`).

#### 1.8.1 StringAppender (`preprocess.rs:780-914`)

- `push(c)`: if `c` is `.` or `,`, first pop trailing chars while the last is whitespace or ASCII
  punctuation not in `keeps()` (`" ' @ + % # &`, and `$` after a digit; `:788-818`). Effects:
  `...` → `.`, `?...` → `.`, `!.` → `.`, `.,` → `,`, `Hallo , Welt` → `Hallo, Welt`, `5,-.` → `5.`;
  `!!!`, `?!` stay.
- `push_whitespace` adds one `' '` only if non-empty and not already ending in whitespace (leading
  whitespace dropped, runs collapsed); `push_spoken(w)` = space, `w`, space; `into_string` trims the
  end (`:889-908`).

#### 1.8.2 Character pass (first matching arm wins, `preprocess.rs:1097-1308`)

1. Double quotes `» « ‹ › “ ” „ ‟ ″ ‶ ⹂ ❝ ❞ ❠ 〝 〞 〟 ＂` → `"` (`:1034-1057`); single quotes
   `‘ ’ ‚ ‛ ′ ‵ ❛ ❜ ❟ ＇ ʼ ʻ ʹ ´` and backtick → `'` (`:1061-1081`); `‐ ‑ ‒ ―` → `-`.
2. Star ratings (`★`/`☆` run, optional `½`): "`{n}` Sterne", or "`{n}` von `{total}` Sternen" if
   any empty star; half → "`{full},5`" (`:1102-1120`, `:525-526`). (`★` → "1 Sterne".)
3. `°`/`º` after a standalone `n`/`N` (optional `.`) → "Nummer" (`:1121-1131`).
4. `°`, `℃`, `℉` → "Grad" (+ "Celsius" for `℃`/`°C`, "Fahrenheit" for `℉`/`°F` when the letter is
   not followed by an ASCII alphanumeric) (`:1132-1159`, `:400-408`, `:444`).
5. Native/full-width digits → ASCII (`:937-947`); `٫ ٬ ٪` → `. , %`; bidi/format marks
   U+200E, 200F, 061C, 202A-202E, 2066-2069, FEFF dropped (`:1167-1172`).
6. `−` (U+2212) is *not* converted for De (kept raw; never read as minus) (`:1174`).
7. Full-width ASCII letters/symbols → ASCII, pushed raw (not re-dispatched: `＝` becomes a raw `=`)
   (`:950-968`, `:1177`).
8. Accent fold `Lang::fold` for De = `unaccented` (`:653`, `:919-933`): chars < U+00CC never fold;
   others are looked up in the `FOLDS` pair table (442 pairs, copy verbatim). Kept: all German
   umlauts and ß/ẞ, À-Ë, Í-Ï, Ð, Ñ, Ó-Ö, Ø, Ù-Ü, Þ, à-ë, í-ï, ð, ñ, ó-ö, ø, ù-ü, þ, Đ đ Ħ ħ ı Ĳ Ł ł
   Œ œ Ŋ ŋ Ŧ ſ µ. Folded: Ì Ò Ý ì ò ý ÿ, most Latin Extended-A (ā ă ą ć č ď ē ė ę ě ğ ī İ ń ň ō ő
   ř ś š ş ť ū ů ű ź ż ž …), parts of Extended-B (ǎ ǐ ǒ ǔ ǖ-ǜ ș ț …) and Latin Extended Additional.
   Reason: the tokenizer has no piece for these and would emit byte tokens.
9. Subscripts → digits/`+ -`/letters, raw (`:979-1000`). Superscript runs (`⁰¹²³⁴-⁹⁻⁺ⁿ`) after an
   alphanumeric or `)` → "hoch `{n}`" (`x²` → "x hoch 2", `10⁻⁶` → "10 hoch -6" → "… minus 6"),
   otherwise raw digits (`:1181-1192`, `:1002-1014`).
10. Greek α-ω/Α-Ω → capitalized names "Alpha … Omega" (`:606-608`, `:644-647`).
11. Symbols (`:477-479`): × "mal", ÷ "geteilt durch", ≤ "kleiner oder gleich", ≥ "größer oder
    gleich", ≠ "ungleich", ≈ "ungefähr", √ "Wurzel aus", ∞ "unendlich", ∑ "Sigma", ‰ "Promille";
    ± "plus minus" (`:321`); `❤`/`♥` "liebe" (`:340`); `~` before a digit "etwa" (`:303`);
    `*` at word start before a digit "Stern" (`:359`); `=` "Gleich" (`:57`).
    `&` and `#` have no German word: kept raw (`:375-396`).
12. `–` between a digit word and a digit → `-` (feeds ranges: "8–10" → "8 bis 10") (`:1224`);
    other `–`, `—`, `*`, `[ ] { }`, `• ‣ ◦ · → ← ↑ ↓ ➡ ➜` → whitespace (`:1230-1231`)
    ("Bürger*innen" → "Bürger innen").
13. Currency symbols `$ € £ ¥ ¢ ₹ ₩` glued to the number: "250 €." → "250€.", "€ 5." → "€5."
    (`:1237-1253`). No thousands-space joining for De ("1 000" stays two words, `:1258-1272`).
14. `…` → `.` (`:1273`). `:` kept between two non-space chars ("10:30", "Bürger:innen"); `;`, other
    `:`, `(`, `)` → `", "` (`:1288-1297`).
15. Default: emoji (U+1F000-1FAFF, 2600-27BF, 2B00-2BFF, FE0F, 200D), control chars (incl. `\n`,
    `\t`) and whitespace → `push_whitespace`; everything else pushed as is (`:1298-1306`).

#### 1.8.3 Words and rules (`preprocess/rewrite.rs`)

Split on `' '`. Per word: multi-word span claims first (`rewrite.rs:309-351`), then the RULES table
(`rewrite.rs:45-58`), first `Some` wins, claimed output is final (no further spelling).

Span claims that matter for De: `currency::scaled` (amount + `Tausend|Million|Millionen|Milliarde|Milliarden`:
"$2 Millionen." → "2 Millionen Dollar.", `currency.rs:398-429`); `numbers::digit_run` (below);
`numbers::ending_in` (English keywords, not language-gated, practically never fires).

RULES for De: `numbers`, `currency`, `dashed-digits`, `emails`, `urls` apply. `codes`,
`abbreviations`, `elongations`, `local-dates` do nothing for De; `phones`, `times`, `dates` are off
by default.

Helpers: `PUNCTUATION = "!?.:,;…।॥،؟؛。、！？，"`; `split_suffix` trims trailing PUNCTUATION;
`spell_short`: "www" → "W-W-W", exactly two ASCII letters → "X-Y" uppercase (`rewrite.rs:366-404`).

**numbers** (`numbers.rs:15-65`), on `(body, suffix) = split_suffix(word)`:

- a. Leading zero, ≥2 digits: digit by digit with `null eins zwei drei vier fünf sechs sieben acht
  neun` (`:17-19`, `:123-193`): "007" → "null null sieben".
- b. Ranges `A-B` (`:81-121`): both 1-3 digits (no leading zero unless one digit) with A < B, or
  two 4-digit "years" (start `1` or `20`) with A < B, or year-2digits → "A bis B" verbatim
  ("8-10" → "8 bis 10"; "1500-2000" → "1500 bis 2000"; "3-1" unclaimed).
- c. `digit_run` (multi-word, `:195-224`): ≥3 consecutive groups of 1-8 digits/uppercase (with a
  digit), not all years, or 2 groups with a leading `+` or a group starting with `0` → each group
  digit by digit, groups joined with ", ", "Plus " for a leading `+`
  ("+49 30 123456" → "Plus vier neun, drei null, eins zwei drei vier fünf sechs";
  "Seite 12 13 14" → "Seite eins zwei, eins drei, eins vier").
- d. `number_words` (`:242-312`) on the whole word *including* its suffix: none if it starts with
  `0`+digit; decimal separator `,`; `.` groups thousands only if every group after the first has
  exactly 3 digits (checked on the word with its suffix, so **"1.500." is left unclaimed**);
  optional leading `-` → "minus …"; values ≥ 10^12 unclaimed. Value < 1000 or 1900 ≤ v < 2100 →
  plain digits ("2.050" → "2050"); otherwise per scale group: 1 → "eine Milliarde" / "eine Million" /
  "ein Tausend", n → "`n` Milliarden" / "`n` Millionen" / "`n` Tausend" (n as digits), then the
  remainder < 1000 as digits (`:341-392`); decimals "… Komma `digits verbatim`".
  Tests (`numbers.rs:786-800`): 1000 "ein Tausend"; 1000000 "eine Million"; 2001000 "2 Millionen
  ein Tausend"; -1000 "minus ein Tausend"; 1,234 "1 Komma 234"; 1.042 "ein Tausend 42";
  1.234,567 "ein Tausend 234 Komma 567"; 1.23, 1.2.3, "1.500." unclaimed. 12345 → "12 Tausend 345";
  1848 → "ein Tausend 848"; 3,50 → "3 Komma 50".
- e. Hyphen compound: "1.000-Euro-Schein" → "ein Tausend-Euro-Schein" (`:57-64`).
- Unclaimed and left raw: "3.14", "22.45", "10:30", "50%", "5km", "24.12.2025", ordinals "3."
  (claimed but unchanged).

**currency** (`currency.rs:256-283`, names `:157-242`): leading or trailing symbol + German amount →
"`amount words` `name``suffix`". Names (always plural form): $ Dollar, € Euro, £ Pfund, ¥ Yen,
¢ Cent, ₹ Rupien, ₩ won. No cent splitting for De ("5,99 €." → "5 Komma 99 Euro."). "-€1.000" →
"minus ein Tausend Euro". English-style amounts ("$1.00") are unclaimed.

**dashed-digits** (`dashed_digits.rs:13-83`): digits with ≥2 `-`/`_` separators, not date-like:
groups of 1-3 digits verbatim, groups of ≥4 as single digits separated by spaces, `_` →
"Unterstrich" ("555-123-4567." → "555 123 4 5 6 7."). Date-like "2024-05-12" stays raw.

**emails** (`emails.rs:8-46`): user part with `-` Bindestrich, `.` Punkt, `+` Plus, `_` Unterstrich,
then "ät", domain labels joined by "Punkt", TLD via `spell_short`
("max-mustermann@web.de" → "max Bindestrich mustermann ät web Punkt D-E").

**urls** (`urls.rs:115-168`, 1438 IANA TLDs `tlds.rs:11-163`): optional "H-T-T-P-S Doppelpunkt Slash
Slash", labels joined by "Punkt", `-` Bindestrich, `/` Slash, every digit a separate word, letter
runs via `spell_short` ("www.beispiel.de/info." → "W-W-W Punkt beispiel Punkt D-E Slash info.").
Side effect: "Dr.med." → "D-R Punkt med." ("med" is a TLD).

**Fallback `spell_symbols`** (`preprocess.rs:1388-1428`): `a/b` with both parts ≥2 alphabetic chars
and not a unit (`km kg mg ml … kWh Hz min … rpm`, `:1411-1414`) → "a b" ("und/oder" → "und oder";
"km/h", "3/4" stay); words containing `@` or `+` get "ät" / "Plus" and are re-run through the rules
("C++." → "C Plus Plus."); everything else unchanged.

**`strip_closing_quote`**: trailing `"` removed at the very end of the input; one trailing `'`
removed after `. ! ? , ;`.

More test-pinned examples (`preprocess.rs`): "π≈3" → "Pi ungefähr 3" (`:1516`); "Es kostet € 5." →
"Es kostet 5 Euro." (`:1659`); "Es kostet $2500 heute." → "Es kostet 2 Tausend 500 Dollar heute."
(`:1712`); "Es ist Haus n°3." → "Es ist Haus Nummer 3." (`:1804-1807`); "Es sind 21°C." → "Es sind
21 Grad Celsius." (`:1808-1811`); "Es kostet 250 €." → "Es kostet 250 Euro." (`:1826`).

#### 1.8.4 Porting size and sentence-splitting interaction

- German-only port: ≈ 1000 lines of Rust logic (character pass ~150, appender ~80, char tables ~130,
  rewrite dispatch ~90, numbers ~200, currency ~80, dashed digits ~70, emails+urls ~130, misc ~100)
  plus ≈ 2000 short table entries (FOLDS 442 pairs, 1438 TLDs, quote/sub/superscript sets, ~50
  German words). Expect 1000-1300 lines of C++. Droppable: `codes`, `letters`, `abbreviations`,
  `elongations`, `local_dates`, `hindi`, `japanese`, `phones`, `times`, `dates`, all other languages.
- Nothing protects German abbreviation dots ("z.B.", "Dr.", "ca.", "Nr.", "am 3. Mai", "3.14"):
  the abbreviation rule is English only (`abbreviations.rs:62`) and the dotted guards exclude De
  (`rewrite.rs:146`, `:181`). In the reference this only affects where 50-token chunks may be cut
  (sentences are re-joined greedily). An engine that emits audio sentence by sentence needs its own
  abbreviation list; the reference has none to copy.
- Newlines never reach the splitter (they become spaces in the character pass).

---

## 2. Voice

- File format: safetensors with one tensor `speaker_wavs`, F32, shape `[1, 512, 125]` (channels × frames),
  metadata `{"sig": "ba7a5a45", "epoch": "300"}` (both `default-voice.safetensors` and
  `voices/4Mn9VfG2wsLLEzi5.safetensors` = "Jette", de-de, `voices/voices.jsonl`). 125 frames =
  10 s at 12.5 Hz. These are latents of a separate, larger "speaker Mimi" encoder
  (`config.json` `speaker_mimi`, prefix `mimi_speaker`, ratios `[8,6,5,4]`, 8 transformer layers)
  that is **not** in this checkpoint, so voice cloning from audio is unavailable; only precomputed
  voice files work (`synth.rs:1868-1872` probes `mimi_speaker.encoder.model.0.conv.weight`).
- Loading (`loader.rs:257-293`, `project_latents` `loader.rs:341-366`): transpose to `[1,125,512]`
  and multiply by the speaker projection `flow_lm.condition_provider.conditioners.speaker_wavs.output_proj.weight`
  `[512,512]` (renamed to `flow_lm.speaker_proj_weight` by `remap_key`, `loader.rs:27-30`), no bias:
  `voice_row[t] = W_spk @ speaker_wavs[0,:,t]`. Kept in f32.
- The voice rows are prepended as 125 rows of the flow-LM sequence (1.5), i.e. they are KV-cache
  prefix, not latent frames.
- `embeddings_ext ["ba7a5a45@300"]` is checked against a `model_ext` metadata key
  (`loader.rs:370-388`); these voice files carry `sig`/`epoch` but no `model_ext`, so no check runs.
- A voice-file `.safetensors` holding `emb` instead would be used as-is (already projected); not
  relevant here.
- Cost of priming a voice: 125 rows × 9 layers prefill ≈ 3.54 G MAC (≈ 7.1 GFLOP), plus attention.
  The result is 9 layers × (K,V) × 125 × 512 floats = 1.15 M floats (4.6 MB f32, 2.3 MB f16) and is
  a natural on-disk snapshot.

---

## 3. Flow LM transformer

### 3.1 Weights (names after `remap_key`, `loader.rs:15-40`)

`remap_key` renames `…conditioners.transcript_in_segment.` → `flow_lm.conditioner.`,
`…speaker_wavs.output_proj.weight` → `flow_lm.speaker_proj_weight`, `flow_lm.backbone.` →
`flow_lm.transformer.`, `flow_lm.flow.` → `flow_lm.flow_net.`, `mimi.model.` → `mimi.`, and drops
`flow.w_s_t` (an unused 2→32→32→32→1 MLP present in the files), `quantizer.vq`, `quantizer.logvar_proj`.
The files store the original (left) names; the table uses the file names.

| tensor (file name) | shape (torch) | safetensors | q8/q4k GGUF |
|---|---|---|---|
| `flow_lm.condition_provider.conditioners.transcript_in_segment.embed.weight` | [4001, 512] | BF16 | BF16 |
| `flow_lm.input_linear.weight` | [512, 32] | BF16 | BF16 |
| `flow_lm.bos_emb` | [32] | BF16 | BF16 |
| `flow_lm.emb_mean`, `flow_lm.emb_std` | [32] | BF16 | BF16 |
| `flow_lm.transformer.layers.{0..8}.norm1.{weight,bias}`, `norm2.{weight,bias}` | [512] | BF16 | BF16 |
| `flow_lm.transformer.layers.{i}.self_attn.in_proj.weight` | [1536, 512] | BF16 | Q8_0 / Q4_K |
| `flow_lm.transformer.layers.{i}.self_attn.out_proj.weight` | [512, 512] | BF16 | Q8_0 / Q4_K |
| `flow_lm.transformer.layers.{i}.linear1.weight` | [2048, 512] | BF16 | Q8_0 / Q4_K |
| `flow_lm.transformer.layers.{i}.linear2.weight` | [512, 2048] | BF16 | Q8_0 / Q4_K |
| `flow_lm.out_norm.{weight,bias}` | [512] | BF16 | BF16 |
| `flow_lm.out_eos.weight` / `.bias` | [1, 512] / [1] | BF16 | BF16 |

No biases on `in_proj`, `out_proj`, `linear1`, `linear2`, `input_linear`. The text LUT has
`n_bins + 1 = 4001` rows (ids 0..3999 plus row 4000, never produced by the tokenizer); the
`learnt_padding` `[1,1,512]` is appended as row 4001 at load (`conditioners.rs:203-222`) and is only
used for a CFG null branch (off). No `output_proj` (lut_dim 512 = d_model).

### 3.2 Layer computation (pre-norm, `transformer.rs:591-634`)

For each of the 9 layers, with `x` `[T,512]`:

```
h  = LayerNorm(x; norm1.weight, norm1.bias, eps=1e-5)          # transformer.rs:547
qkv = h @ in_proj^T                                            # [T,1536]
q = qkv[:,   0: 512] → [T,8,64];  k = qkv[:, 512:1024] → [T,8,64];  v = qkv[:,1024:1536] → [T,8,64]
q,k = RoPE(q,k, positions = pos0 .. pos0+T-1)                  # 3.3
append k,v to the layer's KV cache at rows pos0..pos0+T-1
a_h = softmax( q_h K_h^T / sqrt(64) + causal_mask ) V_h        # per head h, over all cached rows
x  = x + (concat_h a_h) @ out_proj^T                           # no layer scale in the flow LM
h  = LayerNorm(x; norm2.weight, norm2.bias, eps=1e-5)
x  = x + gelu_erf(h @ linear1^T) @ linear2^T                   # exact GELU: 0.5 x (1 + erf(x/√2))
```

- Head split is contiguous: head `h` uses columns `64h .. 64h+63` of each of q, k, v
  (`transformer.rs:196-211`). `num_kv_heads = num_heads = 8` (no GQA, no `attn_dim`, no `z_proj`).
- GELU: config `flow_lm.gelu = "erf"` (`flow_lm.rs:256`); the tanh variant is only for old Pocket
  TTS checkpoints (`tts_model.rs:90-93`).
- Attention is fully causal over the whole cache (voice + text + frames), no window
  (`Kind::FlowLm` ignores `context`). For prefill (T > 1) the mask is `0` for key `k ≤ q + pos0`,
  `-inf` otherwise (`transformer.rs:94-108`); for single-row steps no mask is applied (everything
  cached is visible, `transformer.rs:749-761`).
- After the last layer: `LayerNorm(out_norm, eps=1e-5)` (`flow_lm.rs:315`), only in the generation
  step (prefills discard the output). Only the last row is used (`flow_lm.rs:428-429`).
- LayerNorm is the standard biased-variance form `(x-mean)/sqrt(var+eps)*w + b`, accumulated in
  f32 (`xn:cpu_backend.rs:1114-1150`; `LayerNorm::new` sets `remove_mean = true, unbiased = false`,
  `xn:nn/norm.rs:38-41`), as py: `nn.LayerNorm` (`py:modules/transformer.py:39-40`).
- On aarch64 xn evaluates GELU with a vectorized erf (Abramowitz-Stegun 7.1.26, ≈1.5e-7 abs error)
  and `exp` by a degree-6 polynomial (`xn:simd_math/mod.rs:1-7, 117-130, 222-227`); ELU and SiLU use
  the same `exp`.

### 3.3 RoPE (`rope.rs`, `transformer.rs:794-803`)

- head_dim 64, `max_period = 10000` (`flow_lm.max_period`).
- `inv_freq_i = 1 / 10000^(i/32)` for `i = 0..31` (`rope.rs:47`); angle `= pos · inv_freq_i`
  computed in f32.
- **Interleaved pairs**: `xn`'s `rope_i` rotates pairs `(x[2i], x[2i+1])` with angle index `i`:
  `x'[2i] = x[2i]·cos_i − x[2i+1]·sin_i`, `x'[2i+1] = x[2i]·sin_i + x[2i+1]·cos_i`
  (`xn:cpu_backend.rs:686-713`), the same convention as py: `modules/rope.py`
  (`q.view(B,T,H,D/2,2)`, real = `[...,0]`, imag = `[...,1]`). Not the GPT-NeoX "rotate half" layout.
- Position offset = number of rows already cached (`current_end`), so voice rows use 0..124, text
  rows 125.., frames continue.

### 3.4 KV cache

- One `[B, S_budget, 8, 64]` K and V buffer per layer (`transformer.rs:169-180`), rows appended at
  `current_end` (`transformer.rs:84-91`). Keys are stored already rotated.
- Budget: ≥ 512 + N + frame_budget rows (1.5). Each chunk reuses rows ≥ 125.
- Ring/eviction machinery (`transformer.rs:840-929`) is only used by speech-to-speech, not TTS.

### 3.5 Feeding latents back, BOS

- Input row of a generation step: `x = latent @ input_linear^T` (`[32] → [512]`, no bias), then
  `+ cond` (`flow_lm.rs:426-427`, `304-307`).
- The latent fed back is the **raw flow-head output** (normalized latent space). `emb_mean/emb_std`
  are **not** applied to the input; they are applied only on the way to Mimi
  (`tts_model.rs:430-434`). There is no input normalization.
- First step: the latent is `flow_lm.bos_emb` `[32]` (a learnt vector, `flow_lm.rs:332-341`), not
  zeros. (Python marks BOS with NaN and substitutes `bos_emb`, py: `models/flow_lm.py`.)

---

## 4. Flow head ("lsd", `SimpleMLPAdaLN`) and sampling

### 4.1 Weights (`flow_lm.flow_net.*`, all BF16 in every file, f32 at runtime)

| tensor | shape |
|---|---|
| `time_embed.{0,1}.freqs` | [128] |
| `time_embed.{0,1}.mlp.0.{weight,bias}` | [512,256], [512] |
| `time_embed.{0,1}.mlp.2.{weight,bias}` | [512,512], [512] |
| `time_embed.{0,1}.mlp.3.alpha` | [512] |
| `cond_embed.{weight,bias}` | [512,512], [512] |
| `input_proj.{weight,bias}` | [512,32], [512] |
| `res_blocks.{0..5}.in_ln.{weight,bias}` | [512] |
| `res_blocks.{j}.mlp.0.{weight,bias}`, `mlp.2.{weight,bias}` | [512,512], [512] |
| `res_blocks.{j}.adaLN_modulation.1.{weight,bias}` | [1536,512], [1536] |
| `final_layer.adaLN_modulation.1.{weight,bias}` | [1024,512], [1024] |
| `final_layer.linear.{weight,bias}` | [32,512], [32] |

### 4.2 Time embedding (constant, precompute once)

With `lsd_decode_steps = 1` (`config.json`), the only step has `s = 0`, `t = 1`
(`flow_lm.rs:82-94`, computed at load `flow_lm.rs:265-268`):

```
TE_j(τ):  a = τ · freqs_j                          # [128]   (freqs stored in the file)
          e = [cos(a), sin(a)]                     # [256]   cos first
          u = SiLU(e @ mlp.0.W^T + mlp.0.b) @ mlp.2.W^T + mlp.2.b
          TE = u · alpha / sqrt(mean(u²) + 1e-5)   # "rms" (time_rms_norm = "rms"), uncentred, mlp.rs:71-74
t_emb = (TE_0(s=0) + TE_1(t=1)) / 2                # mlp.rs:203-210
```

`t_emb` is a constant `[512]` vector for this checkpoint. (Pocket TTS checkpoints use the centred,
unbiased-variance `rms_var` variant; not this one, `mlp.rs:16-27`.)

### 4.3 Per-frame computation (`mlp.rs:218-237`, `flow_lm.rs:98-111`, `363-384`)

Inputs: `c` = out_norm'd backbone row `[512]`, noise `z` `[32]`.

```
eos_logit = c · out_eos.W + out_eos.b                         # scalar; out_eos.b ≈ -7.66
x  = z @ input_proj^T + input_proj.b                          # [512]
y  = t_emb + (c @ cond_embed^T + cond_embed.b)
ya = SiLU(y)                                                  # shared by all blocks
for j in 0..5:
    [shift, scale, gate] = split3(ya @ adaLN_j^T + b_j)       # [1536] → 3 × [512], in this order
    h = LayerNorm(x; in_ln_j.weight, in_ln_j.bias, eps=1e-6)
    h = h·(1 + scale) + shift
    h = SiLU(h @ mlp0_j^T + b) @ mlp2_j^T + b
    x = x + gate · h
[shift, scale] = split2(ya @ final.adaLN^T + b)               # [1024] → 2 × [512]
h = LayerNorm(x; no affine, eps=1e-6)                          # mlp.rs:136-138
v = (h·(1 + scale) + shift) @ final.linear^T + final.linear.b  # [32]
latent = z + v · (1/1)                                         # one LSD Euler step, step size 1
```

### 4.4 Noise, temperature

- `z_i ~ N(0, σ²)`, `σ = sqrt(temperature)`, 32 independent draws per frame in index order 0..31
  (`flow_lm.rs:358-360`, `NormalRng` `flow_lm.rs:26-44`).
- **Temperature at runtime is 0.3**: the CLI default is `--temperature 0.3` (`bin/ptts/main.rs:37-39`)
  and `SynthBuilder` defaults to 0.3 (`synth.rs:1594`), same as `generation_config.json`
  (`temperature 0.3`) and Python `DEFAULT_TEMPERATURE = 0.3` (py: `default_parameters.py:4`).
  `config.json` `temp: 0.8` is ignored (explicitly kept only for compatibility,
  `tts_model.rs:789-801`). So σ = 0.5477. Temperature 0 gives σ = 0 (deterministic).
- No noise clamping in Rust (Python default `noise_clamp None` too).

### 4.5 EOS predictor

- `is_eos = eos_logit > eos_threshold` with `eos_threshold = 4.0` from `config.json`
  (`flow_lm.rs:436-438`, strict `>` on the raw logit, not a probability). It is computed on the
  same backbone row as the latent of that frame.
- Stopping (`EosPolicy`, `plan.rs:61-95`, loop `synth.rs:1353-1371`): every frame is emitted
  (sent to Mimi) first; on the first frame with `is_eos`, a countdown of `frames_after_eos`
  starts; generation stops after the EOS frame plus `frames_after_eos` further frames
  (frames 0..e+f emitted, total e+1+f). Without EOS it stops at `frame_budget`. `processor_config`'s
  `min_frames_before_eos 0` matches (no minimum).
- Python differs here (it adds 2 to `frames_after_eos`, and stops before emitting frame `e+f`,
  py: `models/tts_model.py:793-801, 994-999`); the Rust behaviour is the one to match.

### 4.6 Classifier-free guidance

Off by default (`cfg_coef None`, `synth.rs:1596`; `1.0` is treated as off, `synth.rs:311-314`).
When on, a second "null" state (voice and text replaced by learnt padding rows) is run and the
backbone rows are mixed `h = null + coef·(h − null)` before the head (`flow_lm.rs:443-468`). Not
needed for the default path.

---

## 5. Mimi decoder

### 5.1 Weights (`mimi.*`; F32 in safetensors, BF16 in both GGUFs, f32 at runtime)

| tensor | shape (torch) | role |
|---|---|---|
| `mimi.quantizer.output_proj.weight` | [512, 32, 1] | 1x1 conv 32→512, no bias |
| `mimi.upsample.convtr.convtr.weight` | [512, 1, 32] | depthwise ConvTranspose1d, k=32, s=16, groups=512, no bias |
| `mimi.decoder_transformer.transformer.layers.{0,1}.self_attn.in_proj.weight` | [1536, 512] | no bias |
| `….self_attn.out_proj.weight` | [512, 512] | no bias |
| `….linear1.weight` / `linear2.weight` | [2048,512] / [512,2048] | no bias |
| `….norm1.{weight,bias}`, `norm2.{weight,bias}` | [512] | LayerNorm eps 1e-5 |
| `….layer_scale_1.scale`, `layer_scale_2.scale` | [512] | learnt per-channel scales |
| `mimi.decoder.model.0.conv.{weight,bias}` | [512,512,7], [512] | init conv |
| `mimi.decoder.model.2.convtr.{weight,bias}` | [512,256,12], [256] | up ×6 (torch ConvTranspose layout `[in,out,k]`) |
| `mimi.decoder.model.3.block.1.conv.{weight,bias}` | [128,256,3], [128] | resblock conv k3 |
| `mimi.decoder.model.3.block.3.conv.{weight,bias}` | [256,128,1], [256] | resblock conv k1 |
| `mimi.decoder.model.5.convtr.{weight,bias}` | [256,128,10], [128] | up ×5 |
| `mimi.decoder.model.6.block.1.conv` / `block.3.conv` | [64,128,3] / [128,64,1] | resblock |
| `mimi.decoder.model.8.convtr.{weight,bias}` | [128,64,8], [64] | up ×4 |
| `mimi.decoder.model.9.block.1.conv` / `block.3.conv` | [32,64,3] / [64,32,1] | resblock |
| `mimi.decoder.model.11.conv.{weight,bias}` | [1,64,3], [1] | final conv |

There is no Mimi encoder, no `input_proj`/`output_proj` on the decoder transformer
(d_model 512 = dimension 512, `transformer.rs:966-980`), and no codebooks.

### 5.2 Rates

`ratios [6,5,4]` → hop 120 samples → SEANet runs at 24000/120 = **200 Hz**. The latent rate is
12.5 Hz, so the decoder first upsamples ×16 (`mimi.rs:240-249`). One latent = 16 transformer
steps = 1920 samples = 80 ms. (Unlike the original Mimi, whose decoder transformer runs at 25 Hz:
this distilled decoder's transformer runs at 200 Hz.)

### 5.3 Exact per-call computation (`tts_model.rs:425-442`, `mimi.rs:280-293`, `seanet.rs:357-373`)

Input: `F` latents `[F,32]` (normally F = 1; the decoder thread batches whatever is queued, up to 16,
`synth.rs:1037-1071`; the result is the same for any F).

```
1. denorm:    l = latent * emb_std + emb_mean                  # per channel, [F,32]   (flow_lm.emb_*)
2. proj:      p = W_q @ l   (1x1 conv, W_q = quantizer.output_proj [512,32])            → [512, F]
3. upsample:  u = StreamingConvTranspose1d(p; depthwise, k=32, s=16, no bias)          → [512, 16F]
4. transformer (2 layers, T = 16F rows, 200 Hz), per layer:
       h = LN1(x);  q,k,v = split(h @ in_proj^T) (same packing as 3.2); RoPE (interleaved, period 1e4,
       positions = absolute 200 Hz step index since the chunk's decoder reset);
       attention over [cached keys (≤ 249)] + [T new keys], mask: key j visible to query i iff
       j ≤ i and i − j < 250 (absolute indices);
       x = x + layer_scale_1 ⊙ (attn @ out_proj^T)
       x = x + layer_scale_2 ⊙ (gelu_erf(LN2(x) @ linear1^T) @ linear2^T)
   then the cache keeps only its last 249 rows (KvCache.trim, transformer.rs:300-317)
5. SEANet decoder (all convs causal & streaming, ELU α=1):
       z = Conv1d(512→512, k7)(u')                              # model.0     [512, 16F]
       z = ELU(z); z = ConvTr(512→256, k12, s6)(z)              # model.2     [256, 96F]
       z = z + Conv(128→256,k1)(ELU(Conv(256→128,k3)(ELU(z))))  # model.3     resblock
       z = ELU(z); z = ConvTr(256→128, k10, s5)(z)              # model.5     [128, 480F]
       z = z + Conv(64→128,k1)(ELU(Conv(128→64,k3)(ELU(z))))    # model.6
       z = ELU(z); z = ConvTr(128→64, k8, s4)(z)                # model.8     [64, 1920F]
       z = z + Conv(32→64,k1)(ELU(Conv(64→32,k3)(ELU(z))))      # model.9
       z = ELU(z); y = Conv1d(64→1, k3)(z)                      # model.11    [1, 1920F]
```

- Resblocks: `n_residual_layers 1`, kernels `[3, 1]`, dilations `[1, 1]` (`dilation_base^0`),
  hidden = dim / `compress 2`, identity skip (no shortcut conv), all convs with bias
  (`seanet.rs:20-71`, `274-304`).
- No final activation (no tanh) after `model.11`.
- All convs in the decoder have stride 1 (only the convtrs upsample); padding mode is `Constant`
  (zeros) (`mimi.rs:203`).
- The transformer's mask/trim semantics are pocket-tts's `delta < context` window
  (`transformer.rs:763-787`, py: `modules/attention.py:22-29`): a sliding window of 250 steps
  (1.25 s) including the current step.

### 5.4 Streaming state (exact)

- **StreamingConv1d** (`conv.rs:198-246`): state `prev` = the last `(k−1)·dil + 1 − stride`
  input columns (initially zeros). Each call: `x' = concat(prev, x)` along time, `y = conv(x')`
  with no padding, `prev = last (k_eff − stride) columns of x'`. With stride 1 this is plain causal
  (left zero) padding: k7 → 6 columns, k3 → 2, k1 → 0. Output length = input length.
- **StreamingConvTranspose1d** (`conv.rs:282-317`): state `partial` `[C_out, k − s]` (zeros
  initially). Each call: `y = conv_transpose(x)` (length `(T−1)·s + k`, bias included);
  `y[:, 0:k−s] += partial`; `partial = y[:, T·s : T·s + k − s] − bias`; emit `y[:, 0 : T·s]`.
  So every call on T inputs emits exactly `T·s` final samples, and the `k − s` overlap tail is held
  bias-free for the next call. For k = 2s (all convtrs here: 32/16, 12/6, 10/5, 8/4), the tail is
  `s` columns.
- **Decoder transformer KV** (`transformer.rs:257-318`, `420-467`): per layer, K and V of up to
  249 previous 200 Hz steps (stored rotated); `absolute_offset` counts every step since reset and
  is the RoPE position. Reference implementation concatenates and slices tensors each call; a ring
  buffer of 250 is equivalent.
- **Reset**: a fresh decoder state per chunk (`synth.rs:1025`, `1084-1086`), i.e. zero conv
  history, zero convtr tails, empty KV, RoPE position 0.

### 5.5 Latency between a latent and its audio

Zero frames of algorithmic lookahead: decoding latent k immediately yields its 1920 samples, and
those samples are final (later frames only add to the held-back overlap tails, which belong to the
next frame's output span). The last frame's tails are discarded at chunk end. Hence the first audio
needs exactly one flow-LM step plus one Mimi call after the text prefill.

---

## 6. Post-processing and output

- **Fade-in** (`plan.rs:97-134`, applied in `finish_pcm`, `synth.rs:1219-1231`): the first
  `24000·20/1000 = 480` samples of every chunk are multiplied by `0.5 − 0.5·cos(π·n/480)`,
  `n = 0..479` (restarted per chunk, carried across calls). It removes the click Mimi produces when
  starting from a blank state.
- **Nothing else by default**: no fade-out, no `end_on_pause`, no silence trimming, no loudness
  normalization, no resampling of the output (`processor_config.json`'s `fade_out_duration`,
  `end_on_pause`, `pause_duration`, `silence_floor_db` are not read anywhere in `ptts/src`; they
  belong to the transformers processor). `normalize_loudness` (EBU R128 to −18 LUFS, `utils.rs:16`)
  is applied only to input audio for voice cloning, which this checkpoint cannot do.
- Optional user-configured post chain (`comp.rs`: `Gain`, `Compressor`, `Limiter`, with latency
  compensation in `synth.rs:1019-1021`, `1089-1095`); empty by default (`synth.rs:1600`).
- Output: mono f32 at 24 kHz, streamed as one block per Mimi call (1920·F samples). The CLI
  concatenates and writes a 16-bit PCM WAV: `(clamp(x, −1, 1) · 32767) as i16` (truncation toward
  zero, `wav.rs:9-13`), 44-byte header (`wav.rs:28-55`).
- Between chunks there is no inserted silence; each chunk's audio simply follows the previous one.

---

## 7. Per-frame compute and memory (one 80 ms frame)

Context length L = number of cached flow-LM rows (125 + N + k; ≈ 250 for a typical sentence).

| stage | MAC / frame | FLOP / frame | weights touched / frame |
|---|---|---|---|
| Flow LM: 9 × (in 786 k + out 262 k + ff 2.10 M) | 28.3 M | 56.6 M | 28.3 M params: Q8_0 30.1 MB, Q4_K 15.9 MB, f32 113 MB |
| Flow LM attention | 9 · 1024 · L ≈ 2.3 M (L=250) | 4.6 M | KV read 9·2·L·512·4 B ≈ 9.2 MB (f32, L=250) |
| Flow head (cond_embed, input_proj, 6 blocks, final) | 8.68 M | 17.4 M | 8.71 M params: **f32 at runtime, 34.8 MB** (17.4 MB as bf16) |
| Mimi: proj + depthwise upsample | 0.03 M | 0.07 M | small |
| Mimi transformer: 2 layers × 16 rows × 3.15 M | 100.7 M | 201 M | 6.30 M params, 25.2 MB f32 (each weight reused 16×) |
| Mimi attention (16 rows × ≤265 keys × 2 layers) | ≈ 8.2 M | 16 M | KV 2·2·250·512·4 B ≈ 1 MB |
| SEANet decoder | 161.8 M | 324 M | 3.97 M params, 15.9 MB f32 |
| **total** | **≈ 310 M** | **≈ 620 M** | ≈ 90-120 MB/frame at reference dtypes |

SEANet breakdown (MAC/frame): init conv 29.4 M; up×6 25.2 M + resblock 12.6 M; up×5 31.5 M +
resblock 15.7 M; up×4 31.5 M + resblock 15.7 M; final conv 0.4 M.

Totals: flow LM + head ≈ 39 M MAC (≈ 13% of compute) but ≈ 65 MB of weight traffic at q8 + f32 head;
Mimi ≈ 271 M MAC (≈ 87% of compute) with ≈ 41 MB of weights that are reused across 16-1920 time
steps per call (GEMM-shaped, compute bound). Real time needs ≈ 7.8 GFLOP/s sustained.

Implications for a Cortex-A76 (NEON fp32 peak ≈ 2 × 4-lane FMA/cycle = 16 FLOP/cycle =
38 GFLOP/s per core at 2.4 GHz; ≈ 14 GB/s single-thread DRAM):

- The flow LM step is a GEMV, memory bound: 30 MB (q8) + 35 MB (f32 head) ≈ 4.6 ms at 14 GB/s per
  frame before any compute. Storing the head in bf16/f16/q8 and the transformer in q4k halves that.
- Mimi is compute bound: ≈ 620 MFLOP/frame minus the flow part ≈ 540 MFLOP → ≈ 14-27 ms per frame
  on one core at 50-100% of the 38 GFLOP/s peak. It parallelizes well across output channels / time.
- Sanity check against the reference's published numbers: Raspberry Pi 5, 1 core, Phonon 40m:
  2.2× real time (≈ 36 ms per 80 ms frame), 88 ms time to first byte (`xn-ptts/README.md:83`).

---

## 8. What the reference does for speed, and its time-to-first-audio path

### 8.1 Speed techniques

- Weight formats: only the 36 flow-LM transformer linears are quantized (Q8_0 or Q4_K, GGUF);
  everything else (text LUT, input_linear, out_eos, flow head, conditioners, speaker projection,
  Mimi) is converted to f32 at load and runs in f32 (`examples/quantize.rs` `should_quantize`;
  `xn-ptts/CLAUDE.md:227`). The CLI default is `--quant f32` with `model.safetensors` (everything
  f32, `main.rs:164`, `checkpoint.rs:22-30`); `--quant q8` picks `model.q8.gguf`, `--quant q4k`
  `model.q4k.gguf`.
- Optional `--quantize-mimi` (hidden, off): Mimi transformer linears + `model.0` conv + first convtr
  requantized to q8_0 at load (`q8.rs`, `seanet.rs:322-336`); later convs stay f32 because
  quantizing the last resblock's 1x1 input adds audible hiss (`xn-ptts/CLAUDE.md:227`).
- Quantized matmul kernels: `xn::quantized::Q80F32` / `Q4kF32` (`synth.rs:1727-1736`). The f32
  activations are quantized on the fly to the weight type's `VecDotType` (Q8_0 blocks for Q8_0
  weights, Q8_K blocks of 256 for Q4_K) and the dot products are int8 (`xn:quantized/k_quants.rs:1997-2010`,
  `VecDotType` at `k_quants.rs:615` and `1321`). On aarch64, Q8_0 weights are repacked at load into
  ggml's `block_q8_0x4` layout (4 output rows interleaved in runs of 8 values) and run by a port of
  `ggml_gemv_q8_0_4x8_q8_0` (`xn:quantized/repack.rs:1-17`, `quantized/mod.rs:290-299`); `sdot` is
  used only when compiled with the `dotprod` target feature (`xn:quantized/neon.rs:15-30`; the
  repo's `.cargo/config.toml` pins `target-cpu=native`). KleidiAI (`kai`) only helps on SME2 CPUs,
  not the A76 (`xn-ptts/CLAUDE.md:66-74`).
- Threading: `xn` has a persistent spin-then-park worker pool per operator (`xn:threadpool.rs:1-17`),
  default one thread per logical core (`xn:utils.rs:25`; `--threads` overrides, `main.rs:111-113`,
  `151-154`); f32 matmuls go through the `xn-gemm` crate. On top, `Synth` runs the flow LM and the Mimi decoder on two OS
  threads connected by bounded channels (latents: 16, PCM blocks: 4; `synth.rs:1213-1216`), so Mimi
  of frame k overlaps the flow LM of frame k+1. The decoder decodes every latent already queued in
  one call (≤ 16, `DECODE_BATCH`) (`synth.rs:1037-1071`).
- Time-to-first-audio priority: the flow-LM thread waits for the decoder to finish the *first*
  frame before computing its second step, so the two threads do not compete during the first decode
  (`synth.rs:1005-1009`, `1361-1366`).
- Voice priming cache: the 125-row voice prefix is computed once per (voice, CFG on/off) and copied
  into each generation's KV buffer (`synth.rs:453-513`).
- Single-row steps skip mask construction (`transformer.rs:749-761`).
- Step graphs (`step_graph.rs`) are CUDA-only (`StepGraph::wanted` returns false without the `cuda`
  feature, `step_graph.rs:63-65`); irrelevant on the Pi.
- The EOS logit is read back every step (`synth.rs:1355`).

### 8.2 Time to first audio (reference `Synth::stream`)

What must happen before the first sample is available (steady state, model and voice loaded):

1. Normalize text, split, prepare, tokenize (CPU, sub-millisecond for a sentence).
2. Voice prefix: cached after the first request for that voice (otherwise +125-row prefill,
   ≈ 7 GFLOP). Copy it into a fresh KV buffer (9 × 2 × 125 × 512 floats).
3. Text prefill: N rows through 9 layers (≈ N × 28.3 M MAC; N ≈ 10-30 for a short sentence →
   0.3-0.85 G MAC). Only the first chunk's prefill is on the critical path; the chunk is at most 50
   tokens (sentence grouping), so long texts start after their first ≤ 50-token group.
4. One generation step at position 125+N with the BOS latent: flow LM row + flow head (≈ 39 M MAC).
5. One Mimi call on that single latent (≈ 271 M MAC) → 1920 samples (80 ms of audio), then the
   20 ms fade-in.

So the first PCM block is emitted after 1 frame (no lookahead frames), and its first 480 samples
are faded in. Prefill length on the critical path = N text rows (+125 voice rows only on a cold
voice).

---

## 9. Sampling / RNG reproduction

- Generator: `NormalRng` = `rand::rngs::StdRng::seed_from_u64(seed)` + `rand_distr::Normal::<f32>::new(0, sqrt(temperature))`
  (`flow_lm.rs:26-44`), with `rand 0.9.4`, `rand_core 0.9.5`, `rand_chacha 0.9.0`, `rand_distr 0.5.1`
  (`xn-ptts/Cargo.lock`). Default seed `4242424242424242` (`main.rs:41-43`, `synth.rs:1595`).
- One RNG per stream (not per chunk); it is advanced only by noise draws: exactly 32 normal draws per
  generated frame, in latent-index order (`flow_lm.rs:358-360`). Nothing else draws from it.
- Bit-exact reproduction of `NormalRng` in C++ (all from the local crate sources under
  `~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/`):
  - `StdRng` is `ChaCha12Rng` (`rand-0.9.4/src/rngs/std.rs:14-16`), a ChaCha with 12 rounds, 64-bit
    block counter and 64-bit stream id both starting at 0, buffered 4 blocks (64 u32 words) at a time
    (`rand_chacha-0.9.0/src/chacha.rs:20, 123-135`).
  - `seed_from_u64` is rand_core's default (`StdRng` does not override it): the 32-byte key is filled
    with 8 PCG32 outputs, `state = state·6364136223846793005 + 11634580027462260723` (advance first),
    `out = rotr32((u32)(((state>>18)^state)>>27), state>>59)`, written little-endian
    (`rand_core-0.9.5/src/lib.rs:466-491`).
  - `next_u64` = two consecutive u32 words, low word first; refills when the buffer is exhausted
    (`rand_core-0.9.5/src/block.rs:197-219`). Every draw here uses `next_u64`, so the word index stays even.
  - `Normal<f32>::sample` = `mean + std·(f32)z` with `z` an f64 `StandardNormal` sample
    (`rand_distr-0.5.1/src/normal.rs:51-57, 224-226, 244-246`), drawn by the 256-layer Ziggurat
    (`rand_distr-0.5.1/src/utils.rs:30-75`): `bits = next_u64()`, `i = bits & 0xff`,
    `u = f64::from_bits((bits>>12) | (1023+1)<<52) − 3.0` (uniform in [−1,1)), `x = u·X[i]`; accept if
    `|x| < X[i+1]`; if `i == 0` use the tail (`normal.rs:67-89`: loop `x = ln(Open01)/R`,
    `y = ln(Open01)` until `−2y ≥ x²`, return `±(R − x)` with the sign of `u`, `R = ZIG_NORM_R`);
    else accept if `F[i+1] + (F[i]−F[i+1])·U[0,1) < exp(−x²/2)`, otherwise retry with a new `next_u64`.
    `X`, `F` are the 257-entry tables in `rand_distr-0.5.1/src/ziggurat_tables.rs` (copy them).
    `U[0,1)` is rand 0.9's `StandardUniform` f64 and `Open01` its open-interval variant
    (`rand-0.9.4/src/distr/float.rs`).
  This is about 150 lines of C++ plus the tables.
- Recommended instead: the reference has a replay hook. `ptts --rng-values file.json` takes a JSON
  array of f32 and uses those values **verbatim** as the noise (no `sqrt(temperature)` scaling,
  cycled when exhausted) (`main.rs:105`, `229-234`; `ReplayRng` `flow_lm.rs:59-79`). So: draw
  noise in the C++ engine (already scaled by 0.5477), dump it as JSON, run the reference with
  `--rng-values` and the same text/voice/quant, and compare latents/audio frame by frame
  (`main.rs:105`, `229-234`).
- For bit-closeness, also match the weight path: `--quant f32` (default; bf16 weights upcast to
  f32, f32 math throughout) is the easiest reference to match. Q8_0/Q4_K runs additionally quantize
  the activations per 32 (Q8_0) or 256 (Q8_K) values (section 8.1); a C++ engine using the same
  GGML block formats and activation quantization can get close, but summation order differs.
- Statistical comparison (when exact noise is not shared): temperature 0.3, EOS behaviour
  (frame count per sentence), and per-frame latent statistics; the transformers integration
  (`generation_config.json`: `do_sample true`, `temperature 0.3`, `eos_threshold 4.0`,
  `num_flow_steps 1`) should agree statistically.

---

## 10. Checkpoint file layouts

### 10.1 `model.safetensors` (121.7 MB)

209 tensors. All `flow_lm.*` are BF16; all `mimi.*` are F32. Contains `flow_lm.flow.w_s_t.*`
(unused, dropped), `…speaker_wavs.learnt_padding` (unused), no Mimi encoder, no `mimi_speaker.*`.
Parameter count: 50.5 M total = flow transformer 28.33 M + flow head 8.71 M (+0.79 M time-embed MLPs)
+ text LUT 2.05 M + speaker projection 0.26 M + small + Mimi 10.30 M (transformer 6.30 M, SEANet
3.97 M, proj/upsample 0.03 M).

### 10.2 `model.q8.gguf` (74.6 MB) and `model.q4k.gguf` (60.4 MB)

- GGUF v3, 209 tensors, **0 metadata KVs**, alignment 32, tensor data starts at byte 16832 in both
  files; tensor offsets are relative to that and 32-aligned. Written by `examples/quantize.rs`
  (`gguf_file::write(&mut writer, &[], &refs)`), with `--force-bf16`, which is why Mimi is BF16 here
  (the safetensors has it F32: the GGUF Mimi weights are bf16-rounded).
- Same tensor names as the safetensors (original names; `remap_key` is applied at load).
- Dimensions are in GGML order (innermost first), i.e. reversed torch shapes, data row-major in
  torch order: e.g. `linear1.weight` torch `[2048,512]` is GGUF `[512, 2048]`; `mimi.decoder.model.0.conv.weight`
  torch `[512,512,7]` is GGUF `[7,512,512]`.
- Types: the 36 tensors `flow_lm.transformer.layers.{0..8}.{self_attn.in_proj,self_attn.out_proj,linear1,linear2}.weight`
  are Q8_0 (q8 file, 30,081,024 bytes total) or Q4_K (q4k file, 15,925,248 bytes); the other 173
  tensors are BF16 (44,455,622 bytes) and identical between the two files.
- Q8_0 block (verified against the safetensors values): 32 weights along the input dimension =
  34 bytes: `f16 d` then 32 × `int8 q`; `w = d·q`, `d = max|w|/127`. A 512-wide row = 16 blocks.
- Q4_K block (standard GGML, verified on the first block): 256 weights = 144 bytes:
  `f16 d, f16 dmin, u8 scales[12], u8 qs[128]`; 8 sub-blocks of 32 with 6-bit scale/min packed in
  `scales` (GGML `get_scale_min_k4`), `w = d·sc_j·q − dmin·m_j`, low nibbles of `qs[0..31]` are
  sub-block 0, high nibbles sub-block 1, etc. A 512-wide row = 2 super-blocks; a 2048-wide row
  (`linear2`) = 8.
- BF16 is the upper 16 bits of an IEEE f32.

### 10.3 Voice files

See 2. `[1,512,125]` F32 `speaker_wavs`, 256,000 bytes of data, 128-byte header.

---

## 11. Open points / ambiguities

Written before the engine existed; how each point was settled is in `docs/decisions/0001` (the
tokenizer, the normalization and the chunks are identical to the reference, the f32 engine
matches it at 81.5 dB SNR with replayed noise, so the noise recipe holds).

1. Nothing was executed (no build/run was permitted): every behaviour here is from reading code and
   file headers. Kernel-level numerics of xn (summation order in its GEMMs/convs, the polynomial
   `exp`/`erf`) mean bit-exactness is only achievable for the f32 path with identical algorithms;
   plan for tolerance-based comparison.
2. HF `tokenizers` Unigram Viterbi tie-breaks were not executed; validate the C++ tokenizer against
   the reference tokenizer on a corpus.
3. The `NormalRng` recipe (section 9) is transcribed from the local crate sources but untested.
4. Python Pocket TTS differs from the Rust runtime in the EOS tail (+2 frames, different off-by-one)
   and text preparation (space padding); the Rust runtime is the one this checkpoint ships for.
