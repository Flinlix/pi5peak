# normgen: how `src/normalize.cpp` and `src/unicode_upper.inc` are made

`src/normalize.cpp` is a port of the xn-ptts normalizer for the five languages of the Phonon
checkpoints (de, en, fr, es, pt; decision 0003), written from the template `normalize.cpp.in`
and tables taken from the Rust source and from rustc itself. The language is a runtime
parameter, as the reference's `Lang` is. To make it again (needs `research/setup-reference.sh`
for the xn-ptts source, and rustc):

```bash
cd tts
rustc -O -o build/gen tools/normgen/gen.rs && build/gen > tools/normgen/tables.txt        # character classes
rustc -O -o build/upper tools/normgen/upper.rs && build/upper > src/unicode_upper.inc   # char::to_uppercase
python3 tools/normgen/assemble.py                    # writes src/normalize.cpp
python3 tools/normgen/gen_corpus.py                  # writes the corpora (below)
python3 research/reference/compare_norm.py                        # the port against the reference, per language
python3 research/reference/compare_chunks.py                      # the sentence chunks, per language
```

`gen_corpus.py` writes one corpus per language: `tests/data/norm_corpus.txt` (German: `hand.txt` and
520 generated lines) and `tests/data/norm_corpus_<lang>.txt` for en, fr, es and pt (`hand_<lang>.txt`,
with the cases of the reference's own unit tests, and 640 generated lines). The comparisons use
each language's own checkpoint, `models/<lang>/tokenizer.json`, and run `build/norm_dump <lang>`
and `build/p40 chunks --lang <lang>` against `reftool chunks <tokenizer.json> <lang>`.

Each step reproduces the committed file byte for byte (checked with rustc 1.100 and xn-ptts
45432e0).
