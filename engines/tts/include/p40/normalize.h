// Text normalization, a port of the reference runtime's `Normalize::for_lang(lang).apply(text)`
// with `Rules::DEFAULT` (xn-ptts `ptts/src/preprocess.rs` and `preprocess/rewrite/*.rs`) for the
// five languages the Phonon checkpoints are trained for: German, English, French, Spanish and
// Portuguese. The output matches the reference byte for byte in each of them (checked by
// research/reference/compare_norm.py against reftool, one corpus per language). xn-ptts
// (https://github.com/gradium-ai/xn-ptts) is MIT OR Apache-2.0; the port is used under the
// Apache License 2.0 (NOTICE).
#pragma once
#include <string>

namespace p40 {

// The languages ported, as the reference's `Lang` names them (its other ten are not ported).
enum class Lang { De, En, Fr, Es, Pt };

// `code` ("de", "en", "fr", "es" or "pt") as a Lang; false for anything else, `out` untouched.
bool parse_lang(const std::string &code, Lang &out);
// The code of `lang`, as parse_lang reads it.
const char *lang_code(Lang lang);

// Normalize `utf8_text` in `lang` before tokenization: typographic characters folded or
// dropped, symbols spelled out in the language, numbers given their scale words, amounts,
// dashed digit groups, emails and URLs read out (and, in English, abbreviations expanded and
// elongated words shortened). Invalid UTF-8 is read as U+FFFD per maximal invalid subsequence,
// as Rust's `String::from_utf8_lossy` does (the reference itself only takes valid UTF-8).
std::string normalize_text(const std::string &utf8_text, Lang lang);

// Rust char semantics (tables dumped from rustc 1.100), for prepare_text_prompt.
bool uni_is_whitespace(char32_t c);
bool uni_is_alphanumeric(char32_t c);
std::u32string uni_to_upper(char32_t c);  // full mapping (e.g. U+FB01 -> "FI")

}  // namespace p40
