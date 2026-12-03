// Text normalization: a port of xn-ptts `Normalize::for_lang(lang).apply(text)` with
// `Rules::DEFAULT`, for the five languages of the Phonon checkpoints (German, English, French,
// Spanish, Portuguese). xn-ptts (https://github.com/gradium-ai/xn-ptts) is MIT OR Apache-2.0;
// this port is used under the Apache License 2.0 (NOTICE). References are to `ptts/src/`:
// `preprocess.rs` (the `Lang` methods, the character pass, StringAppender, spell_symbols,
// strip_closing_quote) and `preprocess/rewrite.rs` + `preprocess/rewrite/*.rs` (word rules).
//
// The reference has fifteen languages. The other ten (Arabic, Hindi, Korean, Polish, Swedish,
// Finnish, Norwegian, Italian, Dutch, Japanese) are not ported: their branches are left out where
// they occur, which is marked "(other languages)" where the structure keeps a place for them.
// For the five, the default rules that can fire are numbers, currency, dashed-digits, emails and
// urls, abbreviations and elongations (English only), plus the multi-word spans
// currency::scaled, numbers::digit_run, numbers::ending_in and abbreviations::ranks (English).
// codes, local-dates, currency::unit_after, the Hindi and Japanese spans and the "numbered"
// reading decline every word of these five (they need letter names, units, or the tables of the
// other languages); phones, times and dates are off by default.
//
// Unicode semantics. The Rust code uses `char::is_whitespace`, `is_control`, `is_alphabetic`,
// `is_alphanumeric` and `str::to_uppercase`. The tables below were dumped from the very rustc
// (1.100.0) that built the reference tool, by iterating over every char, so they are exact, not
// approximations. Elsewhere:
//  - `to_uppercase` is only used to look a URL label up among the (ASCII) top-level domains, so
//    only the chars whose full uppercase is pure ASCII matter: ASCII itself and the 11 listed in
//    kUpperToAscii (dumped the same way). Any other char makes the lookup fail, as it does in Rust.
//    It also capitalizes the number sign ("N°" as "Numéro"), whose first letter is ASCII.
//  - `is_uppercase` / `is_lowercase` are only asked of a label that passed that lookup, whose
//    chars are then ASCII or from kUpperToAscii (all lowercase).
//  - `to_lowercase` (numbers::ending_in) is compared with ASCII words; the only non-ASCII char
//    whose lowercase is ASCII is the Kelvin sign (to "k"), which no compared word holds, so an
//    ASCII case-insensitive comparison of an all-ASCII word is exact.
// Invalid UTF-8 input is decoded as U+FFFD per maximal invalid subsequence, as Rust's
// `String::from_utf8_lossy` does (the reference only accepts valid UTF-8, so this cannot be
// compared against it).
#include "p40/normalize.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace p40 {
namespace {

using sv = std::string_view;
using u32vec = std::vector<char32_t>;

// ---------------------------------------------------------------------------------------------
// UTF-8

void put_utf8(std::string &out, char32_t c) {
    if (c < 0x80) {
        out += (char)c;
    } else if (c < 0x800) {
        out += (char)(0xC0 | (c >> 6));
        out += (char)(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        out += (char)(0xE0 | (c >> 12));
        out += (char)(0x80 | ((c >> 6) & 0x3F));
        out += (char)(0x80 | (c & 0x3F));
    } else {
        out += (char)(0xF0 | (c >> 18));
        out += (char)(0x80 | ((c >> 12) & 0x3F));
        out += (char)(0x80 | ((c >> 6) & 0x3F));
        out += (char)(0x80 | (c & 0x3F));
    }
}

// Lossy decode: each maximal invalid subsequence becomes one U+FFFD (Unicode 3.9 / Rust's
// `from_utf8_lossy`).
u32vec decode_lossy(sv s) {
    u32vec out;
    out.reserve(s.size());
    size_t i = 0, n = s.size();
    auto byte = [&](size_t k) { return (unsigned char)s[k]; };
    while (i < n) {
        unsigned char b = byte(i);
        if (b < 0x80) {
            out.push_back(b);
            i++;
            continue;
        }
        int len = 0;
        unsigned char lo = 0x80, hi = 0xBF;
        char32_t c = 0;
        if (b >= 0xC2 && b <= 0xDF) {
            len = 2, c = b & 0x1F;
        } else if (b >= 0xE0 && b <= 0xEF) {
            len = 3, c = b & 0x0F;
            if (b == 0xE0) lo = 0xA0;
            if (b == 0xED) hi = 0x9F;
        } else if (b >= 0xF0 && b <= 0xF4) {
            len = 4, c = b & 0x07;
            if (b == 0xF0) lo = 0x90;
            if (b == 0xF4) hi = 0x8F;
        } else {
            out.push_back(0xFFFD);
            i++;
            continue;
        }
        size_t k = i + 1;
        bool ok = true;
        for (int j = 1; j < len; j++, k++) {
            if (k >= n) {
                ok = false;
                break;
            }
            unsigned char t = byte(k);
            unsigned char l = j == 1 ? lo : 0x80, h = j == 1 ? hi : 0xBF;
            if (t < l || t > h) {
                ok = false;
                break;
            }
            c = (c << 6) | (t & 0x3F);
        }
        if (ok) {
            out.push_back(c);
            i += len;
        } else {
            out.push_back(0xFFFD);
            i = k;  // the valid prefix is the maximal subpart; the failing byte starts over
        }
    }
    return out;
}

// Decode the (valid) UTF-8 char at byte `i` of `s`, and advance `i` past it.
char32_t next_char(sv s, size_t &i) {
    unsigned char b = (unsigned char)s[i];
    int len = b < 0x80 ? 1 : b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4;
    if (i + len > s.size()) len = (int)(s.size() - i);
    char32_t c = len == 1 ? b : len == 2 ? (b & 0x1F) : len == 3 ? (b & 0x0F) : (b & 0x07);
    for (int j = 1; j < len; j++) c = (c << 6) | ((unsigned char)s[i + j] & 0x3F);
    i += len;
    return c;
}

// The last char of non-empty valid UTF-8 `s`, and its byte length.
char32_t last_char(sv s, size_t &len) {
    size_t k = s.size() - 1;
    while (k > 0 && ((unsigned char)s[k] & 0xC0) == 0x80) k--;
    len = s.size() - k;
    size_t i = k;
    return next_char(s, i);
}

char32_t first_char(sv s, size_t &len) {
    size_t i = 0;
    char32_t c = next_char(s, i);
    len = i;
    return c;
}

std::string encode(const u32vec &v) {
    std::string out;
    out.reserve(v.size());
    for (char32_t c : v) put_utf8(out, c);
    return out;
}

size_t char_count(sv s) {
    size_t n = 0;
    for (unsigned char b : s) n += (b & 0xC0) != 0x80;
    return n;
}

// ---------------------------------------------------------------------------------------------
// Unicode properties, exact for rustc 1.100.0 (see the top of the file).

// kAlphabetic: 775 ranges
static const uint32_t kAlphabetic[][2] = {
    {0x41, 0x5A}, {0x61, 0x7A}, {0xAA, 0xAA}, {0xB5, 0xB5}, {0xBA, 0xBA}, {0xC0, 0xD6},
    {0xD8, 0xF6}, {0xF8, 0x2C1}, {0x2C6, 0x2D1}, {0x2E0, 0x2E4}, {0x2EC, 0x2EC}, {0x2EE, 0x2EE},
    {0x345, 0x345}, {0x363, 0x374}, {0x376, 0x377}, {0x37A, 0x37D}, {0x37F, 0x37F}, {0x386, 0x386},
    {0x388, 0x38A}, {0x38C, 0x38C}, {0x38E, 0x3A1}, {0x3A3, 0x3F5}, {0x3F7, 0x481}, {0x48A, 0x52F},
    {0x531, 0x556}, {0x558, 0x559}, {0x560, 0x588}, {0x58B, 0x58C}, {0x5B0, 0x5BD}, {0x5BF, 0x5BF},
    {0x5C1, 0x5C2}, {0x5C4, 0x5C5}, {0x5C7, 0x5C9}, {0x5D0, 0x5EA}, {0x5EF, 0x5F2}, {0x610, 0x61A},
    {0x620, 0x657}, {0x659, 0x65F}, {0x66E, 0x6D3}, {0x6D5, 0x6DC}, {0x6E1, 0x6E8}, {0x6ED, 0x6EF},
    {0x6FA, 0x6FC}, {0x6FF, 0x6FF}, {0x710, 0x73F}, {0x74D, 0x7B1}, {0x7CA, 0x7EA}, {0x7F4, 0x7F5},
    {0x7FA, 0x7FA}, {0x800, 0x817}, {0x81A, 0x82C}, {0x840, 0x858}, {0x860, 0x86A}, {0x870, 0x887},
    {0x889, 0x88F}, {0x897, 0x897}, {0x8A0, 0x8C9}, {0x8D4, 0x8DF}, {0x8E3, 0x8E9}, {0x8F0, 0x93B},
    {0x93D, 0x94C}, {0x94E, 0x950}, {0x955, 0x963}, {0x971, 0x983}, {0x985, 0x98C}, {0x98F, 0x990},
    {0x993, 0x9A8}, {0x9AA, 0x9B0}, {0x9B2, 0x9B2}, {0x9B6, 0x9B9}, {0x9BD, 0x9C4}, {0x9C7, 0x9C8},
    {0x9CB, 0x9CC}, {0x9CE, 0x9CE}, {0x9D7, 0x9D7}, {0x9DC, 0x9DD}, {0x9DF, 0x9E3}, {0x9F0, 0x9F1},
    {0x9FC, 0x9FC}, {0xA01, 0xA03}, {0xA05, 0xA0A}, {0xA0F, 0xA10}, {0xA13, 0xA28}, {0xA2A, 0xA30},
    {0xA32, 0xA33}, {0xA35, 0xA36}, {0xA38, 0xA39}, {0xA3E, 0xA42}, {0xA47, 0xA48}, {0xA4B, 0xA4C},
    {0xA51, 0xA51}, {0xA59, 0xA5C}, {0xA5E, 0xA5E}, {0xA70, 0xA75}, {0xA81, 0xA83}, {0xA85, 0xA8D},
    {0xA8F, 0xA91}, {0xA93, 0xAA8}, {0xAAA, 0xAB0}, {0xAB2, 0xAB3}, {0xAB5, 0xAB9}, {0xABD, 0xAC5},
    {0xAC7, 0xAC9}, {0xACB, 0xACC}, {0xAD0, 0xAD0}, {0xAE0, 0xAE3}, {0xAF9, 0xAFC}, {0xB01, 0xB03},
    {0xB05, 0xB0C}, {0xB0F, 0xB10}, {0xB13, 0xB28}, {0xB2A, 0xB30}, {0xB32, 0xB33}, {0xB35, 0xB39},
    {0xB3D, 0xB44}, {0xB47, 0xB48}, {0xB4B, 0xB4C}, {0xB56, 0xB57}, {0xB5C, 0xB5D}, {0xB5F, 0xB63},
    {0xB71, 0xB71}, {0xB82, 0xB83}, {0xB85, 0xB8A}, {0xB8E, 0xB90}, {0xB92, 0xB95}, {0xB99, 0xB9A},
    {0xB9C, 0xB9C}, {0xB9E, 0xB9F}, {0xBA3, 0xBA4}, {0xBA8, 0xBAA}, {0xBAE, 0xBB9}, {0xBBE, 0xBC2},
    {0xBC6, 0xBC8}, {0xBCA, 0xBCC}, {0xBD0, 0xBD0}, {0xBD7, 0xBD7}, {0xC00, 0xC0C}, {0xC0E, 0xC10},
    {0xC12, 0xC28}, {0xC2A, 0xC39}, {0xC3D, 0xC44}, {0xC46, 0xC48}, {0xC4A, 0xC4C}, {0xC55, 0xC56},
    {0xC58, 0xC5A}, {0xC5C, 0xC5D}, {0xC60, 0xC63}, {0xC80, 0xC83}, {0xC85, 0xC8C}, {0xC8E, 0xC90},
    {0xC92, 0xCA8}, {0xCAA, 0xCB3}, {0xCB5, 0xCB9}, {0xCBD, 0xCC4}, {0xCC6, 0xCC8}, {0xCCA, 0xCCC},
    {0xCD5, 0xCD6}, {0xCDC, 0xCDE}, {0xCE0, 0xCE3}, {0xCF1, 0xCF3}, {0xD00, 0xD0C}, {0xD0E, 0xD10},
    {0xD12, 0xD3A}, {0xD3D, 0xD44}, {0xD46, 0xD48}, {0xD4A, 0xD4C}, {0xD4E, 0xD4E}, {0xD54, 0xD57},
    {0xD5F, 0xD63}, {0xD7A, 0xD7F}, {0xD81, 0xD83}, {0xD85, 0xD96}, {0xD9A, 0xDB1}, {0xDB3, 0xDBB},
    {0xDBD, 0xDBD}, {0xDC0, 0xDC6}, {0xDCF, 0xDD4}, {0xDD6, 0xDD6}, {0xDD8, 0xDDF}, {0xDF2, 0xDF3},
    {0xE01, 0xE3A}, {0xE40, 0xE46}, {0xE4D, 0xE4D}, {0xE81, 0xE82}, {0xE84, 0xE84}, {0xE86, 0xE8A},
    {0xE8C, 0xEA3}, {0xEA5, 0xEA5}, {0xEA7, 0xEB9}, {0xEBB, 0xEBD}, {0xEC0, 0xEC4}, {0xEC6, 0xEC6},
    {0xECD, 0xECD}, {0xEDC, 0xEDF}, {0xF00, 0xF00}, {0xF40, 0xF47}, {0xF49, 0xF6C}, {0xF71, 0xF83},
    {0xF88, 0xF97}, {0xF99, 0xFBC}, {0x1000, 0x1036}, {0x1038, 0x1038}, {0x103B, 0x103F}, {0x1050, 0x108F},
    {0x109A, 0x109D}, {0x10A0, 0x10C5}, {0x10C7, 0x10C7}, {0x10CD, 0x10CD}, {0x10D0, 0x10FA}, {0x10FC, 0x1248},
    {0x124A, 0x124D}, {0x1250, 0x1256}, {0x1258, 0x1258}, {0x125A, 0x125D}, {0x1260, 0x1288}, {0x128A, 0x128D},
    {0x1290, 0x12B0}, {0x12B2, 0x12B5}, {0x12B8, 0x12BE}, {0x12C0, 0x12C0}, {0x12C2, 0x12C5}, {0x12C8, 0x12D6},
    {0x12D8, 0x1310}, {0x1312, 0x1315}, {0x1318, 0x135A}, {0x1380, 0x138F}, {0x13A0, 0x13F5}, {0x13F8, 0x13FD},
    {0x1401, 0x166C}, {0x166F, 0x167F}, {0x1681, 0x169A}, {0x16A0, 0x16EA}, {0x16EE, 0x16F8}, {0x1700, 0x1713},
    {0x171F, 0x1733}, {0x1740, 0x1753}, {0x1760, 0x176C}, {0x176E, 0x1770}, {0x1772, 0x1773}, {0x1780, 0x17B3},
    {0x17B6, 0x17C8}, {0x17D7, 0x17D7}, {0x17DC, 0x17DC}, {0x1820, 0x1878}, {0x1880, 0x18AA}, {0x18B0, 0x18F5},
    {0x1900, 0x191E}, {0x1920, 0x192B}, {0x1930, 0x1938}, {0x1950, 0x196D}, {0x1970, 0x1974}, {0x1980, 0x19AB},
    {0x19B0, 0x19C9}, {0x1A00, 0x1A1B}, {0x1A20, 0x1A5E}, {0x1A61, 0x1A74}, {0x1AA7, 0x1AA7}, {0x1ABF, 0x1AC0},
    {0x1ACC, 0x1ACE}, {0x1B00, 0x1B33}, {0x1B35, 0x1B43}, {0x1B45, 0x1B4C}, {0x1B80, 0x1BA9}, {0x1BAC, 0x1BAF},
    {0x1BBA, 0x1BE5}, {0x1BE7, 0x1BF1}, {0x1C00, 0x1C36}, {0x1C4D, 0x1C4F}, {0x1C5A, 0x1C7D}, {0x1C80, 0x1C8A},
    {0x1C90, 0x1CBA}, {0x1CBD, 0x1CBF}, {0x1CE9, 0x1CEC}, {0x1CEE, 0x1CF3}, {0x1CF5, 0x1CF6}, {0x1CFA, 0x1CFA},
    {0x1D00, 0x1DBF}, {0x1DD3, 0x1DF4}, {0x1E00, 0x1F15}, {0x1F18, 0x1F1D}, {0x1F20, 0x1F45}, {0x1F48, 0x1F4D},
    {0x1F50, 0x1F57}, {0x1F59, 0x1F59}, {0x1F5B, 0x1F5B}, {0x1F5D, 0x1F5D}, {0x1F5F, 0x1F7D}, {0x1F80, 0x1FB4},
    {0x1FB6, 0x1FBC}, {0x1FBE, 0x1FBE}, {0x1FC2, 0x1FC4}, {0x1FC6, 0x1FCC}, {0x1FD0, 0x1FD3}, {0x1FD6, 0x1FDB},
    {0x1FE0, 0x1FEC}, {0x1FF2, 0x1FF4}, {0x1FF6, 0x1FFC}, {0x2071, 0x2071}, {0x207F, 0x207F}, {0x208F, 0x209F},
    {0x2102, 0x2102}, {0x2107, 0x2107}, {0x210A, 0x2113}, {0x2115, 0x2115}, {0x2119, 0x211D}, {0x2124, 0x2124},
    {0x2126, 0x2126}, {0x2128, 0x2128}, {0x212A, 0x212D}, {0x212F, 0x2139}, {0x213C, 0x213F}, {0x2145, 0x2149},
    {0x214E, 0x214E}, {0x2160, 0x2188}, {0x24B6, 0x24E9}, {0x2C00, 0x2CE4}, {0x2CEB, 0x2CEE}, {0x2CF2, 0x2CF3},
    {0x2D00, 0x2D25}, {0x2D27, 0x2D27}, {0x2D2D, 0x2D2D}, {0x2D30, 0x2D67}, {0x2D6F, 0x2D6F}, {0x2D80, 0x2D96},
    {0x2DA0, 0x2DA6}, {0x2DA8, 0x2DAE}, {0x2DB0, 0x2DB6}, {0x2DB8, 0x2DBE}, {0x2DC0, 0x2DC6}, {0x2DC8, 0x2DCE},
    {0x2DD0, 0x2DD6}, {0x2DD8, 0x2DDE}, {0x2DE0, 0x2DFF}, {0x2E2F, 0x2E2F}, {0x3005, 0x3007}, {0x3021, 0x3029},
    {0x3031, 0x3035}, {0x3038, 0x303C}, {0x3041, 0x3096}, {0x309D, 0x309F}, {0x30A1, 0x30FA}, {0x30FC, 0x30FF},
    {0x3105, 0x312F}, {0x3131, 0x318E}, {0x31A0, 0x31BF}, {0x31F0, 0x31FF}, {0x3400, 0x4DBF}, {0x4E00, 0xA48C},
    {0xA4D0, 0xA4FD}, {0xA500, 0xA60C}, {0xA610, 0xA61F}, {0xA62A, 0xA62B}, {0xA640, 0xA66E}, {0xA674, 0xA67B},
    {0xA67F, 0xA6EF}, {0xA717, 0xA71F}, {0xA722, 0xA788}, {0xA78B, 0xA7DD}, {0xA7E2, 0xA7E2}, {0xA7F1, 0xA805},
    {0xA807, 0xA827}, {0xA840, 0xA873}, {0xA880, 0xA8C3}, {0xA8C5, 0xA8C5}, {0xA8F2, 0xA8F7}, {0xA8FB, 0xA8FB},
    {0xA8FD, 0xA8FF}, {0xA90A, 0xA92A}, {0xA930, 0xA952}, {0xA960, 0xA97C}, {0xA980, 0xA9B2}, {0xA9B4, 0xA9BF},
    {0xA9CF, 0xA9CF}, {0xA9E0, 0xA9EF}, {0xA9FA, 0xA9FE}, {0xAA00, 0xAA36}, {0xAA40, 0xAA4D}, {0xAA60, 0xAA76},
    {0xAA7A, 0xAABE}, {0xAAC0, 0xAAC0}, {0xAAC2, 0xAAC2}, {0xAADB, 0xAADD}, {0xAAE0, 0xAAEF}, {0xAAF2, 0xAAF5},
    {0xAB01, 0xAB06}, {0xAB09, 0xAB0E}, {0xAB11, 0xAB16}, {0xAB20, 0xAB26}, {0xAB28, 0xAB2E}, {0xAB30, 0xAB5A},
    {0xAB5C, 0xAB69}, {0xAB6C, 0xAB6D}, {0xAB70, 0xABEA}, {0xAC00, 0xD7A3}, {0xD7B0, 0xD7C6}, {0xD7CB, 0xD7FB},
    {0xF900, 0xFA6D}, {0xFA70, 0xFAD9}, {0xFB00, 0xFB06}, {0xFB13, 0xFB17}, {0xFB1D, 0xFB28}, {0xFB2A, 0xFB36},
    {0xFB38, 0xFB3C}, {0xFB3E, 0xFB3E}, {0xFB40, 0xFB41}, {0xFB43, 0xFB44}, {0xFB46, 0xFBB1}, {0xFBD3, 0xFD3D},
    {0xFD50, 0xFD8F}, {0xFD92, 0xFDC7}, {0xFDF0, 0xFDFB}, {0xFE70, 0xFE74}, {0xFE76, 0xFEFC}, {0xFF21, 0xFF3A},
    {0xFF41, 0xFF5A}, {0xFF66, 0xFFBE}, {0xFFC2, 0xFFC7}, {0xFFCA, 0xFFCF}, {0xFFD2, 0xFFD7}, {0xFFDA, 0xFFDC},
    {0x10000, 0x1000B}, {0x1000D, 0x10026}, {0x10028, 0x1003A}, {0x1003C, 0x1003D}, {0x1003F, 0x1004D}, {0x10050, 0x1005D},
    {0x10080, 0x100FA}, {0x10140, 0x10174}, {0x10280, 0x1029C}, {0x102A0, 0x102D0}, {0x10300, 0x1031F}, {0x1032D, 0x1034A},
    {0x10350, 0x1037A}, {0x10380, 0x1039D}, {0x103A0, 0x103C3}, {0x103C8, 0x103CF}, {0x103D1, 0x103D5}, {0x10400, 0x1049D},
    {0x104B0, 0x104D3}, {0x104D8, 0x104FB}, {0x10500, 0x10527}, {0x10530, 0x10563}, {0x10570, 0x1057A}, {0x1057C, 0x1058A},
    {0x1058C, 0x10592}, {0x10594, 0x10595}, {0x10597, 0x105A1}, {0x105A3, 0x105B1}, {0x105B3, 0x105B9}, {0x105BB, 0x105BC},
    {0x105C0, 0x105F3}, {0x10600, 0x10736}, {0x10740, 0x10755}, {0x10760, 0x10767}, {0x10780, 0x10785}, {0x10787, 0x107B0},
    {0x107B2, 0x107BF}, {0x10800, 0x10805}, {0x10808, 0x10808}, {0x1080A, 0x10835}, {0x10837, 0x10838}, {0x1083C, 0x1083C},
    {0x1083F, 0x10855}, {0x10860, 0x10876}, {0x10880, 0x1089E}, {0x108E0, 0x108F2}, {0x108F4, 0x108F5}, {0x10900, 0x10915},
    {0x10920, 0x10939}, {0x10940, 0x10959}, {0x10980, 0x109B7}, {0x109BE, 0x109BF}, {0x10A00, 0x10A03}, {0x10A05, 0x10A06},
    {0x10A0C, 0x10A13}, {0x10A15, 0x10A17}, {0x10A19, 0x10A35}, {0x10A60, 0x10A7C}, {0x10A80, 0x10A9C}, {0x10AC0, 0x10AC7},
    {0x10AC9, 0x10AE4}, {0x10B00, 0x10B35}, {0x10B40, 0x10B55}, {0x10B60, 0x10B72}, {0x10B80, 0x10B91}, {0x10C00, 0x10C48},
    {0x10C80, 0x10CB2}, {0x10CC0, 0x10CF2}, {0x10D00, 0x10D27}, {0x10D4A, 0x10D65}, {0x10D69, 0x10D69}, {0x10D6F, 0x10D85},
    {0x10E80, 0x10EA9}, {0x10EAB, 0x10EAC}, {0x10EB0, 0x10EB1}, {0x10EC2, 0x10EC7}, {0x10ECB, 0x10ECD}, {0x10ED9, 0x10EEE},
    {0x10EF3, 0x10EF3}, {0x10EF5, 0x10EF5}, {0x10EF7, 0x10EF8}, {0x10EFA, 0x10EFC}, {0x10F00, 0x10F1C}, {0x10F27, 0x10F27},
    {0x10F30, 0x10F45}, {0x10F70, 0x10F81}, {0x10FB0, 0x10FC4}, {0x10FE0, 0x10FF6}, {0x11000, 0x11045}, {0x11071, 0x11075},
    {0x11080, 0x110B8}, {0x110C2, 0x110C2}, {0x110D0, 0x110E8}, {0x11100, 0x11132}, {0x11144, 0x11147}, {0x11150, 0x11172},
    {0x11176, 0x11176}, {0x11180, 0x111BF}, {0x111C1, 0x111C4}, {0x111CE, 0x111CF}, {0x111DA, 0x111DA}, {0x111DC, 0x111DC},
    {0x11200, 0x11211}, {0x11213, 0x11234}, {0x11237, 0x11237}, {0x1123E, 0x11241}, {0x11280, 0x11286}, {0x11288, 0x11288},
    {0x1128A, 0x1128D}, {0x1128F, 0x1129D}, {0x1129F, 0x112A8}, {0x112B0, 0x112E8}, {0x11300, 0x11303}, {0x11305, 0x1130C},
    {0x1130F, 0x11310}, {0x11313, 0x11328}, {0x1132A, 0x11330}, {0x11332, 0x11333}, {0x11335, 0x11339}, {0x1133D, 0x11344},
    {0x11347, 0x11348}, {0x1134B, 0x1134C}, {0x11350, 0x11350}, {0x11357, 0x11357}, {0x1135D, 0x11363}, {0x11380, 0x11389},
    {0x1138B, 0x1138B}, {0x1138E, 0x1138E}, {0x11390, 0x113B5}, {0x113B7, 0x113C0}, {0x113C2, 0x113C2}, {0x113C5, 0x113C5},
    {0x113C7, 0x113CA}, {0x113CC, 0x113CD}, {0x113D1, 0x113D1}, {0x113D3, 0x113D3}, {0x11400, 0x11441}, {0x11443, 0x11445},
    {0x11447, 0x1144A}, {0x1145F, 0x11461}, {0x11480, 0x114C1}, {0x114C4, 0x114C5}, {0x114C7, 0x114C7}, {0x11580, 0x115B5},
    {0x115B8, 0x115BE}, {0x115D8, 0x115DD}, {0x11600, 0x1163E}, {0x11640, 0x11640}, {0x11644, 0x11644}, {0x11680, 0x116B5},
    {0x116B8, 0x116B8}, {0x11700, 0x1171A}, {0x1171D, 0x1172A}, {0x11740, 0x11746}, {0x11800, 0x11838}, {0x118A0, 0x118DF},
    {0x118FF, 0x11906}, {0x11909, 0x11909}, {0x1190C, 0x11913}, {0x11915, 0x11916}, {0x11918, 0x11935}, {0x11937, 0x11938},
    {0x1193B, 0x1193C}, {0x1193F, 0x11942}, {0x119A0, 0x119A7}, {0x119AA, 0x119D7}, {0x119DA, 0x119DF}, {0x119E1, 0x119E1},
    {0x119E3, 0x119E4}, {0x11A00, 0x11A32}, {0x11A35, 0x11A3E}, {0x11A50, 0x11A97}, {0x11A9D, 0x11A9D}, {0x11AB0, 0x11AF8},
    {0x11B0A, 0x11B0A}, {0x11B60, 0x11B67}, {0x11BC0, 0x11BE0}, {0x11C00, 0x11C08}, {0x11C0A, 0x11C36}, {0x11C38, 0x11C3E},
    {0x11C40, 0x11C40}, {0x11C72, 0x11C8F}, {0x11C92, 0x11CA7}, {0x11CA9, 0x11CB6}, {0x11D00, 0x11D06}, {0x11D08, 0x11D09},
    {0x11D0B, 0x11D36}, {0x11D3A, 0x11D3A}, {0x11D3C, 0x11D3D}, {0x11D3F, 0x11D41}, {0x11D43, 0x11D43}, {0x11D46, 0x11D47},
    {0x11D60, 0x11D65}, {0x11D67, 0x11D68}, {0x11D6A, 0x11D8E}, {0x11D90, 0x11D91}, {0x11D93, 0x11D96}, {0x11D98, 0x11D98},
    {0x11DB0, 0x11DDB}, {0x11DF0, 0x11DF1}, {0x11EE0, 0x11EF6}, {0x11F00, 0x11F10}, {0x11F12, 0x11F3A}, {0x11F3E, 0x11F40},
    {0x11FB0, 0x11FB0}, {0x12000, 0x12399}, {0x12400, 0x1246F}, {0x12475, 0x12543}, {0x12550, 0x12686}, {0x12F90, 0x12FF0},
    {0x13000, 0x1342F}, {0x13441, 0x13446}, {0x13460, 0x143FA}, {0x14400, 0x14646}, {0x16100, 0x1612E}, {0x16800, 0x16A38},
    {0x16A40, 0x16A5E}, {0x16A70, 0x16ABE}, {0x16AD0, 0x16AED}, {0x16B00, 0x16B2F}, {0x16B40, 0x16B43}, {0x16B63, 0x16B77},
    {0x16B7D, 0x16B8F}, {0x16D40, 0x16D6C}, {0x16E40, 0x16E7F}, {0x16EA0, 0x16EB8}, {0x16EBB, 0x16ED3}, {0x16F00, 0x16F4A},
    {0x16F4F, 0x16F87}, {0x16F8F, 0x16F9F}, {0x16FE0, 0x16FE1}, {0x16FE3, 0x16FE3}, {0x16FF0, 0x16FF6}, {0x17000, 0x18CDA},
    {0x18CFF, 0x18D20}, {0x18D80, 0x18DF2}, {0x18E00, 0x19191}, {0x191A0, 0x191D2}, {0x1AFF0, 0x1AFF3}, {0x1AFF5, 0x1AFFB},
    {0x1AFFD, 0x1AFFE}, {0x1B000, 0x1B128}, {0x1B132, 0x1B132}, {0x1B150, 0x1B152}, {0x1B155, 0x1B155}, {0x1B164, 0x1B168},
    {0x1B170, 0x1B2FB}, {0x1BC00, 0x1BC6A}, {0x1BC70, 0x1BC7C}, {0x1BC80, 0x1BC88}, {0x1BC90, 0x1BC99}, {0x1BC9E, 0x1BC9E},
    {0x1D400, 0x1D454}, {0x1D456, 0x1D49C}, {0x1D49E, 0x1D49F}, {0x1D4A2, 0x1D4A2}, {0x1D4A5, 0x1D4A6}, {0x1D4A9, 0x1D4AC},
    {0x1D4AE, 0x1D4B9}, {0x1D4BB, 0x1D4BB}, {0x1D4BD, 0x1D4C3}, {0x1D4C5, 0x1D505}, {0x1D507, 0x1D50A}, {0x1D50D, 0x1D514},
    {0x1D516, 0x1D51C}, {0x1D51E, 0x1D539}, {0x1D53B, 0x1D53E}, {0x1D540, 0x1D544}, {0x1D546, 0x1D546}, {0x1D54A, 0x1D550},
    {0x1D552, 0x1D6A6}, {0x1D6A8, 0x1D6C0}, {0x1D6C2, 0x1D6DA}, {0x1D6DC, 0x1D6FA}, {0x1D6FC, 0x1D714}, {0x1D716, 0x1D734},
    {0x1D736, 0x1D74E}, {0x1D750, 0x1D76E}, {0x1D770, 0x1D788}, {0x1D78A, 0x1D7A8}, {0x1D7AA, 0x1D7C2}, {0x1D7C4, 0x1D7CB},
    {0x1DF00, 0x1DF81}, {0x1DF90, 0x1DF96}, {0x1DFCD, 0x1E006}, {0x1E008, 0x1E018}, {0x1E01B, 0x1E021}, {0x1E023, 0x1E024},
    {0x1E026, 0x1E02A}, {0x1E030, 0x1E06D}, {0x1E08F, 0x1E08F}, {0x1E100, 0x1E12C}, {0x1E137, 0x1E13D}, {0x1E14E, 0x1E14E},
    {0x1E290, 0x1E2AD}, {0x1E2C0, 0x1E2EB}, {0x1E4D0, 0x1E4EB}, {0x1E5D0, 0x1E5ED}, {0x1E5F0, 0x1E5F0}, {0x1E6C0, 0x1E6DE},
    {0x1E6E0, 0x1E6F5}, {0x1E6FE, 0x1E6FF}, {0x1E7E0, 0x1E7E6}, {0x1E7E8, 0x1E7EB}, {0x1E7ED, 0x1E7EE}, {0x1E7F0, 0x1E7FE},
    {0x1E800, 0x1E8C4}, {0x1E900, 0x1E943}, {0x1E947, 0x1E947}, {0x1E94B, 0x1E94B}, {0x1EE00, 0x1EE03}, {0x1EE05, 0x1EE1F},
    {0x1EE21, 0x1EE22}, {0x1EE24, 0x1EE24}, {0x1EE27, 0x1EE27}, {0x1EE29, 0x1EE32}, {0x1EE34, 0x1EE37}, {0x1EE39, 0x1EE39},
    {0x1EE3B, 0x1EE3B}, {0x1EE42, 0x1EE42}, {0x1EE47, 0x1EE47}, {0x1EE49, 0x1EE49}, {0x1EE4B, 0x1EE4B}, {0x1EE4D, 0x1EE4F},
    {0x1EE51, 0x1EE52}, {0x1EE54, 0x1EE54}, {0x1EE57, 0x1EE57}, {0x1EE59, 0x1EE59}, {0x1EE5B, 0x1EE5B}, {0x1EE5D, 0x1EE5D},
    {0x1EE5F, 0x1EE5F}, {0x1EE61, 0x1EE62}, {0x1EE64, 0x1EE64}, {0x1EE67, 0x1EE6A}, {0x1EE6C, 0x1EE72}, {0x1EE74, 0x1EE77},
    {0x1EE79, 0x1EE7C}, {0x1EE7E, 0x1EE7E}, {0x1EE80, 0x1EE89}, {0x1EE8B, 0x1EE9B}, {0x1EEA1, 0x1EEA3}, {0x1EEA5, 0x1EEA9},
    {0x1EEAB, 0x1EEBB}, {0x1F130, 0x1F149}, {0x1F150, 0x1F169}, {0x1F170, 0x1F189}, {0x20000, 0x2A6DF}, {0x2A700, 0x2B81E},
    {0x2B820, 0x2CEAD}, {0x2CEB0, 0x2EBE0}, {0x2EBF0, 0x2EE5D}, {0x2F800, 0x2FA1D}, {0x30000, 0x3134A}, {0x31350, 0x33479},
    {0x3D000, 0x3FC3F},
};
// kNumeric: 148 ranges
static const uint32_t kNumeric[][2] = {
    {0x30, 0x39}, {0xB2, 0xB3}, {0xB9, 0xB9}, {0xBC, 0xBE}, {0x660, 0x669}, {0x6F0, 0x6F9},
    {0x7C0, 0x7C9}, {0x966, 0x96F}, {0x9E6, 0x9EF}, {0x9F4, 0x9F9}, {0xA66, 0xA6F}, {0xAE6, 0xAEF},
    {0xB66, 0xB6F}, {0xB72, 0xB77}, {0xBE6, 0xBF2}, {0xC66, 0xC6F}, {0xC78, 0xC7E}, {0xCE6, 0xCEF},
    {0xD58, 0xD5E}, {0xD66, 0xD78}, {0xDE6, 0xDEF}, {0xE50, 0xE59}, {0xED0, 0xED9}, {0xF20, 0xF33},
    {0x1040, 0x1049}, {0x1090, 0x1099}, {0x1369, 0x137C}, {0x16EE, 0x16F0}, {0x17E0, 0x17E9}, {0x17F0, 0x17F9},
    {0x1810, 0x1819}, {0x1946, 0x194F}, {0x19D0, 0x19DA}, {0x1A80, 0x1A89}, {0x1A90, 0x1A99}, {0x1B50, 0x1B59},
    {0x1BB0, 0x1BB9}, {0x1C40, 0x1C49}, {0x1C50, 0x1C59}, {0x2070, 0x2070}, {0x2074, 0x2079}, {0x2080, 0x2089},
    {0x2150, 0x2182}, {0x2185, 0x2189}, {0x2460, 0x249B}, {0x24EA, 0x24FF}, {0x2776, 0x2793}, {0x2CFD, 0x2CFD},
    {0x3007, 0x3007}, {0x3021, 0x3029}, {0x3038, 0x303A}, {0x3192, 0x3195}, {0x3220, 0x3229}, {0x3248, 0x324F},
    {0x3251, 0x325F}, {0x3280, 0x3289}, {0x32B1, 0x32BF}, {0xA620, 0xA629}, {0xA6E6, 0xA6EF}, {0xA830, 0xA835},
    {0xA8D0, 0xA8D9}, {0xA900, 0xA909}, {0xA9D0, 0xA9D9}, {0xA9F0, 0xA9F9}, {0xAA50, 0xAA59}, {0xABF0, 0xABF9},
    {0xFF10, 0xFF19}, {0x10107, 0x10133}, {0x10140, 0x10178}, {0x1018A, 0x1018B}, {0x102E1, 0x102FB}, {0x10320, 0x10323},
    {0x10341, 0x10341}, {0x1034A, 0x1034A}, {0x103D1, 0x103D5}, {0x104A0, 0x104A9}, {0x10858, 0x1085F}, {0x10879, 0x1087F},
    {0x108A7, 0x108AF}, {0x108FB, 0x108FF}, {0x10916, 0x1091B}, {0x109BC, 0x109BD}, {0x109C0, 0x109CF}, {0x109D2, 0x109FF},
    {0x10A40, 0x10A48}, {0x10A7D, 0x10A7E}, {0x10A9D, 0x10A9F}, {0x10AEB, 0x10AEF}, {0x10B58, 0x10B5F}, {0x10B78, 0x10B7F},
    {0x10BA9, 0x10BAF}, {0x10CFA, 0x10CFF}, {0x10D30, 0x10D39}, {0x10D40, 0x10D49}, {0x10E60, 0x10E7E}, {0x10F1D, 0x10F26},
    {0x10F51, 0x10F54}, {0x10FC5, 0x10FCB}, {0x11052, 0x1106F}, {0x110F0, 0x110F9}, {0x11136, 0x1113F}, {0x111D0, 0x111D9},
    {0x111E1, 0x111F4}, {0x112F0, 0x112F9}, {0x11450, 0x11459}, {0x114D0, 0x114D9}, {0x11650, 0x11659}, {0x116C0, 0x116C9},
    {0x116D0, 0x116E3}, {0x11730, 0x1173B}, {0x118E0, 0x118F2}, {0x11950, 0x11959}, {0x11BF0, 0x11BF9}, {0x11C50, 0x11C6C},
    {0x11D50, 0x11D59}, {0x11DA0, 0x11DA9}, {0x11DE0, 0x11DE9}, {0x11F50, 0x11F59}, {0x11FC0, 0x11FD4}, {0x12400, 0x1246F},
    {0x12475, 0x1247F}, {0x12550, 0x12686}, {0x16130, 0x16139}, {0x16A60, 0x16A69}, {0x16AC0, 0x16AC9}, {0x16B50, 0x16B59},
    {0x16B5B, 0x16B61}, {0x16D70, 0x16D79}, {0x16E80, 0x16E96}, {0x16FF4, 0x16FF6}, {0x1CCF0, 0x1CCF9}, {0x1D2C0, 0x1D2D3},
    {0x1D2E0, 0x1D2F3}, {0x1D360, 0x1D378}, {0x1D7CE, 0x1D7FF}, {0x1E140, 0x1E149}, {0x1E2F0, 0x1E2F9}, {0x1E4F0, 0x1E4F9},
    {0x1E5F1, 0x1E5FA}, {0x1E8C7, 0x1E8CF}, {0x1E950, 0x1E959}, {0x1EC71, 0x1ECAB}, {0x1ECAD, 0x1ECAF}, {0x1ECB1, 0x1ECB4},
    {0x1ED01, 0x1ED2D}, {0x1ED2F, 0x1ED3D}, {0x1F100, 0x1F10C}, {0x1FBF0, 0x1FBF9},
};
// kWhitespace: 10 ranges
static const uint32_t kWhitespace[][2] = {
    {0x9, 0xD}, {0x20, 0x20}, {0x85, 0x85}, {0xA0, 0xA0}, {0x1680, 0x1680}, {0x2000, 0x200A},
    {0x2028, 0x2029}, {0x202F, 0x202F}, {0x205F, 0x205F}, {0x3000, 0x3000},
};
// kControl: 2 ranges
static const uint32_t kControl[][2] = {
    {0x0, 0x1F}, {0x7F, 0x9F},
};

bool in_ranges(const uint32_t (*r)[2], size_t n, char32_t c) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (c < r[mid][0]) {
            hi = mid;
        } else if (c > r[mid][1]) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

#define RANGES(t) t, sizeof(t) / sizeof(t[0])
bool is_whitespace(char32_t c) { return in_ranges(RANGES(kWhitespace), c); }
bool is_control(char32_t c) { return in_ranges(RANGES(kControl), c); }
bool is_alphabetic(char32_t c) { return in_ranges(RANGES(kAlphabetic), c); }
bool is_alphanumeric(char32_t c) {
    return in_ranges(RANGES(kAlphabetic), c) || in_ranges(RANGES(kNumeric), c);
}
#undef RANGES

bool is_ascii_digit(char32_t c) { return c >= '0' && c <= '9'; }
bool is_ascii_upper(char32_t c) { return c >= 'A' && c <= 'Z'; }
bool is_ascii_lower(char32_t c) { return c >= 'a' && c <= 'z'; }
bool is_ascii_alpha(char32_t c) { return is_ascii_upper(c) || is_ascii_lower(c); }
bool is_ascii_alnum(char32_t c) { return is_ascii_alpha(c) || is_ascii_digit(c); }
bool is_ascii_punct(char32_t c) {
    return (c >= 0x21 && c <= 0x2F) || (c >= 0x3A && c <= 0x40) || (c >= 0x5B && c <= 0x60) ||
           (c >= 0x7B && c <= 0x7E);
}
char ascii_upper(char c) { return (c >= 'a' && c <= 'z') ? (char)(c - 32) : c; }
char ascii_lower(char c) { return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c; }

bool eq_ignore_ascii_case(sv a, sv b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++)
        if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
    return true;
}

// ---------------------------------------------------------------------------------------------
// Tables of the character pass, copied from the Rust source.

// preprocess.rs FOLDS: letters with a diacritic the tokenizer has no piece for, each followed by
// the letter it folds to.
const char *const kFolds =
    "ÌIÒOÝYìiòoýyÿyĀAāaĂAăaĄAąaĆCćcĈCĉcĊCċcČCčcĎDďdĒEēeĔEĕeĖEėeĘE"
    "ęeĚEěeĜGĝgĞGğgĠGġgĢGģgĤHĥhĨIĩiĪIīiĬIĭiĮIįiİIĴJĵjĶKķkĹLĺlĻLļl"
    "ĽLľlŃNńnŅNņnŇNňnŌOōoŎOŏoŐOőoŔRŕrŖRŗrŘRřrŚSśsŜSŝsŞSşsŠSšsŢTţt"
    "ŤTťtŨUũuŪUūuŬUŭuŮUůuŰUűuŲUųuŴWŵwŶYŷyŸYŹZźzŻZżzŽZžzƠOơoƯUưuǍA"
    "ǎaǏIǐiǑOǒoǓUǔuǕUǖuǗUǘuǙUǚuǛUǜuǞAǟaǠAǡaǦGǧgǨKǩkǪOǫoǬOǭoǰjǴGǵg"
    "ǸNǹnǺAǻaȀAȁaȂAȃaȄEȅeȆEȇeȈIȉiȊIȋiȌOȍoȎOȏoȐRȑrȒRȓrȔUȕuȖUȗuȘSșs"
    "ȚTțtȞHȟhȦAȧaȨEȩeȪOȫoȬOȭoȮOȯoȰOȱoȲYȳyḀAḁaḂBḃbḄBḅbḆBḇbḈCḉcḊDḋd"
    "ḌDḍdḎDḏdḐDḑdḒDḓdḔEḕeḖEḗeḘEḙeḚEḛeḜEḝeḞFḟfḠGḡgḢHḣhḤHḥhḦHḧhḨHḩh"
    "ḪHḫhḬIḭiḮIḯiḰKḱkḲKḳkḴKḵkḶLḷlḸLḹlḺLḻlḼLḽlḾMḿmṀMṁmṂMṃmṄNṅnṆNṇn"
    "ṈNṉnṊNṋnṌOṍoṎOṏoṐOṑoṒOṓoṔPṕpṖPṗpṘRṙrṚRṛrṜRṝrṞRṟrṠSṡsṢSṣsṤSṥs"
    "ṦSṧsṨSṩsṪTṫtṬTṭtṮTṯtṰTṱtṲUṳuṴUṵuṶUṷuṸUṹuṺUṻuṼVṽvṾVṿvẀWẁwẂWẃw"
    "ẄWẅwẆWẇwẈWẉwẊXẋxẌXẍxẎYẏyẐZẑzẒZẓzẔZẕzẖhẗtẘwẙyẠAạaẢAảaẤAấaẦAầa"
    "ẨAẩaẪAẫaẬAậaẮAắaẰAằaẲAẳaẴAẵaẶAặaẸEẹeẺEẻeẼEẽeẾEếeỀEềeỂEểeỄEễe"
    "ỆEệeỈIỉiỊIịiỌOọoỎOỏoỐOốoỒOồoỔOổoỖOỗoỘOộoỚOớoỜOờoỞOởoỠOỡoỢOợo"
    "ỤUụuỦUủuỨUứuỪUừuỬUửuỮUữuỰUựuỲYỳyỴYỵyỶYỷyỸYỹy";

// preprocess.rs `unaccented`: the first pair in FOLDS whose letter is `c`. `Lang::fold` is
// `unaccented` for all five languages (other languages keep some letters).
std::optional<char32_t> unaccented(char32_t c) {
    if (c < 0xCC) return std::nullopt;
    static const std::unordered_map<char32_t, char32_t> map = [] {
        std::unordered_map<char32_t, char32_t> m;
        u32vec v = decode_lossy(kFolds);
        for (size_t i = 0; i + 1 < v.size(); i += 2) m.emplace(v[i], v[i + 1]);  // first wins
        return m;
    }();
    auto it = map.find(c);
    if (it == map.end()) return std::nullopt;
    return it->second;
}

// preprocess.rs `native_digit`.
std::optional<char32_t> native_digit(char32_t c) {
    char32_t zero;
    if (c >= U'٠' && c <= U'٩') {
        zero = U'٠';
    } else if (c >= U'۰' && c <= U'۹') {
        zero = U'۰';
    } else if (c >= U'०' && c <= U'९') {
        zero = U'०';
    } else if (c >= U'０' && c <= U'９') {
        zero = U'０';
    } else {
        return std::nullopt;
    }
    return (char32_t)('0' + (c - zero));
}

// preprocess.rs `fullwidth`.
std::optional<char32_t> fullwidth(char32_t c) {
    if ((c >= U'Ａ' && c <= U'Ｚ') || (c >= U'ａ' && c <= U'ｚ') || c == U'＄' || c == U'％' ||
        c == U'＋' || c == U'＝' || c == U'＠' || c == U'／' || c == U'＃' || c == U'＆' ||
        c == U'＊' || c == U'－')
        return (char32_t)(c - 0xFEE0);
    if (c == U'￥') return U'¥';
    if (c == U'￦') return U'₩';
    return std::nullopt;
}

// preprocess.rs `subscript`.
std::optional<char32_t> subscript(char32_t c) {
    if (c >= U'₀' && c <= U'₉') return (char32_t)('0' + (c - U'₀'));
    switch (c) {
    case U'₊': return U'+';
    case U'₋': return U'-';
    case U'ₐ': return U'a';
    case U'ₑ': return U'e';
    case U'ₒ': return U'o';
    case U'ₓ': return U'x';
    case U'ₕ': return U'h';
    case U'ₖ': return U'k';
    case U'ₗ': return U'l';
    case U'ₘ': return U'm';
    case U'ₙ': return U'n';
    case U'ₚ': return U'p';
    case U'ₛ': return U's';
    case U'ₜ': return U't';
    case U'ᵢ': return U'i';
    case U'ⱼ': return U'j';
    default: return std::nullopt;
    }
}

// preprocess.rs `superscript`.
std::optional<char32_t> superscript(char32_t c) {
    switch (c) {
    case U'⁰': return U'0';
    case U'¹': return U'1';
    case U'²': return U'2';
    case U'³': return U'3';
    case U'⁻': return U'-';
    case U'⁺': return U'+';
    case U'ⁿ': return U'n';
    default: break;
    }
    if (c >= U'⁴' && c <= U'⁹') return (char32_t)('4' + (c - U'⁴'));
    return std::nullopt;
}

// preprocess.rs `is_emoji`.
bool is_emoji(char32_t c) {
    return (c >= 0x1F000 && c <= 0x1FAFF) || (c >= 0x2600 && c <= 0x27BF) ||
           (c >= 0x2B00 && c <= 0x2BFF) || c == 0xFE0F || c == 0x200D;
}

// preprocess.rs `is_double_quote`.
bool is_double_quote(char32_t c) {
    switch (c) {
    case U'»': case U'«': case U'‹': case U'›': case U'“': case U'”': case U'„': case U'‟':
    case U'″': case U'‶': case U'⹂': case U'❝': case U'❞': case U'❠': case U'〝': case U'〞':
    case U'〟': case U'＂':
        return true;
    default:
        return false;
    }
}

// preprocess.rs `is_single_quote`.
bool is_single_quote(char32_t c) {
    switch (c) {
    case U'‘': case U'’': case U'‚': case U'‛': case U'′': case U'‵': case U'❛': case U'❜':
    case U'❟': case U'＇': case U'ʼ': case U'ʻ': case U'ʹ': case U'´': case U'`':
        return true;
    default:
        return false;
    }
}

// ---------------------------------------------------------------------------------------------
// preprocess.rs: `Lang` and its methods, for the five languages. Each switch lists the five;
// the other languages' rows of the Rust source are not ported.

// preprocess.rs SpecialChars: the spoken forms of `@`, `+`, `=` and of the separators inside
// emails and URLs.
struct SpecialChars {
    const char *at, *plus, *equals, *colon, *slash, *dash, *dot, *underscore;
};

const SpecialChars &special_chars(Lang lang) {
    static const SpecialChars en{"at",    "plus",  "equals", "colon",
                                 "slash", "dash",  "dot",    "underscore"};
    static const SpecialChars fr{"arobaze", "plus",  "égal",  "deux-points",
                                 "slash",   "tiret", "point", "underscore"};
    static const SpecialChars de{"ät",    "Plus",        "Gleich", "Doppelpunkt",
                                 "Slash", "Bindestrich", "Punkt",  "Unterstrich"};
    static const SpecialChars es{"arroba", "mas",   "igual", "dos-puntos",
                                 "slash",  "guion", "punto", "guion bajo"};
    static const SpecialChars pt{"arroba", "mais",  "igual", "dois-pontos",
                                 "slash",  "hifen", "ponto", "underscore"};
    switch (lang) {
    case Lang::En: return en;
    case Lang::Fr: return fr;
    case Lang::De: return de;
    case Lang::Es: return es;
    case Lang::Pt: return pt;
    }
    return de;
}

// `Lang::about`: "~5".
const char *about(Lang lang) {
    switch (lang) {
    case Lang::En: return "about";
    case Lang::Fr: return "environ";
    case Lang::De: return "etwa";
    case Lang::Es: case Lang::Pt: return "aproximadamente";
    }
    return "";
}

// `Lang::plus_minus`: "±".
const char *plus_minus(Lang lang) {
    switch (lang) {
    case Lang::En: return "plus or minus";
    case Lang::Fr: return "plus ou moins";
    case Lang::De: return "plus minus";
    case Lang::Es: return "más o menos";
    case Lang::Pt: return "mais ou menos";
    }
    return "";
}

// `Lang::love`: "❤".
const char *love(Lang lang) {
    switch (lang) {
    case Lang::En: return "love";
    case Lang::Fr: return "aime";
    case Lang::De: return "liebe";
    case Lang::Es: case Lang::Pt: return "amo";
    }
    return "";
}

// `Lang::star`: the "*" of "*67".
const char *star(Lang lang) {
    switch (lang) {
    case Lang::En: return "star";
    case Lang::Fr: return "étoile";
    case Lang::De: return "Stern";
    case Lang::Es: case Lang::Pt: return "asterisco";
    }
    return "";
}

// `Lang::ampersand` and `Lang::spells_number_sign` are None and false in the five languages,
// which keep `&` and `#` for the model to read (other languages).

// `Lang::celsius` and `Lang::fahrenheit`: the same word in the five languages.
const char *const kCelsius = "Celsius";
const char *const kFahrenheit = "Fahrenheit";

// `Lang::number_sign`: the word "n°" abbreviates.
const char *number_sign(Lang lang) {
    switch (lang) {
    case Lang::En: return "number";
    case Lang::Fr: return "numéro";
    case Lang::De: return "Nummer";
    case Lang::Es: case Lang::Pt: return "número";
    }
    return "";
}

// `Lang::degrees`.
const char *degrees(Lang lang, bool one) {
    switch (lang) {
    case Lang::En: return one ? "degree" : "degrees";
    case Lang::Fr: return one ? "degré" : "degrés";
    case Lang::De: return "Grad";
    case Lang::Es: return one ? "grado" : "grados";
    case Lang::Pt: return one ? "grau" : "graus";
    }
    return "";
}

// The `i`th of the `|`-separated words of `row`, if it has that many.
std::optional<std::string> nth_word(sv row, size_t i) {
    for (size_t k = 0; k < i; k++) {
        size_t bar = row.find('|');
        if (bar == sv::npos) return std::nullopt;
        row.remove_prefix(bar + 1);
    }
    return std::string(row.substr(0, row.find('|')));
}

// `Lang::symbol`: the spoken form of one of "×÷≤≥≠≈√∞∑‰", each language's row reading them in
// that order.
std::optional<std::string> symbol(Lang lang, char32_t c) {
    static const char32_t kSymbols[] = U"×÷≤≥≠≈√∞∑‰";
    size_t i = 0;
    while (kSymbols[i] && kSymbols[i] != c) i++;
    if (!kSymbols[i] || c == 0) return std::nullopt;
    const char *row = "";
    switch (lang) {
    case Lang::En:
        row = "times|divided by|less than or equal to|greater than or equal to|is not equal to|"
              "approximately|square root of|infinity|sigma|per mille";
        break;
    case Lang::Fr:
        row = "fois|divisé par|inférieur ou égal à|supérieur ou égal à|différent de|environ|"
              "racine carrée de|infini|sigma|pour mille";
        break;
    case Lang::De:
        row = "mal|geteilt durch|kleiner oder gleich|größer oder gleich|ungleich|ungefähr|"
              "Wurzel aus|unendlich|Sigma|Promille";
        break;
    case Lang::Es:
        row = "por|dividido entre|menor o igual que|mayor o igual que|distinto de|aproximadamente|"
              "raíz cuadrada de|infinito|sigma|por mil";
        break;
    case Lang::Pt:
        row = "vezes|dividido por|menor ou igual a|maior ou igual a|diferente de|aproximadamente|"
              "raiz quadrada de|infinito|sigma|por mil";
        break;
    }
    return nth_word(row, i);
}

// `Lang::stars`: "★★★☆☆" read as `n` stars, out of `of` when some are empty.
std::string stars(Lang lang, const std::string &n, std::optional<size_t> of) {
    const std::string o = of ? std::to_string(*of) : "";
    switch (lang) {
    case Lang::En: return of ? n + " out of " + o + " stars" : n + " stars";
    case Lang::Fr: return of ? n + " étoiles sur " + o : n + " étoiles";
    case Lang::De: return of ? n + " von " + o + " Sternen" : n + " Sterne";
    case Lang::Es: return of ? n + " de " + o + " estrellas" : n + " estrellas";
    case Lang::Pt: return of ? n + " de " + o + " estrelas" : n + " estrelas";
    }
    return n;
}

// `Lang::power`: a superscript after a letter, a digit or ")".
std::string power(Lang lang, const std::string &n) {
    switch (lang) {
    case Lang::En:
        if (n == "2") return "squared";
        if (n == "3") return "cubed";
        return "to the power of " + n;
    case Lang::Fr:
        if (n == "2") return "au carré";
        if (n == "3") return "au cube";
        return "puissance " + n;
    case Lang::De: return "hoch " + n;
    case Lang::Es:
        if (n == "2") return "al cuadrado";
        if (n == "3") return "al cubo";
        return "elevado a " + n;
    case Lang::Pt:
        if (n == "2") return "ao quadrado";
        if (n == "3") return "ao cubo";
        return "elevado a " + n;
    }
    return n;
}

// `Lang::greek`: the name, the same in the five languages, with its first letter capitalized in
// German.
std::optional<std::string> greek(Lang lang, char32_t c) {
    size_t i;
    if (c >= U'α' && c <= U'ρ') {
        i = (size_t)(c - U'α');
    } else if (c == U'ς') {
        i = 17;
    } else if (c >= U'σ' && c <= U'ω') {
        i = (size_t)(c - U'α') - 1;
    } else if (c >= U'Α' && c <= U'Ρ') {
        i = (size_t)(c - U'Α');
    } else if (c >= U'Σ' && c <= U'Ω') {
        i = (size_t)(c - U'Α') - 1;
    } else {
        return std::nullopt;
    }
    auto name = nth_word(
        "alpha|beta|gamma|delta|epsilon|zeta|eta|theta|iota|kappa|lambda|mu|nu|xi|omicron|pi|rho|"
        "sigma|tau|upsilon|phi|chi|psi|omega",
        i);
    if (name && lang == Lang::De) (*name)[0] = ascii_upper((*name)[0]);
    return name;
}

// `Lang::decimal_separator`.
const char *decimal_separator(Lang lang) {
    switch (lang) {
    case Lang::En: return "point";
    case Lang::Fr: return "virgule";
    case Lang::De: return "Komma";
    case Lang::Es: return "coma";
    case Lang::Pt: return "vírgula";
    }
    return "";
}

// ---------------------------------------------------------------------------------------------
// Tables of the word rules, copied from the Rust source.

// rewrite/currency.rs `Currency` (the ones the five languages can reach), `SYMBOLS` and
// `is_symbol`.
enum class Cur { Dollar, Euro, Pound, Yen, Cent, Real, Rupee, Won };

std::optional<Cur> currency_from_symbol(char32_t c) {
    switch (c) {
    case U'$': return Cur::Dollar;
    case U'€': return Cur::Euro;
    case U'£': return Cur::Pound;
    case U'¥': return Cur::Yen;
    case U'¢': return Cur::Cent;
    case U'₹': return Cur::Rupee;
    case U'₩': return Cur::Won;
    default: return std::nullopt;
    }
}

bool is_currency_symbol(char32_t c) { return currency_from_symbol(c).has_value(); }

// `Currency::name`: the singular and the plural (the five languages have a name for each
// currency they reach). `Currency::from_unit` has no units in these languages, so
// currency::unit_after never fires (other languages).
std::pair<const char *, const char *> currency_name(Cur c, Lang lang) {
    switch (c) {
    case Cur::Dollar:
        switch (lang) {
        case Lang::En: case Lang::Fr: return {"dollar", "dollars"};
        case Lang::De: return {"Dollar", "Dollar"};
        case Lang::Es: case Lang::Pt: return {"dólar", "dólares"};
        }
        break;
    case Cur::Euro:
        if (lang == Lang::De) return {"Euro", "Euro"};
        return {"euro", "euros"};
    case Cur::Pound:
        switch (lang) {
        case Lang::En: return {"pound", "pounds"};
        case Lang::Fr: return {"livre", "livres"};
        case Lang::De: return {"Pfund", "Pfund"};
        case Lang::Es: case Lang::Pt: return {"libra", "libras"};
        }
        break;
    case Cur::Yen:
        switch (lang) {
        case Lang::De: return {"Yen", "Yen"};
        case Lang::En: return {"yen", "yen"};
        case Lang::Fr: return {"yen", "yens"};
        case Lang::Es: return {"yen", "yenes"};
        case Lang::Pt: return {"iene", "ienes"};
        }
        break;
    case Cur::Cent:
        switch (lang) {
        case Lang::En: case Lang::Fr: return {"cent", "cents"};
        case Lang::De: return {"Cent", "Cent"};
        case Lang::Es: case Lang::Pt: return {"centavo", "centavos"};
        }
        break;
    case Cur::Real: return {"real", "reais"};
    case Cur::Rupee:
        switch (lang) {
        case Lang::En: return {"rupee", "rupees"};
        case Lang::Fr: return {"roupie", "roupies"};
        case Lang::De: return {"Rupie", "Rupien"};
        case Lang::Es: case Lang::Pt: return {"rupia", "rupias"};
        }
        break;
    case Cur::Won: return {"won", "won"};
    }
    return {"", ""};
}

// `Currency::name_for`: always the plural in the five languages, but "1¢" takes the singular.
const char *currency_name_for(Cur c, Lang lang, sv amount) {
    auto [one, many] = currency_name(c, lang);
    return c == Cur::Cent && amount == "1" ? one : many;
}

// rewrite.rs PUNCTUATION.
bool is_punctuation(char32_t c) {
    switch (c) {
    case U'!': case U'?': case U'.': case U':': case U',': case U';': case U'…': case U'।':
    case U'॥': case U'،': case U'؟': case U'؛': case U'。': case U'、': case U'！': case U'？':
    case U'，':
        return true;
    default:
        return false;
    }
}

// rewrite/tlds.rs TLDS: IANA's list, uppercase and sorted.
const char *const kTlds[] = {
    "AAA", "AARP", "ABB", "ABBOTT", "ABBVIE", "ABC", "ABLE", "ABOGADO", "ABUDHABI", "AC", "ACADEMY",
    "ACCENTURE", "ACCOUNTANT", "ACCOUNTANTS", "ACO", "ACTOR", "AD", "ADS", "ADULT", "AE", "AEG",
    "AERO", "AETNA", "AF", "AFL", "AFRICA", "AG", "AGAKHAN", "AGENCY", "AI", "AIG", "AIRBUS",
    "AIRFORCE", "AIRTEL", "AKDN", "AL", "ALIBABA", "ALIPAY", "ALLFINANZ", "ALLSTATE", "ALLY",
    "ALSACE", "ALSTOM", "AM", "AMAZON", "AMERICANEXPRESS", "AMERICANFAMILY", "AMEX", "AMFAM",
    "AMICA", "AMSTERDAM", "ANALYTICS", "ANDROID", "ANQUAN", "ANZ", "AO", "AOL", "APARTMENTS", "APP",
    "APPLE", "AQ", "AQUARELLE", "AR", "ARAB", "ARAMCO", "ARCHI", "ARMY", "ARPA", "ART", "ARTE",
    "AS", "ASDA", "ASIA", "ASSOCIATES", "AT", "ATHLETA", "ATTORNEY", "AU", "AUCTION", "AUDI",
    "AUDIBLE", "AUDIO", "AUSPOST", "AUTHOR", "AUTO", "AUTOS", "AW", "AWS", "AX", "AXA", "AZ",
    "AZURE", "BA", "BABY", "BAIDU", "BANAMEX", "BAND", "BANK", "BAR", "BARCELONA", "BARCLAYCARD",
    "BARCLAYS", "BAREFOOT", "BARGAINS", "BASEBALL", "BASKETBALL", "BAUHAUS", "BAYERN", "BB", "BBC",
    "BBT", "BBVA", "BCG", "BCN", "BD", "BE", "BEATS", "BEAUTY", "BEER", "BERLIN", "BEST", "BESTBUY",
    "BET", "BF", "BG", "BH", "BHARTI", "BI", "BIBLE", "BID", "BIKE", "BING", "BINGO", "BIO", "BIZ",
    "BJ", "BLACK", "BLACKFRIDAY", "BLOCKBUSTER", "BLOG", "BLOOMBERG", "BLUE", "BM", "BMS", "BMW",
    "BN", "BNPPARIBAS", "BO", "BOATS", "BOEHRINGER", "BOFA", "BOM", "BOND", "BOO", "BOOK",
    "BOOKING", "BOSCH", "BOSTIK", "BOSTON", "BOT", "BOUTIQUE", "BOX", "BR", "BRADESCO",
    "BRIDGESTONE", "BROADWAY", "BROKER", "BROTHER", "BRUSSELS", "BS", "BT", "BUILD", "BUILDERS",
    "BUSINESS", "BUY", "BUZZ", "BV", "BW", "BY", "BZ", "BZH", "CA", "CAB", "CAFE", "CAL", "CALL",
    "CALVINKLEIN", "CAM", "CAMERA", "CAMP", "CANON", "CAPETOWN", "CAPITAL", "CAPITALONE", "CAR",
    "CARAVAN", "CARDS", "CARE", "CAREER", "CAREERS", "CARS", "CASA", "CASE", "CASH", "CASINO",
    "CAT", "CATERING", "CATHOLIC", "CBA", "CBN", "CBRE", "CC", "CD", "CENTER", "CEO", "CERN", "CF",
    "CFA", "CFD", "CG", "CH", "CHANEL", "CHANNEL", "CHARITY", "CHASE", "CHAT", "CHEAP", "CHINTAI",
    "CHRISTMAS", "CHROME", "CHURCH", "CI", "CIPRIANI", "CIRCLE", "CISCO", "CITADEL", "CITI",
    "CITIC", "CITY", "CK", "CL", "CLAIMS", "CLEANING", "CLICK", "CLINIC", "CLINIQUE", "CLOTHING",
    "CLOUD", "CLUB", "CLUBMED", "CM", "CN", "CO", "COACH", "CODES", "COFFEE", "COLLEGE", "COLOGNE",
    "COM", "COMMBANK", "COMMUNITY", "COMPANY", "COMPARE", "COMPUTER", "COMSEC", "CONDOS",
    "CONSTRUCTION", "CONSULTING", "CONTACT", "CONTRACTORS", "COOKING", "COOL", "COOP", "CORSICA",
    "COUNTRY", "COUPON", "COUPONS", "COURSES", "CPA", "CR", "CREDIT", "CREDITCARD", "CREDITUNION",
    "CRICKET", "CROWN", "CRS", "CRUISE", "CRUISES", "CU", "CUISINELLA", "CV", "CW", "CX", "CY",
    "CYMRU", "CYOU", "CZ", "DAD", "DANCE", "DATA", "DATE", "DATING", "DATSUN", "DAY", "DCLK", "DDS",
    "DE", "DEAL", "DEALER", "DEALS", "DEGREE", "DELIVERY", "DELL", "DELOITTE", "DELTA", "DEMOCRAT",
    "DENTAL", "DENTIST", "DESI", "DESIGN", "DEV", "DHL", "DIAMONDS", "DIET", "DIGITAL", "DIRECT",
    "DIRECTORY", "DISCOUNT", "DISCOVER", "DISH", "DIY", "DJ", "DK", "DM", "DNP", "DO", "DOCS",
    "DOCTOR", "DOG", "DOMAINS", "DOT", "DOWNLOAD", "DRIVE", "DTV", "DUBAI", "DUPONT", "DURBAN",
    "DVAG", "DVR", "DZ", "EARTH", "EAT", "EC", "ECO", "EDEKA", "EDU", "EDUCATION", "EE", "EG",
    "EMAIL", "EMERCK", "ENERGY", "ENGINEER", "ENGINEERING", "ENTERPRISES", "EPSON", "EQUIPMENT",
    "ER", "ERICSSON", "ERNI", "ES", "ESQ", "ESTATE", "ET", "EU", "EUROVISION", "EUS", "EVENTS",
    "EXCHANGE", "EXPERT", "EXPOSED", "EXPRESS", "EXTRASPACE", "FAGE", "FAIL", "FAIRWINDS", "FAITH",
    "FAMILY", "FAN", "FANS", "FARM", "FARMERS", "FASHION", "FAST", "FEDEX", "FEEDBACK", "FERRARI",
    "FERRERO", "FI", "FIDELITY", "FIDO", "FILM", "FINAL", "FINANCE", "FINANCIAL", "FIRE",
    "FIRESTONE", "FIRMDALE", "FISH", "FISHING", "FIT", "FITNESS", "FJ", "FK", "FLICKR", "FLIGHTS",
    "FLIR", "FLORIST", "FLOWERS", "FLY", "FM", "FO", "FOO", "FOOD", "FOOTBALL", "FORD", "FOREX",
    "FORSALE", "FORUM", "FOUNDATION", "FOX", "FR", "FREE", "FRESENIUS", "FRL", "FROGANS",
    "FRONTIER", "FTR", "FUJITSU", "FUN", "FUND", "FURNITURE", "FUTBOL", "FYI", "GA", "GAL",
    "GALLERY", "GALLO", "GALLUP", "GAME", "GAMES", "GAP", "GARDEN", "GAY", "GB", "GBIZ", "GD",
    "GDN", "GE", "GEA", "GENT", "GENTING", "GEORGE", "GF", "GG", "GGEE", "GH", "GI", "GIFT",
    "GIFTS", "GIVES", "GIVING", "GL", "GLASS", "GLE", "GLOBAL", "GLOBO", "GM", "GMAIL", "GMBH",
    "GMO", "GMX", "GN", "GODADDY", "GOLD", "GOLDPOINT", "GOLF", "GOO", "GOODYEAR", "GOOG", "GOOGLE",
    "GOP", "GOT", "GOV", "GP", "GQ", "GR", "GRAINGER", "GRAPHICS", "GRATIS", "GREEN", "GRIPE",
    "GROCERY", "GROUP", "GS", "GT", "GU", "GUCCI", "GUGE", "GUIDE", "GUITARS", "GURU", "GW", "GY",
    "HAIR", "HAMBURG", "HANGOUT", "HAUS", "HBO", "HDFC", "HDFCBANK", "HEALTH", "HEALTHCARE", "HELP",
    "HELSINKI", "HERE", "HERMES", "HIPHOP", "HISAMITSU", "HITACHI", "HIV", "HK", "HKT", "HM", "HN",
    "HOCKEY", "HOLDINGS", "HOLIDAY", "HOMEDEPOT", "HOMEGOODS", "HOMES", "HOMESENSE", "HONDA",
    "HORSE", "HOSPITAL", "HOST", "HOSTING", "HOT", "HOTELS", "HOTMAIL", "HOUSE", "HOW", "HR",
    "HSBC", "HT", "HU", "HUGHES", "HYATT", "HYUNDAI", "IBM", "ICBC", "ICE", "ICU", "ID", "IE",
    "IEEE", "IFM", "IKANO", "IL", "IM", "IMAMAT", "IMDB", "IMMO", "IMMOBILIEN", "IN", "INC",
    "INDUSTRIES", "INFINITI", "INFO", "ING", "INK", "INSTITUTE", "INSURANCE", "INSURE", "INT",
    "INTERNATIONAL", "INTUIT", "INVESTMENTS", "IO", "IPIRANGA", "IQ", "IR", "IRISH", "IS",
    "ISMAILI", "IST", "ISTANBUL", "IT", "ITAU", "ITV", "JAGUAR", "JAVA", "JCB", "JE", "JEEP",
    "JETZT", "JEWELRY", "JIO", "JLL", "JM", "JMP", "JNJ", "JO", "JOBS", "JOBURG", "JOT", "JOY",
    "JP", "JPMORGAN", "JPRS", "JUEGOS", "JUNIPER", "KAUFEN", "KDDI", "KE", "KERRYHOTELS",
    "KERRYPROPERTIES", "KFH", "KG", "KH", "KI", "KIA", "KIDS", "KIM", "KINDLE", "KITCHEN", "KIWI",
    "KM", "KN", "KOELN", "KOMATSU", "KOSHER", "KP", "KPMG", "KPN", "KR", "KRD", "KRED", "KUOKGROUP",
    "KW", "KY", "KYOTO", "KZ", "LA", "LACAIXA", "LAMBORGHINI", "LAMER", "LAND", "LANDROVER",
    "LANXESS", "LASALLE", "LAT", "LATINO", "LATROBE", "LAW", "LAWYER", "LB", "LC", "LDS", "LEASE",
    "LECLERC", "LEFRAK", "LEGAL", "LEGO", "LEXUS", "LGBT", "LI", "LIDL", "LIFE", "LIFEINSURANCE",
    "LIFESTYLE", "LIGHTING", "LIKE", "LILLY", "LIMITED", "LIMO", "LINCOLN", "LINK", "LIVE",
    "LIVING", "LK", "LLC", "LLP", "LOAN", "LOANS", "LOCKER", "LOCUS", "LOL", "LONDON", "LOTTE",
    "LOTTO", "LOVE", "LPL", "LPLFINANCIAL", "LR", "LS", "LT", "LTD", "LTDA", "LU", "LUNDBECK",
    "LUXE", "LUXURY", "LV", "LY", "MA", "MADRID", "MAIF", "MAISON", "MAKEUP", "MAN", "MANAGEMENT",
    "MANGO", "MAP", "MARKET", "MARKETING", "MARKETS", "MARRIOTT", "MARSHALLS", "MATTEL", "MBA",
    "MC", "MCKINSEY", "MD", "ME", "MED", "MEDIA", "MEET", "MELBOURNE", "MEME", "MEMORIAL", "MEN",
    "MENU", "MERCKMSD", "MG", "MH", "MIAMI", "MICROSOFT", "MIL", "MINI", "MINT", "MIT",
    "MITSUBISHI", "MK", "ML", "MLB", "MLS", "MM", "MMA", "MN", "MO", "MOBI", "MOBILE", "MODA",
    "MOE", "MOI", "MOM", "MONASH", "MONEY", "MONSTER", "MORMON", "MORTGAGE", "MOSCOW", "MOTO",
    "MOTORCYCLES", "MOV", "MOVIE", "MP", "MQ", "MR", "MS", "MSD", "MT", "MTN", "MTR", "MU",
    "MUSEUM", "MUSIC", "MV", "MW", "MX", "MY", "MZ", "NA", "NAB", "NAGOYA", "NAME", "NAVY", "NBA",
    "NC", "NE", "NEC", "NET", "NETBANK", "NETFLIX", "NETWORK", "NEUSTAR", "NEW", "NEWS", "NEXT",
    "NEXTDIRECT", "NEXUS", "NF", "NFL", "NG", "NGO", "NHK", "NI", "NICO", "NIKE", "NIKON", "NINJA",
    "NISSAN", "NISSAY", "NL", "NO", "NOKIA", "NORTON", "NOW", "NOWRUZ", "NOWTV", "NP", "NR", "NRA",
    "NRW", "NTT", "NU", "NYC", "NZ", "OBI", "OBSERVER", "OFFICE", "OKINAWA", "OLAYAN",
    "OLAYANGROUP", "OLLO", "OM", "OMEGA", "ONE", "ONG", "ONL", "ONLINE", "OOO", "OPEN", "ORACLE",
    "ORANGE", "ORG", "ORGANIC", "ORIGINS", "OSAKA", "OTSUKA", "OTT", "OVH", "PA", "PAGE",
    "PANASONIC", "PARIS", "PARS", "PARTNERS", "PARTS", "PARTY", "PAY", "PCCW", "PE", "PET", "PF",
    "PFIZER", "PG", "PH", "PHARMACY", "PHD", "PHILIPS", "PHONE", "PHOTO", "PHOTOGRAPHY", "PHOTOS",
    "PHYSIO", "PICS", "PICTET", "PICTURES", "PID", "PIN", "PING", "PINK", "PIONEER", "PIZZA", "PK",
    "PL", "PLACE", "PLAY", "PLAYSTATION", "PLUMBING", "PLUS", "PM", "PN", "PNC", "POHL", "POKER",
    "POLITIE", "PORN", "POST", "PR", "PRAXI", "PRESS", "PRIME", "PRO", "PROD", "PRODUCTIONS",
    "PROF", "PROGRESSIVE", "PROMO", "PROPERTIES", "PROPERTY", "PROTECTION", "PRU", "PRUDENTIAL",
    "PS", "PT", "PUB", "PW", "PWC", "PY", "QA", "QPON", "QUEBEC", "QUEST", "RACING", "RADIO", "RE",
    "READ", "REALESTATE", "REALTOR", "REALTY", "RECIPES", "RED", "REDUMBRELLA", "REHAB", "REISE",
    "REISEN", "REIT", "RELIANCE", "REN", "RENT", "RENTALS", "REPAIR", "REPORT", "REPUBLICAN",
    "REST", "RESTAURANT", "REVIEW", "REVIEWS", "REXROTH", "RICH", "RICHARDLI", "RICOH", "RIL",
    "RIO", "RIP", "RO", "ROCKS", "RODEO", "ROGERS", "ROOM", "RS", "RSVP", "RU", "RUGBY", "RUHR",
    "RUN", "RW", "RWE", "RYUKYU", "SA", "SAARLAND", "SAFE", "SAFETY", "SAKURA", "SALE", "SALON",
    "SAMSCLUB", "SAMSUNG", "SANDVIK", "SANDVIKCOROMANT", "SANOFI", "SAP", "SARL", "SAS", "SAVE",
    "SAXO", "SB", "SBI", "SBS", "SC", "SCB", "SCHAEFFLER", "SCHMIDT", "SCHOLARSHIPS", "SCHOOL",
    "SCHULE", "SCHWARZ", "SCIENCE", "SCOT", "SD", "SE", "SEARCH", "SEAT", "SECURE", "SECURITY",
    "SEEK", "SELECT", "SENER", "SERVICES", "SEVEN", "SEW", "SEX", "SEXY", "SFR", "SG", "SH",
    "SHANGRILA", "SHARP", "SHELL", "SHIA", "SHIKSHA", "SHOES", "SHOP", "SHOPPING", "SHOUJI", "SHOW",
    "SI", "SILK", "SINA", "SINGLES", "SITE", "SJ", "SK", "SKI", "SKIN", "SKY", "SKYPE", "SL",
    "SLING", "SM", "SMART", "SMILE", "SN", "SNCF", "SO", "SOCCER", "SOCIAL", "SOFTBANK", "SOFTWARE",
    "SOHU", "SOLAR", "SOLUTIONS", "SONG", "SONY", "SOY", "SPA", "SPACE", "SPORT", "SPOT", "SR",
    "SRL", "SS", "ST", "STADA", "STAPLES", "STAR", "STATEBANK", "STATEFARM", "STC", "STCGROUP",
    "STOCKHOLM", "STORAGE", "STORE", "STREAM", "STUDIO", "STUDY", "STYLE", "SU", "SUCKS",
    "SUPPLIES", "SUPPLY", "SUPPORT", "SURF", "SURGERY", "SUZUKI", "SV", "SWATCH", "SWISS", "SX",
    "SY", "SYDNEY", "SYSTEMS", "SZ", "TAB", "TAIPEI", "TALK", "TAOBAO", "TARGET", "TATAMOTORS",
    "TATAR", "TATTOO", "TAX", "TAXI", "TC", "TCI", "TD", "TDK", "TEAM", "TECH", "TECHNOLOGY", "TEL",
    "TEMASEK", "TENNIS", "TEVA", "TF", "TG", "TH", "THD", "THEATER", "THEATRE", "TIAA", "TICKETS",
    "TIENDA", "TIPS", "TIRES", "TIROL", "TJ", "TJMAXX", "TJX", "TK", "TKMAXX", "TL", "TM", "TMALL",
    "TN", "TO", "TODAY", "TOKYO", "TOOLS", "TOP", "TORAY", "TOSHIBA", "TOTAL", "TOURS", "TOWN",
    "TOYOTA", "TOYS", "TR", "TRADE", "TRADING", "TRAINING", "TRAVEL", "TRAVELERS",
    "TRAVELERSINSURANCE", "TRUST", "TRV", "TT", "TUBE", "TUI", "TUNES", "TUSHU", "TV", "TVS", "TW",
    "TZ", "UA", "UBANK", "UBS", "UG", "UK", "UNICOM", "UNIVERSITY", "UNO", "UOL", "UPS", "US", "UY",
    "UZ", "VA", "VACATIONS", "VANA", "VANGUARD", "VC", "VE", "VEGAS", "VENTURES", "VERISIGN",
    "VERSICHERUNG", "VET", "VG", "VI", "VIAJES", "VIDEO", "VIG", "VIKING", "VILLAS", "VIN", "VIP",
    "VIRGIN", "VISA", "VISION", "VIVA", "VIVO", "VLAANDEREN", "VN", "VODKA", "VOLVO", "VOTE",
    "VOTING", "VOTO", "VOYAGE", "VU", "WALES", "WALMART", "WALTER", "WANG", "WANGGOU", "WATCH",
    "WATCHES", "WEATHER", "WEATHERCHANNEL", "WEBCAM", "WEBER", "WEBSITE", "WED", "WEDDING", "WEIBO",
    "WEIR", "WF", "WHOSWHO", "WIEN", "WIKI", "WILLIAMHILL", "WIN", "WINDOWS", "WINE", "WINNERS",
    "WME", "WOLTERSKLUWER", "WOODSIDE", "WORK", "WORKS", "WORLD", "WOW", "WS", "WTC", "WTF", "XBOX",
    "XEROX", "XIHUAN", "XIN", "XN--11B4C3D", "XN--1CK2E1B", "XN--1QQW23A", "XN--2SCRJ9C",
    "XN--30RR7Y", "XN--3BST00M", "XN--3DS443G", "XN--3E0B707E", "XN--3HCRJ9C", "XN--3PXU8K",
    "XN--42C2D9A", "XN--45BR5CYL", "XN--45BRJ9C", "XN--45Q11C", "XN--4DBRK0CE", "XN--4GBRIM",
    "XN--54B7FTA0CC", "XN--55QW42G", "XN--55QX5D", "XN--5SU34J936BGSG", "XN--5TZM5G", "XN--6FRZ82G",
    "XN--6QQ986B3XL", "XN--80ADXHKS", "XN--80AO21A", "XN--80AQECDR1A", "XN--80ASEHDB", "XN--80ASWG",
    "XN--8Y0A063A", "XN--90A3AC", "XN--90AE", "XN--90AIS", "XN--9DBQ2A", "XN--9ET52U",
    "XN--9KRT00A", "XN--B4W605FERD", "XN--BCK1B9A5DRE4C", "XN--C1AVG", "XN--C2BR7G", "XN--CCK2B3B",
    "XN--CCKWCXETD", "XN--CG4BKI", "XN--CLCHC0EA0B2G2A9GCD", "XN--CZR694B", "XN--CZRS0T",
    "XN--CZRU2D", "XN--D1ACJ3B", "XN--D1ALF", "XN--E1A4C", "XN--ECKVDTC9D", "XN--EFVY88H",
    "XN--FCT429K", "XN--FHBEI", "XN--FIQ228C5HS", "XN--FIQ64B", "XN--FIQS8S", "XN--FIQZ9S",
    "XN--FJQ720A", "XN--FLW351E", "XN--FPCRJ9C3D", "XN--FZC2C9E2C", "XN--FZYS8D69UVGM",
    "XN--G2XX48C", "XN--GCKR3F0F", "XN--GECRJ9C", "XN--GK3AT1E", "XN--H2BREG3EVE", "XN--H2BRJ9C",
    "XN--H2BRJ9C8C", "XN--HXT814E", "XN--I1B6B1A6A2E", "XN--IMR513N", "XN--IO0A7I", "XN--J1AEF",
    "XN--J1AMH", "XN--J6W193G", "XN--JLQ480N2RG", "XN--JVR189M", "XN--KCRX77D1X4A", "XN--KPRW13D",
    "XN--KPRY57D", "XN--KPUT3I", "XN--L1ACC", "XN--LGBBAT1AD8J", "XN--MGB9AWBF", "XN--MGBA3A3EJT",
    "XN--MGBA3A4F16A", "XN--MGBA7C0BBN0A", "XN--MGBAAM7A8H", "XN--MGBAB2BD", "XN--MGBAH1A3HJKRD",
    "XN--MGBAI9AZGQP6J", "XN--MGBAYH7GPA", "XN--MGBBH1A", "XN--MGBBH1A71E", "XN--MGBC0A9AZCG",
    "XN--MGBCA7DZDO", "XN--MGBCPQ6GPA1A", "XN--MGBERP4A5D4AR", "XN--MGBGU82A", "XN--MGBI4ECEXP",
    "XN--MGBPL2FH", "XN--MGBT3DHD", "XN--MGBTX2B", "XN--MGBX4CD0AB", "XN--MIX891F", "XN--MK1BU44C",
    "XN--MXTQ1M", "XN--NGBC5AZD", "XN--NGBE9E0A", "XN--NGBRX", "XN--NODE", "XN--NQV7F",
    "XN--NQV7FS00EMA", "XN--NYQY26A", "XN--O3CW4H", "XN--OGBPF8FL", "XN--OTU796D", "XN--P1ACF",
    "XN--P1AI", "XN--PGBS0DH", "XN--PSSY2U", "XN--Q7CE6A", "XN--Q9JYB4C", "XN--QCKA1PMC",
    "XN--QXA6A", "XN--QXAM", "XN--RHQV96G", "XN--ROVU88B", "XN--RVC1E0AM3E", "XN--S9BRJ9C",
    "XN--SES554G", "XN--T60B56A", "XN--TCKWE", "XN--TIQ49XQYJ", "XN--UNUP4Y",
    "XN--VERMGENSBERATER-CTB", "XN--VERMGENSBERATUNG-PWB", "XN--VHQUV", "XN--VUQ861B",
    "XN--W4R85EL8FHU5DNRA", "XN--W4RS40L", "XN--WGBH1C", "XN--WGBL6A", "XN--XHQ521B",
    "XN--XKC2AL3HYE2A", "XN--XKC2DL3A5EE0H", "XN--Y9A3AQ", "XN--YFRO4I67O", "XN--YGBI2AMMX",
    "XN--ZFR164B", "XXX", "XYZ", "YACHTS", "YAHOO", "YAMAXUN", "YANDEX", "YE", "YODOBASHI", "YOGA",
    "YOKOHAMA", "YOU", "YOUTUBE", "YT", "YUN", "ZA", "ZAPPOS", "ZARA", "ZERO", "ZIP", "ZM", "ZONE",
    "ZUERICH", "ZW",
};

// The non-ASCII chars whose full uppercase (`char::to_uppercase`) is all ASCII, all of them
// lowercase letters.
struct UpperToAscii {
    char32_t c;
    const char *upper;
};
const UpperToAscii kUpperToAscii[] = {
    {0xDF, "SS"},  // ß
    {0x131, "I"},  // ı
    {0x17F, "S"},  // ſ
    {0xFB00, "FF"},  // ﬀ
    {0xFB01, "FI"},  // ﬁ
    {0xFB02, "FL"},  // ﬂ
    {0xFB03, "FFI"},  // ﬃ
    {0xFB04, "FFL"},  // ﬄ
    {0xFB05, "ST"},  // ﬅ
    {0xFB06, "ST"},  // ﬆ
    {0x1DF95, "SS"},  // 𝾕
};

const char *upper_to_ascii(char32_t c) {
    for (const auto &u : kUpperToAscii)
        if (u.c == c) return u.upper;
    return nullptr;
}

// rewrite/tlds.rs `is_tld`.
bool is_tld(sv label) {
    std::string up;
    size_t i = 0;
    while (i < label.size()) {
        char32_t c = next_char(label, i);
        if (c < 0x80) {
            up += ascii_upper((char)c);
        } else if (const char *u = upper_to_ascii(c)) {
            up += u;
        } else {
            return false;  // its uppercase is not ASCII, and every TLD is
        }
    }
    auto less = [](const char *a, const std::string &b) { return sv(a) < sv(b); };
    auto it = std::lower_bound(std::begin(kTlds), std::end(kTlds), up, less);
    return it != std::end(kTlds) && sv(*it) == sv(up);
}

// preprocess.rs SLASH_UNITS.
const char *const kSlashUnits[] = {
    "km", "kg", "mg", "ml", "mL", "dL", "mol", "kJ", "kW", "kWh", "Hz", "min", "hr", "hrs", "sec",
    "ft", "lb", "lbs", "oz", "mi", "mph", "kph", "yd", "cm", "mm", "yr", "wk", "mo", "kcal", "rpm",
};

// ---------------------------------------------------------------------------------------------
// String helpers (rewrite.rs).

std::string join(const std::vector<std::string> &v, sv sep) {
    std::string out;
    for (size_t i = 0; i < v.size(); i++) {
        if (i) out += sep;
        out += v[i];
    }
    return out;
}

// `str::split(c)`: always at least one part.
std::vector<sv> split(sv s, char c) {
    std::vector<sv> out;
    size_t start = 0;
    for (;;) {
        size_t p = s.find(c, start);
        if (p == sv::npos) {
            out.push_back(s.substr(start));
            return out;
        }
        out.push_back(s.substr(start, p - start));
        start = p + 1;
    }
}

bool starts_with(sv s, sv p) { return s.size() >= p.size() && s.substr(0, p.size()) == p; }
bool ends_with(sv s, sv p) { return s.size() >= p.size() && s.substr(s.size() - p.size()) == p; }

// rewrite.rs `split_suffix`: `word` without its trailing punctuation, and that punctuation.
std::pair<sv, sv> split_suffix(sv word) {
    sv body = word;
    while (!body.empty()) {
        size_t len;
        char32_t c = last_char(body, len);
        if (!is_punctuation(c)) break;
        body.remove_suffix(len);
    }
    return {body, word.substr(body.size())};
}

// rewrite.rs `suffix`: whether `rest` is all sentence punctuation.
bool is_suffix(sv rest) {
    size_t i = 0;
    while (i < rest.size())
        if (!is_punctuation(next_char(rest, i))) return false;
    return true;
}

// rewrite.rs `all_digits`.
bool all_digits(sv s) {
    if (s.empty()) return false;
    for (char c : s)
        if (c < '0' || c > '9') return false;
    return true;
}

// rewrite.rs `spell_short`.
std::string spell_short(sv w) {
    if (w == "www" || w == "WWW") return "W-W-W";
    if (w.size() == 2 && (unsigned char)w[0] < 0x80 && (unsigned char)w[1] < 0x80) {
        std::string s;
        s += ascii_upper(w[0]);
        s += '-';
        s += ascii_upper(w[1]);
        return s;
    }
    return std::string(w);
}

// ---------------------------------------------------------------------------------------------
// rewrite/numbers.rs

// `spell`: each char a word of its own, the digits by their names in the language, dashes
// dropped.
std::string spell(sv s, Lang lang) {
    static const char *const en[10] = {"zero", "one", "two",   "three", "four",
                                       "five", "six", "seven", "eight", "nine"};
    static const char *const fr[10] = {"zéro", "un",  "deux", "trois", "quatre",
                                       "cinq", "six", "sept", "huit",  "neuf"};
    static const char *const de[10] = {"null", "eins",  "zwei",   "drei", "vier",
                                       "fünf", "sechs", "sieben", "acht", "neun"};
    static const char *const es[10] = {"cero",  "uno",  "dos",   "tres", "cuatro",
                                       "cinco", "seis", "siete", "ocho", "nueve"};
    static const char *const pt[10] = {"zero",  "um",   "dois", "três", "quatro",
                                       "cinco", "seis", "sete", "oito", "nove"};
    const char *const *words = de;
    switch (lang) {
    case Lang::En: words = en; break;
    case Lang::Fr: words = fr; break;
    case Lang::De: words = de; break;
    case Lang::Es: words = es; break;
    case Lang::Pt: words = pt; break;
    }
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t start = i;
        char32_t c = next_char(s, i);
        if (c == '-') continue;
        if (is_ascii_digit(c))
            out.push_back(words[c - '0']);
        else
            out.push_back(std::string(s.substr(start, i - start)));
    }
    return join(out, " ");
}

// `range`: "20-25" as "20 to 25", "2024-25" as "2024 to 25".
std::optional<std::string> range(sv body, Lang lang) {
    size_t dash = body.find('-');
    if (dash == sv::npos) return std::nullopt;
    sv from = body.substr(0, dash), to = body.substr(dash + 1);
    // German ranges start from a single digit too.
    const size_t shortest = lang == Lang::De ? 1 : 2;
    auto small = [&](sv s) {
        return s.size() >= shortest && s.size() <= 3 && all_digits(s) &&
               (s.size() == 1 || s[0] != '0');
    };
    auto year = [](sv s) {
        return s.size() == 4 && all_digits(s) && (starts_with(s, "1") || starts_with(s, "20"));
    };
    bool ok;
    if (small(from) && small(to)) {
        ok = std::stoul(std::string(from)) < std::stoul(std::string(to));
    } else if (from.size() == 4 && to.size() == 4) {
        ok = year(from) && year(to) && from < to;
    } else if (from.size() == 4 && to.size() == 2) {
        // The five languages have no ten-year limit (other languages).
        ok = year(from) && all_digits(to) && from.substr(2) < to;
    } else {
        ok = false;
    }
    if (!ok) return std::nullopt;
    const char *word = "";
    switch (lang) {
    case Lang::En: word = "to"; break;
    case Lang::Fr: word = "à"; break;
    case Lang::De: word = "bis"; break;
    case Lang::Es: case Lang::Pt: word = "a"; break;
    }
    return std::string(from) + " " + word + " " + std::string(to);
}

// `scale_words`: `n` of the scale `scale`, 0 a milliard, 1 a million, 2 a thousand, with the
// form the count takes in the language.
std::string scale_words(int64_t n, int scale, Lang lang) {
    static const char *const one[5][3] = {
        {"eine Milliarde", "eine Million", "ein Tausend"},  // De
        {"1 billion", "1 million", "1 thousand"},           // En
        {"1 milliard", "1 million", "mille"},               // Fr
        {"1 mil millones", "1 millón", "mil"},              // Es
        {"1 bilhão", "1 milhão", "mil"},                    // Pt
    };
    static const char *const many[5][3] = {
        {"Milliarden", "Millionen", "Tausend"},
        {"billion", "million", "thousand"},
        {"milliards", "millions", "mille"},
        {"mil millones", "millones", "mil"},
        {"bilhões", "milhões", "mil"},
    };
    const int l = (int)lang;
    if (n == 1) return one[l][scale];
    return std::to_string(n) + " " + many[l][scale];
}

// `thousands`: groups of a thousand, each with its scale word.
std::string thousands(int64_t value, Lang lang) {
    std::vector<std::string> parts;
    const int64_t divs[3] = {1000000000LL, 1000000LL, 1000LL};
    for (int scale = 0; scale < 3; scale++) {
        int64_t n = (value / divs[scale]) % 1000;
        if (n != 0) parts.push_back(scale_words(n, scale, lang));
    }
    if (value % 1000 != 0) parts.push_back(std::to_string(value % 1000));
    return join(parts, " ");
}

// `minus`.
const char *minus(Lang lang) {
    switch (lang) {
    case Lang::Fr: return "moins";
    case Lang::Es: case Lang::Pt: return "menos";
    case Lang::En: case Lang::De: return "minus";
    }
    return "minus";
}

// `number_words`: what `numbers` reads `word` as, and the trailing punctuation it carries
// through. English groups thousands with commas and marks decimals with a dot; French does
// neither group (once the character pass has joined the groups it spaces) and marks decimals
// with a comma; German, Spanish and Portuguese mark decimals with a comma and may group with
// dots, but a dot only groups when every group after the first has three digits.
std::optional<std::pair<std::string, sv>> number_words(sv word, Lang lang) {
    if (word.size() >= 2 && word[0] == '0' && word[1] >= '0' && word[1] <= '9') return std::nullopt;
    char group = 0;  // 0: no group separator
    char point = ',';
    if (lang == Lang::En) {
        group = ',', point = '.';
    } else if (lang == Lang::Fr) {
        group = 0, point = ',';
    } else {
        sv int_part = word;
        size_t comma = word.rfind(',');
        if (comma != sv::npos) int_part = word.substr(0, comma);
        bool grouped = false;
        if (int_part.find('.') != sv::npos) {
            grouped = true;
            auto groups = split(int_part, '.');
            for (size_t i = 1; i < groups.size(); i++)
                if (groups[i].size() != 3) grouped = false;
        }
        group = grouped ? '.' : 0;
    }
    bool negative = false;
    sv rest = word;
    if (!rest.empty() && rest[0] == '-') {
        negative = true;
        rest.remove_prefix(1);
    }
    size_t end = 0;
    while (end < rest.size() && ((rest[end] >= '0' && rest[end] <= '9') ||
                                 (group && rest[end] == group)))
        end++;
    sv int_digits = rest.substr(0, end);
    while (group && !int_digits.empty() && int_digits.back() == group) int_digits.remove_suffix(1);
    if (int_digits.empty()) return std::nullopt;
    rest = rest.substr(int_digits.size());
    std::optional<sv> decimal;
    if (!rest.empty() && rest[0] == point) {
        sv after = rest.substr(1);
        size_t n = 0;
        while (n < after.size() && after[n] >= '0' && after[n] <= '9') n++;
        if (n > 0) {
            decimal = after.substr(0, n);
            rest = after.substr(n);
        }
    }
    if (!is_suffix(rest)) return std::nullopt;
    // `digits.parse::<i64>()`, then values of 10^12 or more are declined: a value that overflows
    // i64 is declined as well, so only the length past the leading zeros matters.
    std::string digits;
    for (char c : int_digits)
        if (c >= '0' && c <= '9') digits += c;
    size_t nz = digits.find_first_not_of('0');
    if (nz == std::string::npos) nz = digits.size();
    if (digits.size() - nz > 12) return std::nullopt;
    int64_t value = 0;
    for (size_t i = nz; i < digits.size(); i++) value = value * 10 + (digits[i] - '0');
    if (value >= 1000000000000LL) return std::nullopt;
    std::string words;
    if (value < 1000 || (value >= 1900 && value < 2100))
        words = std::to_string(value);
    else
        words = thousands(value, lang);
    if (decimal) words = words + " " + decimal_separator(lang) + " " + std::string(*decimal);
    if (negative) words = std::string(minus(lang)) + " " + words;
    return std::make_pair(words, rest);
}

// `numbers`: large numbers with their scale words, ranges, codes with a leading zero, and the
// Spanish ordinals "1.er" and "3.er".
std::optional<std::string> numbers(sv word, Lang lang) {
    auto [body, end] = split_suffix(word);
    if (body.size() >= 2 && body[0] == '0' && all_digits(body))
        return spell(body, lang) + std::string(end);
    // `is_identifier` is false in the five languages, and Korean and Arabic have their own
    // readings here (other languages).
    if (auto r = range(body, lang)) return *r + std::string(end);
    if (lang == Lang::Es && ends_with(body, "er")) {
        sv n = body.substr(0, body.size() - 2);
        if (ends_with(n, ".")) n.remove_suffix(1);
        if (n == "1") return "primer" + std::string(end);
        if (n == "3") return "tercer" + std::string(end);
    }
    if (auto nw = number_words(word, lang)) return nw->first + std::string(nw->second);
    size_t dash = word.find('-');
    if (dash == sv::npos) return std::nullopt;
    sv head = word.substr(0, dash), tail = word.substr(dash);
    sv after = tail.substr(1);
    if (after.empty()) return std::nullopt;
    size_t len;
    if (!is_alphabetic(first_char(after, len))) return std::nullopt;
    auto nw = number_words(head, lang);
    if (!nw || !nw->second.empty()) return std::nullopt;
    return nw->first + std::string(tail);
}

using Words = std::vector<sv>;
using Span = std::optional<std::pair<std::string, size_t>>;

// `digit_run`: three groups of digits or more (not all years), or two with a leading plus or a
// leading zero, read digit by digit.
Span digit_run(const Words &words, size_t at, Lang lang) {
    auto group = [](sv s) {
        if (s.size() < 1 || s.size() > 8) return false;
        bool digit = false;
        for (char c : s) {
            if (c >= '0' && c <= '9')
                digit = true;
            else if (!(c >= 'A' && c <= 'Z'))
                return false;
        }
        return digit;
    };
    if (at >= words.size()) return std::nullopt;
    bool plus = starts_with(words[at], "+");
    std::vector<sv> bodies;
    sv end;
    for (size_t k = at; k < words.size(); k++) {
        auto [body, suffix] = split_suffix(words[k]);
        if (bodies.empty() && plus) body = body.substr(1);
        if (!group(body)) break;
        bodies.push_back(body);
        if (!suffix.empty()) {
            end = suffix;
            break;
        }
    }
    bool years = true;
    for (sv b : bodies)
        if (!(b.size() == 4 && (b.substr(0, 2) == "19" || b.substr(0, 2) == "20"))) years = false;
    bool long_run = bodies.size() >= 3 && !years;
    bool zero = false;
    for (sv b : bodies)
        if (starts_with(b, "0")) zero = true;
    if (!long_run && !(bodies.size() == 2 && (plus || zero))) return std::nullopt;
    std::vector<std::string> spelled;
    for (sv b : bodies) spelled.push_back(spell(b, lang));
    std::string s = join(spelled, ", ");
    if (plus) s = std::string(special_chars(lang).plus) + " " + s;
    return std::make_pair(s + std::string(end), bodies.size());
}

// `ending_in`: "ending in -1234" read digit by digit. `prev.to_lowercase()` is compared with
// ASCII words: see the top of the file.
Span ending_in(const std::optional<std::string> &prev, const Words &words, size_t at, Lang lang) {
    if (!prev) return std::nullopt;
    if (!(eq_ignore_ascii_case(*prev, "ending") || eq_ignore_ascii_case(*prev, "ends") ||
          eq_ignore_ascii_case(*prev, "ended")))
        return std::nullopt;
    if (at >= words.size() || words[at] != "in") return std::nullopt;
    if (at + 1 >= words.size()) return std::nullopt;
    auto [body, end] = split_suffix(words[at + 1]);
    if (!starts_with(body, "-")) return std::nullopt;
    sv code = body.substr(1);
    bool digit = false;
    for (char c : code) {
        if (c >= '0' && c <= '9')
            digit = true;
        else if (!((c >= 'A' && c <= 'Z') || c == '-'))
            return std::nullopt;
    }
    if (!digit) return std::nullopt;
    return std::make_pair("in " + spell(code, lang) + std::string(end), (size_t)2);
}

// ---------------------------------------------------------------------------------------------
// rewrite/currency.rs

// `split_symbol`: the currency of a symbol that leads or trails `word`, and the amount; in
// Portuguese also the "R$" of the real.
std::optional<std::pair<Cur, sv>> split_symbol(sv word, Lang lang) {
    if (lang == Lang::Pt && starts_with(word, "R$")) return std::make_pair(Cur::Real, word.substr(2));
    // The rupee's "Rs" and the Japanese and Korean units after the amount (other languages).
    if (word.empty()) return std::nullopt;
    size_t len;
    char32_t c = first_char(word, len);
    if (auto cur = currency_from_symbol(c)) return std::make_pair(*cur, word.substr(len));
    c = last_char(word, len);
    if (auto cur = currency_from_symbol(c))
        return std::make_pair(*cur, word.substr(0, word.size() - len));
    return std::nullopt;
}

// `with_name`: `amount` followed by the currency's `name`. Scale words are nouns, so in French,
// Spanish and Portuguese a currency right after one takes a linking "de" ("2 millions de
// dollars"), elided before a vowel in French ("2 millions d'euros").
std::string with_name(const std::string &amount, const char *name, Lang lang) {
    static const char *const fr[] = {"million", "millions", "milliard", "milliards", nullptr};
    static const char *const es[] = {"millón", "millones", nullptr};
    static const char *const pt[] = {"milhão", "milhões", "bilhão", "bilhões", nullptr};
    const char *const *nouns = nullptr;
    if (lang == Lang::Fr) nouns = fr;
    if (lang == Lang::Es) nouns = es;
    if (lang == Lang::Pt) nouns = pt;
    bool noun = false;
    for (const char *const *n = nouns; n && *n; n++)
        if (ends_with(amount, *n)) noun = true;
    if (!noun) return amount + " " + name;
    sv nm(name);
    if (lang == Lang::Fr && !nm.empty() &&
        (std::strchr("aeiou", nm[0]) != nullptr || starts_with(nm, "é")))
        return amount + " d'" + name;
    return amount + " de " + name;
}

// `split_scale`: an English amount with a scale suffix, "3.2m", "3bn".
std::optional<std::pair<sv, const char *>> split_scale(sv amount, Lang lang) {
    if (lang != Lang::En) return std::nullopt;
    static const char *const suffixes[][2] = {
        {"thousand", "thousand"}, {"million", "million"}, {"billion", "billion"},
        {"trillion", "trillion"}, {"bn", "billion"},      {"BN", "billion"},
        {"mn", "million"},        {"tn", "trillion"},     {"k", "thousand"},
        {"K", "thousand"},        {"m", "million"},       {"M", "million"},
        {"b", "billion"},         {"B", "billion"},
    };
    for (const auto &s : suffixes) {
        if (!ends_with(amount, s[0])) continue;
        sv number = amount.substr(0, amount.size() - std::strlen(s[0]));
        if (!number.empty() && is_ascii_digit((unsigned char)number.back()))
            return std::make_pair(number, s[1]);
    }
    return std::nullopt;
}

// `scale_word`: the scale words an amount can be followed by.
bool scale_word(sv word, Lang lang) {
    static const char *const en[] = {"thousand", "million", "billion", "trillion", nullptr};
    static const char *const fr[] = {"mille", "million", "millions", "milliard", "milliards",
                                     nullptr};
    static const char *const de[] = {"Tausend",    "Million",    "Millionen",
                                     "Milliarde",  "Milliarden", nullptr};
    static const char *const es[] = {"mil", "millón", "millones", nullptr};
    static const char *const pt[] = {"mil", "milhão", "milhões", "bilhão", "bilhões", nullptr};
    const char *const *words = de;
    switch (lang) {
    case Lang::En: words = en; break;
    case Lang::Fr: words = fr; break;
    case Lang::De: words = de; break;
    case Lang::Es: words = es; break;
    case Lang::Pt: words = pt; break;
    }
    for (const char *const *w = words; *w; w++)
        if (word == *w) return true;
    return false;
}

// `with_scale`: "2 million dollars" (the Hindi fractions are other languages).
std::optional<std::string> with_scale(sv amount, sv scale, Cur cur, Lang lang) {
    auto nw = number_words(amount, lang);
    if (!nw || !nw->second.empty()) return std::nullopt;
    return with_name(nw->first + " " + std::string(scale), currency_name(cur, lang).second, lang);
}

// `with_cents`: an amount with exactly two decimals read as whole units and cents, in English
// ("1,234.56") and French ("1234,56"); the other three languages read it as a decimal.
std::optional<std::string> with_cents(sv amount, Cur cur, Lang lang) {
    // Whole units grouped by `group`: a first group of up to three digits, then groups of three.
    auto grouped = [](sv whole, char group) {
        auto parts = split(whole, group);
        for (size_t i = 0; i < parts.size(); i++) {
            if (!all_digits(parts[i])) return false;
            if (i == 0 ? parts[i].size() > 3 : parts[i].size() != 3) return false;
        }
        return true;
    };
    sv whole, cents;
    if (lang == Lang::En) {
        size_t p = amount.rfind('.');
        if (p == sv::npos) return std::nullopt;
        whole = amount.substr(0, p), cents = amount.substr(p + 1);
        if (!grouped(whole, ',')) return std::nullopt;
    } else if (lang == Lang::Fr) {
        size_t p = amount.rfind(',');
        if (p == sv::npos) return std::nullopt;
        whole = amount.substr(0, p), cents = amount.substr(p + 1);
        if (!all_digits(whole)) return std::nullopt;
    } else {
        return std::nullopt;
    }
    if (cents.size() != 2 || !all_digits(cents)) return std::nullopt;
    std::string digits;
    for (char c : whole)
        if (c >= '0' && c <= '9') digits += c;
    auto nw = number_words(whole, lang);
    if (!nw) return std::nullopt;
    const std::string &whole_words = nw->first;
    // One unit is singular here even where the whole amount is always plural.
    const char *name =
        digits == "1" ? currency_name(cur, lang).first : currency_name_for(cur, lang, digits);
    std::string units = with_name(whole_words, name, lang);
    if (cents == "00") return units;
    if (cents[0] == '0') cents.remove_prefix(1);
    const char *and_word = lang == Lang::Fr ? "et" : "and";
    const char *cent = lang == Lang::Fr && cur == Cur::Euro ? "centimes" : "cents";
    std::string spoken = std::string(cents) + " " + cent;
    if (whole_words == "0") return spoken;
    return units + " " + and_word + " " + spoken;
}

// `currency`: a number with a currency symbol before or after it, read as `numbers` reads the
// number, followed by the currency's name.
std::optional<std::string> currency(sv word, Lang lang) {
    auto [body, suffix] = split_suffix(word);
    // "-$500" reads as "$-500" does.
    if (starts_with(body, "-")) {
        sv b = body.substr(1);
        size_t len = 0;
        bool symbol = false;
        if (!b.empty() && is_currency_symbol(first_char(b, len))) {
            symbol = true;
        } else if (lang == Lang::Pt && starts_with(b, "R$")) {
            symbol = true;
            len = 2;
        }
        if (symbol) {
            std::string w = std::string(b.substr(0, len)) + "-" + std::string(b.substr(len)) +
                            std::string(suffix);
            return currency(w, lang);
        }
    }
    auto ss = split_symbol(body, lang);
    if (!ss) return std::nullopt;
    auto [cur, amount] = *ss;
    if (auto sc = split_scale(amount, lang)) {
        auto spoken = with_scale(sc->first, sc->second, cur, lang);
        if (!spoken) return std::nullopt;
        return *spoken + std::string(suffix);
    }
    if (cur != Cur::Cent) {
        if (auto spoken = with_cents(amount, cur, lang)) return *spoken + std::string(suffix);
    }
    auto nw = number_words(amount, lang);
    if (!nw) return std::nullopt;
    return with_name(nw->first, currency_name_for(cur, lang, amount), lang) + std::string(suffix);
}

// `scaled`: "$2 million" as "2 million dollars".
Span scaled(const Words &words, size_t at, Lang lang) {
    if (at + 1 >= words.size()) return std::nullopt;
    sv word = words[at];
    auto [scale, suffix] = split_suffix(words[at + 1]);
    auto ss = split_symbol(word, lang);
    if (!ss) return std::nullopt;
    if (lang == Lang::Pt && scale == "bi") scale = ss->second == "1" ? "bilhão" : "bilhões";
    else if (lang == Lang::Pt && scale == "mi") scale = ss->second == "1" ? "milhão" : "milhões";
    if (!scale_word(scale, lang)) return std::nullopt;
    auto spoken = with_scale(ss->second, scale, ss->first, lang);
    if (!spoken) return std::nullopt;
    return std::make_pair(*spoken + std::string(suffix), (size_t)2);
}

// ---------------------------------------------------------------------------------------------
// rewrite/dashed_digits.rs

std::optional<std::string> dashed_digits(sv word, Lang lang) {
    auto [body, suffix] = split_suffix(word);
    size_t seps = 0;
    for (char c : body) {
        if (c == '-' || c == '_')
            seps++;
        else if (!(c >= '0' && c <= '9'))
            return std::nullopt;
    }
    if (seps < 2) return std::nullopt;
    // `groups`: None when a separator is leading, trailing or doubled.
    std::vector<std::pair<sv, char>> groups;
    size_t start = 0;
    for (size_t i = 0; i < body.size(); i++) {
        if (body[i] != '-' && body[i] != '_') continue;
        if (i == start) return std::nullopt;
        groups.push_back({body.substr(start, i - start), body[i]});
        start = i + 1;
    }
    if (start == body.size()) return std::nullopt;
    groups.push_back({body.substr(start), 0});
    // `looks_like_date`, only for a dashed sequence.
    auto day_month = [](sv x, sv y) {
        if (x.size() > 2 || y.size() > 2) return false;
        unsigned a = std::stoul(std::string(x)), b = std::stoul(std::string(y));
        return (a >= 1 && a <= 31 && b >= 1 && b <= 12) || (a >= 1 && a <= 12 && b >= 1 && b <= 31);
    };
    if (body.find('_') == sv::npos && groups.size() == 3) {
        sv a = groups[0].first, b = groups[1].first, c = groups[2].first;
        if ((a.size() == 4 && day_month(b, c)) ||
            ((c.size() == 4 || c.size() == 2) && day_month(a, b)))
            return std::nullopt;
    }
    std::vector<std::string> words;
    for (auto &[g, sep] : groups) {
        if (g.size() >= 4) {
            for (size_t i = 0; i < g.size(); i++) words.push_back(std::string(1, g[i]));
        } else {
            words.push_back(std::string(g));
        }
        if (sep == '_') words.push_back(special_chars(lang).underscore);
    }
    return join(words, " ") + std::string(suffix);
}

// ---------------------------------------------------------------------------------------------
// rewrite/emails.rs

// `speak` of emails.rs: the pieces of `part`, each separator `spoken` has a word for replaced
// by that word.
template <class F>
void speak_separators(sv part, std::vector<std::string> &words, F spoken) {
    size_t start = 0;
    for (size_t i = 0; i < part.size(); i++) {
        if (const char *w = spoken(part[i])) {
            if (start < i) words.push_back(std::string(part.substr(start, i - start)));
            words.push_back(w);
            start = i + 1;
        }
    }
    if (start < part.size()) words.push_back(std::string(part.substr(start)));
}

// `label`: the domain label `s` starts with (ASCII letters, digits and dashes), and the rest.
std::optional<std::pair<sv, sv>> email_label(sv s) {
    size_t n = 0;
    while (n < s.size() && ((unsigned char)s[n] < 0x80 && (is_ascii_alnum(s[n]) || s[n] == '-')))
        n++;
    if (n == 0) return std::nullopt;
    return std::make_pair(s.substr(0, n), s.substr(n));
}

// `letters::names` is None in the five languages, which read the address with their separator
// words rather than spell it (other languages).
std::optional<std::string> emails(sv word, Lang lang) {
    size_t at = word.find('@');
    if (at == sv::npos) return std::nullopt;
    sv user = word.substr(0, at), rest = word.substr(at + 1);
    if (user.empty()) return std::nullopt;
    for (char c : user)
        if (!((unsigned char)c < 0x80 && (is_ascii_alnum(c) || c == '-' || c == '_' || c == '.' ||
                                          c == '+')))
            return std::nullopt;
    auto first = email_label(rest);
    if (!first) return std::nullopt;
    std::vector<sv> labels{first->first};
    rest = first->second;
    while (starts_with(rest, ".")) {
        auto l = email_label(rest.substr(1));
        if (!l) break;
        labels.push_back(l->first);
        rest = l->second;
    }
    if (!is_suffix(rest)) return std::nullopt;
    if (labels.size() < 2) return std::nullopt;
    sv suffix = rest;
    sv tld = labels.back();
    const SpecialChars &sc = special_chars(lang);
    std::vector<std::string> words;
    speak_separators(user, words, [&sc](char c) -> const char * {
        switch (c) {
        case '-': return sc.dash;
        case '.': return sc.dot;
        case '+': return sc.plus;
        case '_': return sc.underscore;
        default: return nullptr;
        }
    });
    words.push_back(sc.at);
    for (size_t i = 0; i + 1 < labels.size(); i++) {
        if (i > 0) words.push_back(sc.dot);
        speak_separators(labels[i], words,
                         [&sc](char c) -> const char * { return c == '-' ? sc.dash : nullptr; });
    }
    words.push_back(sc.dot);
    return join(words, " ") + " " + spell_short(tld) + std::string(suffix);
}

// ---------------------------------------------------------------------------------------------
// rewrite/urls.rs

// `run`: the run of chars `s` starts with that `keep` accepts, and the rest; None when empty.
template <class F>
std::optional<std::pair<sv, sv>> run(sv s, F keep) {
    size_t i = 0;
    while (i < s.size()) {
        size_t k = i;
        if (!keep(next_char(s, k))) break;
        i = k;
    }
    if (i == 0) return std::nullopt;
    return std::make_pair(s.substr(0, i), s.substr(i));
}

// `speak` of urls.rs: dashes and slashes spoken, each ASCII digit a word of its own, and
// two-letter words spelled out.
void speak_url(sv part, const SpecialChars &sc, std::vector<std::string> &words) {
    size_t start = 0;
    for (size_t i = 0; i < part.size(); i++) {
        char c = part[i];
        std::string word;
        if (c == '-')
            word = sc.dash;
        else if (c == '/')
            word = sc.slash;
        else if (c >= '0' && c <= '9')
            word = std::string(1, c);
        else
            continue;
        if (start < i) words.push_back(spell_short(part.substr(start, i - start)));
        words.push_back(word);
        start = i + 1;
    }
    if (start < part.size()) words.push_back(spell_short(part.substr(start)));
}

std::optional<std::string> urls(sv word, Lang lang) {
    const SpecialChars &sc = special_chars(lang);
    std::vector<std::string> words;
    sv rest = word;
    if (starts_with(word, "https://")) {
        words.push_back("H-T-T-P-S");
        rest = word.substr(8);
    } else if (starts_with(word, "http://")) {
        words.push_back("H-T-T-P");
        rest = word.substr(7);
    }
    bool schemed = !words.empty();
    if (schemed) {
        words.push_back(sc.colon);
        words.push_back(sc.slash);
        words.push_back(sc.slash);
    }
    auto label_char = [](char32_t c) { return is_alphanumeric(c) || c == '-'; };
    auto first = run(rest, label_char);
    if (!first) return std::nullopt;
    std::vector<sv> labels{first->first};
    rest = first->second;
    while (starts_with(rest, ".")) {
        auto l = run(rest.substr(1), label_char);
        if (!l) break;
        labels.push_back(l->first);
        rest = l->second;
    }
    std::optional<sv> path;
    if (auto p = run(rest, [](char32_t c) { return is_alphanumeric(c) || c == '-' || c == '/'; })) {
        path = p->first;
        rest = p->second;
    }
    if (!is_suffix(rest)) return std::nullopt;
    sv suffix = rest;
    sv tld = labels.back();
    if (labels.size() < 2 || !is_tld(tld)) return std::nullopt;
    // A TLD's chars are ASCII or lowercase letters from kUpperToAscii here.
    bool upper = false, lower = false;
    size_t i = 0;
    while (i < tld.size()) {
        char32_t c = next_char(tld, i);
        if (is_ascii_upper(c)) upper = true;
        if (is_ascii_lower(c) || upper_to_ascii(c)) lower = true;
    }
    if (upper && lower && !schemed && !eq_ignore_ascii_case(labels[0], "www")) return std::nullopt;
    // `letters::names` is None in the five languages (other languages spell the address).
    for (size_t k = 0; k < labels.size(); k++) {
        if (k > 0) words.push_back(sc.dot);
        speak_url(labels[k], sc, words);
    }
    if (path) speak_url(*path, sc, words);
    return join(words, " ") + std::string(suffix);
}

// ---------------------------------------------------------------------------------------------
// rewrite/abbreviations.rs and rewrite/elongations.rs (English only)

// abbreviations.rs EN.
const char *const kAbbreviationsEn[][2] = {
    {"Lt", "Lieutenant"},       {"Lt.", "Lieutenant"},        {"Col.", "Colonel"},
    {"Sgt.", "Sergeant"},       {"Sgt", "Sergeant"},          {"Capt.", "Captain"},
    {"Cpl.", "Corporal"},       {"Gen.", "General"},          {"Adm.", "Admiral"},
    {"Sen.", "Senator"},        {"Sens.", "Senators"},        {"Rep.", "Representative"},
    {"Reps.", "Representatives"}, {"Gov.", "Governor"},       {"Pres.", "President"},
    {"Det.", "Detective"},      {"Insp.", "Inspector"},       {"Supt.", "Superintendent"},
    {"Ft.", "Fort"},            {"Mt.", "Mount"},             {"Jan.", "January"},
    {"Feb.", "February"},       {"Mar.", "March"},            {"Apr.", "April"},
    {"Jun.", "June"},           {"Jul.", "July"},             {"Aug.", "August"},
    {"Sep.", "September"},      {"Sept.", "September"},       {"Oct.", "October"},
    {"Nov.", "November"},       {"Dec.", "December"},         {"Mon.", "Monday"},
    {"Tue.", "Tuesday"},        {"Tues.", "Tuesday"},         {"Wed.", "Wednesday"},
    {"Thu.", "Thursday"},       {"Thur.", "Thursday"},        {"Thurs.", "Thursday"},
    {"Fri.", "Friday"},         {"Sat.", "Saturday"},         {"Sun.", "Sunday"},
    {"vol.", "volume"},         {"Vol.", "Volume"},           {"ed.", "edition"},
    {"approx.", "approximately"}, {"Approx.", "Approximately"}, {"dept.", "department"},
    {"Dept.", "Department"},    {"vs.", "versus"},            {"w/", "with"},
    {"W/", "With"},             {"w/o", "without"},           {"W/o", "Without"},
};

std::optional<std::string> abbreviations(sv word, Lang lang) {
    if (lang != Lang::En) return std::nullopt;
    auto [body, suffix] = split_suffix(word);
    sv abbreviation = body;
    if (starts_with(suffix, ".")) {
        abbreviation = word.substr(0, body.size() + 1);
        suffix.remove_prefix(1);
    }
    for (const auto &a : kAbbreviationsEn)
        if (abbreviation == a[0]) return std::string(a[1]) + std::string(suffix);
    return std::nullopt;
}

// `ranks`: "Lt Col" as "Lieutenant Colonel".
Span ranks(const Words &words, size_t at, Lang lang) {
    if (lang != Lang::En || at + 1 >= words.size()) return std::nullopt;
    auto [rank, suffix] = split_suffix(words[at + 1]);
    if (words[at] != "Lt" || rank != "Col") return std::nullopt;
    return std::make_pair("Lieutenant Colonel" + std::string(suffix), (size_t)2);
}

// `elongations`: "sooo" as "so". Every char of the word is checked to be an ASCII letter first,
// so its bytes are its chars.
std::optional<std::string> elongations(sv word, Lang lang) {
    if (lang != Lang::En) return std::nullopt;
    auto [body, suffix] = split_suffix(word);
    bool all_upper = true;
    for (char c : body) {
        if (!is_ascii_alpha((unsigned char)c)) return std::nullopt;
        if (!is_ascii_upper((unsigned char)c)) all_upper = false;
    }
    if (all_upper) return std::nullopt;
    auto stretched = [](char c) { return sv("aeiouyhw").find(ascii_lower(c)) != sv::npos; };
    const size_t n = body.size();
    bool any = false;
    for (size_t i = 0; i + 2 < n; i++)
        if (body[i] == body[i + 1] && body[i + 1] == body[i + 2] && stretched(body[i])) any = true;
    if (!any) return std::nullopt;
    std::string out;
    for (size_t i = 0; i < n; i++) {
        const char c = body[i];
        const bool run = i >= 1 && body[i - 1] == c && stretched(c);
        const size_t lo = i >= 2 ? i - 2 : 0, hi = std::min(i + 3, n);
        bool long_run = false;
        for (size_t k = lo; k + 3 <= hi; k++)
            if (body[k] == c && body[k + 1] == c && body[k + 2] == c) long_run = true;
        if (!(run && long_run)) out += c;
    }
    return out + std::string(suffix);
}

// ---------------------------------------------------------------------------------------------
// rewrite.rs: the rules and the word loop.

// `rewrite_word` and `claim` with the default rules, in the order of RULES: numbers, currency,
// dashed-digits, codes (which declines every word of the five languages), emails, urls,
// abbreviations, elongations, local-dates (which declines them as well). The dotted
// abbreviations `claim` declines first, and the words Japanese and Korean read inside, are other
// languages.
std::optional<std::string> rewrite_word(sv word, Lang lang) {
    if (auto r = numbers(word, lang)) return r;
    if (auto r = currency(word, lang)) return r;
    if (auto r = dashed_digits(word, lang)) return r;
    if (auto r = emails(word, lang)) return r;
    if (auto r = urls(word, lang)) return r;
    if (auto r = abbreviations(word, lang)) return r;
    if (auto r = elongations(word, lang)) return r;
    return std::nullopt;
}

// ---------------------------------------------------------------------------------------------
// preprocess.rs: StringAppender.

constexpr char32_t kNone = 0xFFFFFFFF;  // an absent char (end of input, no previous char)

struct Appender {
    u32vec buf;

    bool keeps(char32_t last) const {
        switch (last) {
        case '"': case '\'': case '@': case '+': case '%': case '#': case '&':
            return true;
        case '$':
            return buf.size() >= 2 && is_ascii_digit(buf[buf.size() - 2]);
        default:
            return false;
        }
    }

    void push(char32_t c) {
        if (c == '.' || c == ',') {
            while (!buf.empty() && (is_whitespace(buf.back()) ||
                                    (is_ascii_punct(buf.back()) && !keeps(buf.back()))))
                buf.pop_back();
        }
        buf.push_back(c);
    }

    void push_str(sv s) {
        size_t i = 0;
        while (i < s.size()) push(next_char(s, i));
    }

    bool last_is_whitespace() const { return !buf.empty() && is_whitespace(buf.back()); }

    void push_whitespace() {
        if (!last_is_whitespace() && !buf.empty()) push(' ');
    }

    void pop_whitespace() {
        while (last_is_whitespace()) buf.pop_back();
    }

    void push_spoken(sv word) {
        push_whitespace();
        push_str(word);
        push_whitespace();
    }

    // Whether the text, its trailing whitespace aside, ends with a "1" that is a number of its
    // own (not the end of "21" or "1.1"): "1°" is one degree.
    bool ends_with_one() const {
        size_t len = 0;
        for (size_t k = buf.size(); k-- > 0;) {
            if (!is_whitespace(buf[k])) {
                len = k + 1;
                break;
            }
        }
        if (len == 0 || buf[len - 1] != '1') return false;
        if (len >= 2) {
            char32_t p = buf[len - 2];
            if (is_ascii_digit(p) || p == '.' || p == ',') return false;
        }
        return true;
    }

    bool ends_with_n() const {
        size_t n = buf.size();
        if (n > 0 && buf[n - 1] == '.') n--;
        if (n == 0 || (buf[n - 1] != 'n' && buf[n - 1] != 'N')) return false;
        return !(n >= 2 && is_alphanumeric(buf[n - 2]));
    }

    bool ends_with_spaced_digit() const {
        if (!last_is_whitespace()) return false;
        for (size_t k = buf.size(); k-- > 0;)
            if (!is_whitespace(buf[k])) return is_ascii_digit(buf[k]);
        return false;
    }

    // `thousands_lead`: how many digits (one to three, not starting with zero) the number the
    // text ends with has, when it is a word of its own that does not follow another number.
    std::optional<size_t> thousands_lead() const {
        size_t n = 0;
        while (n < buf.size() && is_ascii_digit(buf[buf.size() - 1 - n])) n++;
        const size_t before = buf.size() - n;
        if (n < 1 || n > 3 || buf[before] == '0') return std::nullopt;
        if (before > 0) {
            char32_t l = buf[before - 1];
            if (is_alphanumeric(l) || l == ',' || l == '.' || l == '+') return std::nullopt;
        }
        for (size_t k = before; k-- > 0;) {
            if (is_whitespace(buf[k])) continue;
            if (is_ascii_digit(buf[k])) return std::nullopt;
            break;
        }
        return n;
    }

    bool ends_with_plain_number() const {
        bool any = false;
        for (size_t k = buf.size(); k-- > 0;) {
            if (is_whitespace(buf[k])) break;
            if (!is_ascii_digit(buf[k])) return false;
            any = true;
        }
        return any;
    }

    std::string into_string() {
        pop_whitespace();
        return encode(buf);
    }
};

// preprocess.rs `thousands_groups`: how many groups of exactly three digits, each but the first
// after a whitespace, the 64 chars of `in` from `from` on start with; 0 when more digits follow
// one of them.
size_t thousands_groups(const u32vec &in, size_t from) {
    const size_t m = std::min(in.size() - from, (size_t)64);
    size_t n = 0, i = 0;
    for (;;) {
        size_t d = 0;
        while (i + d < m && is_ascii_digit(in[from + i + d])) d++;
        if (d == 0) return n;
        if (d != 3) return 0;
        n++;
        i += 3;
        if (!(i < m && is_whitespace(in[from + i]))) return n;
        i += 1;
    }
}

// ---------------------------------------------------------------------------------------------
// preprocess.rs: spell_symbols and its helpers.

// `split_slash`: `word` with each slash a space, when every part is a word of two letters or
// more and not a unit.
std::optional<std::string> split_slash(sv word) {
    sv body = word;
    while (!body.empty() && is_ascii_punct((unsigned char)body.back()) && body.back() != '/')
        body.remove_suffix(1);
    auto parts = split(body, '/');
    if (parts.size() <= 1) return std::nullopt;
    for (sv p : parts) {
        if (char_count(p) < 2) return std::nullopt;
        size_t i = 0;
        while (i < p.size())
            if (!is_alphabetic(next_char(p, i))) return std::nullopt;
        for (const char *u : kSlashUnits)
            if (p == u) return std::nullopt;
    }
    std::string out;
    for (size_t k = 0; k < parts.size(); k++) {
        if (k) out += ' ';
        out += parts[k];
    }
    return out + std::string(word.substr(body.size()));
}

std::string rewrite_each(sv text, Lang lang) {
    std::vector<std::string> out;
    for (sv w : split(text, ' ')) {
        auto r = rewrite_word(w, lang);
        out.push_back(r ? *r : std::string(w));
    }
    return join(out, " ");
}

// `spell_symbols`: the `@` and `+` of a word no rule claimed spelled out, and the pieces given
// their own turn at the rules; a slash between words read as a pause.
std::string spell_symbols(sv word, Lang lang) {
    if (auto text = split_slash(word)) return rewrite_each(*text, lang);
    if (word.find('@') == sv::npos && word.find('+') == sv::npos) return std::string(word);
    const SpecialChars &sc = special_chars(lang);
    Appender res;
    size_t i = 0;
    while (i < word.size()) {
        char32_t c = next_char(word, i);
        if (c == '@')
            res.push_spoken(sc.at);
        else if (c == '+')
            res.push_spoken(sc.plus);
        else
            res.push(c);
    }
    std::string text = res.into_string();
    return rewrite_each(text, lang);
}

// rewrite.rs `rewrite_text`. `numbered` is false in the five languages, and of the spans only
// currency::scaled, numbers::digit_run, numbers::ending_in and abbreviations::ranks can claim
// their words (unit_after, the Hindi, local-date and Japanese spans are other languages).
std::string rewrite_text(sv text, Lang lang) {
    Words words = split(text, ' ');
    std::vector<std::string> out;
    out.reserve(words.size());
    size_t i = 0;
    while (i < words.size()) {
        std::optional<std::string> prev;
        if (!out.empty()) prev = out.back();
        Span span = scaled(words, i, lang);
        if (!span) span = digit_run(words, i, lang);
        if (!span) span = ending_in(prev, words, i, lang);
        if (!span) span = ranks(words, i, lang);
        if (span) {
            out.push_back(span->first);
            i += span->second;
            continue;
        }
        auto r = rewrite_word(words[i], lang);
        out.push_back(r ? *r : spell_symbols(words[i], lang));
        i++;
    }
    return join(out, " ");
}

// preprocess.rs `strip_closing_quote`.
std::string strip_closing_quote(sv text) {
    while (!text.empty() && text.back() == '"') text.remove_suffix(1);
    if (!text.empty() && text.back() == '\'') {
        sv rest = text.substr(0, text.size() - 1);
        if (!rest.empty() && rest.back() != 0 && std::strchr(".!?,;", rest.back()) != nullptr)
            return std::string(rest);
    }
    return std::string(text);
}

}  // namespace

bool parse_lang(const std::string &code, Lang &out) {
    for (Lang l : {Lang::De, Lang::En, Lang::Fr, Lang::Es, Lang::Pt}) {
        if (code == lang_code(l)) {
            out = l;
            return true;
        }
    }
    return false;
}

const char *lang_code(Lang lang) {
    switch (lang) {
    case Lang::De: return "de";
    case Lang::En: return "en";
    case Lang::Fr: return "fr";
    case Lang::Es: return "es";
    case Lang::Pt: return "pt";
    }
    return "";
}

// preprocess.rs `normalize_text(input, lang, Rules::DEFAULT)`: the character pass, then the word
// rules, then the closing quote. The arms are in the order of the Rust `match`; those only other
// languages take are left out where they stand (the Korean minus and `=`, the minus sign `−`, the
// Hindi `|`, `&` and `#` spelled out, the Japanese `~`, the Finnish `:`, the Finnish, Swedish,
// Norwegian and Polish thousands, and the Japanese character spacing at the end).
std::string normalize_text(const std::string &utf8_text, Lang lang) {
    const u32vec in = decode_lossy(utf8_text);
    const size_t n = in.size();
    auto at = [&](size_t k) { return k < n ? in[k] : kNone; };
    Appender res;
    char32_t prev = kNone;
    // Where the digits of a French number joined across a thousands space end, so that a further
    // group joins too: "1 000 000".
    size_t grouped = 0;
    size_t i = 0;
    while (i < n) {
        const char32_t c = in[i++];
        const char32_t peek = at(i);
        if (is_double_quote(c)) {
            res.push('"');
        } else if (is_single_quote(c)) {
            res.push('\'');
        } else if (c == U'‐' || c == U'‑' || c == U'‒' || c == U'―') {
            res.push('-');
        } else if (c == U'★' || c == U'☆') {
            size_t full = c == U'★', empty = c == U'☆';
            while (at(i) == U'★' || at(i) == U'☆') {
                full += at(i) == U'★';
                empty += at(i) == U'☆';
                i++;
            }
            bool half = at(i) == U'½';
            if (half) i++;
            std::string count = std::to_string(full);
            if (half) count += lang == Lang::En ? ".5" : ",5";
            std::optional<size_t> of;
            if (empty > 0) of = full + empty + half;
            res.push_spoken(stars(lang, count, of));
        } else if ((c == U'°' || c == U'º') && res.ends_with_n()) {
            if (!res.buf.empty() && res.buf.back() == '.') res.buf.pop_back();
            bool capital = false;
            if (!res.buf.empty()) {
                capital = res.buf.back() == 'N';
                res.buf.pop_back();
            }
            std::string word = number_sign(lang);
            if (capital) word[0] = ascii_upper(word[0]);  // an ASCII letter in the five
            res.push_spoken(word);
        } else if (c == U'°' || c == U'℃' || c == U'℉') {
            res.push_spoken(degrees(lang, res.ends_with_one()));
            const char *scale = nullptr;
            if (c == U'℃' || (c == U'°' && (peek == 'C' || peek == U'م')))
                scale = kCelsius;
            else if (c == U'℉' || (c == U'°' && (peek == 'F' || peek == U'ف')))
                scale = kFahrenheit;
            char32_t after = at(c == U'°' ? i + 1 : i);
            if (scale && !(after != kNone && is_ascii_alnum(after))) {
                if (c == U'°') i++;
                res.push_str(scale);
            }
        } else if (auto d = native_digit(c)) {
            res.push(*d);
        } else if (c == U'٫') {
            res.push('.');
        } else if (c == U'٬') {
            res.push(',');
        } else if (c == U'٪') {
            res.push('%');
        } else if (c == 0x200E || c == 0x200F || c == 0x061C || (c >= 0x202A && c <= 0x202E) ||
                   (c >= 0x2066 && c <= 0x2069) || c == 0xFEFF) {
            // Bidirectional and byte-order marks say nothing aloud. The minus sign U+2212 is
            // only folded in the languages the serving stack does not read, so not here.
        } else if (auto f = fullwidth(c)) {
            res.push(*f);
        } else if (auto u = unaccented(c)) {
            res.push(*u);
        } else if (auto s = subscript(c)) {
            res.push(*s);
        } else if (auto s0 = superscript(c)) {
            std::string num(1, (char)*s0);
            while (auto d2 = superscript(at(i))) {
                num += (char)*d2;
                i++;
            }
            if (prev != kNone && (is_alphanumeric(prev) || prev == ')'))
                res.push_spoken(power(lang, num));
            else
                res.push_str(num);
        } else if (auto g = greek(lang, c)) {
            res.push_spoken(*g);
        } else if (auto sym = symbol(lang, c)) {
            res.push_spoken(*sym);
        } else if (c == U'±') {
            res.push_spoken(plus_minus(lang));
        } else if (c == U'❤' || c == U'♥') {
            if (at(i) == 0xFE0F) i++;
            res.push_spoken(love(lang));
        } else if (c == '~' && is_ascii_digit(peek)) {
            res.push_spoken(about(lang));
        } else if (c == '*' && (prev == kNone || is_whitespace(prev)) && is_ascii_digit(peek)) {
            res.push_spoken(star(lang));
        } else if (c == U'–' && res.ends_with_plain_number() && is_ascii_digit(peek)) {
            res.push('-');
        } else if (c == U'–' || c == '*' || c == U'—' || c == '[' || c == ']' || c == '{' ||
                   c == '}') {
            res.push_whitespace();
        } else if (c == U'•' || c == U'‣' || c == U'◦' || c == U'·' || c == U'→' || c == U'←' ||
                   c == U'↑' || c == U'↓' || c == U'➡' || c == U'➜') {
            res.push_whitespace();
        } else if (is_currency_symbol(c) && res.ends_with_spaced_digit() && !is_ascii_digit(peek)) {
            // "250 €": the symbol joins the number before it.
            res.pop_whitespace();
            res.push(c);
        } else if (is_currency_symbol(c) && !(prev != kNone && is_ascii_alpha(prev)) &&
                   peek != kNone && is_whitespace(peek) && is_ascii_digit(at(i + 1)) && [&] {
                       // `spaced_amount_follows`: the digits do not run into a dash.
                       size_t k = i + 1;
                       while (k < n && is_ascii_digit(in[k])) k++;
                       return at(k) != '-';
                   }()) {
            // "€ 5,50": the symbol joins the number after it.
            res.push(c);
            i++;
        } else if (lang == Lang::Fr && is_whitespace(c) &&
                   (res.buf.size() == grouped || [&] {
                       auto lead = res.thousands_lead();
                       return lead && (*lead < 3 || thousands_groups(in, i) == 1);
                   }()) &&
                   thousands_groups(in, i) > 0) {
            // "40 000": French groups thousands with a space, which goes, so that the numbers
            // rule reads one number.
            grouped = res.buf.size() + 3;
        } else if (lang == Lang::Pt && is_whitespace(c) && res.buf.size() >= 2 &&
                   res.buf[res.buf.size() - 2] == 'R' && res.buf.back() == '$' &&
                   is_ascii_digit(peek) && [&] {
                       size_t k = i;
                       while (k < n && is_ascii_digit(in[k])) k++;
                       return at(k) != '-';
                   }()) {
            // "R$ 40": the space after the real's sign goes.
        } else if (c == U'…') {
            res.push('.');
        } else if (c == '=') {
            res.push_spoken(special_chars(lang).equals);
        } else if (c == ':' && prev != kNone && !is_whitespace(prev) && peek != kNone &&
                   !is_whitespace(peek)) {
            res.push(':');
        } else if (c == ';' || c == ':' || c == '(' || c == ')') {
            res.pop_whitespace();
            res.push(',');
            res.push_whitespace();
        } else if (is_emoji(c) || is_control(c) || is_whitespace(c)) {
            res.push_whitespace();
        } else {
            res.push(c);
        }
        prev = c;
    }
    const std::string text = res.into_string();
    return strip_closing_quote(rewrite_text(text, lang));
}

#include "unicode_upper.inc"

bool uni_is_whitespace(char32_t c) { return is_whitespace(c); }
bool uni_is_alphanumeric(char32_t c) { return is_alphanumeric(c); }
std::u32string uni_to_upper(char32_t c) {
    size_t lo = 0, hi = sizeof(kUpper) / sizeof(kUpper[0]);
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (kUpper[mid].c < (uint32_t)c) lo = mid + 1;
        else if (kUpper[mid].c > (uint32_t)c) hi = mid;
        else { std::u32string o; for (int k = 0; k < kUpper[mid].n; k++) o += (char32_t)kUpper[mid].u[k]; return o; }
    }
    return std::u32string(1, c);
}

}  // namespace p40
