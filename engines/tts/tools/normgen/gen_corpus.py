"""Write the normalization corpora, one per language: tests/data/norm_corpus.txt (German: the
hand-written lines of hand.txt, then 520 generated ones) and tests/data/norm_corpus_<lang>.txt for en,
fr, es and pt (hand_<lang>.txt, then 640 generated ones). The generated lines are numbers,
currencies, dates, times, units, symbols, addresses and mixed fragments, from a fixed seed per
language."""
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
rng = random.Random(20261124)
hand = open(os.path.join(HERE, "hand.txt"), encoding="utf-8").read().split("\n")
if hand[-1] == "":
    hand.pop()
frags = [
    "1234",
    "1.000",
    "1.000.000",
    "2,5",
    "-3",
    "007",
    "0",
    "05",
    "12",
    "999",
    "1999",
    "2024",
    "12345678",
    "1234567890123",
    "8-10",
    "2024-25",
    "1990-2000",
    "555-123-4567",
    "12_34_56",
    "2024-05-12",
    "3-1",
    "+49",
    "030",
    "12",
    "345",
    "$5",
    "5€",
    "€",
    "$",
    "£",
    "¥",
    "¢",
    "₹",
    "₩",
    "Millionen",
    "Tausend",
    "Milliarden",
    "Euro",
    "a@b.de",
    "info@x.com",
    "www.test.de",
    "https://a.b/c",
    "http://x.org",
    "foo.bar",
    "Dr.",
    "z.B.",
    "ca.",
    '"',
    "“",
    "”",
    "„",
    "‚",
    "‘",
    "’",
    "«",
    "»",
    "‹",
    "›",
    "'",
    "`",
    "´",
    "°",
    "°C",
    "°F",
    "℃",
    "℉",
    "n°",
    "º",
    "²",
    "³",
    "⁻",
    "⁴",
    "₂",
    "₀",
    "ⁿ",
    "α",
    "β",
    "π",
    "Ω",
    "Σ",
    "ς",
    "×",
    "÷",
    "≤",
    "≥",
    "≠",
    "≈",
    "√",
    "∞",
    "∑",
    "‰",
    "±",
    "★",
    "☆",
    "½",
    "❤",
    "♥",
    "️",
    "~",
    "*",
    "–",
    "—",
    "-",
    "‐",
    "•",
    "→",
    "·",
    "[",
    "]",
    "{",
    "}",
    "…",
    "...",
    ".",
    ",",
    ";",
    ":",
    "(",
    ")",
    "!",
    "?",
    "=",
    "+",
    "&",
    "#",
    "%",
    "/",
    "_",
    "|",
    "@",
    "😀",
    "👍",
    "🎉",
    "‍",
    "️",
    "🇩🇪",
    "⭐",
    "é",
    "ā",
    "ś",
    "ł",
    "ß",
    "ü",
    "ö",
    "ä",
    "Ä",
    "ẞ",
    "ı",
    "ﬁ",
    "ì",
    "ò",
    "Ａ",
    "ｚ",
    "１",
    "９",
    "＄",
    "＠",
    "＋",
    "＝",
    "！",
    "，",
    "٣",
    "۴",
    "५",
    "٫",
    "٬",
    "٪",
    "‎",
    "‏",
    "‪",
    "‬",
    "⁦",
    "﻿",
    "−",
    "\t",
    " ",
    "　",
    " ",
    "  ",
    "Hallo",
    "Welt",
    "und",
    "oder",
    "und/oder",
    "km/h",
    "C++",
    "Bürger",
    "innen",
    "Uhr",
    "Grad",
    "Stern",
    "Preis",
    "Das",
    "ist",
    "ein",
    "Test",
    "Haus",
    "Nummer",
    "N",
    "n",
    "x",
    "m",
    "ending",
    "in",
    "-1234",
    "in",
    "ABC",
    "DE",
]
seps = [" ", " ", " ", "", "", ", ", ". ", " - "]
lines = []
for _ in range(400):
    k = rng.randint(1, 9)
    s = ""
    for j in range(k):
        s += rng.choice(frags)
        if j + 1 < k:
            s += rng.choice(seps)
    lines.append(s)
# Numbers with random grouping/decimals/signs, in a sentence.
for _ in range(120):
    n = rng.randint(0, 10 ** rng.randint(1, 13))
    s = str(n)
    r = rng.random()
    if r < 0.3:
        s = f"{n:,}".replace(",", ".")
    elif r < 0.5:
        s = f"{n:,}".replace(",", ".") + "," + str(rng.randint(0, 99)).zfill(2)
    elif r < 0.6:
        s = "-" + s
    elif r < 0.7:
        s = (
            s + rng.choice(["€", " €", "$"])
            if rng.random() < 0.5
            else rng.choice(["$", "€", "€ ", "£"]) + s
        )
    lines.append(
        rng.choice(["", "Es sind ", "Das kostet ", "Etwa "])
        + s
        + rng.choice(["", ".", "!", ",", "?", " Euro.", " Millionen."])
    )
out = [""] + hand + lines
open(
    os.path.join(HERE, "..", "..", "tests", "data", "norm_corpus.txt"), "w", encoding="utf-8"
).write("\n".join(out) + "\n")
print("de", len(out))


# The other four languages: the symbol fragments above, the language's own words, and numbers
# written the way the language writes them.
SYMBOLS = frags[: frags.index("Hallo")]
NBSP, NNBSP = " ", " "
WORDS = {
    "en": [
        "Hello", "world", "and", "or", "and/or", "km/h", "C++", "number", "No.", "n", "N",
        "degrees", "star", "price", "The", "is", "a", "test", "ending", "ends", "ended", "in",
        "-1234", "-AB12", "Lt", "Lt.", "Col", "Col.", "Sgt.", "Mar.", "Dec.", "Sun.", "vs.",
        "approx.", "w/", "w/o", "sooo", "Hiii", "WWW", "Ahhh", "thousand", "million", "billion",
        "trillion", "bn", "k", "m", "M", "dollars", "cents", "PM", "am", "1st", "2nd", "3rd",
        "21st", "4th", "%", "mph", "lbs", "ft", "kg", "mg/kg", "info@example.com",
        "j.doe+tag@example.org", "www.example.com", "https://example.org/a-b/c1",
        "example.co.uk", "Example.Com", "it.Now", "e.g.", "i.e.", "+1", "+44", "020", "7946",
        "0958", "555", "0123", "ABC", "US", "UK", "$1.50", "$1,234.56", "£3.2m", "€3bn", "$5k",
        "1.5¢", "90°", "1°", "21°C", "-40°F", "n°", "N°", "10:30", "3:45pm", "12/25", "2024-05-12",
    ],
    "fr": [
        "Bonjour", "le", "la", "et", "ou", "et/ou", "km/h", "C++", "numéro", "n", "N", "degrés",
        "étoile", "prix", "Le", "est", "un", "test", "mille", "million", "millions", "milliard",
        "milliards", "euros", "centimes", "1er", "2e", "3ème", "XXIe", "%", "kg", "h", "min",
        "contact@example.com", "jean.dupont@example.org", "www.example.fr",
        "https://example.org/fr/aide", "example.com", "+33", "06", "12", "34", "56", "78", "01",
        "75001", "1 000", "40 000", "1 200 000", "12 345,67", "1" + NBSP + "000",
        "42,00" + NBSP + "€", "0,07" + NNBSP + "$", "1" + NNBSP + "200", "3" + NBSP + "000" + NBSP + "000",
        "4,59€", "€1000", "2 € millions", "n°5", "N°", "21°C", "1°", "-5°C", "14:30", "14h30",
        "12/05/2024", "d'euros",
    ],
    "es": [
        "Hola", "el", "la", "y", "o", "y/o", "km/h", "C++", "número", "n", "N", "n.º", "nº",
        "N.º", "grados", "asterisco", "precio", "El", "es", "un", "test", "mil", "millón",
        "millones", "euros", "dólares", "1.er", "3.er", "1er", "3er", "2.º", "1.ª", "%", "kg",
        "soporte@example.com", "ana.garcia@example.org", "www.example.es",
        "https://example.org/es/ayuda", "+34", "912", "345", "678", "91", "1.500", "1.234,56",
        "2.000.000", "3,5", "4,59€", "€ 5,50", "$2", "21°C", "1°", "-5°C", "10:30", "12/05/2024",
    ],
    "pt": [
        "Olá", "o", "a", "e", "ou", "e/ou", "km/h", "C++", "número", "n", "N", "nº", "Nº", "n.º",
        "graus", "asterisco", "preço", "O", "é", "um", "teste", "mil", "milhão", "milhões",
        "bilhão", "bilhões", "bi", "mi", "reais", "R$", "R$5", "R$ 1.234,56", "R$1,5", "-R$",
        "1º", "2ª", "%", "kg", "suporte@example.com", "ana.silva@example.org", "www.example.com.br",
        "https://example.org/pt/ajuda", "+55", "11", "91234", "5678", "1.500", "1.234,56",
        "2.000.000", "3,5", "4,59€", "$2", "21°C", "1°", "-5°C", "10:30", "12/05/2024",
    ],
}
CURRENCY_WORDS = {
    "en": ["", " dollars.", " million.", " thousand", " billion!", " bn", " people."],
    "fr": ["", " euros.", " millions.", " mille", " milliards !", " de personnes."],
    "es": ["", " euros.", " millones.", " mil", " millón", " de personas."],
    "pt": ["", " reais.", " milhões.", " mil", " bilhões", " mi", " bi", " de pessoas."],
}
LEADS = {
    "en": ["", "It is ", "That costs ", "About ", "The total was ", "We raised "],
    "fr": ["", "C'est ", "Ça coûte ", "Environ ", "Le total était de ", "Il a levé "],
    "es": ["", "Son ", "Cuesta ", "Unos ", "El total fue de ", "Recaudó "],
    "pt": ["", "São ", "Custa ", "Cerca de ", "O total foi de ", "Captou "],
}
SEEDS = {"en": 20261125, "fr": 20261126, "es": 20261127, "pt": 20261128}


def grouped(n, sep):
    return f"{n:,}".replace(",", sep)


def number(r, lang):
    """A number written as `lang` writes one: grouped or not, with decimals or not."""
    n = r.randint(0, 10 ** r.randint(1, 13))
    dec = str(r.randint(0, 99)).zfill(r.choice([1, 2, 2, 3]))
    k = r.random()
    if lang == "en":
        if k < 0.3:
            return grouped(n, ",")
        if k < 0.55:
            return grouped(n, ",") + "." + dec
        if k < 0.65:
            return str(n) + "." + dec
        return str(n)
    if lang == "fr":
        sep = r.choice([" ", " ", NBSP, NNBSP])
        if k < 0.35:
            return grouped(n, sep)
        if k < 0.55:
            return grouped(n, sep) + "," + dec
        if k < 0.65:
            return str(n) + "," + dec
        return str(n)
    if k < 0.3:
        return grouped(n, ".")
    if k < 0.55:
        return grouped(n, ".") + "," + dec
    if k < 0.65:
        return str(n) + "," + dec
    return str(n)


def amount(r, lang, s):
    """`s` with a currency symbol before or after it, joined or spaced."""
    symbols = ["$", "€", "£", "¥", "¢", "₹", "₩"] + (["R$", "R$ "] if lang == "pt" else [])
    sym = r.choice(symbols)
    k = r.random()
    if k < 0.4:
        return sym + s
    if k < 0.7:
        return s + sym.strip()
    if k < 0.85:
        return s + r.choice([" ", NBSP, NNBSP]) + sym.strip()
    return r.choice(["-", ""]) + sym.strip() + " " + s


def generated(lang):
    r = random.Random(SEEDS[lang])
    pieces = SYMBOLS + WORDS[lang]
    gen = []
    # Mixed fragments.
    for _ in range(400):
        k = r.randint(1, 9)
        s = ""
        for j in range(k):
            s += r.choice(pieces)
            if j + 1 < k:
                s += r.choice(seps)
        gen.append(s)
    # Numbers and amounts in a sentence.
    for _ in range(160):
        s = number(r, lang)
        k = r.random()
        if k < 0.15:
            s = "-" + s
        elif k < 0.55:
            s = amount(r, lang, s)
        gen.append(r.choice(LEADS[lang]) + s + r.choice(["", ".", "!", ",", "?"] + CURRENCY_WORDS[lang]))
    # Codes, ranges, dates, times, temperatures, percentages and units built from digits.
    for _ in range(80):
        d = [str(r.randint(0, 10 ** r.randint(1, 4))).zfill(r.randint(1, 4)) for _ in range(4)]
        shape = r.choice([
            "{0}-{1}-{2}", "{0}_{1}_{2}", "{0}-{1}", "+{0} {1} {2} {3}", "0{0} {1} {2}",
            "{0} {1} {2} {3}", "{0}:{1}", "{0}/{1}/{2}", "{0}°C", "{0} °F", "{0}%", "{0},{1} %",
            "{0}.{1}%", "~{0}", "*{0}", "{0}–{1}", "{0}×{1}", "{0}²", "{0} km/h", "{0}kg",
            "ending in -{0}{1}", "{0}-{1}-{2}-{3}", "#{0}", "n°{0}", "N° {0}", "{0}e", "{0}.er",
        ])
        gen.append(r.choice(LEADS[lang]) + shape.format(*d) + r.choice(["", ".", ",", "!"]))
    return gen


for lang in ["en", "fr", "es", "pt"]:
    path = os.path.join(HERE, f"hand_{lang}.txt")
    own = open(path, encoding="utf-8").read().split("\n")
    if own[-1] == "":
        own.pop()
    lang_out = [""] + own + generated(lang)
    open(
        os.path.join(HERE, "..", "..", "tests", "data", f"norm_corpus_{lang}.txt"), "w", encoding="utf-8"
    ).write("\n".join(lang_out) + "\n")
    print(lang, len(lang_out))
