// Reference dumps from the ptts library, for checking the C++ engine.
// `reftool chunks <tokenizer.json> [lang]`: for each stdin line, print one JSON line with the
// normalized text (in `lang`, default de) and its chunks (text, tokens, frames_after_eos,
// frame_budget).
// `reftool tok <tokenizer.json>`: for each stdin line, print the token ids of the raw line.
use ptts::Tokenizer as _;
use std::io::BufRead;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).expect("mode");
    let tok = ptts::tok::Tok::open(std::path::Path::new(args.get(2).expect("tokenizer.json"))).unwrap();
    let lang = args.get(3).map_or("de", String::as_str);
    let norm = ptts::preprocess::Normalize::for_lang(lang.parse().unwrap());
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        match mode.as_str() {
            "tok" => {
                let ids = tok.encode(&line).unwrap();
                println!("{}", serde_json::json!({"text": line, "ids": ids}));
            }
            "chunks" => {
                let normalized = norm.apply(&line).to_string();
                let out = match ptts::plan::chunks(&tok, &line, norm, 50, 12.5) {
                    Ok(ch) => serde_json::json!({"text": line, "normalized": normalized,
                        "chunks": ch.iter().map(|c| serde_json::json!({"text": c.text, "tokens": c.tokens,
                            "frames_after_eos": c.frames_after_eos, "frame_budget": c.frame_budget})).collect::<Vec<_>>()}),
                    Err(e) => serde_json::json!({"text": line, "normalized": normalized, "error": e.to_string()}),
                };
                println!("{}", out);
            }
            _ => panic!("unknown mode"),
        }
    }
}
