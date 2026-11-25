fn ranges(f: impl Fn(char) -> bool) -> Vec<(u32, u32)> {
    let mut v: Vec<(u32, u32)> = vec![];
    for u in 0..=0x10FFFFu32 {
        let Some(c) = char::from_u32(u) else { continue };
        if f(c) {
            if let Some(last) = v.last_mut() { if last.1 + 1 == u { last.1 = u; continue; } }
            // surrogate gap: treat 0xD7FF -> 0xE000 as not contiguous (fine)
            v.push((u, u));
        }
    }
    v
}
fn dump(name: &str, v: &[(u32, u32)]) {
    println!("// {name}: {} ranges", v.len());
    print!("static const uint32_t {name}[][2] = {{");
    for (i, (a, b)) in v.iter().enumerate() {
        if i % 6 == 0 { print!("\n   "); }
        print!(" {{0x{:X}, 0x{:X}}},", a, b);
    }
    println!("\n}};");
}
fn main() {
    dump("kAlphabetic", &ranges(|c| c.is_alphabetic()));
    dump("kNumeric", &ranges(|c| c.is_numeric()));
    dump("kWhitespace", &ranges(|c| c.is_whitespace()));
    dump("kControl", &ranges(|c| c.is_control()));
    // non-ASCII chars whose full uppercase mapping is all ASCII
    for u in 0x80..=0x10FFFFu32 {
        let Some(c) = char::from_u32(u) else { continue };
        let up: String = c.to_uppercase().collect();
        if up.is_ascii() { println!("UP 0x{:X} {} lower={} upper={} alnum={}", u, up, c.is_lowercase(), c.is_uppercase(), c.is_alphanumeric()); }
    }
    // non-ASCII chars whose lowercase is all ASCII
    for u in 0x80..=0x10FFFFu32 {
        let Some(c) = char::from_u32(u) else { continue };
        let lo: String = c.to_lowercase().collect();
        if lo.is_ascii() { println!("LO 0x{:X} {}", u, lo); }
    }
}
