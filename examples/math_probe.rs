//! Probe: show what the L0 text-layer formula reader (`src/mathlatex.rs`, the U5
//! item) does to one page — no model, no render.
//!
//! It runs the library's own `rewrite_page`, so what it prints is exactly what
//! `[l0] math_latex = true` produces at release time, and prints one line per
//! rewritten span (`$$…$$` display, `$…$` inline) with the source markdown it
//! replaced.
//!
//! Usage:
//!   cargo run --release --example math_probe -- <file.pdf> [page0] [--dump]
//!
//! `--dump` also prints the page markdown the reader started from.
//!
//! Note: on a page whose text layer is invisible (a scan with an OCR layer) the
//! reader has nothing to read — those pages route to L1 and never reach this
//! code. The math gold suite (`scripts/opb_math_score.py`) is the harness that
//! measures it.

use std::collections::HashMap;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: math_probe <file.pdf> [page0] [--dump]");
    let mut page0: u32 = 0;
    let mut dump = false;
    for a in args {
        match a.as_str() {
            "--dump" => dump = true,
            other => page0 = other.parse().unwrap_or(0),
        }
    }
    let bytes = std::fs::read(&path).expect("read pdf");

    // The visible page box, from pdfium (the same box the math reader uses).
    let page_h = {
        let pdfium = firecrawl_pdfium::Pdfium::load().expect("pdfium");
        let doc = pdfium.load_document(bytes.clone(), None).expect("doc");
        let h = docs2md::render::page_geometry(&doc, page0 as usize)
            .map(|((_, _, _, bh), _)| bh as f64)
            .unwrap_or(0.0);
        h
    };

    // The page markdown as the L0 extractor produces it (the text the reader
    // rewrites; the engine's later heading/table shaping does not touch formulas).
    let l0 = docs2md::l0::extract(&bytes).expect("l0");
    let Some(page) = l0.pages.get(page0 as usize) else {
        eprintln!("no page {page0}");
        return;
    };
    let before = page.markdown.clone();
    let tier = if page.needs_ocr { "needs-ocr" } else { "L0-native" };
    if dump {
        println!("--- markdown before ---\n{before}\n--- end ---");
    }
    if dump {
        println!("--- page height {page_h:.1} pt ---");
    }
    let after = docs2md::mathlatex::rewrite_page(&bytes, page0, &before, page_h);

    // Report every span the reader injected, with the source line it replaced.
    let mut spans: Vec<&str> = Vec::new();
    let mut rest = after.as_str();
    let mut count: HashMap<&str, usize> = HashMap::new();
    while let Some(at) = rest.find('$') {
        rest = &rest[at..];
        let (open, close) = if rest.starts_with("$$") { ("$$", "$$") } else { ("$", "$") };
        let body = &rest[open.len()..];
        let Some(end) = body.find(close) else { break };
        spans.push(&rest[..open.len() + end + close.len()]);
        *count.entry(open).or_default() += 1;
        rest = &body[end + close.len()..];
    }
    println!(
        "page {} ({}): {} display, {} inline span(s)",
        page0 + 1,
        tier,
        count.get("$$").copied().unwrap_or(0),
        count.get("$").copied().unwrap_or(0)
    );
    for s in &spans {
        println!("  {s}");
    }
    if after == before {
        println!("  (page unchanged: no formula the reader could match exactly once)");
    }
}
