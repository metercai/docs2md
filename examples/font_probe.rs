//! Probe: print the positioned text runs of one page with their **font names**,
//! so inline math (a run of TeX math-font glyphs inside a prose line) can be
//! located from the text layer alone.
//!
//! Usage:
//!   cargo run --release --example font_probe -- <file.pdf> [page0]

use std::collections::HashSet;

use pdf_inspector::extractor::extract_text_with_positions_mem_pages;
use pdf_inspector::types::ItemType;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: font_probe <file.pdf> [page0]");
    let page0: u32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let bytes = std::fs::read(&path).expect("read pdf");
    let page_set = HashSet::from([page0 + 1]);
    let items = extract_text_with_positions_mem_pages(&bytes, Some(&page_set)).expect("extract");
    let mut rows: Vec<_> = items
        .iter()
        .filter(|it| matches!(it.item_type, ItemType::Text) && !it.text.trim().is_empty())
        .collect();
    rows.sort_by(|a, b| b.y.total_cmp(&a.y).then_with(|| a.x.total_cmp(&b.x)));
    let mut last_y = f32::NAN;
    for it in rows {
        if !(last_y - it.y).abs().lt(&1.0) {
            println!("--- y={:.1}", it.y);
            last_y = it.y;
        }
        println!(
            "  x={:6.1} w={:5.1} sz={:4.1} rot={:5.1} {:28} {:?}",
            it.x,
            it.width,
            it.font_size,
            it.rotation,
            it.font,
            it.text
        );
    }
}
