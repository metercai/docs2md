//! L0's document-type switch and the vendored `anydoc` front end.
//!
//! Every supported non-PDF format must be recognized from its own bytes
//! (not just the file name), convert to GitHub-Flavored Markdown, and come
//! out of `convert_any` as a single `L0-<format>` page — no rendering, no
//! models, no page routing. A PDF must still take the PDF pipeline, which is
//! what the detect test pins.

use docs2md::config::Config;
use docs2md::l0::{detect_kind, DocKind};
use docs2md::Engine;
use std::path::{Path, PathBuf};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/formats")
        .join(name)
}

/// Convert one fixture through the public entry point and return
/// (tier, markdown).
fn convert(name: &str) -> (String, String) {
    let path = fixture(name);
    let bytes = std::fs::read(&path).expect("fixture readable");
    let mut engine = Engine::new(Config::default()).expect("default engine");
    let result = engine
        .convert_any(&bytes, Some(&path), None)
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(result.pages.len(), 1, "{name}: one page of output");
    let page = &result.pages[0];
    assert_eq!(page.chars, result.markdown.chars().count(), "{name}: chars");
    assert!(page.note.is_none(), "{name}: no quality note");
    (page.tier.clone(), result.markdown)
}

#[test]
fn docx_routes_to_l0_and_keeps_the_table() {
    let (tier, md) = convert("handmade-tables.docx");
    assert_eq!(tier, "L0-docx");
    assert!(md.contains("| Head A |"), "GFM table: {md}");
    assert!(md.contains("after the table"), "body text: {md}");
}

#[test]
fn odt_routes_to_l0_and_keeps_list_structure() {
    let (tier, md) = convert("handmade-lists.odt");
    assert_eq!(tier, "L0-odt");
    assert!(md.contains("- 1 one"), "list item: {md}");
}

#[test]
fn odp_routes_to_l0() {
    let (tier, md) = convert("pres.odp");
    assert_eq!(tier, "L0-odp");
    assert!(!md.trim().is_empty(), "presentation has text");
}

#[test]
fn ods_routes_to_l0() {
    let (tier, md) = convert("handmade-gaps.ods");
    assert_eq!(tier, "L0-ods");
    assert!(md.contains('|'), "spreadsheet becomes a GFM table: {md}");
}

#[test]
fn rtf_routes_to_l0() {
    let (tier, md) = convert("handmade-merge.rtf");
    assert_eq!(tier, "L0-rtf");
    assert!(!md.trim().is_empty());
}

#[test]
fn epub_routes_to_l0_and_keeps_headings() {
    let (tier, md) = convert("handmade-features.epub");
    assert_eq!(tier, "L0-epub");
    assert!(md.contains("# Feature Book"), "chapter heading: {md}");
    assert!(md.contains("**Inline-styled bold paragraph.**"), "runs: {md}");
}

#[test]
fn csv_routes_to_l0_as_a_table() {
    let (tier, md) = convert("handmade-semicolon.csv");
    assert_eq!(tier, "L0-csv");
    assert!(md.contains("| a | b | c |"), "header row: {md}");
}

#[test]
fn legacy_ole_and_ooxml_spreadsheets_route_to_l0() {
    for (name, needle) in [
        ("handmade-merged.xlsx", "Merged across"),
        ("sheet.xls", "|"),
        ("handmade-sheet.xlsb", "|"),
    ] {
        let (tier, md) = convert(name);
        assert_eq!(tier, "L0-excel", "{name}");
        assert!(md.contains(needle), "{name}: {md}");
    }
}

#[test]
fn legacy_ole_and_ooxml_words_and_presentations_route_to_l0() {
    for (name, tier) in [
        ("handmade-blockstyle.doc", "L0-doc"),
        ("handmade-multimaster.ppt", "L0-ppt"),
        ("handmade-order.pptx", "L0-pptx"),
    ] {
        let (got, md) = convert(name);
        assert_eq!(got, tier, "{name}");
        assert!(!md.trim().is_empty(), "{name} has text");
    }
}

#[test]
fn detection_prefers_content_over_the_name() {
    // A real docx renamed `.pdf` still routes to the docx front end: the ZIP
    // content types win, and a mislabeled file must not be fed to the PDF
    // reader.
    let bytes = std::fs::read(fixture("handmade-tables.docx")).unwrap();
    let kind = detect_kind(&bytes, Some(Path::new("renamed.pdf")));
    assert!(matches!(kind, DocKind::Other(_)), "content wins: {kind:?}");

    // A PDF (header only, enough for the switch) with a `.docx` name stays a
    // PDF: the pipeline decides, not the name.
    let kind = detect_kind(b"%PDF-1.7\n%...\n", Some(Path::new("fake.docx")));
    assert_eq!(kind, DocKind::Pdf);

    // CSV carries no signature: the name is the only signal available.
    let kind = detect_kind(b"a,b\n1,2\n", Some(Path::new("sheet.csv")));
    assert!(matches!(kind, DocKind::Other(_)));
    // ... and an unnamed signature-less blob falls back to the PDF path, so
    // the reader produces a PDF-shaped error instead of a silent mis-route.
    assert_eq!(detect_kind(b"a,b\n1,2\n", None), DocKind::Pdf);
}
