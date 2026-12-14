//! L0: the document-type switch, then native extraction.
//!
//! A file is first classified: **PDF** goes through the L0 native extraction
//! below (pdf-inspector, no rendering, no models, no OCR) and, page by page,
//! on to L1/L2; **Word, PowerPoint, Excel, OpenDocument, RTF, EPUB and CSV**
//! are converted by the vendored `anydoc` front end (see
//! `vendor/anydoc/PATCHES.md`), which parses the container directly — no
//! rendering, no models, no page routing. That is the whole of L0: bytes in,
//! Markdown out, and only the pages that truly have no text layer leave it.
//!
//! For PDFs, pages with an embedded text layer convert directly; pages without
//! one (scanned images) are flagged `needs_ocr` and fall to the L1/L2 path.

use pdf_inspector::extract_pages_markdown_mem;
use std::path::Path;

/// What the input bytes are, decided before any PDF work happens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocKind {
    /// A PDF: the L0 native / L1 Indra / L2 VLM pipeline.
    Pdf,
    /// Anything the `anydoc` front end reads: Word, PowerPoint, Excel,
    /// OpenDocument, RTF, EPUB, CSV.
    Other(anydoc::Format),
}

/// Detect the document kind from the bytes, falling back to the file name.
///
/// **Content wins**: the byte signature is what each container specification
/// designates (the ZIP `mimetype`/content types, OLE stream names, the RTF
/// open group, `%PDF-`). The name is consulted only for content that carries
/// no signature — CSV — and for content nothing recognizes, which is still
/// treated as a PDF so the reader reports a PDF-shaped error instead of a
/// silent mis-route.
pub fn detect_kind(bytes: &[u8], name: Option<&Path>) -> DocKind {
    match anydoc::Format::from_bytes(bytes) {
        Some(anydoc::Format::Pdf) => DocKind::Pdf,
        Some(f) => DocKind::Other(f),
        None => match name.and_then(anydoc::Format::from_path) {
            Some(anydoc::Format::Pdf) | None => DocKind::Pdf,
            Some(f) => DocKind::Other(f),
        },
    }
}

/// Convert a non-PDF document to GitHub-Flavored Markdown.
///
/// Every format is parsed from its container by `anydoc`: OOXML (`docx`,
/// `pptx`, `xlsx`, `xlsb`, and the macro-enabled variants), OpenDocument
/// (`odt`, `odp`, `ods`), the OLE binary formats (`doc`, `ppt`, `xls`), RTF,
/// EPUB 2/3 and CSV. No rendering, no OCR, no model load.
pub fn convert_other(bytes: &[u8], format: anydoc::Format) -> Result<String, String> {
    anydoc::to_markdown_bytes(bytes, Some(format))
        .map_err(|e| format!("{} conversion failed: {e}", label(format)))
}

/// Short, stable name for a format — used in tier strings and logs.
pub fn label(format: anydoc::Format) -> &'static str {
    match format {
        anydoc::Format::Doc => "doc",
        anydoc::Format::Docx => "docx",
        anydoc::Format::Odt => "odt",
        anydoc::Format::Pdf => "pdf",
        anydoc::Format::Ppt => "ppt",
        anydoc::Format::Pptx => "pptx",
        anydoc::Format::Rtf => "rtf",
        anydoc::Format::Epub => "epub",
        anydoc::Format::Excel => "excel",
        anydoc::Format::Ods => "ods",
        anydoc::Format::Odp => "odp",
        anydoc::Format::Csv => "csv",
    }
}

/// Per-page L0 outcome.
#[derive(Debug, Clone)]
pub struct L0Page {
    /// 0-based page index (as reported by pdf-inspector).
    pub page: u32,
    /// Markdown produced for this page (empty for image-only pages).
    pub markdown: String,
    /// True when the page has no usable text layer and needs rendering +
    /// OCR (L1 routing).
    pub needs_ocr: bool,
    /// Machine reason for `needs_ocr` (e.g. "no text"), for logging only.
    pub ocr_reason: Option<String>,
    /// pdf-inspector's free table signal (span geometry, no rendering, no
    /// models). Used to reroute table pages to L1 (whose order model emits
    /// `<table>` structure the native layer flattens away) without a layout
    /// model — the zero-model replacement for the former C1 structural
    /// reroute.
    pub has_table: bool,
    /// pdf-inspector's free multi-column signal (text-layer `column_items`
    /// x-clustering, no rendering, no models; always false on image-only
    /// pages, which never reach this gate). Reroutes multi-column pages to
    /// L1, whose order model keeps column reading order the native layer
    /// flattens away.
    pub has_columns: bool,
}

/// Result of the L0 pass over a whole document.
#[derive(Debug, Clone)]
pub struct L0Result {
    pub pages: Vec<L0Page>,
}

/// Run L0 native extraction over the PDF bytes.
pub fn extract(bytes: &[u8]) -> Result<L0Result, String> {
    let doc = extract_pages_markdown_mem(bytes, None)
        .map_err(|e| format!("L0 extraction failed: {e}"))?;
    let tables = doc.pages_with_tables;
    let columns = doc.pages_with_columns;
    let pages = doc
        .pages
        .into_iter()
        .map(|p| L0Page {
            page: p.page,
            markdown: p.markdown,
            needs_ocr: p.needs_ocr,
            ocr_reason: p.ocr_reason,
            // pdf-inspector reports these 1-indexed; `page` is 0-based.
            has_table: tables.contains(&(p.page + 1)),
            has_columns: columns.contains(&(p.page + 1)),
        })
        .collect();
    Ok(L0Result { pages })
}
