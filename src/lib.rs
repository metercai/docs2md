//! docs2md — three-tier PDF → Markdown.
//!
//!   L0  native text extraction (pdf-inspector) — no rendering, no models.
//!   L1  Indra (feature `indra`, default): indra-ocr 1.1.2 port,
//!       layout-aware markdown output.
//!   L2  PP-OCRv6-small (embedded, decision E): the local fallback engine,
//!       reached ONLY through the L1→L2 serial metric chain (plan §2.1) —
//!       never by a pre-emptive layout detector (decision B).
//!   L3  external VLM service (a llama-server wrapper): the end of the
//!       cascade (plan §2.2, decision F). Reached when L2 (PP-OCRv6) is
//!       weak/invalid, or when L1 itself is unavailable/failed.
//!
//! Per-page routing:
//!   * page has a usable text layer            → L0 (direct); a page whose
//!     text layer is only textual yet carries a table (pdf-inspector's
//!     free `has_table` signal) is rerouted to L1, whose order model emits
//!     `<table>` structure (decision C).
//!   * needs OCR → render once → L1 (Indra). The serial metric chain is
//!     evaluated as the Indra pipeline advances (after det / the script
//!     pre-pass / rec / assemble); a hit stops the pipeline and escalates
//!     the page to L2 (PP-OCRv6) on the same rendered image. A weak or
//!     invalid L2 result (chars < l3.min_chars or mean conf < l3.hard,
//!     plan §2.2) escalates to L3 (the VLM). The cascade always lands on
//!     output: L3 result, or the best local text with a note, or an
//!     explicit low-confidence marker — no page comes out empty (G).

// Re-exported so an application that embeds docs2md as a library can control
// how PDFium is loaded (one process-wide instance; the first load wins):
//
//     docs2md::Pdfium::load_from_path("/opt/app/lib/libpdfium.so")?;
//     let mut engine = docs2md::Engine::new(cfg)?;
//
// Without this, the discovery chain in `firecrawl-pdfium` applies: the
// `PDFIUM_LIB_PATH` env var, then the library next to the host executable,
// then `./target/pdfium/<slug>/{lib,bin}`, then the system loader.
pub use firecrawl_pdfium::Pdfium;

pub mod blocks;
pub mod config;
pub mod l0;
pub mod l1;
pub mod l2;
pub mod markdown;
pub mod mathlatex;
pub mod render;
pub mod route;
pub mod tuning;

use config::Config;
use firecrawl_pdfium::PdfDocument;
use l1::{build_engine, L1Engine, LayerItem, LayerPage, OcrPage};
use l2::{L2Client, PageImage};
use route::vlm_gate;
use rusto::layout::LayoutDetector;
use rusto::types::LayoutConfig;
use std::collections::HashSet;
use std::path::PathBuf;

/// Optional per-page stage timing, gated by the `DOCS2MD_STAGE_MS` env var.
///
/// When the var is set (to anything) each page's wall time splits into seven
/// named buckets — `render` (PDFium), `luma` (RGBA→gray), `preproc` (preview
/// + skew search + orient model + turn warp), and the four rten inference
/// stages `det` / `script` / `rec` / `assemble` — accumulated into per-thread
/// counters; the page loop emits one line with those plus the residual
/// `other` (markdown, fusion, logging, anything not named above).
/// When the var is unset the counters are inert: `add` returns after one
/// env-var probe and `take` yields `None`, so the stderr and the markdown
/// are identical to an uninstrumented build.
///
/// Build-gated behind the `stage-timing` feature so the default release
/// binary carries none of this (the size gate).
#[cfg(feature = "stage-timing")]
pub(crate) mod stagems {
    use std::cell::Cell;

    thread_local! {
        static RENDER_MS: Cell<u128> = const { Cell::new(0) };
        static LUMA_MS: Cell<u128> = const { Cell::new(0) };
        static PREPROC_MS: Cell<u128> = const { Cell::new(0) };
        static DET_MS: Cell<u128> = const { Cell::new(0) };
        static SCR_MS: Cell<u128> = const { Cell::new(0) };
        static REC_MS: Cell<u128> = const { Cell::new(0) };
        static ASM_MS: Cell<u128> = const { Cell::new(0) };
    }

    fn enabled() -> bool {
        std::env::var_os("DOCS2MD_STAGE_MS").is_some()
    }

    /// Accumulate `ms` into a named stage counter (no-op when the var is
    /// unset or the stage is unknown).
    pub fn add(stage: &str, ms: u128) {
        if !enabled() {
            return;
        }
        match stage {
            "render" => RENDER_MS.with(|c| c.set(c.get() + ms)),
            "luma" => LUMA_MS.with(|c| c.set(c.get() + ms)),
            "preproc" => PREPROC_MS.with(|c| c.set(c.get() + ms)),
            "det" => DET_MS.with(|c| c.set(c.get() + ms)),
            "script" => SCR_MS.with(|c| c.set(c.get() + ms)),
            "rec" => REC_MS.with(|c| c.set(c.get() + ms)),
            "assemble" => ASM_MS.with(|c| c.set(c.get() + ms)),
            _ => {}
        }
    }

    /// Read and reset all seven stage counters. `None` when the var is
    /// unset (the page loop then emits nothing). Order:
    /// render, luma, preproc, det, script, rec, assemble.
    pub fn take() -> Option<[u128; 7]> {
        if !enabled() {
            return None;
        }
        let r = RENDER_MS.with(|c| { let v = c.get(); c.set(0); v });
        let l = LUMA_MS.with(|c| { let v = c.get(); c.set(0); v });
        let p = PREPROC_MS.with(|c| { let v = c.get(); c.set(0); v });
        let d = DET_MS.with(|c| { let v = c.get(); c.set(0); v });
        let s = SCR_MS.with(|c| { let v = c.get(); c.set(0); v });
        let rc = REC_MS.with(|c| { let v = c.get(); c.set(0); v });
        let a = ASM_MS.with(|c| { let v = c.get(); c.set(0); v });
        Some([r, l, p, d, s, rc, a])
    }
}

/// What produced a page's final markdown, plus any quality note.
#[derive(Debug, Clone)]
pub struct PageRecord {
    /// 1-based page number.
    pub page: u32,
    /// Which tier produced the output, e.g. "L0-native", "L1-indra",
    /// "L2-vlm(first)", "L2-vlm(chain:cjk)", "L2-vlm(gate:conf)",
    /// "L1(chain:cjk)(l2-unavailable)", "L1->L2-vlm(l1-failed)",
    /// "L1-ppv6(small)" (rollback).
    pub tier: String,
    /// Final visible character count.
    pub chars: usize,
    /// A quality note (e.g. the "needs a higher-tier OCR model" marker), or
    /// None when the page is clean.
    pub note: Option<String>,
    /// Structured layout blocks (label + normalized bbox + text). A new
    /// output surface: empty for L2-vlm pages and for engines that emit no
    /// structure; never affects the markdown bytes or tier routing.
    pub blocks: Vec<crate::l1::Block>,
}

/// Result of converting a whole document.
#[derive(Debug, Clone)]
pub struct DocResult {
    pub markdown: String,
    pub pages: Vec<PageRecord>,
}

/// The orchestrator. Holds the (lazy) L1 engine, the L2 VLM client, and the
/// (lazy) layout detector for the optional `--blocks` L0 relabel (decision D).
/// Construct once per run; call `convert` on each document.
pub struct Engine {
    cfg: Config,
    /// The VLM client — L2 of the cascade. Reached for a page with no text
    /// layer (`[route] scans_to_vlm`), for a page the serial chain stopped
    /// early on, and for a complete-but-weak reading (`[l2] min_chars` /
    /// `[l2] hard`) — only when it is configured.
    l2: L2Client,
    /// The L1 primary (Indra when enabled, else PP-OCRv6).
    l1: Option<Box<dyn L1Engine>>,
    l1_failed: bool,
    /// Why L1 is unavailable (for notes), empty when available/unused.
    l1_unavailable: String,
    /// The layout detector (decision D: the optional `--blocks` L0 relabel
    /// only — never a routing signal). Lazily loaded on the first L0 page
    /// when `blocks_requested` is set; `None` when the flag is off, the
    /// model is missing, or it failed to load (the relabel is then
    /// silently skipped, the same way it behaved when no model existed).
    layout: Option<LayoutDetector>,
    layout_failed: bool,
    /// Set by the CLI when `--blocks` is passed explicitly. Off by
    /// default: the default path never loads or runs the layout model
    /// (plan §3 cost invariant).
    blocks_requested: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("config: {0}")]
    Config(#[from] config::ConfigError),
    #[error("pdf: {0}")]
    Pdf(String),
    #[error("l1: {0}")]
    L1(String),
    #[error("convert: {0}")]
    Other(String),
}

impl Engine {
    pub fn new(cfg: Config) -> Result<Self, Error> {
        let l2 = L2Client::new(&cfg.l2);
        Ok(Self {
            cfg,
            l2,
            l1: None,
            l1_failed: false,
            l1_unavailable: String::new(),
            layout: None,
            layout_failed: false,
            blocks_requested: false,
        })
    }

    /// Mark the optional L0 layout relabel as requested (the CLI sets this
    /// when `--blocks` is passed). Default off: without it the layout model
    /// is never loaded or run, even when configured.
    pub fn set_blocks_requested(&mut self, on: bool) {
        self.blocks_requested = on;
    }

    /// Ensure the layout detector is loaded (decision D: the `--blocks`
    /// relabel only). Loaded at most once, on first request; `None` when
    /// no model is configured, it is missing, or it failed to load — in
    /// every case the caller silently skips the relabel (the blocks stay
    /// at their E1 labels), the same way it behaved before the model
    /// existed. Never reached on the default path (`blocks_requested` off).
    fn ensure_layout(&mut self) -> Option<&mut LayoutDetector> {
        if self.layout.is_some() {
            return self.layout.as_mut();
        }
        if self.layout_failed {
            return None;
        }
        match &self.cfg.l1.layout_model {
            Some(p) if p.exists() => {
                let mut lc = LayoutConfig::default(p.clone());
                lc.target_size = self.cfg.l1.layout_target_size as i32;
                match LayoutDetector::new(lc) {
                    Ok(ld) => {
                        eprintln!("[blocks] layout model loaded: {}", p.display());
                        self.layout = Some(ld);
                        self.layout.as_mut()
                    }
                    Err(e) => {
                        eprintln!("[blocks] layout model failed to load: {e}; relabel skipped");
                        self.layout_failed = true;
                        None
                    }
                }
            }
            Some(p) => {
                eprintln!(
                    "[blocks] layout model not found: {}; relabel skipped",
                    p.display()
                );
                self.layout_failed = true;
                None
            }
            None => {
                eprintln!("[blocks] no layout_model configured; relabel skipped");
                self.layout_failed = true;
                None
            }
        }
    }

    /// D (optional `--blocks` relabel): the normalized layout regions that
    /// [`l0_blocks`] should relabel an L0 page with, or `None` when the
    /// relabel does not apply (flag off — default; model missing; page
    /// unrenderable). Renders the page once and runs the layout detector;
    /// a render or detect failure silently degrades to `None` (the blocks
    /// keep their E1 labels — a relabel failure is never a page failure).
    fn l0_relabel_regions(
        &mut self,
        bytes: &[u8],
        page0: u32,
    ) -> Option<Vec<(f64, f64, f64, f64, &'static str)>> {
        if !self.blocks_requested {
            return None;
        }
        let (png, _, _) = render::render_pdf_bytes(
            bytes,
            page0 as usize,
            self.cfg.l0.dpi,
            self.cfg.l0.max_render_side,
        )
        .ok()?;
        let (pw, ph) = render::png_size(&png);
        if pw == 0 || ph == 0 {
            return None;
        }
        let img = image::load_from_memory(&png).ok()?;
        let mat = rusto::image_impl::Mat::new(img);
        let out = self.ensure_layout()?.detect(&mat).ok()?;
        Some(blocks::layout_regions_to_relabel(
            &out.regions,
            pw as f64,
            ph as f64,
        ))
    }

    /// C1 (T3): the page's text layer for the L1 fusion, or `None` when there
    /// is no usable layer (a scan), the page is rotated (C2 handles the
    /// turn), or extraction failed. Builds one [`LayerItem`] per PDF text run
    /// (raw spans in PDF-user space, y-up) from the same
    /// `extract_text_with_positions` the L0 blocks read. `pbox` is the render
    /// content box (CropBox ∩ MediaBox) and `rot` the page `/Rotate`, both
    /// from the render the caller already did.
    fn extract_layer(
        &self,
        bytes: &[u8],
        page0: u32,
        pbox: (f32, f32, f32, f32),
        rot: i32,
    ) -> Option<LayerPage> {
        if rot != 0 {
            return None; // straight pages only (C1); the turn lands in C2
        }
        let page_set = HashSet::from([page0 + 1]);
        let items =
            pdf_inspector::extractor::extract_text_with_positions_mem_pages(bytes, Some(&page_set))
                .ok()?;
        let box_rect = (pbox.0 as f64, pbox.1 as f64, pbox.2 as f64, pbox.3 as f64);
        let items: Vec<LayerItem> = items
            .iter()
            .filter(|it| matches!(it.item_type, pdf_inspector::types::ItemType::Text))
            .filter(|it| !it.text.is_empty())
            .map(|it| LayerItem {
                x0: it.x as f64,
                y0: it.y as f64,
                x1: (it.x + it.width) as f64,
                y1: (it.y + it.height) as f64,
                text: it.text.clone(),
                baseline_shift: it.baseline_shift as f64,
                rotation: it.rotation as f64,
            })
            .collect();
        if items.is_empty() {
            return None;
        }
        Some(LayerPage {
            items,
            box_rect,
            rotation: rot,
            per_char: false,
            fuse_text: true,
        })
    }

    /// The page's text layer at CHARACTER resolution, from PDFium's
    /// `FPDFText` per-character `loose_bounds`.  The pdf-inspector path above
    /// gives one box per run and an even share of the run's width per
    /// character; the table model reads words from the tokens' x positions, so
    /// that share is what stands between an exact character and an exact cell
    /// (`table_cell` on L1 pages).  One item per character: `run_char_pts`
    /// then places each character at its own box's centre.
    ///
    /// `None` for a page that is not upright, a page whose layer is empty, or
    /// a right-to-left layer (`run_char_pts` mirrors a run by its text, which
    /// a single-character item cannot see; the run path keeps those pages).
    fn extract_layer_chars(
        doc: &firecrawl_pdfium::PdfDocument,
        page0: u32,
        pbox: (f32, f32, f32, f32),
        rot: i32,
    ) -> Option<LayerPage> {
        if rot != 0 {
            return None;
        }
        let page = doc.page(page0 as usize).ok()?;
        let text = page.text().ok()?;
        let layer_text = text.text();
        if layer_text
            .chars()
            .any(|c| matches!(c as u32, 0x0590..=0x08FF | 0xFB1D..=0xFDFF | 0xFE70..=0xFEFF))
        {
            return None;
        }
        let mut items: Vec<LayerItem> = Vec::new();
        for c in text.chars() {
            let Some(u) = c.unicode else { continue };
            let b = &c.loose_bounds;
            if !(b.right > b.left) || !(b.top > b.bottom) {
                continue;
            }
            items.push(LayerItem {
                x0: b.left,
                y0: b.bottom,
                x1: b.right,
                y1: b.top,
                text: u.to_string(),
                baseline_shift: 0.0,
                rotation: 0.0,
            });
        }
        if items.is_empty() {
            return None;
        }
        Some(LayerPage {
            items,
            box_rect: (pbox.0 as f64, pbox.1 as f64, pbox.2 as f64, pbox.3 as f64),
            rotation: rot,
            per_char: true,
            fuse_text: true,
        })
    }
    /// Gated wrapper: the layer is extracted only when `route.layer_fusion` is
    /// on — OFF in the C1 build, ON since 2026-12-12 for a formula-bearing page
    /// only (`layer_fusion_math_only`). Off ⇒ `None`, no PDFium text pass.
    fn extract_layer_gated(
        &self,
        bytes: &[u8],
        doc: Option<&firecrawl_pdfium::PdfDocument>,
        page0: u32,
        pbox: (f32, f32, f32, f32),
        rot: i32,
        has_table: bool,
        math_like: bool,
    ) -> Option<LayerPage> {
        // `layer_fusion_math_only`: the exact characters are worth it where the
        // OCR mangles symbols — a formula-bearing layer (the same `math_share`
        // signal `math_gate` reroutes on).  Measured: the full OPB gain of
        // fusion sits in `olmo_arxiv_math` (+542, -2) while opendataloader-bench
        // loses 1.6 points overall when every page is fused.
        if tuning::LAYER_FUSION_MATH_ONLY && !math_like {
            return None;
        }
        if !tuning::LAYER_FUSION {
            return None;
        }
        // Scoped fusion (I1-b): the 2026-12-09 A/B showed that fusing a page
        // that carries a table costs the table family (0.4500 -> 0.3833 on
        // OPB-48): the layer's exact characters stop agreeing with the
        // detected line boxes the table grid is built from. Pages with no
        // table evidence get the exact characters.
        // A table page keeps its recognizer reading (the layer costs the table
        // family there): its layer is still returned, with `fuse_text` off, for
        // the phases that want it (the table verifier's text-layer weights).
        let text_ok = !has_table;
        let mark = move |l: LayerPage| LayerPage {
            fuse_text: text_ok,
            ..l
        };
        if tuning::LAYER_CHARS {
            if let Some(doc) = doc {
                if let Some(layer) = Self::extract_layer_chars(doc, page0, pbox, rot) {
                    return Some(mark(layer));
                }
            }
        }
        self.extract_layer(bytes, page0, pbox, rot).map(mark)
    }

    /// T1'/C3 + the borderless-table gate: the two free signals that come out
    /// of ONE PDFium text pass over an L0-candidate page.
    ///
    /// * coverage (`route.coverage_gate`) — the non-whitespace characters of
    ///   the L0 markdown over the non-whitespace characters of the page's
    ///   complete firecrawl-pdfium text (PDFium FPDFText — the full per-page
    ///   layer; C3b swapped the denominator off pdf-inspector's under-covering
    ///   positioned API). Returns the cov when
    ///   [`route::coverage_should_reroute`] fires.
    /// * tabularity (`route.table_gate`) — whether the layer's per-character
    ///   geometry is a grid of cells ([`route::looks_tabular`]), which is what
    ///   a borderless table looks like when no ruling line lets pdf-inspector
    ///   report `has_table`.
    ///
    /// Both are C-level extraction: no render, no model. Returns
    /// `(cov_fire, tabular)`, with `cov_fire = None` when the page covers its
    /// layer. NOTE: the cov criterion depends on pdf-inspector's markdown
    /// extraction (numerator) and PDFium's text (denominator) — re-verify
    /// `cov_theta` when either crate is upgraded (48 + 623-page distribution
    /// method, C3b plan §0.3).
    fn s0_layer_gate(&self, p: &l0::L0Page, doc: &PdfDocument) -> (Option<f32>, bool, bool) {
        let (want_cov, want_tab) = (tuning::COVERAGE_GATE, tuning::TABLE_GATE);
        let want_math = tuning::MATH_GATE;
        if !want_cov && !want_tab && !want_math {
            return (None, false, false);
        }
        let page = match doc.page(p.page as usize) {
            Ok(page) => page,
            Err(_) => return (None, false, false),
        };
        let text = match page.text() {
            Ok(t) => t,
            Err(_) => return (None, false, false),
        };
        let cov = if want_cov {
            let l0_chars = p.markdown.chars().filter(|c| !c.is_whitespace()).count();
            let layer_chars = text.text().chars().filter(|c| !c.is_whitespace()).count();
            route::coverage_should_reroute(
                l0_chars,
                layer_chars,
                tuning::COV_THETA,
                tuning::COV_MIN_LAYER,
            )
        } else {
            None
        };
        // Four vetoes on the grid signal, each measured on the 47-document
        // corpus (2623 pages), the 402-page OPB sample and the full OPB run
        // before it was allowed to fire:
        //
        // 1. A page whose native output already carries structure — formula
        //    spans from the text layer (`l0.math_latex`) — is not flat prose.
        //    Aligned equation / reference columns fire the grid signal too.
        // 2. A page whose native output kept one markdown block per text row
        //    (headings, list items, one line per cell) is already structured;
        //    only a COLLAPSED grid is worth re-reading.
        // 3. A CJK text layer is read EXACTLY by the native path, while the L1
        //    chain re-reads it with OCR — a losing trade on every CJK page of
        //    the corpus (a brochure grid at dice 0.95, a slide deck at 0.91).
        // 4. A formula-bearing page (Greek letters / math operators in the
        //    layer) is the same trade: the full OPB showed `olmo_arxiv_math`
        //    -128 tests on the pages this gate rerouted, and the pages that
        //    lost carry a Greek share of 0.02 median against 0.00 on the pages
        //    that gained.
        let structured = p.markdown.contains('$');
        let l0_lines = p.markdown.lines().filter(|l| !l.trim().is_empty()).count();
        let cjk = cjk_share(text.text());
        let math = math_share(text.text());
        let veto = structured || cjk > 0.05 || math >= 0.01;
        let tabular = if want_tab && !veto {
            let rows = layer_rows(text.chars());
            let w = page.bounding_box().map(|r| r.width() as f32).unwrap_or(0.0);
            let st = route::tabular_stats(&rows, w);
            let collapsed = l0_lines < st.rows;
            let fire = collapsed && route::looks_tabular(&rows, w);
            if std::env::var_os("D2M_TABLE_GATE_DEBUG").is_some() {
                eprintln!(
                    "[p{}] table_gate: rows={} cols={} rows_hit={} frac={:.2} \
                     l0_lines={} cjk={:.2} math={:.3} collapse={} fire={}",
                    p.page + 1,
                    st.rows,
                    st.cols,
                    st.rows_hit,
                    st.rows_hit as f32 / st.rows.max(1) as f32,
                    l0_lines,
                    cjk,
                    math,
                    collapsed,
                    fire
                );
            }
            fire
        } else {
            false
        };
        // A page whose text layer is formula-bearing reads better through L1:
        // the math reader writes the formula as LaTeX, which is what the math
        // tests ask for, while the text layer can only give its characters
        // (latex tests: 0.167 on L0 pages against 0.354 where L1 + math ran).
        let math_like = want_math && math_share(text.text()) >= 0.01;
        (cov, tabular, math_like)
    }

    /// Ensure the L1 primary engine (Indra when enabled, else PP-OCRv6) is
    /// built. Returns a human reason if it is unavailable (init failed), and
    /// `None` when ready.
    fn ensure_l1(&mut self) -> Option<&mut dyn L1Engine> {
        if self.l1.is_some() {
            let engine = self.l1.as_mut()?;
            return Some(engine.as_mut());
        }
        if self.l1_failed {
            return None;
        }
        match build_engine(&self.cfg.l1) {
            Ok(e) => {
                self.l1 = Some(e);
                Some(self.l1.as_mut().unwrap().as_mut())
            }
            Err(msg) => {
                eprintln!("[l1] engine unavailable: {msg}");
                self.l1_failed = true;
                self.l1_unavailable = msg;
                None
            }
        }
    }

    /// Convert a document of any supported type to markdown.
    ///
    /// The document-type switch runs first (`l0::detect_kind`):
    ///
    /// * **PDF** — the L0 native / L1 Indra / L2 VLM pipeline, page by page
    ///   (`pages` limits it to a set of 1-based page numbers);
    /// * **Word, PowerPoint, Excel, OpenDocument, RTF, EPUB, CSV** — the
    ///   vendored `anydoc` front end parses the container straight to
    ///   GitHub-Flavored Markdown. No rendering, no models, no OCR, no page
    ///   routing: the whole file is one page of output and `pages` does not
    ///   apply.
    pub fn convert_any(
        &mut self,
        bytes: &[u8],
        name: Option<&std::path::Path>,
        pages: Option<&[u32]>,
    ) -> Result<DocResult, Error> {
        match l0::detect_kind(bytes, name) {
            l0::DocKind::Pdf => self.convert(bytes, pages),
            l0::DocKind::Other(format) => {
                if pages.is_some() {
                    eprintln!(
                        "[l0] --pages applies to PDFs only — converting the whole {} file",
                        l0::label(format)
                    );
                }
                let t0 = std::time::Instant::now();
                let markdown = l0::convert_other(bytes, format).map_err(Error::Other)?;
                let chars = markdown.chars().count();
                eprintln!(
                    "[l0] {} (anydoc front end) — {chars} chars in {}ms",
                    l0::label(format),
                    t0.elapsed().as_millis()
                );
                Ok(DocResult {
                    markdown,
                    pages: vec![PageRecord {
                        page: 1,
                        tier: format!("L0-{}", l0::label(format)),
                        chars,
                        note: None,
                        blocks: Vec::new(),
                    }],
                })
            }
        }
    }

    /// Convert a PDF (bytes) to markdown via the three tiers. `pages` limits
    /// the pass to a set of 1-based page numbers (None = whole document).
    pub fn convert(&mut self, bytes: &[u8], pages: Option<&[u32]>) -> Result<DocResult, Error> {
        // Say it once per document, not once per worker thread: a worker
        // builds its own engine for the page loop.
        if self.cfg.l2.base_url.trim().is_empty() {
            eprintln!(
                "[l2] no VLM configured — a page that needs one keeps its local \
                 reading and is annotated"
            );
        } else if !self.l2.available() {
            eprintln!("[l2] service unavailable: {}", self.l2.unavailable_reason());
        }
        let t0 = std::time::Instant::now();
        let l0 = l0::extract(bytes).map_err(Error::Pdf)?;
        let page_count = l0.pages.len();
        eprintln!(
            "[l0] {} pages in {}ms",
            page_count,
            t0.elapsed().as_millis()
        );

        // The selected pages, in document order.
        let selected: Vec<l0::L0Page> = l0
            .pages
            .into_iter()
            .filter(|p| pages.is_none_or(|wp| wp.contains(&(p.page + 1))))
            .collect();

        let frags = self.run_pages(bytes, &selected)?;

        // Assemble in page order. The per-page marker is emitted for every
        // page EXCEPT a pure L0-native one (the original loop pushed the
        // marker only on the S0-reroute and needs-ocr branches); the note,
        // when present, precedes the page markdown.
        let mut out = String::new();
        let mut records: Vec<PageRecord> = Vec::with_capacity(frags.len());
        for (md, rec, note) in &frags {
            if self.cfg.output.page_markers && rec.tier != "L0-native" {
                out.push_str(&format!("<!-- page:{} -->\n", rec.page));
            }
            if let Some(n) = note {
                out.push_str(n);
            }
            out.push_str(md);
            out.push('\n');
            records.push(rec.clone());
        }

        Ok(DocResult {
            markdown: out,
            pages: records,
        })
    }

    /// The page pass over the selected pages. `parallel_threads <= 1` (the
    /// default) runs the original serial loop: one engine, one PDFium
    /// document, pages in order. `>1` splits the pages across worker
    /// threads — each a fresh `Engine` (its own L1/L2 engines and PDFium
    /// document; render is stateless, so per-worker documents are safe) —
    /// and reassembles the results in document order, so the markdown and
    /// the per-page records are unaffected by the scheduling.
    fn run_pages(
        &mut self,
        bytes: &[u8],
        selected: &[l0::L0Page],
    ) -> Result<Vec<(String, PageRecord, Option<String>)>, Error> {
        let threads = self.cfg.route.parallel_threads.max(1);
        if threads <= 1 || selected.len() <= 1 {
            let mut doc: Option<PdfDocument> = None;
            let mut frags = Vec::with_capacity(selected.len());
            for p in selected {
                let __t = std::time::Instant::now();
                frags.push(self.process_page(bytes, p, &mut doc)?);
                let wall = __t.elapsed().as_millis();
                eprintln!("[page {}] {}ms", p.page, wall);
                #[cfg(feature = "stage-timing")]
                if let Some(st) = stagems::take() {
                    let other = wall.saturating_sub(st.iter().sum::<u128>());
                    eprintln!(
                        "[p{}] stage render={} luma={} preproc={} det={} script={} rec={} assemble={} other={}",
                        p.page, st[0], st[1], st[2], st[3], st[4], st[5], st[6], other
                    );
                }
            }
            return Ok(frags);
        }
        // needs_ocr pages first (the expensive ones), document order kept
        // within each group (stable sort), then split into near-equal
        // contiguous buckets.
        let mut idx: Vec<usize> = (0..selected.len()).collect();
        idx.sort_by_key(|&i| (!selected[i].needs_ocr, i));
        let n = idx.len();
        let chunk = n.div_ceil(threads);
        let buckets: Vec<Vec<l0::L0Page>> = idx
            .chunks(chunk)
            .map(|c| c.iter().map(|&i| selected[i].clone()).collect())
            .collect();
        let mut handles = Vec::with_capacity(buckets.len());
        for bucket in buckets {
            let cfg = self.cfg.clone();
            let blocks = self.blocks_requested;
            let owned = bytes.to_vec();
            handles.push(std::thread::spawn(move || {
                let mut worker = Engine::new(cfg)?;
                worker.set_blocks_requested(blocks);
                worker.process_chunk(&owned, &bucket)
            }));
        }
        let mut frags: Vec<(u32, String, PageRecord, Option<String>)> = Vec::new();
        for h in handles {
            let res = h
                .join()
                .map_err(|_| Error::Pdf("a parallel page worker panicked".to_string()))?;
            for (md, rec, note) in res? {
                frags.push((rec.page, md, rec, note));
            }
        }
        frags.sort_by_key(|f| f.0);
        Ok(frags
            .into_iter()
            .map(|(_, md, rec, note)| (md, rec, note))
            .collect())
    }

    /// One worker's share: its bucket of pages, processed serially with
    /// this engine (one L1 engine + one PDFium document).
    fn process_chunk(
        &mut self,
        bytes: &[u8],
        bucket: &[l0::L0Page],
    ) -> Result<Vec<(String, PageRecord, Option<String>)>, Error> {
        let mut doc: Option<PdfDocument> = None;
        let mut frags = Vec::with_capacity(bucket.len());
        for p in bucket {
            let __t = std::time::Instant::now();
            frags.push(self.process_page(bytes, p, &mut doc)?);
            let wall = __t.elapsed().as_millis();
            eprintln!("[page {}] {}ms", p.page, wall);
            #[cfg(feature = "stage-timing")]
            if let Some(st) = stagems::take() {
                let other = wall.saturating_sub(st.iter().sum::<u128>());
                eprintln!(
                    "[p{}] stage render={} luma={} preproc={} det={} script={} rec={} assemble={} other={}",
                    p.page, st[0], st[1], st[2], st[3], st[4], st[5], st[6], other
                );
            }
        }
        Ok(frags)
    }

    /// Process one selected page: S0 native / S0 structural reroute /
    /// needs-ocr render + L1 (with the serial chain). Returns the page
    /// markdown (no trailing newline), the provenance record, and the
    /// quality note. A page's markdown is independent of the other pages,
    /// so the same function serves the serial loop (shared engine + shared
    /// PDFium document) and each parallel worker (own engine + own
    /// document).
    fn process_page(
        &mut self,
        bytes: &[u8],
        p: &l0::L0Page,
        doc: &mut Option<PdfDocument>,
    ) -> Result<(String, PageRecord, Option<String>), Error> {
        let page1 = p.page + 1;
        if !p.needs_ocr {
            // S0 candidate: a usable native text layer. Post-route
            // reroute (zero-model): pdf-inspector's free `has_table`
            // signal (span geometry, no rendering, no models) marks a
            // page whose text layer is only textual while the page
            // carries a table — L1's order model emits `<table>`
            // structure, which the native layer flattens away. The
            // former C1 structural reroute (render + PP-DocLayout +
            // G1 a/b) is gone: L0 is model-free, and the layout model
            // no longer participates in routing at all (decision C).
            // `structure_gate` widens the same reroute to multi-column
            // pages via the equally free `pages_with_columns` signal
            // (text-layer x-clustering; always false on image-only
            // pages, which never reach this gate) — column reading
            // order is flattened away by the native layer the same way
            // tables are. The `coverage_gate` (T1'/C3) widens it once
            // more: a page whose L0 output covers less than `cov_theta`
            // of its text layer (at least `cov_min_layer` chars) is
            // broken the same way. The `table_gate` widens it a last time,
            // for the case pdf-inspector's `has_table` misses: a BORDERLESS
            // table leaves no ruling lines, so its text layer reaches L0 as
            // flat prose while the geometry of that layer is still a grid
            // (`route::looks_tabular`, same free text pass as the coverage
            // gate).
            let (cov_fire, tab_like, math_like) = if (tuning::COVERAGE_GATE
                || tuning::TABLE_GATE
                || tuning::MATH_GATE)
                && !p.has_table
            {
                // Only pages not already rerouted by the stronger table /
                // columns signals pay for the PDFium text pass (and the log
                // line keeps one reason per page). Reuse the chunk's shared
                // document: a page that does NOT reroute hands the same doc
                // to l0_blocks below (no second load); a rerouted page pays
                // one load that goes unused (two corpus pages, acceptable).
                if doc.is_none() {
                    let pdfium = firecrawl_pdfium::Pdfium::load()
                        .map_err(|e| Error::Pdf(format!("p{page1}: {e}")))?;
                    *doc = Some(
                        pdfium
                            .load_document(bytes.to_vec(), None)
                            .map_err(|e| Error::Pdf(format!("p{page1}: {e}")))?,
                    );
                }
                self.s0_layer_gate(p, doc.as_ref().unwrap())
            } else {
                (None, false, false)
            };
            if p.has_table || cov_fire.is_some()
                || tab_like
                || math_like
            {
                #[cfg(feature = "stage-timing")]
                let __ren = std::time::Instant::now();
                let page = render::render_pdf_rgba(
                    bytes,
                    p.page as usize,
                    self.cfg.l0.dpi,
                    self.cfg.l0.max_render_side,
                )
                .map_err(|e| Error::Pdf(format!("p{page1} render: {e}")))?;
                #[cfg(feature = "stage-timing")]
                crate::stagems::add("render", __ren.elapsed().as_millis());
                let layer = self.extract_layer_gated(
                    bytes,
                    doc.as_ref(),
                    p.page,
                    page.pbox,
                    page.rotation,
                    p.has_table,
                    math_like,
                );
                if let Some(cov) = cov_fire {
                    eprintln!("[p{page1}] S0 reroute: coverage page (cov={cov:.2}) — L1");
                } else if math_like {
                    eprintln!("[p{page1}] S0 reroute: formula-bearing text layer — L1 (math reader)");
                } else if tab_like {
                    eprintln!("[p{page1}] S0 reroute: borderless table in the text layer — L1");
                } else {
                    eprintln!(
                        "[p{page1}] S0 reroute: {} page — L1",
                        if p.has_table { "table" } else { "columns" }
                    );
                }
                let (page_md, rec, note) = self.l1_dual(page1, &page, layer.as_ref());
                // Keep the native table when L1 found none at all: the reroute
                // exists to READ tables, so an L1 output with no table means
                // the reroute cost the page its structure (9 of the 42 table
                // documents of opendataloader-bench scored TEDS 0.000 exactly
                // that way, while the native layer had a clean grid).
                //
                // Not on a CJK page: the native grid there is a form's field
                // layout, whose cells the layer orders by x and the form's
                // blanks carry across columns, so the pipe table reads as
                // nonsense ("|性别|男 出生地 本人 联系电话 职业|…"), while the
                // chain's prose at least reads in order.
                // ... unless the L1 reading carries the formulas the native one
                // flattens (`math_gate` sent the page here for them): a table
                // the reroute did not read is worth less than the LaTeX the
                // page's `present` tests ask for.
                // A fallback reading (the chain stopped the page early, or the
                // VLM was unreachable) is partial by construction: a stray `$`
                // in it is not the formula the native table flattens, so the
                // native table still wins.
                let partial = rec.tier.contains("(l2-unavailable)")
                    || rec.tier.contains("(low-conf)")
                    || rec.tier.contains("(failed)");
                let math_gain = tuning::TABLE_KEEP_MATH
                    && !partial
                    && page_md.contains('$')
                    && !p.markdown.contains('$');
                if !md_has_table(&page_md)
                    && md_has_table(&p.markdown)
                    && cjk_share(&p.markdown) <= 0.05
                    && !math_gain
                {
                    eprintln!("[p{page1}] S0 reroute: L1 found no table — keeping the native one");
                    let md = p.markdown.clone();
                    // The blocks must survive the swap: a fallback record
                    // carries none at all, and the native layer has the real
                    // geometry — the page's layout tests look at those rows.
                    let blocks = if rec.blocks.is_empty() {
                        self.l0_blocks(bytes, p.page, doc.as_ref(), None, &md)
                    } else {
                        rec.blocks
                    };
                    let keep = PageRecord {
                        page: page1,
                        tier: "L0-native(table-keep)".into(),
                        chars: md.chars().count(),
                        note,
                        blocks,
                    };
                    return Ok((md, keep, None));
                }
                return Ok((page_md, rec, note));
            }
            // D: optional layout relabel of the L0 blocks — only
            // when --blocks was passed explicitly and a layout
            // model is configured (default path: None, no render,
            // no model load).
            let relabel = self.l0_relabel_regions(bytes, p.page);
            // Open the PDFium document lazily — only the first
            // L0-native page pays for it; l0_blocks reuses it.
            if doc.is_none() {
                let pdfium = firecrawl_pdfium::Pdfium::load()
                    .map_err(|e| Error::Pdf(format!("p{page1}: {e}")))?;
                *doc = Some(
                    pdfium
                        .load_document(bytes.to_vec(), None)
                        .map_err(|e| Error::Pdf(format!("p{page1}: {e}")))?,
                );
            }
            // U5: rewrite formula lines of the text layer as $$LaTeX$$ (opt-in;
            // pdf-inspector 1.27 reads them with no model at all).
            let page_md = if tuning::MATH_LATEX {
                let h = render::page_geometry(
                    doc.as_ref().expect("document opened above"),
                    p.page as usize,
                )
                .map(|((_, _, _, bh), _)| bh as f64)
                .unwrap_or(0.0);
                mathlatex::rewrite_page(bytes, p.page, &p.markdown, h)
            } else {
                p.markdown.clone()
            };
            return Ok((
                page_md.clone(),
                PageRecord {
                    page: page1,
                    tier: "L0-native".into(),
                    chars: page_md.chars().count(),
                    note: None,
                    // L6: the L0 blocks need a PDFium document plus a
                    // positioned-text pass (the only cost an L0 page has), so
                    // they are built only when the caller asked for blocks
                    // (`--blocks`, which sets `blocks_requested`). L1/L2 pages
                    // get their blocks from the engine for free.
                    blocks: if self.blocks_requested {
                        self.l0_blocks(bytes, p.page, doc.as_ref(), relabel.as_deref(), &p.markdown)
                    } else {
                        Vec::new()
                    },
                },
                None,
            ));
        }

        // needs_ocr → render once (PDFium), then route.
        #[cfg(feature = "stage-timing")]
        let __ren = std::time::Instant::now();
        let page = render::render_pdf_rgba(
            bytes,
            p.page as usize,
            self.cfg.l0.dpi,
            self.cfg.l0.max_render_side,
        )
        .map_err(|e| Error::Pdf(format!("p{page1} render: {e}")))?;
        #[cfg(feature = "stage-timing")]
        crate::stagems::add("render", __ren.elapsed().as_millis());
        let (pw, ph) = (page.w, page.h);

        // needs_ocr → render once, then route. A page with no usable text
        // layer at all (a scan, a handwriting page, an image table) goes
        // straight to the VLM when `[route] scans_to_vlm` is on and `[l2]` is
        // configured; otherwise the local cascade reads it. The L1→L2 serial
        // metric chain (plan §2.1) still runs inside the Indra pipeline — a
        // hit means a partial reading, which the VLM can complete. No layout
        // detector anywhere in routing (decision B).
        // C1 (T3): pass the page's text layer (None on a pure scan) so
        // the Indra pipeline can fuse it (C2). Gated on `layer_fusion`.
        let layer = self.extract_layer_gated(
            bytes,
            None,
            p.page,
            page.pbox,
            page.rotation,
            p.has_table,
            false,
        );
        let vlm_first = tuning::SCANS_TO_VLM && self.l2.available() && layer.is_none();
        let vlm_hit = if vlm_first {
            self.vlm_first(page1, &page)
        } else {
            None
        };
        let (page_md, rec, note) = match vlm_hit {
            Some(r) => r,
            None => self.l1_dual(page1, &page, layer.as_ref()),
        };
        eprintln!(
            "[p{page1}] needs_ocr ({}) rendered {}x{} => {}",
            p.ocr_reason.as_deref().unwrap_or("?"),
            pw,
            ph,
            rec.tier
        );
        Ok((page_md, rec, note))
    }

    /// L1 — the Indra pipeline reads the page. A page the serial chain stopped
    /// early (a partial reading) or one whose complete reading falls below
    /// `[l2] min_chars` / `[l2] hard` goes to the VLM (L2) when one is
    /// configured — same rendered image, no second render, no layout model
    /// (decisions B + E).
    fn l1_dual(
        &mut self,
        page1: u32,
        page: &render::RgbaPage,
        layer: Option<&LayerPage>,
    ) -> (String, PageRecord, Option<String>) {
        let rc = self.cfg.route.clone();
        let primary = match self.ensure_l1() {
            None => {
                return self.vlm_page(page1, page, "L1->L2-vlm(l1-unavailable)");
            }
            Some(engine) => {
                match engine.ocr_page_rgba_with_layer(&page.px, page.w, page.h, &rc, layer) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("[p{page1}] Indra failed: {e}");
                        return self.vlm_page(page1, page, "L1->L2-vlm(l1-failed)");
                    }
                }
            }
        };
        let chars = primary.char_count();
        let conf = primary.mean_conf();
        let l1_md = primary
            .md
            .clone()
            .unwrap_or_else(|| markdown::ocr_lines_to_markdown(&primary.lines));
        let stand = |md: String| {
            (
                md,
                PageRecord {
                    page: page1,
                    tier: "L1-indra".to_string(),
                    chars,
                    note: None,
                    blocks: primary.blocks.clone(),
                },
                None,
            )
        };
        // A chain hit means the pipeline stopped before assembling a full page:
        // the text on hand is partial by construction, and nothing local can
        // improve it (there is no local L2 engine any more — L2 IS the VLM).
        // A complete reading that is merely weak escalates only when a VLM is
        // configured: without one, a note costs bytes and buys nothing.
        let label = match primary.escalate_l2 {
            Some(tag) => format!("chain:{tag}"),
            None if self.l2.available() => {
                let (min_chars, hard) = self.vlm_thresholds();
                match vlm_gate(chars, conf, min_chars, hard) {
                    Some(tag) => format!("gate:{tag}"),
                    None => return stand(l1_md),
                }
            }
            None => return stand(l1_md),
        };
        eprintln!(
            "[p{page1}] {label} (l1 chars={chars}, conf={conf:.3}) — escalating to L2 (VLM)"
        );
        match self.call_vlm(page1, page) {
            Some(md) => {
                let chars = md.chars().count();
                (
                    md.clone(),
                    PageRecord {
                        page: page1,
                        tier: format!("L2-vlm({label})"),
                        chars,
                        note: None,
                        blocks: Vec::new(),
                    },
                    None,
                )
            }
            None => self.vlm_fallback(page1, &label, &primary, (page.w, page.h)),
        }
    }

    /// The VLM (L2) for one page, or `None` when it is not configured, the PNG
    /// cannot be encoded, or the call fails — the caller then keeps the local
    /// reading.  The PNG is the only thing the VLM needs, so it is encoded
    /// lazily here: a page that never leaves L1 never pays for it.
    fn call_vlm(&self, page1: u32, page: &render::RgbaPage) -> Option<String> {
        if !self.l2.available() {
            eprintln!("[p{page1}] L2 (VLM) unavailable — keeping the local reading");
            return None;
        }
        let png = match crate::render::encode_png(&page.px, page.w, page.h) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[p{page1}] png encode for L2 failed: {e}");
                return None;
            }
        };
        let res = self.l2.ocr_page(&PageImage { png: &png, page1 });
        if res.ok {
            Some(res.markdown)
        } else {
            eprintln!(
                "[p{page1}] L2 (VLM) call failed: {} — keeping the local reading",
                res.error.as_deref().unwrap_or("unknown")
            );
            None
        }
    }

    /// `[l2] min_chars` / `[l2] hard`, with the deprecated `[l3]` section still
    /// honoured (an old config's values win).
    fn vlm_thresholds(&self) -> (usize, f32) {
        match &self.cfg.l3 {
            Some(l3) => (l3.min_chars, l3.hard),
            None => (self.cfg.l2.min_chars, self.cfg.l2.hard),
        }
    }

    /// No page comes out empty: the local reading stands with a note, or the
    /// explicit low-confidence marker when nothing readable exists.
    ///
    /// `label` is the escalation reason — `chain:<tag>` (the pipeline stopped
    /// early, so the reading is partial) or `gate:<tag>` (a complete but weak
    /// reading).
    fn vlm_fallback(
        &self,
        page1: u32,
        label: &str,
        primary: &OcrPage,
        dims: (u32, u32),
    ) -> (String, PageRecord, Option<String>) {
        let keep_md = primary
            .md
            .as_deref()
            .filter(|m| !m.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| markdown::ocr_lines_to_markdown(&primary.lines));
        if !keep_md.trim().is_empty() {
            let chars = keep_md.chars().count();
            let note = Some(markdown::KEEP_L1_NOTE.to_string());
            // The engine's own blocks are preferred; a page the chain stopped
            // before assembly has none, and its line boxes still carry real
            // geometry, so cluster those rather than emit an empty list.
            let blocks = if primary.blocks.is_empty() {
                Self::line_blocks(&primary.lines, dims.0, dims.1)
            } else {
                primary.blocks.clone()
            };
            return (
                keep_md,
                PageRecord {
                    page: page1,
                    tier: format!("L1({label})(l2-unavailable)"),
                    chars,
                    note: note.clone(),
                    blocks,
                },
                note,
            );
        }
        let note = Some(markdown::LOW_CONF_MARKER.to_string());
        (
            String::new(),
            PageRecord {
                page: page1,
                tier: format!("L2-vlm({label})(low-conf)"),
                chars: 0,
                note: note.clone(),
                blocks: Vec::new(),
            },
            note,
        )
    }

    /// Structured blocks for a page that no engine assembled: its line boxes
    /// clustered into text blocks by the span clustering L0 uses, normalized to
    /// the rendered page's [0,1] y-down space.
    ///
    /// Labels are `text` only (no layout head ran on these pages) and the
    /// heading rule is disabled (an infinite size ratio) for the same reason.
    fn line_blocks(lines: &[l1::OcrLine], w: u32, h: u32) -> Vec<crate::l1::Block> {
        if lines.is_empty() || w == 0 || h == 0 {
            return Vec::new();
        }
        let spans: Vec<(f64, f64, f64, f64, String, f64, bool)> = lines
            .iter()
            .map(|l| {
                (
                    l.left as f64,
                    l.top as f64,
                    (l.left + l.width) as f64,
                    (l.top + l.height) as f64,
                    l.text.clone(),
                    0.0,
                    false,
                )
            })
            .collect();
        blocks::spans_to_text_blocks(
            &spans,
            0.0,
            0.0,
            w as f64,
            h as f64,
            0,
            f64::INFINITY,
            1.0,
        )
    }

    /// A page with no usable text layer — a scan, a handwriting page, an image
    /// table — goes straight to the VLM (`[route] scans_to_vlm`, default on,
    /// only when `[l2]` is configured): the local engines have nothing to read
    /// there and the VLM sees the pixels. `None` when the VLM is unavailable,
    /// fails, or answers nothing, so the caller still runs the local cascade.
    fn vlm_first(
        &self,
        page1: u32,
        page: &render::RgbaPage,
    ) -> Option<(String, PageRecord, Option<String>)> {
        let md = self.call_vlm(page1, page)?;
        if md.trim().is_empty() {
            eprintln!("[p{page1}] L2 (VLM) answered nothing — running the local cascade");
            return None;
        }
        let chars = md.chars().count();
        Some((
            md.clone(),
            PageRecord {
                page: page1,
                tier: "L2-vlm(first)".into(),
                chars,
                note: None,
                blocks: Vec::new(),
            },
            None,
        ))
    }

    /// Put one page through the VLM as the page's final answer. The PNG is
    /// encoded lazily, only when the call is actually made (a page that never
    /// leaves L1 never pays for it). A failure — service down, call error, an
    /// empty answer — yields an empty body plus the "needs a higher-tier
    /// model" note; the caller decides whether a local reading stands instead.
    fn vlm_page(
        &self,
        page1: u32,
        page: &render::RgbaPage,
        ok_tier: &str,
    ) -> (String, PageRecord, Option<String>) {
        let unstuck = |note: String| {
            (
                String::new(),
                PageRecord {
                    page: page1,
                    tier: format!("{ok_tier}(failed)"),
                    chars: 0,
                    note: Some(note.clone()),
                    blocks: Vec::new(),
                },
                Some(note),
            )
        };
        if !self.l2.available() {
            let reason = self.l2.unavailable_reason().to_string();
            eprintln!("[p{page1}] L2 (VLM) unavailable ({reason}) — marking page");
            return unstuck(markdown::NEEDS_HIGHER_NOTE.to_string());
        }
        let png = match crate::render::encode_png(&page.px, page.w, page.h) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[p{page1}] L2 png encode failed: {e} — marking page");
                return unstuck(markdown::NEEDS_HIGHER_NOTE.to_string());
            }
        };
        let res = self.l2.ocr_page(&PageImage { png: &png, page1 });
        if res.ok && !res.markdown.trim().is_empty() {
            return (
                res.markdown.clone(),
                PageRecord {
                    page: page1,
                    tier: ok_tier.to_string(),
                    chars: res.markdown.chars().count(),
                    note: None,
                    blocks: Vec::new(),
                },
                None,
            );
        }
        eprintln!(
            "[p{page1}] L2 (VLM) call failed: {} — marking page",
            res.error.unwrap_or_else(|| "empty answer".into())
        );
        unstuck(markdown::NEEDS_HIGHER_NOTE.to_string())
    }

    /// Structured blocks for an L0-native page, from the PDF's embedded text
    /// layer (pdf-inspector positioned text). E1: every block is label
    /// `text`. The items are clustered into reading-order line blocks and
    /// normalized to the rendered page's `[0,1]` y-down space. Coordinate
    /// contract: pdf-inspector reports items relative to the visible page
    /// box (CropBox ∩ MediaBox) with the box's lower-left origin, y-up,
    /// `/Rotate` not applied; the box size is read from PDFium's
    /// `FPDF_GetPageBoundingBox` (the same box the render path renders), so
    /// the items normalize against box origin (0,0). For `/Rotate 180` the
    /// items are mirrored into the display frame (point reflection about
    /// the box centre) before the reading-order sort, so within-row text
    /// keeps the displayed left-to-right order; for `/Rotate 0` they stay
    /// as reported. For `/Rotate 90/270` the mixed raw/rotated-content
    /// space is not trusted, so those pages emit no blocks. A failure at
    /// any step yields an empty vec — blocks never affect the markdown or
    /// routing.
    ///
    /// `relabel` (decision D): normalized layout regions already mapped to
    /// the rendered page's `[0,1]` y-down space (`heading`/`table` only).
    /// Each region relabels the L0 blocks whose centres it contains. Wired
    /// up by the `--blocks` optional relabel (Task 5); always `None` today.
    fn l0_blocks(
        &self,
        bytes: &[u8],
        page0: u32,
        doc: Option<&PdfDocument>,
        relabel: Option<&[(f64, f64, f64, f64, &'static str)]>,
        md: &str,
    ) -> Vec<crate::l1::Block> {
        // Reuse the caller's open document when it has one; otherwise open a
        // local one and keep it alive for the duration of this call.
        let owned_doc: Option<PdfDocument> = match doc {
            Some(_) => None,
            None => {
                let pdfium = match firecrawl_pdfium::Pdfium::load() {
                    Ok(p) => p,
                    Err(_) => return Vec::new(),
                };
                match pdfium.load_document(bytes, None) {
                    Ok(d) => Some(d),
                    Err(_) => return Vec::new(),
                }
            }
        };
        let d: &PdfDocument = match doc {
            Some(d) => d,
            None => owned_doc
                .as_ref()
                .expect("owned_doc is set whenever doc is None"),
        };
        let ((_, _, bw, bh), rotation) = match render::page_geometry(d, page0 as usize) {
            Ok(g) => g,
            Err(_) => return Vec::new(),
        };
        if !(rotation == 0 || rotation == 180) {
            return Vec::new();
        }
        // 1-based page filter: pdf-inspector numbers pages from 1.
        let page_set = HashSet::from([page0 + 1]);
        let items = match pdf_inspector::extractor::extract_text_with_positions_mem_pages(
            bytes,
            Some(&page_set),
        ) {
            Ok(items) => items,
            Err(_) => return Vec::new(),
        };
        let spans: Vec<(f64, f64, f64, f64, String, f64, bool)> = items
            .iter()
            .filter(|it| matches!(it.item_type, pdf_inspector::types::ItemType::Text))
            .map(|it| {
                let (mut x0, mut y0, mut x1, mut y1) = (
                    it.x as f64,
                    it.y as f64,
                    (it.x + it.width) as f64,
                    (it.y + it.height) as f64,
                );
                if rotation == 180 {
                    // Display frame: point reflection about the box centre,
                    // before the reading-order sort (both axes mirror).
                    let (mx0, mx1) = (bw as f64 - x1, bw as f64 - x0);
                    let (my0, my1) = (bh as f64 - y1, bh as f64 - y0);
                    (x0, x1, y0, y1) = (mx0, mx1, my0, my1);
                }
                // B1: carry the text layer's own font size + bold flag (the
                // zero-model heading signal). `font_size` is the span's em;
                // 0.0 when the item reports none (the rule then skips it).
                let font_size = if it.font_size.is_finite() && it.font_size > 0.0 {
                    it.font_size as f64
                } else {
                    0.0
                };
                (x0, y0, x1, y1, it.text.clone(), font_size, it.is_bold)
            })
            .collect();
        let blocks = blocks::spans_to_text_blocks(
            &spans,
            0.0,
            0.0,
            bw as f64,
            bh as f64,
            0,
            tuning::HEADING_SIZE_RATIO,
            tuning::HEADING_BOLD_FRAC,
        );
        let mut blocks = match relabel {
            Some(regions) => blocks::relabel_l0_blocks(blocks, regions),
            None => blocks,
        };
        // Headings the markdown already writes as `#`/`##` are headings in the
        // blocks too: the text layer's size/bold rule misses a section title set
        // in the body size (an arxiv "Introduction" is bold, not larger), which
        // was 60 of the 98 L0 layout failures. The markdown is the page's own
        // reading, so this keeps the two outputs consistent.
        let heads: Vec<String> = md
            .lines()
            .filter_map(|l| {
                let t = l.trim_start();
                if !t.starts_with('#') {
                    return None;
                }
                let body = t.trim_start_matches('#').trim();
                if body.is_empty() {
                    None
                } else {
                    Some(norm_text(body))
                }
            })
            .collect();
        if !heads.is_empty() {
            for b in blocks.iter_mut() {
                if b.label == blocks::TEXT {
                    let t = norm_text(&b.text);
                    // A heading that wraps is several blocks: a block whose text
                    // is the start of a heading line is that heading too.
                    if t.chars().count() >= 3 && heads.iter().any(|h| h.starts_with(&t)) {
                        b.label = blocks::HEADING;
                    }
                }
            }
        }
        blocks
    }
}

/// Text folded for comparing a block with the markdown: whitespace collapsed,
/// lower case, `*`/`_`/`#` marks dropped.
fn norm_text(s: &str) -> String {
    s.chars()
        .filter(|c| !matches!(c, '*' | '_' | '#' | '`'))
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Rows of a page's text layer for [`route::looks_tabular`]: the per-character
/// boxes PDFium reports grouped into text rows (same baseline, within half a
/// glyph height), then each row's characters merged into runs (gaps below a
/// third of a glyph height are inside a word). Whitespace characters are
/// dropped — their boxes carry no extent — so a word space becomes a run gap
/// and a cell gutter a larger one, which is exactly the distinction the
/// detector reads.
fn layer_rows(chars: &[firecrawl_pdfium::PageChar]) -> Vec<route::LayerRow> {
    // One character's geometry: (left, right, centre y, height), in points.
    let mut cs: Vec<(f32, f32, f32, f32)> = chars
        .iter()
        .filter(|c| c.unicode.is_some_and(|u| !u.is_whitespace()))
        .map(|c| {
            let b = &c.loose_bounds;
            (
                b.left as f32,
                b.right as f32,
                ((b.top + b.bottom) * 0.5) as f32,
                (b.top - b.bottom) as f32,
            )
        })
        .filter(|&(l, r, _, h)| r > l && h > 0.0)
        .collect();
    if cs.is_empty() {
        return Vec::new();
    }
    let mut hs: Vec<f32> = cs.iter().map(|c| c.3).collect();
    hs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let h_med = hs[hs.len() / 2].max(0.1);
    // Top-to-bottom rows: PDFium page space is y-up.
    cs.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    let mut rows: Vec<route::LayerRow> = Vec::new();
    let mut row_y = f32::NAN;
    let mut row: Vec<(f32, f32, f32)> = Vec::new();
    let flush = |row: &mut Vec<(f32, f32, f32)>, out: &mut Vec<route::LayerRow>| {
        if row.is_empty() {
            return;
        }
        row.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut r = route::LayerRow::default();
        let (mut l, mut rr, mut h) = (row[0].0, row[0].1, row[0].2);
        for &(cl, cr, ch) in &row[1..] {
            if cl - rr < 0.35 * h_med {
                rr = rr.max(cr);
                h = h.max(ch);
            } else {
                r.runs.push((l, rr));
                (l, rr, h) = (cl, cr, ch);
            }
        }
        r.runs.push((l, rr));
        r.h = h;
        out.push(r);
        row.clear();
    };
    for &(l, r, y, h) in &cs {
        if !(row_y - 0.5 * h_med <= y && y <= row_y + 0.5 * h_med) {
            flush(&mut row, &mut rows);
            row_y = y;
        }
        row.push((l, r, h));
    }
    flush(&mut row, &mut rows);
    rows
}

/// Does this page markdown carry a table? Either engine's form counts: the L1
/// path emits HTML `<table>` (with the TSR grid's spans), the native L0 path a
/// pipe table (a header rule plus its rows).
fn md_has_table(md: &str) -> bool {
    if md.contains("<table") {
        return true;
    }
    let mut pipes = 0usize;
    let mut rule = false;
    for line in md.lines() {
        let t = line.trim_start();
        if !t.starts_with('|') {
            continue;
        }
        pipes += 1;
        if t.contains("---") {
            rule = true;
        }
    }
    pipes >= 3 && rule
}

/// The share of CJK characters among the text layer's non-whitespace
/// characters (Han, kana, Hangul). The borderless-table gate skips a page above
/// a few percent: a CJK text layer is read exactly by the native path, while
/// the L1 chain re-reads it with an OCR model that is weaker there — a trade
/// the corpus measured as a loss on every CJK page it fired on.
fn cjk_share(s: &str) -> f32 {
    let mut n = 0usize;
    let mut k = 0usize;
    for c in s.chars() {
        if c.is_whitespace() {
            continue;
        }
        n += 1;
        // Kana, Han (including extension A and compatibility), Hangul.
        if matches!(
            c as u32,
            0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF
        ) {
            k += 1;
        }
    }
    if n == 0 {
        0.0
    } else {
        k as f32 / n as f32
    }
}

/// The share of Greek letters and math operators among the text layer's
/// non-whitespace characters: a formula-bearing page, which the native path
/// reads exactly while OCR re-reads it as glyph soup. The borderless-table gate
/// skips a page above one percent (`olmo_arxiv_math` carried 0.02 on the pages
/// the reroute cost tests, against 0.00 on the pages it gained).
fn math_share(s: &str) -> f32 {
    let mut n = 0usize;
    let mut k = 0usize;
    for c in s.chars() {
        if c.is_whitespace() {
            continue;
        }
        n += 1;
        // Greek and Coptic, and the two mathematical-operator blocks.
        if matches!(c as u32, 0x0370..=0x03FF | 0x2200..=0x22FF | 0x2A00..=0x2AFF) {
            k += 1;
        }
    }
    if n == 0 {
        0.0
    } else {
        k as f32 / n as f32
    }
}
/// Resolve the config path: explicit arg > $DOCS2MD_CONFIG > ./docs2md.toml.
pub fn resolve_config_path(explicit: Option<&PathBuf>) -> PathBuf {
    if let Some(p) = explicit {
        return p.clone();
    }
    if let Ok(env) = std::env::var("DOCS2MD_CONFIG") {
        return PathBuf::from(env);
    }
    PathBuf::from("docs2md.toml")
}

#[cfg(test)]
mod tests {
    use super::*;
    use l1::{OcrLine, OcrPage};
    use markdown::{KEEP_L1_NOTE, LOW_CONF_MARKER};

    fn page(lines: &[(&str, f32)]) -> OcrPage {
        OcrPage {
            lines: lines
                .iter()
                .map(|(t, c)| OcrLine {
                    text: (*t).to_string(),
                    conf: *c,
                    top: 0.0,
                    left: 0.0,
                    width: 10.0,
                    height: 10.0,
                })
                .collect(),
            md: None,
            blocks: Vec::new(),
            escalate_l2: None,
        }
    }

    fn engine() -> Engine {
        Engine::new(Config::default()).expect("default engine (no L2, no L1 models loaded)")
    }

    // G (no empty page): every branch of the cascade end emits markdown or
    // a non-empty note — the page is never silently empty. With no VLM
    // configured (the default) the local reading is the last resort.

    #[test]
    fn g_vlm_fallback_keeps_local_text_with_note() {
        // A chain-stopped or below-threshold L1 reading is the best text on
        // hand once the VLM is out of reach: it stands, noted.
        let primary = page(&[("some weak text", 0.3)]);
        let (md, rec, note) = engine().vlm_fallback(7, "chain:cjk", &primary, (0, 0));
        assert_eq!(md, "some weak text\n");
        assert_eq!(rec.tier, "L1(chain:cjk)(l2-unavailable)");
        assert!(rec.chars > 0);
        let note = note.expect("note present");
        assert_eq!(note, KEEP_L1_NOTE);
        assert!(!md.trim().is_empty());
    }

    #[test]
    fn g_vlm_fallback_everything_empty_emits_marker() {
        // Nothing readable anywhere: the explicit low-confidence marker
        // (non-empty) so the page is never silently blank.
        let primary = page(&[]);
        let (md, rec, note) = engine().vlm_fallback(9, "gate:conf", &primary, (0, 0));
        assert!(
            md.trim().is_empty(),
            "marker lives in the note, not the body"
        );
        assert_eq!(rec.tier, "L2-vlm(gate:conf)(low-conf)");
        let note = note.expect("note present");
        assert_eq!(note, LOW_CONF_MARKER);
        assert!(!note.trim().is_empty(), "the page itself is never empty");
    }
}
