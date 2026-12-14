//! L1: embedded pure-Rust OCR behind an `L1Engine` trait.
//!
//! There is exactly one L1 engine: the **Indra** pipeline (port of
//! indra-ocr 1.2.0 under `src/l1/indra/`). PP-OCRv6 was removed from the
//! routing path when L2 became the VLM, and then from the codebase; the
//! `crates/ocr` (rusto) dependency remains only for the layout model the
//! optional `--blocks` relabel uses.
//!
//! The Indra weights are `include_bytes!`-embedded (the "one binary" build),
//! or read from `[l1] indra_model_dir` in the packaged release.

use crate::config::L1Config;

/// One text-layer run for the L1 text-layer fusion (plan 0.3.2 T3/T4).
/// Run-level: one item per PDF text run (a pdfium/pdftext segment between
/// line breaks). Coordinates are a **span in the extractor's PDF-user space
/// (bottom-left origin, y-up, points)** — the same frame `l0_blocks` reads —
/// so the L1 engine maps it to the display frame (top-left, y-down) with the
/// same rotation logic as [`crate::blocks`] before assigning it to detected
/// lines. `scale` on [`LayerPage`] turns points into rendered pixels.
#[derive(Debug, Clone)]
pub struct LayerItem {
    /// Span left edge (PDF points, x-right).
    pub x0: f64,
    /// Span bottom edge (PDF points, y-up).
    pub y0: f64,
    /// Span right edge.
    pub x1: f64,
    /// Span top edge.
    pub y1: f64,
    /// The run's text, in content order (spaces preserved).
    pub text: String,
    /// Signed baseline offset vs the body text (super/subscript); 0 = body.
    pub baseline_shift: f64,
    /// Run rotation in degrees CCW from +x (0 = horizontal left-to-right).
    pub rotation: f64,
}

/// A page's usable text layer for the L1 fusion: its runs plus the render
/// geometry needed to map them into the rendered image. `None` at the L1 call
/// means "no text layer" (a scan) or "fusion disabled" — the engine then runs
/// the plain OCR path (byte-identical to before the fusion landed).
#[derive(Debug, Clone)]
pub struct LayerPage {
    /// The page's text runs (spans, PDF-user space, y-up), in content order.
    pub items: Vec<LayerItem>,
    /// The render content box (x0, y0, w, h) in the same PDF-user space.
    pub box_rect: (f64, f64, f64, f64),
    /// The page's `/Rotate` in degrees (0/90/180/270).
    pub rotation: i32,
    /// One item per CHARACTER (the PDFium path) instead of one per text run
    /// (pdf-inspector): a line's runs are then single characters, so the word
    /// gaps come from the character advances, not from the run boundaries.
    pub per_char: bool,
    /// Whether the layer may replace a LINE's text (the text fusion). A page
    /// whose table the model must read keeps its recognizer reading there.
    pub fuse_text: bool,
}

impl LayerPage {
    /// Rendered-pixels-per-point, recovered from the rendered bitmap width and
    /// the render box width (uniform scale). The render may be capped to
    /// `MAX_PAGE_PIXELS`, so this — not `requested_dpi/72` — is the true scale.
    pub fn scale(&self, render_w_px: f64) -> f64 {
        if self.box_rect.2 > 0.0 {
            render_w_px / self.box_rect.2
        } else {
            1.0
        }
    }
}

/// One recognized text line (pixel frame, y-down) with its confidence.
#[derive(Debug, Clone)]
pub struct OcrLine {
    pub text: String,
    /// Per-line recognition confidence (0..1). Feeds the chain's rec-stage
    /// conf criterion, the output-level gate, and the L2→L3 criteria
    /// (mean line conf).
    pub conf: f32,
    /// Bounding box: top, left, width, height (pixels).
    pub top: f32,
    pub left: f32,
    pub width: f32,
    pub height: f32,
}

/// One structured layout block: a labelled region with its text. `label` is
/// one of `crate::blocks::LABELS`; `bbox` is `[x0, y0, x1, y1]` normalized to
/// `[0, 1]` relative to the page (y-down, top-left origin) — the exact
/// coordinate space the layout judge consumes.
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    pub label: &'static str,
    pub bbox: [f64; 4],
    pub text: String,
}

/// A page's OCR result (reading order is the engine's; the orchestrator
/// re-sorts by line top for stable output).
#[derive(Debug, Clone)]
pub struct OcrPage {
    pub lines: Vec<OcrLine>,
    /// Engine markdown, when the engine produces it (Indra: the layout-aware
    /// markdown, table post-filter already applied; PP-OCRv6: `None` — the
    /// orchestrator builds markdown from the lines).
    pub md: Option<String>,
    /// Structured blocks in reading order (`[]` for engines that produce no
    /// layout structure — PP-OCRv6 today). A new output surface: it does not
    /// affect markdown bytes or routing.
    pub blocks: Vec<Block>,
    /// The serial metric chain hit during this page's pipeline run
    /// (plan §2.1): `None` = the chain passed, the L1 output stands;
    /// `Some(tag)` = the chain stopped at stage `tag`
    /// ("det" | "cjk" | "novariant" | "unsure" | "conf" | "chars") and the
    /// orchestrator escalates the page to L2 (PP-OCRv6). The `lines`/`md`
    /// carried with it are the (possibly partial) L1 output kept as the
    /// low-confidence fallback (the G no-empty-page guarantee).
    pub escalate_l2: Option<&'static str>,
}

impl OcrPage {
    /// Tag the page with the chain stage that stopped it (plan §2.1). The
    /// orchestrator reads this to escalate the page to L2 (PP-OCRv6).
    pub fn with_escalate(mut self, tag: Option<&'static str>) -> Self {
        self.escalate_l2 = tag;
        self
    }

    /// Total visible characters (the chain's chars signal).
    pub fn char_count(&self) -> usize {
        self.lines.iter().map(|l| l.text.chars().count()).sum()
    }
    /// Mean per-line confidence (the chain rec-stage / output-gate / L3
    /// conf signal). 1.0 for an empty page.
    pub fn mean_conf(&self) -> f32 {
        if self.lines.is_empty() {
            return 1.0;
        }
        let sum: f32 = self.lines.iter().map(|l| l.conf).sum();
        sum / self.lines.len() as f32
    }
}

/// The L1 engine abstraction. PP-OCRv6 is the v1 implementation; Indra is a
/// reserved slot (feature `indra`) that will implement this trait once its
/// ONNX pipeline is ported to Rust.
pub trait L1Engine: Send {
    /// Name for logs / provenance.
    fn name(&self) -> &str;
    /// Recognize one rendered page (PNG bytes, pixel y-down). `rc` carries
    /// the routing thresholds — the Indra engine evaluates the L1→L2 serial
    /// metric chain (plan §2.1) against it; PP-OCRv6 ignores it.
    fn ocr_page(&mut self, png: &[u8], rc: &crate::config::RouteConfig) -> Result<OcrPage, String>;

    /// `ocr_page` with the page's usable text layer (plan 0.3.2 T3/T4). The
    /// default ignores the layer and runs the plain OCR path, so an engine
    /// that has not implemented the fusion keeps byte-identical output —
    /// this is what keeps `l1_dual`'s `layer = None` gate a 0/48 no-op.
    fn ocr_page_with_layer(
        &mut self,
        png: &[u8],
        rc: &crate::config::RouteConfig,
        _layer: Option<&LayerPage>,
    ) -> Result<OcrPage, String> {
        self.ocr_page(png, rc)
    }

    /// Recognize one page from raw RGBA pixels (row-major, as `firecrawl-pdfium`
    /// renders them). The default re-encodes to PNG with the same encoder the
    /// render path uses and runs the plain path, so an engine that has not
    /// implemented the fast path keeps byte-identical output. Engines whose
    /// input is grayscale (Indra) override this to skip the lossless
    /// encode/decode round trip — see `preproc::Gray::from_rgba`.
    fn ocr_page_rgba(
        &mut self,
        px: &[u8],
        w: u32,
        h: u32,
        rc: &crate::config::RouteConfig,
    ) -> Result<OcrPage, String> {
        let png = crate::render::encode_png(px, w, h)?;
        self.ocr_page(&png, rc)
    }

    /// `ocr_page_rgba` with the page's usable text layer. The default
    /// re-encodes and runs [`ocr_page_with_layer`] (byte-identical output
    /// for engines without the fast path).
    fn ocr_page_rgba_with_layer(
        &mut self,
        px: &[u8],
        w: u32,
        h: u32,
        rc: &crate::config::RouteConfig,
        layer: Option<&LayerPage>,
    ) -> Result<OcrPage, String> {
        let png = crate::render::encode_png(px, w, h)?;
        self.ocr_page_with_layer(&png, rc, layer)
    }
}

/// The Indra engine (feature `indra`): port of the indra-ocr 1.1.2 pipeline,
/// embedded under assets/models/indra/. Page pipeline (P1-P6): preview ->
/// skew -> orientation -> detect -> recognize -> reading order -> markdown,
/// with the table post-filter applied in-engine (the engine's markdown is
/// the post-filtered one).
#[cfg(feature = "indra")]
pub mod indra;

#[cfg(feature = "indra")]
pub struct IndraEngine {
    /// Loaded models + LM tables; drives the page pipeline.
    engine: indra::IndraEngine,
}

#[cfg(feature = "indra")]
impl IndraEngine {
    /// Embedded-model build (feature `embed-models`): the stable entry point
    /// used by the p1–p9 gates and by `build_engine` when no model directory is
    /// configured.
    pub fn new() -> Result<Self, String> {
        Self::new_with(None)
    }

    /// Build from `dir` when given (the packaged layout, e.g. `models/indra`),
    /// else from the embedded blobs.
    pub fn new_with(dir: Option<&std::path::Path>) -> Result<Self, String> {
        let engine = indra::IndraEngine::init_with(dir)?;
        Ok(Self { engine })
    }

    /// Route handwritten line bands to `rec_hw.onnx` (`[l1] hw_route`).
    pub fn set_hw_route(&mut self, on: bool) {
        self.engine.hw_route = on;
    }

    /// Read sideways text lines (`[l1] sideways`).
    pub fn set_sideways(&mut self, on: bool) {
        self.engine.sideways = on;
    }

    /// Read mathematics lines with the math family (`[l1] math_ocr`).
    pub fn set_math_ocr(&mut self, on: bool) {
        self.engine.math_ocr = on;
    }

    /// Apply the local table post-filter (`[l1] table_postfilter`).
    pub fn set_table_postfilter(&mut self, on: bool) {
        self.engine.table_postfilter = on;
    }

    /// Apply the false-table verifier (`[route] table_verify`).
    pub fn set_table_verify(&mut self, on: bool) {
        if !on {
            self.engine.table_verify_head = None;
        }
    }

    /// Use the accept head (`[l1] math_accept_head`).
    pub fn set_math_accept_head(&mut self, on: bool) {
        if !on {
            self.engine.math_accept_head = None;
        }
    }

    /// Apply the math read gate (`[l1] math_read_gate`).
    pub fn set_math_read_gate(&mut self, on: bool) {
        if !on {
            self.engine.math_gate_head = None;
        }
    }

    /// Join a table's header band to the table below it
    /// (`[l1] merge_table_headers`).
    pub fn set_merge_table_headers(&mut self, on: bool) {
        self.engine.merge_table_headers = on;
    }
}

#[cfg(feature = "indra")]
impl L1Engine for IndraEngine {
    fn name(&self) -> &str {
        "indra"
    }

    fn ocr_page(&mut self, png: &[u8], rc: &crate::config::RouteConfig) -> Result<OcrPage, String> {
        let gray = indra::preproc::Gray::from_png(png)?;
        self.engine.ocr_page(&gray, rc)
    }

    /// Fast path: the grayscale page straight from the rendered pixels —
    /// no lossless PNG encode/decode round trip (bit-identical to
    /// `ocr_page` on the same render, see `Gray::from_rgba`).
    fn ocr_page_rgba(
        &mut self,
        px: &[u8],
        w: u32,
        h: u32,
        rc: &crate::config::RouteConfig,
    ) -> Result<OcrPage, String> {
        let gray = indra::preproc::Gray::from_rgba(px, w, h)?;
        self.engine.ocr_page(&gray, rc)
    }

    /// C2 (T4): the fusion entry point. Passes the page's text layer to the
    /// pipeline so covered lines read the exact PDF characters; `None` runs
    /// the plain pipeline (byte-identical to `ocr_page`).
    fn ocr_page_with_layer(
        &mut self,
        png: &[u8],
        rc: &crate::config::RouteConfig,
        layer: Option<&super::LayerPage>,
    ) -> Result<OcrPage, String> {
        let gray = indra::preproc::Gray::from_png(png)?;
        self.engine.ocr_page_with_layer(&gray, rc, layer)
    }

    /// Fast path for the fusion entry (see [`ocr_page_rgba`]).
    fn ocr_page_rgba_with_layer(
        &mut self,
        px: &[u8],
        w: u32,
        h: u32,
        rc: &crate::config::RouteConfig,
        layer: Option<&super::LayerPage>,
    ) -> Result<OcrPage, String> {
        #[cfg(feature = "stage-timing")]
        let __luma = std::time::Instant::now();
        let gray = indra::preproc::Gray::from_rgba(px, w, h)?;
        #[cfg(feature = "stage-timing")]
        crate::stagems::add("luma", __luma.elapsed().as_millis());
        self.engine.ocr_page_with_layer(&gray, rc, layer)
    }
}

/// Build the L1 engine: the Indra pipeline, configured by `[l1]`.
///
/// This is the only engine. A build without the `indra` feature cannot read
/// pages at all, and says so instead of silently degrading.
pub fn build_engine(cfg: &L1Config) -> Result<Box<dyn L1Engine>, String> {
    #[cfg(feature = "indra")]
    {
        let mut eng = IndraEngine::new_with(cfg.indra_model_dir.as_deref())?;
        eng.set_math_ocr(crate::tuning::MATH_OCR);
        eng.set_math_read_gate(crate::tuning::MATH_READ_GATE);
        eng.set_math_accept_head(crate::tuning::MATH_ACCEPT_HEAD);
        eng.set_table_verify(crate::tuning::TABLE_VERIFY);
        eng.set_table_postfilter(crate::tuning::TABLE_POSTFILTER);
        Ok(Box::new(eng))
    }
    #[cfg(not(feature = "indra"))]
    {
        let _ = cfg;
        Err("this build was compiled without the `indra` feature, so it has no \
             OCR engine at all — rebuild with default features"
            .to_string())
    }
}
