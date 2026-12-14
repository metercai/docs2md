//! Frozen tuning constants.
//!
//! Everything in this module used to be a config key. Each value is the one
//! that measured best on the two benchmarks (see `docs/benchmarks.md` for the
//! full numbers and `docs/config.md` for the reasoning); exposing them as
//! configuration only created combinations nobody had measured. To A/B one of
//! them again, flip the constant here and rebuild — the call sites read these
//! and nothing else.
//!
//! What stays configurable is what depends on the deployment rather than on
//! quality: model paths, the VLM endpoint and its service knobs, the render
//! DPI and the page-worker count (memory), and the output shape.

// ── L0 ──────────────────────────────────────────────────────────────────

/// L0 heading heuristic: a line is a heading when its median span font size is
/// at least this multiple of the page's body size.
pub const HEADING_SIZE_RATIO: f64 = 1.2;
/// … and at least this fraction of its spans are bold.
pub const HEADING_BOLD_FRAC: f64 = 0.5;
/// Read formulas out of the PDF text layer (zero-model, `mathlatex`). ON: the
/// gold run moved `olmo_arxiv_math` math 0.1322 -> 0.1495 with OPB-48 flat.
pub const MATH_LATEX: bool = true;

// ── L1 / Indra ──────────────────────────────────────────────────────────

/// Read mathematics lines with the encoder-decoder family. ON: OPB-48 text
/// 0.5606 -> 0.6742 after the cache-stride fix.
pub const MATH_OCR: bool = true;
/// Skip a flagged math line whose reading would not be used (time only).
/// ON: the full corpus 40m00s -> 36m26s with the same tests.
pub const MATH_READ_GATE: bool = true;
/// Decide a reading with the learned accept head, and take it back on a table
/// line after the layout. ON: full OPB tables 65.5 -> 66.0, headline 72.0 -> 72.2.
pub const MATH_ACCEPT_HEAD: bool = true;
/// The learned false-table verifier. ON: decisions match the product block by
/// block; ODL TEDS 0.8017 -> 0.8123.
pub const TABLE_VERIFY: bool = true;
/// The local table post-filter (compaction / confidence / caption rules). ON;
/// the product has no such heuristic — its filter is `TABLE_VERIFY`.
pub const TABLE_POSTFILTER: bool = true;

// ── Routing ─────────────────────────────────────────────────────────────

/// Reroute a page whose L0 output covers less than `COV_THETA` of its text
/// layer (at least `COV_MIN_LAYER` chars) — the native extraction is broken.
pub const COVERAGE_GATE: bool = true;
/// The coverage threshold: 0.6 leaves 0.082 above the worst broken page and
/// 0.239 below the best healthy one (623-page fixture).
pub const COV_THETA: f32 = 0.6;
/// A page needs at least this many non-whitespace layer characters before the
/// coverage gate considers it at all.
pub const COV_MIN_LAYER: usize = 200;
/// Reroute a BORDERLESS table (its text layer is flat prose, its geometry a
/// grid) to L1. ON: the 2026-12-11 measurement moved the table family.
pub const TABLE_GATE: bool = true;
/// Reroute a formula-bearing text page to L1 so the math reader sees it. ON.
pub const MATH_GATE: bool = true;
/// Send a page with NO text layer at all straight to the VLM (when one is
/// configured): handwriting, degraded scans, image tables.
pub const SCANS_TO_VLM: bool = true;

// ── Text-layer fusion ───────────────────────────────────────────────────

/// Feed the page's PDF text layer into L1: covered lines take the layer's exact
/// characters. ON: full OPB 69.57 -> 71.5.
pub const LAYER_FUSION: bool = true;
/// Read the layer at character resolution (per-glyph boxes) instead of one box
/// per run, with word gaps from the character advances. ON: 71.5 -> 71.7 and
/// ODL 0.8759 -> 0.8779.
pub const LAYER_CHARS: bool = true;
/// Restrict fusion to formula-bearing pages. OFF: with the character advances
/// fusing every non-table page is better on both benches.
pub const LAYER_FUSION_MATH_ONLY: bool = false;
/// Keep the native L0 table when the L1 reading carries formulas the native one
/// flattens. ON: full OPB present +63 tests, headline 71.7 -> 71.9.
pub const TABLE_KEEP_MATH: bool = true;
