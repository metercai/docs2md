//! Routing: the L1→L2 serial metric chain and the VLM gate.
//!
//! The chain is evaluated as the indra pipeline advances — after det, after
//! the script pre-pass, after rec, after assemble — and the first hit stops
//! the pipeline. A hit means the page's local reading is partial by
//! construction, so the orchestrator hands it to the VLM (L2). Every stage
//! reads an intermediate quantity the pipeline already computes (no extra
//! inference); the thresholds live in `[route.chain]` (config.rs, the single
//! source of truth).
//!
//! There is no local L2 engine any more: PP-OCRv6 was removed from the path
//! (it never beat Indra on any page class — see docs/routing.md), so L2 IS
//! the VLM. [`vlm_gate`] decides whether a complete-but-weak reading is worth
//! a VLM attempt; [`output_gate`] is the pipeline-internal variant the Indra
//! rec/assemble stages call. Routing never loads or runs an external layout
//! model (decision B).
use crate::config::RouteConfig;
use crate::l1::OcrPage;

/// The script pre-pass metrics for one page (plan §2.1 [script] stage),
/// computed by `rec::route_script` from the per-line script routing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScriptMetrics {
    /// Total routed lines.
    pub n: usize,
    /// Lines whose raw classifier argmax is the cjk group (a Chinese-major
    /// page goes to the engine that reads Chinese better: PP-OCRv6).
    pub cjk: usize,
    /// Lines the classifier is not sure about (double-read from the base
    /// recognizer).
    pub unsure: usize,
    /// The dominant raw script group (mode; alphabetical tie-break).
    pub dominant: Option<String>,
    /// Whether this build loads a rec variant for the dominant group
    /// (base always counts as loaded).
    pub dominant_has_variant: bool,
}

impl ScriptMetrics {
    pub fn cjk_frac(&self) -> f32 {
        self.frac(self.cjk)
    }
    pub fn unsure_frac(&self) -> f32 {
        self.frac(self.unsure)
    }
    fn frac(&self, k: usize) -> f32 {
        if self.n == 0 {
            0.0
        } else {
            k as f32 / self.n as f32
        }
    }
}

/// Chain-stage tags, in pipeline order: the value carried in
/// `OcrPage.escalate_l2` and in the page's tier string.
pub const TAG_DET: &str = "det";
pub const TAG_CJK: &str = "cjk";
pub const TAG_NOVARIANT: &str = "novariant";
pub const TAG_UNSURE: &str = "unsure";
pub const TAG_CONF: &str = "conf";
pub const TAG_CHARS: &str = "chars";

/// [det] stage (plan §2.1): fewer line boxes than `det_min_lines` => L2 —
/// a near-image page, escalated before any recognition (the whole rec pass
/// is saved).
pub fn chain_det(boxes: usize, rc: &RouteConfig) -> Option<&'static str> {
    if boxes < rc.chain.det_min_lines {
        Some(TAG_DET)
    } else {
        None
    }
}

/// [script] stage (plan §2.1), evaluated after the pre-pass and BEFORE any
/// recognition: the only criterion left is a dominant script group that has no
/// recognizer variant in this build (`TAG_NOVARIANT`).
///
/// The former CJK criteria are **gone**, not merely off: the 100-page Chinese
/// gold set measured Indra + `rec_cjk` at 0.6289 against 0.4836 for the second
/// engine that criterion sent pages to, and the mixed-page set measured +1.9 in
/// the same direction — there was never a page class where escalating on script
/// helped. The unsure (double-read) criterion went the same way: quality-neutral,
/// twice the cost.
pub fn chain_script(sm: &ScriptMetrics) -> Option<&'static str> {
    if sm.n == 0 {
        return None;
    }
    if sm.dominant.is_some() && !sm.dominant_has_variant {
        return Some(TAG_NOVARIANT);
    }
    None
}

/// [rec] / [assemble] output-level gate — the single source of the two
/// output criteria (former G3 `hard_conf` / `min_chars`, new semantics:
/// OR, no char-count precondition on the conf item):
///
/// * mean line conf < `rec_hard_conf`        => `conf`
/// * output characters < `min_chars`         => `chars`
///
/// Callers:
/// * the chain's rec stage passes `chars = usize::MAX` (assemble has not
///   run yet, so only the conf criterion can fire);
/// * the chain's assemble stage passes the real markdown length (conf
///   already passed at the rec stage, so only chars can fire).
pub fn output_gate(chars: usize, mean_conf: f32, rc: &RouteConfig) -> Option<&'static str> {
    if mean_conf < rc.chain.rec_hard_conf {
        Some(TAG_CONF)
    } else if chars < rc.chain.min_chars {
        Some(TAG_CHARS)
    } else {
        None
    }
}

/// Output-size signal for the output-level gate: the engine markdown's
/// length when the engine produces one (Indra), otherwise the line-text
/// total (PP-OCRv6).
pub fn output_chars(page: &OcrPage) -> usize {
    page.md
        .as_ref()
        .map_or_else(|| page.char_count(), |m| m.chars().count())
}

/// The VLM gate (the old `[l3]` gate, now `[l2] min_chars` / `[l2] hard`): a
/// complete-but-weak local reading is worth a VLM attempt.
///
/// * output characters < `min_chars` => `chars` — an empty page (0) hits
///   here; this item covers the mean_conf-of-empty-page = 1.0 trap
///   (plan §1.7), so it is checked first and never depends on the conf item;
/// * mean line conf < `hard`         => `conf` (non-empty pages).
///
/// Only consulted when a VLM is configured: without one the local reading
/// simply stands.
pub fn vlm_gate(chars: usize, mean_conf: f32, min_chars: usize, hard: f32) -> Option<&'static str> {
    if chars < min_chars {
        Some(TAG_CHARS)
    } else if mean_conf < hard {
        Some(TAG_CONF)
    } else {
        None
    }
}

/// [cov] S0 stage (plan 0.3.2 T1'/C3, C3b): a usable-native-text page whose
/// L0 output covers less than `theta` of its complete text layer (the layer
/// holding at least `min_layer` non-whitespace chars) had its extraction
/// broken by the native flattening — reroute to L1. Returns the observed
/// cov when it fires (for logging), `None` otherwise.
///
/// The criterion is `<` (strict): a page covering exactly `theta` keeps the
/// native output. Calibrated on the firecrawl-pdfium per-page text layer
/// (PDFium FPDFText — the full per-page layer; C3b swapped the denominator
/// off pdf-inspector's under-covering positioned API): on OPB-48 the two
/// broken pages sit at cov 0.518 / 0.021 and every healthy page at ≥1.005;
/// on the 623-page fixture the minimum healthy cov is 0.839 and no page
/// falls in 0.6–0.839. θ=0.6 leaves 0.082 above the worst broken page and
/// 0.239 below the best healthy page.
pub fn coverage_should_reroute(
    l0_chars: usize,
    layer_chars: usize,
    theta: f32,
    min_layer: usize,
) -> Option<f32> {
    if layer_chars < min_layer {
        return None; // scan / near-empty: not a candidate
    }
    let cov = l0_chars as f32 / layer_chars as f32;
    if cov < theta {
        Some(cov)
    } else {
        None
    }
}
/// One row of a page's text layer: its runs left-to-right (left, right edges,
/// in points) and the row's glyph height in points.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LayerRow {
    pub runs: Vec<(f32, f32)>,
    pub h: f32,
}

/// Gap between two runs that separates columns, in glyph heights: a word space
/// is well under one height, a cell gutter is several.
const COL_GAP: f32 = 1.2;
/// A column boundary must recur in at least this many rows ...
const COL_MIN_ROWS: usize = 3;
/// ... and at least this many distinct boundaries must recur. Two, because one
/// recurring boundary is a two-column page (a paragraph gutter), not a table.
const COL_MIN_COLS: usize = 2;
/// Rows that must carry the recurring boundaries, so a stray pair of aligned
/// lines (a footer, a heading with a page number) cannot fire on its own. Ten,
/// because the alignment has to persist down the page: on the 402-page OPB
/// sample the pages that lose from rerouting all carried fewer (calibration in
/// `.hermes/qa/2026-12-11-borderless-table-gate.md`).
const COL_MIN_HIT_ROWS: usize = 10;
/// Boundary-match tolerance, as a fraction of the page width.
const COL_TOL: f32 = 0.02;

/// Does this page's text layer look like it carries a table (a grid of cells)
/// even though nothing drew its borders?
///
/// A borderless table leaves no ruling lines for the L0 extractor to find, so
/// its text layer reaches the native path as flat prose. Its geometry, though,
/// still shows the grid: several column boundaries (a run-to-run gap of more
/// than one glyph height) that recur at the same x across consecutive rows.
/// This is the zero-model, geometry-only detector for that case — it reads the
/// per-character boxes the coverage gate already asks PDFium for, and never
/// renders or runs a model.
///
/// `page_w` is the page's content width in points (the match tolerance is a
/// fraction of it). A two-column prose page has one recurring boundary and does
/// not fire; neither does a single-column page, however wide its word gaps.
pub fn looks_tabular(rows: &[LayerRow], page_w: f32) -> bool {
    let st = tabular_stats(rows, page_w);
    st.cols >= COL_MIN_COLS && st.rows_hit >= COL_MIN_HIT_ROWS
}

/// The evidence behind [`looks_tabular`], for logs and calibration.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TabularStats {
    /// Rows of the page's text layer.
    pub rows: usize,
    /// Distinct x positions that recur as a column-sized gap in at least
    /// [`COL_MIN_ROWS`] rows.
    pub cols: usize,
    /// Distinct rows that carry at least one of those boundaries.
    pub rows_hit: usize,
}

/// Measure the grid in a page's text layer: how many column boundaries recur,
/// and across how many rows. [`looks_tabular`] is this plus the thresholds.
pub fn tabular_stats(rows: &[LayerRow], page_w: f32) -> TabularStats {
    let tol = page_w.max(1.0) * COL_TOL;
    let mut st = TabularStats {
        rows: rows.len(),
        ..TabularStats::default()
    };
    // (boundary x, row index) for every column-sized gap on the page.
    let mut hits: Vec<(f32, usize)> = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        let h = if r.h > 0.0 { r.h } else { 1.0 };
        for w in r.runs.windows(2) {
            let gap = w[1].0 - w[0].1;
            if gap >= COL_GAP * h {
                hits.push(((w[0].1 + w[1].0) * 0.5, i));
            }
        }
    }
    if hits.len() < COL_MIN_COLS * COL_MIN_ROWS {
        return st;
    }
    hits.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    // Greedy clustering in x: each cluster is one candidate column boundary,
    // and its weight is the number of DISTINCT rows that put a gap in it (a
    // single row with many gaps is one wide-spaced line, not a grid).
    let mut rows_hit = std::collections::BTreeSet::new();
    let mut i = 0;
    while i < hits.len() {
        let base = hits[i].0;
        let mut j = i;
        let mut seen = std::collections::BTreeSet::new();
        while j < hits.len() && hits[j].0 - base <= tol {
            seen.insert(hits[j].1);
            j += 1;
        }
        if seen.len() >= COL_MIN_ROWS {
            st.cols += 1;
            rows_hit.extend(seen);
        }
        i = j;
    }
    st.rows_hit = rows_hit.len();
    st
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::L3Config;

    fn rc() -> RouteConfig {
        RouteConfig::default()
    }

    // --- [det] ----------------------------------------------------------

    #[test]
    fn det_below_min_escalates() {
        assert_eq!(chain_det(0, &rc()), Some(TAG_DET));
        assert_eq!(chain_det(2, &rc()), Some(TAG_DET));
    }

    #[test]
    fn det_at_or_above_min_passes() {
        assert_eq!(chain_det(3, &rc()), None);
        assert_eq!(chain_det(40, &rc()), None);
    }

    // --- [script] -------------------------------------------------------

    fn sm(n: usize, cjk: usize, unsure: usize) -> ScriptMetrics {
        ScriptMetrics {
            n,
            cjk,
            unsure,
            dominant: Some(if cjk >= n - cjk {
                "cjk".to_string()
            } else {
                "base".to_string()
            }),
            dominant_has_variant: true,
        }
    }

    #[test]
    fn script_empty_never_fires() {
        assert_eq!(chain_script(&ScriptMetrics::default()), None);
    }

    #[test]
    fn script_never_escalates_on_script_alone() {
        // The CJK / unsure criteria are deleted (gold set: Indra + rec_cjk
        // reads Chinese better than any second engine, and the unsure leg was
        // neutral). A page that is mostly CJK, or entirely unsure, stays L1.
        assert_eq!(chain_script(&sm(40, 30, 0)), None);
        assert_eq!(chain_script(&sm(40, 10, 0)), None);
        assert_eq!(chain_script(&sm(40, 0, 40)), None);
        assert_eq!(chain_script(&sm(40, 30, 30)), None);
    }

    #[test]
    fn script_novariant_escalates() {
        let mut s = sm(40, 0, 0);
        s.dominant = Some("math".to_string());
        s.dominant_has_variant = false;
        assert_eq!(chain_script(&s), Some(TAG_NOVARIANT));
    }

    // --- [rec] / [assemble] output gate ---------------------------------

    #[test]
    fn gate_low_conf_escalates() {
        // mean conf 0.4 (< 0.5) escalates regardless of output size
        // (former G3 required chars < min_chars first; that precondition is
        // gone).
        assert_eq!(output_gate(5000, 0.4, &rc()), Some(TAG_CONF));
        // usize::MAX keeps only the conf criterion live (chain rec stage).
        assert_eq!(output_gate(usize::MAX, 0.4, &rc()), Some(TAG_CONF));
    }

    #[test]
    fn gate_low_conf_but_long_output_escalates() {
        // high-output low-conf page: the former G3 said Ok, the chain says
        // conf (plan §2.1: mean_conf < 0.5 with no char precondition).
        assert_eq!(output_gate(5000, 0.3, &rc()), Some(TAG_CONF));
    }

    #[test]
    fn gate_short_output_escalates() {
        // 20 chars (< 60), healthy conf => chars.
        assert_eq!(output_gate(20, 0.9, &rc()), Some(TAG_CHARS));
        assert_eq!(output_gate(0, 0.9, &rc()), Some(TAG_CHARS));
    }

    #[test]
    fn gate_conf_wins_over_chars() {
        // both fire: the gate checks conf first (the chain evaluates the
        // conf criterion at the earlier rec stage).
        assert_eq!(output_gate(20, 0.3, &rc()), Some(TAG_CONF));
    }

    #[test]
    fn gate_healthy_passes() {
        assert_eq!(output_gate(300, 0.9, &rc()), None);
        assert_eq!(output_gate(60, 0.5, &rc()), None);
        // boundaries: conf exactly 0.5 passes (criterion is `<`), chars
        // exactly 60 passes.
    }

    // --- VLM gate (former L2→L3 gate; now `[l2] min_chars` / `hard`) -----

    fn gate() -> (usize, f32) {
        (L3Config::default().min_chars, L3Config::default().hard)
    }

    #[test]
    fn vlm_short_output_escalates() {
        let (min_chars, hard) = gate();
        // 20 chars (< 30), healthy conf => chars.
        assert_eq!(vlm_gate(20, 0.9, min_chars, hard), Some(TAG_CHARS));
        // an empty page (0 chars) hits here — the item that covers the
        // mean_conf-of-empty-page = 1.0 trap (plan §1.7).
        assert_eq!(vlm_gate(0, 1.0, min_chars, hard), Some(TAG_CHARS));
    }

    #[test]
    fn vlm_low_conf_escalates() {
        let (min_chars, hard) = gate();
        // a non-empty page with mean conf below 0.5 => conf.
        assert_eq!(vlm_gate(5000, 0.4, min_chars, hard), Some(TAG_CONF));
        // boundary: conf exactly 0.5 passes (criterion is `<`).
        assert_eq!(vlm_gate(5000, 0.5, min_chars, hard), None);
    }

    #[test]
    fn vlm_chars_wins_over_conf() {
        let (min_chars, hard) = gate();
        // both fire: the chars item is listed first (plan §2.2) and is
        // the empty-page cover.
        assert_eq!(vlm_gate(20, 0.3, min_chars, hard), Some(TAG_CHARS));
    }

    #[test]
    fn vlm_healthy_passes() {
        let (min_chars, hard) = gate();
        assert_eq!(vlm_gate(300, 0.9, min_chars, hard), None);
        // boundary: exactly 30 chars passes.
        assert_eq!(vlm_gate(30, 0.9, min_chars, hard), None);
    }
    // --- [cov] S0 coverage gate (plan 0.3.2 T1'/C3) ---------------------

    #[test]
    fn cov_small_layer_never_fires() {
        // layer below min_layer is not a candidate, no matter how low cov.
        assert_eq!(coverage_should_reroute(0, 0, 0.5, 200), None);
        assert_eq!(coverage_should_reroute(10, 199, 0.5, 200), None);
    }

    #[test]
    fn cov_fires_at_min_layer() {
        // exactly min_layer with low coverage fires.
        assert_eq!(coverage_should_reroute(50, 200, 0.5, 200), Some(0.25));
    }

    #[test]
    fn cov_at_theta_passes() {
        // the criterion is `<`: covering exactly theta keeps the native
        // output (the healthy side of the calibration split).
        assert_eq!(coverage_should_reroute(1000, 2000, 0.5, 200), None);
        // just below fires.
        assert_eq!(coverage_should_reroute(999, 2000, 0.5, 200), Some(0.4995));
    }

    #[test]
    fn cov_above_theta_passes() {
        assert_eq!(coverage_should_reroute(1600, 2000, 0.5, 200), None);
    }

    #[test]
    fn cov_theta_is_configurable() {
        // theta = 0.7: a 0.5-coverage page now fires.
        assert_eq!(coverage_should_reroute(1000, 2000, 0.7, 200), Some(0.5));
        assert_eq!(coverage_should_reroute(1600, 2000, 0.7, 200), None);
    }

    #[test]
    fn cov_calibrated_values_fire() {
        // The two OPB-48 broken pages under the C3b firecrawl denominator
        // (plan §0.3): odot (1654/3190 ≈ 0.518) and the olmo table page
        // (94/4367 ≈ 0.021). Both fire at θ=0.6 (odot needs θ>0.518).
        let a = coverage_should_reroute(1654, 3190, 0.6, 200);
        assert!(a.is_some() && (a.unwrap() - 0.5185).abs() < 1e-3);
        let b = coverage_should_reroute(94, 4367, 0.6, 200);
        assert!(b.is_some() && (b.unwrap() - 0.0215).abs() < 1e-3);
        // A healthy page (cov ≥1.005 on OPB-48) stays native at θ=0.6.
        assert_eq!(coverage_should_reroute(3001, 2986, 0.6, 200), None);
    }

    // --- looks_tabular (borderless tables) --------------------------------

    /// A row of runs at the given (left, right) extents, 10 pt tall.
    fn row(runs: &[(f32, f32)]) -> LayerRow {
        LayerRow {
            runs: runs.to_vec(),
            h: 10.0,
        }
    }

    /// `n` rows of a 3-column grid: runs at 50..150, 300..400, 550..650 on an
    /// 800-point-wide page (two ~150 pt gutters, far above one glyph height).
    fn grid(n: usize) -> Vec<LayerRow> {
        (0..n)
            .map(|_| row(&[(50.0, 150.0), (300.0, 400.0), (550.0, 650.0)]))
            .collect()
    }

    #[test]
    fn grid_of_cells_is_tabular() {
        let st = tabular_stats(&grid(12), 800.0);
        assert_eq!((st.rows, st.cols, st.rows_hit), (12, 2, 12));
        assert!(looks_tabular(&grid(12), 800.0));
    }

    #[test]
    fn single_column_prose_is_not_tabular() {
        // One run per row: a sentence, however wide its word gaps.
        let rows: Vec<LayerRow> = (0..20).map(|_| row(&[(50.0, 750.0)])).collect();
        assert!(!looks_tabular(&rows, 800.0));
        // A single wide-spaced line is not a grid either (one row, three runs).
        assert!(!looks_tabular(
            &[row(&[(50.0, 100.0), (300.0, 350.0), (600.0, 700.0)])],
            800.0
        ));
    }

    #[test]
    fn two_column_prose_is_not_tabular() {
        // Two runs per row, one recurring gutter: one boundary, below
        // COL_MIN_COLS, so a two-column page stays native.
        let rows: Vec<LayerRow> = (0..20)
            .map(|_| row(&[(50.0, 350.0), (450.0, 750.0)]))
            .collect();
        assert_eq!(tabular_stats(&rows, 800.0).cols, 1);
        assert!(!looks_tabular(&rows, 800.0));
    }

    #[test]
    fn short_aligned_block_is_not_tabular() {
        // Nine rows of the same grid: below COL_MIN_HIT_ROWS (10), the
        // alignment is too short to be a table (a footer pair, a masthead).
        assert_eq!(tabular_stats(&grid(9), 800.0).rows_hit, 9);
        assert!(!looks_tabular(&grid(9), 800.0));
    }

    #[test]
    fn word_gaps_do_not_count_as_columns() {
        // Runs separated by less than one glyph height are words, not cells.
        let rows: Vec<LayerRow> = (0..20)
            .map(|_| row(&[(50.0, 100.0), (105.0, 150.0), (155.0, 200.0)]))
            .collect();
        assert_eq!(tabular_stats(&rows, 800.0).cols, 0);
        assert!(!looks_tabular(&rows, 800.0));
    }

    #[test]
    fn walls_are_matched_within_tolerance() {
        // Boundaries drift by 8 pt across rows on an 800 pt page (±1% < 2%
        // tolerance), which one table on a scanned page does.
        let rows: Vec<LayerRow> = (0..12)
            .map(|i| {
                let d = (i % 3) as f32 * 8.0;
                row(&[(50.0, 150.0), (300.0 + d, 400.0 + d), (550.0, 650.0)])
            })
            .collect();
        assert!(looks_tabular(&rows, 800.0));
    }
    // --- output_chars ---------------------------------------------------

    #[test]
    fn output_chars_prefers_markdown() {
        let p = OcrPage {
            lines: vec![],
            md: Some("abcd".to_string()),
            blocks: Vec::new(),
            escalate_l2: None,
        };
        assert_eq!(output_chars(&p), 4);
        let q = OcrPage {
            lines: vec![],
            md: None,
            blocks: Vec::new(),
            escalate_l2: None,
        };
        assert_eq!(output_chars(&q), 0);
    }
}
