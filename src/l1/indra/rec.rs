//! P3: greedy line recognition (port of pipeline.recognize / line_groups).
//!
//! A page's line boxes are cropped to ink maps (P1 primitives), routed to a
//! recognizer group by script.onnx (`line_groups`), each group's recognizer is
//! run on width-batched padded crops, and the per-timestep argmax output is
//! collapsed (CTC: drop blanks and merge runs) to the line text. The group
//! whose reading has the higher confidence wins a double-read line (the
//! classifier's unsure lines are read by base as well). A line under
//! `MIN_CONF` comes back empty.
//!
//! The recognizer output `ids` is the per-timestep argmax (blanks and repeats
//! included); the CTC collapse happens here, not in the ONNX graph. The
//! language-model beam search (plan P4) is NOT applied in this stage — the P3
//! gate compares the pure greedy reading (the reference generator disables
//! the LM to match).

use crate::l1::indra::lm::beam_search;
use crate::l1::indra::markdown::Tok;
use crate::l1::indra::preproc::{self, Gray, InkMap};
use crate::l1::indra::{IndraEngine, Session};

use rayon::prelude::*;

/// A recognized line (the greedy reading).
#[derive(Debug, Clone)]
pub struct Line {
    pub text: String,
    pub conf: f32,
    /// The group whose reading won ("base" when the classifier is unsure or
    /// the line is base-routed).
    pub group: String,
    /// Page x of each kept CTC step (token mapping for the order stage, P5).
    pub xs: Vec<f64>,
    /// Token ids paired with `xs` (the P6 split/tidy/gutter/markdown stages
    /// re-decode text from the ids, exactly as the product's
    /// `(token id, page x)` rec tokens). Empty for a low-confidence line.
    pub toks: Vec<Tok>,
}

/// Lines under this mean CTC peak probability come back with no text.
pub const MIN_CONF: f32 = 0.5;
/// A line goes to its group's recognizer only when the classifier is surer
/// than this; unsure lines are read by base as well.
pub const ROUTE_SURE: f32 = 0.95;
// Language-model beam search (pipeline constants): a greedy reading whose
// mean peak conf falls in [MIN_CONF, gate) is re-read by the CTC prefix beam;
// meta.json "lm_params" may override a group's alpha/beta/gate.
pub const LM_GATE: f64 = 0.9;
pub const LM_ALPHA: f64 = 0.5;
pub const LM_BETA: f64 = 1.5;
pub const LM_BEAM: usize = 8;

/// How many alternatives per step the plain-logits path keeps for the beam —
/// the same 8 the extended export carries.
const TOP_K: usize = 8;
/// A class under this probability at a step is not tried by the beam.
pub const LM_CAND_FLOOR: f64 = 3e-3;
/// Width-batch limits (pipeline.width_batches defaults).
const BATCH_MAX: usize = 64;
const BATCH_RATIO: f64 = 1.3;
const BATCH_MIN_W: i32 = 64;
const BATCH_MAX_AREA: i32 = 64 * 640;

/// Per-line script-group routing (port of pipeline.line_groups): the group
/// whose recognizer reads the line, whether the classifier is sure of it
/// (max probability over `ROUTE_SURE`), and the raw classifier argmax (the
/// script class BEFORE the "no rec variant for it" fallback to base).
/// `names` follows `crops` order. A group without its recognizer is read by
/// base.
pub fn line_groups(
    script: &Session,
    crops: &[InkMap],
    script_groups: &[String],
    group_names: &[&str],
) -> (Vec<String>, Vec<bool>, Vec<String>) {
    let n = crops.len();
    let mut out = vec!["base".to_string(); n];
    let mut sure = vec![true; n];
    let mut raw = vec!["base".to_string(); n];
    if n == 0 {
        return (out, sure, raw);
    }
    let widths: Vec<i32> = crops.iter().map(|c| c.w as i32).collect();
    for part in preproc::width_batches(&widths, BATCH_MAX, BATCH_RATIO, BATCH_MIN_W, BATCH_MAX_AREA)
    {
        let idx: Vec<usize> = part;
        let batch: Vec<&InkMap> = idx.iter().map(|&i| &crops[i]).collect();
        let (arr, widths_in) = preproc::pad_batch(&batch, preproc::WIDTH_MULTIPLE);
        let h = batch[0].h;
        let wm = arr.len() / (idx.len() * h);
        // rten rejects script-model inputs narrower than 32 px (a MaxPool
        // layer sees W=1 and errors), where ORT runs them fine. Such narrow
        // lines are exactly the ones the classifier can't be sure of (a 22px
        // crop carries no script signal), and unsure lines are read by the
        // base recognizer from the tall crops, which accept any width — the
        // same path Python's own routing takes for them. So a failed run
        // degrades the whole batch to base/unsure instead of panicking.
        let o = match script.run_fi(
            "x",
            &[idx.len(), 1, h, wm],
            &arr,
            "widths",
            &[idx.len()],
            &widths_in,
        ) {
            Ok(o) => o,
            Err(_) => {
                for &j in &idx {
                    sure[j] = false;
                }
                continue;
            }
        };
        let p = o[0].as_float().expect("script probs");
        for (k, &j) in idx.iter().enumerate() {
            let row = &p[k * 4..k * 4 + 4];
            let (ai, pk) = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            let g = script_groups.get(ai).map(|s| s.as_str()).unwrap_or("base");
            raw[j] = g.to_string();
            out[j] = if group_names.contains(&g) {
                g.to_string()
            } else {
                "base".to_string()
            };
            sure[j] = *pk > ROUTE_SURE;
        }
    }
    (out, sure, raw)
}

/// The script pre-pass (plan §2.1): the line crops (window-1 for the group
/// recognizers + the script classifier, window-`rec_window` for the base
/// recognizer) plus the per-line script routing, computed ONCE per page. It
/// is the pre-pass `recognize_crops` used to run internally; lifting it out
/// lets the L1→L2 chain evaluate the script-stage criteria (cjk / unsure /
/// no-rec-variant line fractions) BEFORE any recognition, so a page that
/// escalates at the script stage saves the whole recognition pass.
pub struct RouteScript {
    /// Window-1 crops (group recognizers + the script classifier).
    pub crops: Vec<InkMap>,
    /// Window-`rec_window` crops (the base recognizer); the window-1 crops
    /// when `rec_window == 1`.
    pub tall: Vec<InkMap>,
    /// The page is a vertical one turned a quarter turn (every line is CJK).
    pub vertical: bool,
    /// Per-line routed group (base fallback already applied; the vertical
    /// page is all "cjk").
    pub names: Vec<String>,
    /// Per-line classifier-sure flag (vertical page: all sure).
    pub sure: Vec<bool>,
    /// Per-line raw classifier argmax (before the base fallback): the
    /// "no rec variant" chain criterion reads this.
    pub raw: Vec<String>,
    /// Per-line: `hw.onnx` reads the line band as handwritten (indra 1.2.0).
    /// Those lines are read by `rec_hw.onnx` instead of the script group.
    pub hw: Vec<bool>,
    /// The handwriting recognizer's crops, at `rec_hw_height` x
    /// `rec_hw_window`; `None` for a line that is not routed there.
    pub hw_crops: Vec<Option<InkMap>>,
}

impl RouteScript {
    /// The chain's [script]-stage metrics (plan §2.1), per-line counts over
    /// the RAW classifier argmax (before the base fallback — the chain asks
    /// "what script does this page have", not "which recognizer runs").
    /// `loaded`: the script groups this build has a rec variant for
    /// (`engine.rec.keys()`); base always counts as loaded.
    pub fn metrics(&self, loaded: &[&str]) -> crate::route::ScriptMetrics {
        let n = self.raw.len();
        let cjk = self.raw.iter().filter(|g| g.as_str() == "cjk").count();
        let unsure = self.sure.iter().filter(|&s| !s).count();
        // dominant: mode of the raw argmax (BTreeMap key order gives a
        // deterministic alphabetical tie-break).
        let mut dominant: Option<String> = None;
        if n > 0 {
            let mut counts: std::collections::BTreeMap<&str, usize> =
                std::collections::BTreeMap::new();
            for g in &self.raw {
                *counts.entry(g.as_str()).or_insert(0) += 1;
            }
            dominant = counts
                .iter()
                .max_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(b.0)))
                .map(|(g, _)| g.to_string());
        }
        let dominant_has_variant = dominant
            .as_deref()
            .map(|d| d == "base" || loaded.contains(&d))
            .unwrap_or(true);
        crate::route::ScriptMetrics {
            n,
            cjk,
            unsure,
            dominant,
            dominant_has_variant,
        }
    }
}

/// Run the script pre-pass for one page (crop + route). See [`RouteScript`].
pub fn route_script(
    engine: &IndraEngine,
    gray: &Gray,
    boxes: &[[f64; 4]],
    vertical: bool,
) -> RouteScript {
    let n = boxes.len();
    let height = engine.meta.rec_height as usize;
    let window = engine.meta.rec_window.max(1) as usize;
    let dark: Vec<Option<bool>> = boxes
        .par_iter()
        .map(|b| Some(preproc::is_dark_line(gray, *b)))
        .collect();
    // Zero-risk parallel: each line's crop is an independent pure function of
    // (gray, box, dark[i]); collect preserves page order.
    let crop = |win: usize| -> Vec<InkMap> {
        boxes
            .par_iter()
            .enumerate()
            .map(|(i, b)| {
                preproc::crop_line(
                    gray,
                    *b,
                    height,
                    preproc::PAD_Y,
                    preproc::PAD_X,
                    4096,
                    win,
                    dark[i],
                )
            })
            .collect()
    };
    let crops = crop(1);
    let tall = if window > 1 {
        crop(window)
    } else {
        crops.clone()
    };
    let group_names: Vec<&str> = engine
        .meta
        .script_groups
        .iter()
        .map(|s| s.as_str())
        .filter(|g| *g != "base" && engine.rec.contains_key(*g))
        .collect();
    let (names, sure, raw) = if n == 0 {
        (vec![], vec![], vec![])
    } else if vertical && group_names.contains(&"cjk") {
        // A vertical page's lines are CJK columns (characters on their
        // side): the CJK recognizer reads all of them. The chain sees this
        // as a 100 % cjk page (plan §2.1 vertical boundary).
        (
            vec!["cjk".to_string(); n],
            vec![true; n],
            vec!["cjk".to_string(); n],
        )
    } else {
        line_groups(
            &engine.script,
            &crops,
            &engine.meta.script_groups,
            &group_names,
        )
    };
    // Handwriting (indra 1.2.0): `hw.onnx` reads each line band at the base
    // height; a line it calls handwritten (`p >= hw_route_min`) is re-cropped at
    // the handwriting recognizer's own height and window.
    let hw: Vec<bool> = if n == 0 || !engine.hw_route {
        vec![false; n]
    } else {
        hw_lines(engine, &crops)
    };
    let hh = engine.meta.rec_hw_height.max(1) as usize;
    let hw_win = engine.meta.rec_hw_window.max(1) as usize;
    let hw_crops: Vec<Option<InkMap>> = if hw.iter().any(|&b| b) {
        boxes
            .par_iter()
            .enumerate()
            .map(|(i, b)| {
                hw[i].then(|| {
                    // The product masks ruling lines out of the crop the
                    // handwriting recognizer reads (`crop_lines(..., self.mask)`).
                    preproc::mask_rules(&preproc::crop_line(
                        gray,
                        *b,
                        hh,
                        preproc::PAD_Y,
                        preproc::PAD_X,
                        4096,
                        hw_win,
                        dark[i],
                    ))
                })
            })
            .collect()
    } else {
        vec![None; n]
    };
    RouteScript {
        crops,
        tall,
        vertical,
        names,
        sure,
        raw,
        hw,
        hw_crops,
    }
}

/// `hw.onnx` on a page's window-1 line crops: `true` where its handwritten
/// probability is at least `meta.hw_route_min` (the product's `hw_lines`).
fn hw_lines(engine: &IndraEngine, crops: &[InkMap]) -> Vec<bool> {
    const BATCH: usize = 64;
    let mut out = vec![false; crops.len()];
    let widths: Vec<i32> = crops.iter().map(|c| c.w as i32).collect();
    for part in preproc::width_batches(&widths, BATCH, 1.3, 64, 64 * 640) {
        let idx: Vec<usize> = part;
        let batch: Vec<&InkMap> = idx.iter().map(|&i| &crops[i]).collect();
        let (arr, widths_in) = preproc::pad_batch(&batch, preproc::WIDTH_MULTIPLE);
        let h = batch[0].h;
        let wm = arr.len() / (idx.len() * h);
        let o = match engine.hw_cls.run_fi(
            "x",
            &[idx.len(), 1, h, wm],
            &arr,
            "widths",
            &[idx.len()],
            &widths_in,
        ) {
            Ok(o) => o,
            Err(_) => return out,
        };
        let Some(p) = o[0].as_float() else { return out };

        for (k, &i) in idx.iter().enumerate() {
            if let Some(&v) = p.get(k) {
                out[i] = v >= engine.meta.hw_route_min;
            }
        }
    }
    out
}

/// Greedy recognition of a page's pre-routed lines (port of the
/// pipeline.recognize core): `rs` is the [`route_script`] pre-pass output,
/// `boxes` the line boxes in page pixels (for the token x mapping). Returns
/// one `Line` per crop.
pub fn recognize_groups(
    engine: &IndraEngine,
    rs: &RouteScript,
    boxes: &[[f64; 4]],
    gray: &Gray,
) -> Vec<Line> {
    /// The handwriting pass (product `recognize`'s first pass): base-group lines
    /// that `hw.onnx` calls handwritten are read by `rec_hw` instead. Ported in
    /// full, OFF: on the OPB handwriting suites the pass costs far more than it
    /// gains — 68 pages, text 3.74 -> 1.56 (both the handwriting samples and the
    /// frbench scans), because our crops are not the ones `rec_hw` was trained on
    /// and the classifier's 0.95 threshold fires on print. Flip to `true` to
    /// re-test; the routing is base-only, as the product has it.
    const HW_ROUTE: bool = false;

    let crops = &rs.crops;
    let tall = &rs.tall;
    let n = crops.len();
    let mut out: Vec<Option<Line>> = vec![None; n];
    let mut best_conf = vec![-1.0f32; n];
    /// Short (glyph-like) base lines — a lone `%`, a two-digit cell — read from
    /// the window-1 crop instead of the tall one. OFF, measured: on 40 table
    /// pages the table score drops 71.25 -> 40.00, because base's recognizer is
    /// trained on the tall window and loses the vertical context that separates a
    /// glyph from a rule or a neighbouring row. The hypothesis it tests — that
    /// the tall crop is what turns `%` into `6` on a table header — is therefore
    /// wrong, and the header-cell difference is a crop/rendering difference, not a
    /// window choice.
    const SHORT_LINE_RESCUE: bool = false;
    /// A box is "glyph-like" when it is at most this many line heights wide.
    const SHORT_LINE_RATIO: f64 = 3.0;
    if n == 0 {
        return vec![];
    }
    // The group recognizers (everything but base, and only the ones this
    // build actually has loaded — a group without its recognizer must not be
    // scheduled, its lines are already base-routed).
    let group_names: Vec<&str> = rs
        .names
        .iter()
        .filter(|g| g.as_str() != "base" && engine.rec.contains_key(g.as_str()))
        .fold(Vec::new(), |mut v, g| {
            if !v.contains(&g.as_str()) {
                v.push(g.as_str());
            }
            v
        });

    // A vertical page's lines are CJK columns (characters on their side); the
    // CJK recognizer reads all of them (recognize: vertical branch). Otherwise
    // the script pre-pass routes each line.
    let groups: Vec<(&str, Vec<usize>, bool)> = if rs.vertical && group_names.contains(&"cjk") {
        let mut v = vec![("cjk", (0..n).filter(|&j| !rs.hw[j]).collect(), false)];
        let hw_sel: Vec<usize> = (0..n).filter(|&j| rs.hw[j]).collect();
        if !hw_sel.is_empty() {
            v.push(("hw", hw_sel, false));
        }
        v
    } else {
        // Grouping exactly as recognize(): base reads its own group's
        // lines plus every line the pre-pass marked UNSURE (read from
        // the tall crops); each group recognizer reads only the lines
        // routed to it (window-1).
        let mut base_sel: Vec<usize> = (0..n)
            .filter(|&j| !rs.hw[j] && (rs.names[j] == "base" || !rs.sure[j]))
            .collect();
        // The handwriting pass (product `recognize`, first pass): the base
        // group's lines go through `hw.onnx`, and the ones it calls handwritten
        // are read by `rec_hw` instead — only base lines, never a group's
        // (a CJK line read with the Latin handwriting vocabulary is a loss).
        let mut hw_moved: Vec<usize> = Vec::new();
        if HW_ROUTE && !rs.vertical && !base_sel.is_empty() {
            let sel_crops: Vec<InkMap> = base_sel.iter().map(|&j| crops[j].clone()).collect();
            let hw = hw_lines(engine, &sel_crops);
            let mut keep = Vec::with_capacity(base_sel.len());
            for (k, &j) in base_sel.iter().enumerate() {
                if hw.get(k).copied().unwrap_or(false) {
                    hw_moved.push(j);
                } else {
                    keep.push(j);
                }
            }
            base_sel = keep;
        }
        // Glyph-like base lines (a lone `%`, a single letter, a two-digit cell)
        // read from the window-1 crop instead of the tall one: the tall window
        // is there to give a text line vertical context, but for a one-glyph box
        // inside a table that context is the rules and the neighbouring row, and
        // it can flip the character (`%` -> `6`). Measured on the table pages.
        let (short, tall_base): (Vec<usize>, Vec<usize>) = if SHORT_LINE_RESCUE {
            base_sel.iter().partition(|&&j| {
                let [x0, y0, x1, y1] = boxes[j];
                (x1 - x0) <= SHORT_LINE_RATIO * (y1 - y0).max(1.0)
            })
        } else {
            (Vec::new(), base_sel.clone())
        };
        let mut g = vec![("base", short, false), ("base", tall_base, true)];
        for gn in &group_names {
            let sel: Vec<usize> = (0..n)
                .filter(|&j| !rs.hw[j] && rs.names[j] == *gn)
                .collect();
            g.push((gn, sel, false));
        }
        let hw_sel: Vec<usize> = (0..n).filter(|&j| rs.hw[j]).collect();
        if !hw_sel.is_empty() {
            g.push(("hw", hw_sel, false));
        }
        if !hw_moved.is_empty() {
            g.push(("hw", hw_moved, false));
        }
        g
    };

    for (gname, sel, use_tall) in groups {
        if sel.is_empty() {
            continue;
        }
        // The handwriting group reads through rec_hw with the base vocabulary
        // and no language model (the product ships no lm for it).
        let sess = if gname == "hw" {
            &engine.rec_hw
        } else {
            engine.rec.get(gname).unwrap()
        };
        let vocab = if gname == "hw" {
            &engine.meta.vocab["base"]
        } else {
            &engine.meta.vocab[gname]
        };
        // The group's language model, if its recognizer has an lm.npz (the
        // pipeline builds lms only for files that exist; rtl has none).
        // B1 (deferred parse): hold the `LazyLm` here and parse on first beam
        // trigger below — `LazyLm::get` is `OnceLock::get_or_init`, so the
        // tables are built once per process, on the FIRST line whose greedy
        // conf falls in [MIN_CONF, gate). A page (or a whole multi-page doc)
        // that never triggers the beam never pays the parse. Bit-identical:
        // same bytes, same `parse_npz` + `from_arrays`, same `NgramLm` — only
        // WHEN the parse runs moves.
        // No language model for the handwriting group: giving it base's LM
        // measured worse (handwriting 45/408 with it, 53/408 greedy), so this
        // stays the plain greedy read until rec_hw's own crop contract is
        // matched to the product's.
        let lm_params = if gname == "hw" {
            None
        } else {
            engine.meta.lm_params.get(gname)
        };
        let lm = if gname == "hw" {
            None
        } else {
            engine.lms.get(gname)
        };
        // Gate/alpha/beta stay f64 end to end (Python compares the f32-derived
        // conf as a Python float against the JSON f64 gate).
        let (alpha, beta, gate) = match lm_params {
            Some(p) => (p.alpha, p.beta, p.gate),
            None => (LM_ALPHA, LM_BETA, LM_GATE),
        };
        // Group the batch by the window-1 crop width (recognize:
        // width_batches over crops[j].shape[1]), then pad the SOURCE crop
        // (tall for the base recognizer, the window-1 crop for the groups).
        let widths: Vec<i32> = sel.iter().map(|&j| crops[j].w as i32).collect();
        for part in
            preproc::width_batches(&widths, BATCH_MAX, BATCH_RATIO, BATCH_MIN_W, BATCH_MAX_AREA)
        {
            let idx: Vec<usize> = part; // indices into sel
            let batch: Vec<InkMap> = if gname == "hw" {
                idx.iter()
                    .map(|&i| match rs.hw_crops[sel[i]].as_ref() {
                        Some(c) => c.clone(),
                        None => {
                            // A line the handwriting pass moved out of the base
                            // group: its crop is built here with the hw height
                            // and window (the product's `hw_crops_for`).
                            preproc::mask_rules(&preproc::crop_line(
                                gray,
                                boxes[sel[i]],
                                engine.meta.rec_hw_height.max(1) as usize,
                                preproc::PAD_Y,
                                preproc::PAD_X,
                                4096,
                                engine.meta.rec_hw_window.max(1) as usize,
                                None,
                            ))
                        }
                    })
                    .collect()
            } else if use_tall {
                idx.iter().map(|&i| tall[sel[i]].clone()).collect()
            } else {
                idx.iter().map(|&i| crops[sel[i]].clone()).collect()
            };
            let batch: Vec<&InkMap> = batch.iter().collect();
            // A group whose model asks for widened lines (`rec_xscale_rtl`).
            let xscale = engine.meta.rec_xscale.get(gname).copied().unwrap_or(1.0);
            let widened: Vec<InkMap>;
            let batch: Vec<&InkMap> = if (xscale - 1.0).abs() > f32::EPSILON {
                widened = batch.iter().map(|l| preproc::widen(l, xscale)).collect();
                widened.iter().collect()
            } else {
                batch
            };
            let (arr, widths_in) = preproc::pad_batch(&batch, preproc::WIDTH_MULTIPLE);
            let h = batch[0].h;
            let wm = arr.len() / (idx.len() * h);
            let o = sess
                .run_fi(
                    "x",
                    &[idx.len(), 1, h, wm],
                    &arr,
                    "widths",
                    &[idx.len()],
                    &widths_in,
                )
                ;
            // A graph that refuses the batch (a crop narrower than its minimum,
            // which a rule or a sideways line can be) leaves those lines empty at
            // confidence 0 instead of killing the page: the caller's conf gate
            // then treats them as unread, as it already does for a low reading.
            let o = match o {
                Ok(o) => o,
                Err(e) => {
                    if std::env::var_os("D2M_REC_STRICT").is_some() {
                        panic!("rec {gname}: {e}");
                    }
                    for &j in &idx {
                        out[j] = Some(Line {
                            text: String::new(),
                            conf: 0.0,
                            group: gname.to_string(),
                            xs: vec![],
                            toks: vec![],
                        });
                    }
                    continue;
                }
            };
            // outputs: ids, conf, lengths, blank, topv, topi (the beam uses 3-5).
            let ids = o[0].as_int().expect("rec ids");
            let b = idx.len();
            let t = ids.len() / b;
            let stride = wm as f64 / (t as f64).max(1.0);
            // Two export shapes are accepted. Ours (and the assets shipped up
            // to indra 1.1.2) carries the beam's inputs beside the ids: conf,
            // lengths, blank, top-k values, top-k ids. Upstream's own graphs
            // since 1.2.0 stop at `ids, lengths, logits`, so the same numbers are
            // derived here — one softmax per step — which keeps a model bump a
            // file swap instead of a re-export.
            let (lengths, conf, blank_v, topv_v, topi_v): (Vec<i32>, Vec<f32>, Vec<f64>, Vec<f64>, Vec<i64>) =
                if o.len() >= 6 {
                    (
                        o[2].as_int().expect("rec lengths").to_vec(),
                        o[1].as_float().expect("rec conf").to_vec(),
                        o[3].as_float().map(|v| v.iter().map(|&x| x as f64).collect()).unwrap_or_default(),
                        o[4].as_float().map(|v| v.iter().map(|&x| x as f64).collect()).unwrap_or_default(),
                        o[5].as_int().map(|v| v.iter().map(|&x| x as i64).collect()).unwrap_or_default(),
                    )
                } else {
                    let lengths = o[1].as_int().expect("rec lengths").to_vec();
                    let logits = o[2].as_float().expect("rec logits");
                    let classes = if b * t == 0 { 0 } else { logits.len() / (b * t) };
                    assert!(classes > 0, "rec logits: empty");
                    let mut conf = vec![0.0f32; b * t];
                    let mut blank_v = vec![0.0f64; b * t];
                    let mut topv_v = vec![0.0f64; b * t * TOP_K];
                    let mut topi_v = vec![0i64; b * t * TOP_K];
                    for step in 0..b * t {
                        let row = &logits[step * classes..(step + 1) * classes];
                        // Softmax over the step's classes (max-shifted for stability).
                        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let sum: f32 = row.iter().map(|&v| (v - max).exp()).sum();
                        let prob = |c: usize| ((row[c] - max).exp() / sum) as f64;
                        // The beam search works in LOG space (as the product's
                        // ctc.py does: its `blank`/`topv` are log-probabilities,
                        // and `b0 > ln(0.999)` is only meaningful there).
                        // Passing probabilities here makes every step look
                        // "certainly blank" (0.0 > ln 0.999) and the re-read
                        // returns an empty prefix, which silently voids the line.
                        let logp = |c: usize| {
                            let p = prob(c);
                            if p > 0.0 { p.ln() } else { f64::NEG_INFINITY }
                        };
                        let mut best: Vec<(usize, f64)> = (0..classes).map(|c| (c, prob(c))).collect();
                        best.sort_by(|a, b2| b2.1.total_cmp(&a.1));
                        conf[step] = best.first().map(|&(_, p)| p as f32).unwrap_or(0.0);
                        blank_v[step] = logp(0);
                        for (i, &(c, _)) in best.iter().take(TOP_K).enumerate() {
                            topv_v[step * TOP_K + i] = logp(c);
                            topi_v[step * TOP_K + i] = c as i64;
                        }
                    }
                    (lengths, conf, blank_v, topv_v, topi_v)
                };
            let kt = TOP_K;
            for (k, &si) in idx.iter().enumerate() {
                let j = sel[si];
                let n_len = lengths[k] as usize;
                let seq = &ids[k * t..k * t + n_len];
                let pm = &conf[k * t..k * t + n_len];
                // CTC collapse: keep = (seq != 0) & (first | seq != prev raw).
                let mut kept: Vec<usize> = Vec::new();
                for tt in 0..n_len {
                    let v = seq[tt];
                    let differs = tt == 0 || v != seq[tt - 1];
                    if v != 0 && differs {
                        kept.push(tt);
                    }
                }
                let confv = if kept.is_empty() {
                    0.0f32
                } else {
                    let mut s = 0.0f32;
                    for &tt in &kept {
                        s += pm[tt];
                    }
                    s / kept.len() as f32
                };
                let conf64 = f64::from(confv);
                let mut ids_kept: Vec<i32> = kept.iter().map(|&tt| seq[tt]).collect();
                let mut kept_steps: Vec<usize> = kept.clone();
                // A greedy reading under the group's gate is re-read by the
                // CTC prefix beam (recognize: ids/steps replaced, conf kept).
                if let Some(lm) = lm {
                    if MIN_CONF as f64 <= conf64 && conf64 < gate {
                        let base = k * t;
                        let blank: Vec<f64> = blank_v[base..base + n_len].to_vec();
                        let topv: Vec<f64> =
                            topv_v[base * kt..base * kt + n_len * kt].to_vec();
                        let topi: Vec<i64> =
                            topi_v[base * kt..base * kt + n_len * kt].to_vec();
                        let (b_ids, b_steps) = beam_search(
                            &blank,
                            &topv,
                            &topi,
                            lm.get(), // B1: the first beam trigger parses the group's LM
                            alpha,
                            beta,
                            LM_BEAM,
                            LM_CAND_FLOOR,
                        );
                        ids_kept = b_ids.iter().map(|&x| x as i32).collect();
                        kept_steps = b_steps;
                    }
                }
                if confv <= best_conf[j] {
                    continue;
                }
                best_conf[j] = confv;
                // Token x: the CTC peak's timestep mapped back through the crop.
                let [x0, y0, x1, y1] = boxes[j];
                let h = (y1 - y0).max(1.0);
                let ix0 = (x0 - 0.3 * h).floor();
                let cw = (x1 + 0.3 * h).ceil() - ix0;
                let xscale = engine.meta.rec_xscale.get(gname).copied().unwrap_or(1.0) as f64;
                let f = cw / (crops[j].w as f64 * xscale);
                if confv < MIN_CONF {
                    // Low-confidence read: the product stores no text and no
                    // token positions (recognize: ("", conf, [])).
                    out[j] = Some(Line {
                        text: String::new(),
                        conf: confv,
                        group: gname.to_string(),
                        xs: vec![],
                        toks: vec![],
                    });
                    continue;
                }
                let xs: Vec<f64> = kept_steps
                    .iter()
                    .map(|&tt| ix0 + (tt as f64 + 0.5) * stride * f)
                    .collect();
                let text = vocab.decode_seq(&ids_kept);
                // Token kind follows the product's `as_chars`: base reads token
                // IDs (re-decoded through the base vocab by the P6 stages); a
                // group recognizer's ids mean nothing in the base vocab, so its
                // tokens are the group-vocab CHARACTERS (decode_tokens joins
                // them, NFC + RTL flip).
                let as_chars = !use_tall;
                let toks: Vec<Tok> = ids_kept
                    .iter()
                    .zip(xs.iter())
                    .map(|(&id, &x)| {
                        if as_chars {
                            Tok::Ch(
                                vocab
                                    .chars
                                    .get((id - 1) as usize)
                                    .and_then(|s| s.chars().next())
                                    .unwrap_or('\0'),
                                x,
                            )
                        } else {
                            Tok::Id(id, x)
                        }
                    })
                    .collect();
                out[j] = Some(Line {
                    text,
                    conf: confv,
                    group: gname.to_string(),
                    xs,
                    toks,
                });
            }
        }
    }
    out.into_iter()
        .map(|l| {
            l.unwrap_or(Line {
                text: String::new(),
                conf: 0.0,
                group: "base".to_string(),
                xs: vec![],
                toks: vec![],
            })
        })
        .collect()
}

/// Product path (port of pipeline.recognize): the script pre-pass
/// ([`route_script`]: crop each line box from the page — window-1 for the
/// groups, window-`rec_window` for base, dark-on-light detected once per box
/// — plus the per-line script routing), then the greedy reading.
/// `vertical`: the page is a vertical one turned a quarter turn (every line
/// to the CJK recognizer).
pub fn recognize(
    engine: &IndraEngine,
    gray: &Gray,
    boxes: &[[f64; 4]],
    vertical: bool,
) -> Vec<Line> {
    if boxes.is_empty() {
        return vec![];
    }
    let rs = route_script(engine, gray, boxes, vertical);
    recognize_groups(engine, &rs, boxes, gray)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> IndraEngine {
        IndraEngine::init().expect("indra init")
    }

    #[test]
    fn line_groups_routes_by_argmax() {
        let e = engine();
        // A 32x64 all-ink crop and an all-paper crop; the classifier must return
        // one of the four groups per line and a sane sure flag.
        let ink = InkMap {
            w: 64,
            h: 32,
            data: vec![1.0f32; 2048],
        };
        let paper = InkMap {
            w: 64,
            h: 32,
            data: vec![0.0f32; 2048],
        };
        let (names, sure, raw) = line_groups(
            &e.script,
            &[ink, paper],
            &e.meta.script_groups,
            &["cjk", "rtl", "world"],
        );
        assert_eq!(names.len(), 2);
        assert_eq!(sure.len(), 2);
        assert_eq!(raw.len(), 2);
        for g in &names {
            assert!(
                g == "base" || g == "cjk" || g == "rtl" || g == "world",
                "unexpected group {g}"
            );
        }
    }

    #[test]
    fn line_groups_reads_a_narrow_crop() {
        // A crop narrower than the model's stride is padded to the product's
        // MIN_BATCH_WIDTH (32) instead of erroring, so the script model reads
        // it like any other line. (This used to degrade to base/unsure because
        // pad_batch had no floor.)
        let e = engine();
        let narrow = InkMap {
            w: 24,
            h: 32,
            data: vec![1.0f32; 24 * 32],
        };
        let (names, sure, _raw) = line_groups(
            &e.script,
            &[narrow],
            &e.meta.script_groups,
            &["cjk", "rtl", "world"],
        );
        assert_eq!(names.len(), 1);
        assert!(
            ["base", "cjk", "rtl", "world"].contains(&names[0].as_str()),
            "got {}",
            names[0]
        );
        assert_eq!(sure.len(), 1);
    }

    #[test]
    fn recognize_groups_gives_one_line_per_crop() {
        let e = engine();
        // Two 32x64 paper lines: the recognizer reads nothing of confidence, so
        // both lines come back empty (conf < MIN_CONF) but present.
        let paper = InkMap {
            w: 64,
            h: 32,
            data: vec![0.0f32; 2048],
        };
        let tall = InkMap {
            w: 64,
            h: 96,
            data: vec![0.0f32; 6144],
        };
        let rs = RouteScript {
            crops: vec![paper.clone(), paper.clone()],
            tall: vec![tall.clone(), tall.clone()],
            vertical: false,
            names: vec!["base".to_string(), "base".to_string()],
            sure: vec![true, true],
            raw: vec!["base".to_string(), "base".to_string()],
            hw: vec![false, false],
            hw_crops: vec![None, None],
        };
        let boxes: Vec<[f64; 4]> = vec![[10.0, 10.0, 100.0, 20.0], [10.0, 40.0, 100.0, 50.0]];
        let empty = crate::l1::indra::preproc::Gray {
            w: 200,
            h: 60,
            data: vec![255u8; 200 * 60],
        };
        let lines = recognize_groups(&e, &rs, &boxes, &empty);
        assert_eq!(lines.len(), 2);
        for l in &lines {
            assert_eq!(l.text, "", "paper line must read empty");
            assert!(l.conf < MIN_CONF);
        }
    }

    #[test]
    fn recognize_product_path_runs() {
        let e = engine();
        // A 64x64 page with one dark horizontal bar (a crude "line"); the
        // product path must return one Line without panicking.
        let mut g = Gray {
            w: 64,
            h: 64,
            data: vec![255u8; 4096],
        };
        for x in 0..64 {
            g.data[20 * 64 + x] = 0;
            g.data[21 * 64 + x] = 0;
        }
        let boxes = [[4.0, 16.0, 60.0, 24.0]];
        let lines = recognize(&e, &g, &boxes, false);
        assert_eq!(lines.len(), 1);
    }
}
