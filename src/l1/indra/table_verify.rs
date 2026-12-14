//! False-table verifier (indra 1.2.0 `table_verify.py`): a logistic model over
//! 43 features of every block the order model classes Table.  A block the model
//! calls a false table loses the Table class and its table HTML, so it is
//! written as text / a header / a list instead of a table the page does not
//! have.
//!
//! Features: the table as rendered (rows, columns, cells, fill, words per cell,
//! numeric cells, a two-column key-value pattern), the block's text (math
//! tokens, whole-formula lines, sentence ends, characters per line), the line
//! geometry (height spread, rows by vertical centre, lines per row, gaps,
//! distinct left / right edges, width spread), the block's size on the page, the
//! Table blocks on the page, ruling-line pixels in the block crop, the order
//! model's class distribution, whether the table heads were plausible and
//! whether `tsr_rel.onnx` read the table.
//!
//! `table_verify.json` carries one weight set at its top level (pages read by
//! OCR) and, optionally, one under `layer` (pages read from a PDF text layer).

use std::collections::HashMap;

use crate::l1::indra::preproc::Gray;

/// The feature names a weight set expects, in its own order.
#[derive(Debug, Clone)]
pub struct TableVerifier {
    names: Vec<String>,
    mean: Vec<f64>,
    scale: Vec<f64>,
    w: Vec<f64>,
    b: f64,
    pub threshold: f64,
}

/// One block's features, by the product's names.
pub type Feats = HashMap<String, f64>;

impl TableVerifier {
    fn parse(m: &serde_json::Value) -> Result<Self, String> {
        let vec_of = |k: &str| -> Result<Vec<f64>, String> {
            let arr = m[k].as_array().ok_or(format!("table_verify: no {k}"))?;
            Ok(arr.iter().map(|v| v.as_f64().unwrap_or(0.0)).collect())
        };
        let names: Vec<String> = m["features"]
            .as_array()
            .ok_or("table_verify: no features")?
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        Ok(Self {
            names,
            mean: vec_of("mean")?,
            scale: vec_of("scale")?,
            w: vec_of("weights")?,
            b: m["bias"].as_f64().ok_or("table_verify: no bias")?,
            threshold: m["threshold"].as_f64().ok_or("table_verify: no threshold")?,
        })
    }

    /// `(the OCR-page verifier, the text-layer verifier)` from `table_verify.json`.
    pub fn load(bytes: &[u8]) -> Result<(Self, Option<Self>), String> {
        let m: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| format!("table_verify.json: {e}"))?;
        let base = Self::parse(&m)?;
        let layer = if m.get("layer").is_some() {
            Some(Self::parse(&m["layer"])?)
        } else {
            None
        };
        Ok((base, layer))
    }

    /// P(false table), as the product computes it (nan -> 0, clipped score).
    pub fn p_false(&self, f: &Feats) -> f64 {
        let mut z = self.b;
        for (k, name) in self.names.iter().enumerate() {
            let v = f.get(name.as_str()).copied().unwrap_or(0.0);
            let v = if v.is_finite() { v } else { 0.0 };
            let mu = self.mean.get(k).copied().unwrap_or(0.0);
            let sd = self.scale.get(k).copied().unwrap_or(1.0).max(1e-12);
            z += self.w.get(k).copied().unwrap_or(0.0) * (v - mu) / sd;
        }
        let z = z.clamp(-50.0, 50.0);
        1.0 / (1.0 + (-z).exp())
    }

    /// The decision when it holds for every value of the two ruling features
    /// (each in [0, 1]) — the score is linear in them, so its extremes are at
    /// the corners.  `None` when `ruling()` has to run.
    pub fn decided(&self, f: &Feats) -> Option<bool> {
        let mut seen: Option<bool> = None;
        for (h, v) in [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)] {
            let mut g = f.clone();
            g.insert("rule_h".into(), h);
            g.insert("rule_v".into(), v);
            let d = self.p_false(&g) >= self.threshold;
            match seen {
                None => seen = Some(d),
                Some(s) if s == d => {}
                _ => return None,
            }
        }
        seen
    }
}

/// `parse_table`: rows of cell texts, a `colspan` expanded into empty cells.
pub fn parse_table(html: &str) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    for row in html.split("<tr").skip(1) {
        let body_end = row.find("</tr>").unwrap_or(row.len());
        let row = &row[..body_end];
        let mut cells: Vec<String> = Vec::new();
        let mut rest = row;
        loop {
            let Some(p) = rest.find("<td").or_else(|| rest.find("<th")) else {
                break;
            };
            let tag = &rest[p..];
            let Some(gt) = tag.find('>') else { break };
            let attr = &tag[..gt];
            let close = tag[gt..]
                .find("</td>")
                .or_else(|| tag[gt..].find("</th>"))
                .unwrap_or(tag.len() - gt);
            let inner = &tag[gt + 1..gt + close];
            let span = colspan(attr).unwrap_or(1);
            let text = unescape(strip_tags(inner)).trim().to_string();
            cells.push(text);
            for _ in 1..span {
                cells.push(String::new());
            }
            rest = &tag[(gt + close + 1).min(tag.len())..];
        }
        rows.push(cells);
    }
    rows
}

fn colspan(attr: &str) -> Option<usize> {
    let i = attr.find("colspan=\"")?;
    let digits: String = attr[i + 9..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

fn strip_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut depth = 0usize;
    for c in s.chars() {
        match c {
            '<' => {
                depth += 1;
                out.push(' ');
            }
            '>' => depth = depth.saturating_sub(1),
            c if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out
}

fn unescape(s: String) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

/// `_any_run`: per row of `ink`, does a morphological open with a
/// (length x 1) rectangle keep a pixel?  The same result as OpenCV's defaults
/// (anchor at the centre, the border counts as ink for the erosion).
fn any_run(ink: &[bool], h: usize, w: usize, length: usize) -> Vec<bool> {
    let a = length / 2;
    let b = length.saturating_sub(1).saturating_sub(a);
    let mut out = vec![false; h];
    for y in 0..h {
        let row = &ink[y * w..(y + 1) * w];
        let mut keep = row.iter().all(|&v| v);
        if b + 1 <= w && row[..b + 1].iter().all(|&v| v) {
            keep = true;
        }
        if a + 1 <= w && row[w - a - 1..].iter().all(|&v| v) {
            keep = true;
        }
        if !keep && length <= w {
            let mut run = 0usize;
            for &v in row {
                run = if v { run + 1 } else { 0 };
                if run >= length {
                    keep = true;
                    break;
                }
            }
        }
        out[y] = keep;
    }
    out
}

/// `ruling`: share of the box's rows (columns) covered by long dark strokes.
pub fn ruling(gray: &Gray, bx: [f64; 4]) -> (f64, f64) {
    let (w, h) = (gray.w, gray.h);
    let x0 = (bx[0] - 4.0).max(0.0) as usize;
    let y0 = (bx[1] - 4.0).max(0.0) as usize;
    let x1 = ((bx[2] + 4.0) as usize).min(w);
    let y1 = ((bx[3] + 4.0) as usize).min(h);
    if x1 <= x0 || y1 <= y0 || (x1 - x0) < 4 || (y1 - y0) < 4 {
        return (0.0, 0.0);
    }
    let (cw, ch) = (x1 - x0, y1 - y0);
    let mut vals: Vec<u8> = Vec::with_capacity(cw * ch);
    for y in y0..y1 {
        let row = &gray.data[y * w + x0..y * w + x1];
        vals.extend_from_slice(row);
    }
    let mut sorted = vals.clone();
    sorted.sort_unstable();
    let p50 = sorted[sorted.len() / 2] as i32;
    let t = (p50 - 30).clamp(0, 160) as u8;
    let ink: Vec<bool> = vals.iter().map(|&v| v < t).collect();
    let horiz = any_run(&ink, ch, cw, (cw / 3).max(8));
    // The transpose: column runs.
    let mut tr = vec![false; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            tr[x * ch + y] = ink[y * cw + x];
        }
    }
    let vert = any_run(&tr, cw, ch, (ch / 3).max(8));
    let hs = horiz.iter().filter(|&&v| v).count() as f64 / ch as f64;
    let vs = vert.iter().filter(|&&v| v).count() as f64 / cw as f64;
    (hs, vs)
}

/// `alignment`: rows by vertical centre, lines per row, gaps, distinct edges.
fn alignment(b: &[[f64; 4]]) -> Feats {
    let mut f: Feats = HashMap::new();
    let n = b.len();
    if n == 0 {
        for k in [
            "g_rows",
            "g_lines_row",
            "g_multi_rows",
            "g_gap",
            "g_gap_cv",
            "g_left_edges",
            "g_right_edges",
            "g_width_cv",
            "g_wide_lines",
        ] {
            f.insert(k.into(), 0.0);
        }
        return f;
    }
    let h = median(&mut b.iter().map(|r| r[3] - r[1]).collect()).max(1.0);
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&i, &j| {
        ((b[i][1] + b[i][3]) / 2.0)
            .total_cmp(&((b[j][1] + b[j][3]) / 2.0))
    });
    let mut rows: Vec<Vec<usize>> = Vec::new();
    for i in idx {
        let cy = (b[i][1] + b[i][3]) / 2.0;
        if let Some(last) = rows.last() {
            let mean: f64 =
                last.iter().map(|&j| (b[j][1] + b[j][3]) / 2.0).sum::<f64>() / last.len() as f64;
            if (cy - mean).abs() < 0.5 * h {
                rows.last_mut().unwrap().push(i);
                continue;
            }
        }
        rows.push(vec![i]);
    }
    let mut gaps: Vec<f64> = Vec::new();
    for r in &rows {
        let mut xs: Vec<usize> = r.clone();
        xs.sort_by(|&i, &j| b[i][0].total_cmp(&b[j][0]));
        for w in xs.windows(2) {
            gaps.push((b[w[1]][0] - b[w[0]][2]) / h);
        }
    }
    let edges = |v: Vec<f64>| -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        let mut s = v;
        s.sort_by(|a, b| a.total_cmp(b));
        let mut c = 1usize;
        for w in s.windows(2) {
            if w[1] - w[0] > 0.5 * h {
                c += 1;
            }
        }
        c as f64
    };
    let multi = rows.iter().filter(|r| r.len() >= 2).count();
    let med_gap = median(&mut gaps.clone());
    let (g_mean, g_sd) = mean_sd(&gaps);
    let widths: Vec<f64> = b.iter().map(|r| r[2] - r[0]).collect();
    let (w_mean, w_sd) = mean_sd(&widths);
    // `b[:, 2].max() - b[:, 0].min()`: the block's own span.
    let wide = b.iter().map(|r| r[2]).fold(f64::NEG_INFINITY, f64::max)
        - b.iter().map(|r| r[0]).fold(f64::INFINITY, f64::min);
    f.insert("g_rows".into(), ((rows.len() as f64) + 1.0).ln());
    f.insert("g_lines_row".into(), n as f64 / rows.len().max(1) as f64);
    f.insert(
        "g_multi_rows".into(),
        multi as f64 / rows.len().max(1) as f64,
    );
    f.insert(
        "g_gap".into(),
        if gaps.is_empty() {
            0.0
        } else {
            ((med_gap.max(0.0)) + 1.0).ln()
        },
    );
    f.insert(
        "g_gap_cv".into(),
        if gaps.len() > 1 {
            g_sd / g_mean.max(1e-6)
        } else {
            0.0
        },
    );
    f.insert("g_left_edges".into(), edges(b.iter().map(|r| r[0]).collect()) / n as f64);
    f.insert(
        "g_right_edges".into(),
        edges(b.iter().map(|r| r[2]).collect()) / n as f64,
    );
    f.insert("g_width_cv".into(), w_sd / w_mean.max(1e-6));
    f.insert(
        "g_wide_lines".into(),
        widths.iter().filter(|&&v| v > 0.6 * wide).count() as f64 / n as f64,
    );
    f
}

/// `np.median`: the middle value, or the mean of the two middles.
fn median(v: &mut Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn mean_sd(v: &[f64]) -> (f64, f64) {
    if v.is_empty() {
        return (0.0, 0.0);
    }
    let m = v.iter().sum::<f64>() / v.len() as f64;
    let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64;
    (m.abs(), var.sqrt())
}

/// `block_features`: everything a weight set reads, except `tsr` and the ruling
/// pair (the caller adds `tsr`; `ruling` runs only when the score's corners
/// disagree).
pub fn block_features(
    blk: &[usize],
    boxes: &[[f64; 4]],
    texts: &[String],
    cls: &[f32],
    html_table: &str,
    gray: Option<&Gray>,
    n_tables: usize,
    heads_ok: bool,
    tab: Option<&[f32]>,
) -> Feats {
    let _ = tab;
    let mut f: Feats = HashMap::new();
    let b: Vec<[f64; 4]> = blk.iter().map(|&i| boxes[i]).collect();
    let (page_w, page_h) = match gray {
        Some(g) => (g.w as f64, g.h as f64),
        None => (
            boxes.iter().map(|r| r[2]).fold(0.0, f64::max),
            boxes.iter().map(|r| r[3]).fold(0.0, f64::max),
        ),
    };
    let bb = [
        b.iter().map(|r| r[0]).fold(f64::INFINITY, f64::min),
        b.iter().map(|r| r[1]).fold(f64::INFINITY, f64::min),
        b.iter().map(|r| r[2]).fold(f64::NEG_INFINITY, f64::max),
        b.iter().map(|r| r[3]).fold(f64::NEG_INFINITY, f64::max),
    ];
    let page_line_h = median(&mut boxes.iter().map(|r| r[3] - r[1]).collect()).max(1.0);
    let rows = parse_table(html_table);
    let ncol: Vec<f64> = if rows.is_empty() {
        vec![0.0]
    } else {
        rows.iter().map(|r| r.len() as f64).collect()
    };
    let maxc = ncol.iter().copied().fold(0.0, f64::max);
    let cells: Vec<&String> = rows.iter().flatten().collect();
    let full: Vec<&String> = cells.iter().copied().filter(|c| !c.is_empty()).collect();
    let lt: Vec<String> = blk.iter().map(|&i| texts[i].trim().to_string()).collect();
    let alltxt = lt.join(" ");
    // A two-column key-value pattern.
    let kv = if maxc == 2.0 && !rows.is_empty() {
        rows.iter()
            .filter(|r| {
                r.len() == 2
                    && !r[0].is_empty()
                    && !r[1].is_empty()
                    && (r[0].ends_with(':') || (r[0].chars().count() <= 40 && !is_num(&r[0])))
            })
            .count() as f64
            / rows.len() as f64
    } else {
        0.0
    };
    // The block's class distribution (softmax over the summed logits).
    let mut z = vec![0.0f64; crate::l1::indra::order::N_BLOCK_CLASSES];
    for &i in blk {
        for (k, slot) in z.iter_mut().enumerate() {
            *slot += cls[i * crate::l1::indra::order::N_BLOCK_CLASSES + k] as f64;
        }
    }
    let mx = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut p: Vec<f64> = z.iter().map(|v| (v - mx).exp()).collect();
    let sum: f64 = p.iter().sum();
    for v in p.iter_mut() {
        *v /= sum;
    }
    f.insert("lines".into(), ((blk.len() as f64) + 1.0).ln());
    f.insert("rows".into(), ((rows.len() as f64) + 1.0).ln());
    f.insert("cols".into(), (median(&mut ncol.clone()) + 1.0).ln());
    f.insert("maxcols".into(), (maxc + 1.0).ln());
    f.insert("cells".into(), ((cells.len() as f64) + 1.0).ln());
    f.insert("rows_le3".into(), f64::from(rows.len() <= 3));
    f.insert("cols_2".into(), f64::from(maxc == 2.0));
    f.insert(
        "fill".into(),
        full.len() as f64 / (rows.len().max(1) as f64 * maxc.max(1.0)),
    );
    let words_mean = if full.is_empty() {
        0.0
    } else {
        full.iter().map(|c| c.split_whitespace().count()).sum::<usize>() as f64
            / full.len() as f64
    };
    f.insert("words_cell".into(), (words_mean + 1.0).ln());
    f.insert(
        "num_cells".into(),
        full.iter().filter(|c| is_num(c)).count() as f64 / full.len().max(1) as f64,
    );
    f.insert("kv2".into(), kv);
    let ntok = alltxt.split_whitespace().count().max(1) as f64;
    f.insert("math_tok".into(), count_math(&alltxt) as f64 / ntok);
    f.insert(
        "whole_math".into(),
        lt.iter().filter(|t| whole_math(t)).count() as f64 / lt.len().max(1) as f64,
    );
    f.insert(
        "sent_end".into(),
        lt.iter().filter(|t| sentence_end(t)).count() as f64 / lt.len().max(1) as f64,
    );
    let chars_mean = if lt.is_empty() {
        0.0
    } else {
        lt.iter().map(|t| t.chars().count()).sum::<usize>() as f64 / lt.len() as f64
    };
    f.insert("chars_line".into(), (chars_mean + 1.0).ln());
    let hts: Vec<f64> = b.iter().map(|r| r[3] - r[1]).collect();
    let (h_mean, h_sd) = mean_sd(&hts);
    f.insert("lh_cv".into(), h_sd / h_mean.max(1e-6));
    f.insert("lh_rel".into(), median(&mut hts.clone()) / page_line_h);
    f.insert(
        "area".into(),
        (bb[2] - bb[0]) * (bb[3] - bb[1]) / (page_w * page_h).max(1.0),
    );
    f.insert("width".into(), (bb[2] - bb[0]) / page_w.max(1.0));
    f.insert("tables_page".into(), ((n_tables as f64) + 1.0).ln());
    f.insert("rule_h".into(), 0.0);
    f.insert("rule_v".into(), 0.0);
    f.insert("heads_ok".into(), f64::from(heads_ok));
    for (k, v) in p.iter().enumerate() {
        f.insert(format!("cls_{k}"), *v);
    }
    for (k, v) in alignment(&b) {
        f.insert(k, v);
    }
    f
}

/// `_NUM`: a numeric-ish cell (currency, signs, separators, digits only).
fn is_num(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            c.is_whitespace()
                || c.is_ascii_digit()
                || "$€£¥%()+-,.:/–".contains(c)
        })
}

/// `_MATH`: `$`, a LaTeX command, or an operator/superscript character.
fn count_math(s: &str) -> usize {
    let mut n = 0usize;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '$' => n += 1,
            '\\' => {
                let mut any = false;
                while matches!(chars.peek(), Some(p) if p.is_ascii_alphabetic()) {
                    chars.next();
                    any = true;
                }
                if any {
                    n += 1;
                }
            }
            '=' | '+' | '×' | '÷' | '±' | '∑' | '∫' | '√' | '∞' | '≤' | '≥' | '≠' | '≈'
            | '^' | '_' | '{' | '}' => n += 1,
            _ => {}
        }
    }
    n
}

/// `_WHOLE_MATH`: `$...$` and nothing else.
fn whole_math(s: &str) -> bool {
    let t = s.trim();
    t.starts_with('$') && t.ends_with('$') && t.len() > 2 && !t[1..t.len() - 1].contains('$')
}

/// `_SENT`: the line ends a sentence.
fn sentence_end(s: &str) -> bool {
    matches!(
        s.trim_end().chars().last(),
        Some('.') | Some('!') | Some('?') | Some('。') | Some('！') | Some('？')
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_table_expands_colspan() {
        let html = "<table><tr><th></th><th colspan=\"2\">G</th></tr>\
                    <tr><td>a</td><td>b</td><td>c</td></tr></table>";
        let rows = parse_table(html);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], vec!["", "G", ""]);
        assert_eq!(rows[1], vec!["a", "b", "c"]);
    }

    #[test]
    fn numeric_and_math_predicates() {
        assert!(is_num("1.95"));
        assert!(is_num("$-12.5%"));
        assert!(!is_num("Change"));
        assert_eq!(count_math("$x^2$ and \\alpha"), 4);
        assert!(whole_math("$x^{2}=1$"));
        assert!(!whole_math("$x$ and $y$"));
        assert!(sentence_end("done."));
        assert!(!sentence_end("done,"));
    }

    #[test]
    fn ruling_finds_a_horizontal_stroke() {
        // A 40x40 light crop with one dark horizontal rule.
        let (w, h) = (40usize, 40usize);
        let mut data = vec![255u8; w * h];
        for x in 0..w {
            data[20 * w + x] = 0;
        }
        let gray = Gray { w, h, data };
        let (hs, _vs) = ruling(&gray, [0.0, 0.0, 39.0, 39.0]);
        assert!(hs > 0.0, "a dark row must count as a rule: {hs}");
    }
}
