//! Table structure for L1 pages (indra 1.2.0, C4): the word features, the
//! separator maps and the word ids its `tsr_rel.onnx` is fed, ported from the
//! product's `table_rel.py`.
//!
//! The three graphs are loaded by the engine (`tsr_split`, `tsr_rel`,
//! `tsr_refine`); this module turns a table block's recognized lines into the
//! tensors they read:
//!
//! * `word_features` — 33 columns: the word's place in the table box, its size,
//!   its text's character classes, its position in its line, the gaps to its
//!   neighbours, the ink in the thin strips around it (rules and cell borders)
//!   and the reach of a rule just below and just above it;
//! * `split_features` — 8 columns from `tsr_split.onnx`'s row/column separator
//!   maps (a model whose `feat` is wider than 33 reads them appended);
//! * `norm_boxes` / `word_ids` — the box input (median line heights from the
//!   table's top-left corner) and the hashed word ids.
//!
//! The relation decode (`read_table`'s `decode`) and the markdown emission are
//! the next step; this module ends at the tensors, which is where the model
//! boundary is.

use crate::l1::indra::preproc::{Gray, InkMap};

/// One word of a table block: its box on the page, its text, and where it sits
/// in its line (`pos` of `n`), which the features encode.
#[derive(Debug, Clone)]
pub struct Word {
    pub rect: [f64; 4],
    pub text: String,
    pub line: usize,
    pub pos: usize,
    pub n: usize,
}

/// Columns of [`word_features`] (the product's `N_FEAT_BASE`).
pub const N_FEAT_BASE: usize = 33;
/// Columns [`split_features`] adds (the product's `N_SPLIT`).
pub const N_SPLIT: usize = 8;

/// Words from a table's lines: split each line's tokens at the space token, give
/// each word a box spanning its tokens plus 0.35 line heights of slack, and drop
/// words whose text is empty.
///
/// `lines` is one entry per line: its box and its tokens as `(text, x)`, in
/// reading order.
pub fn words_of(lines: &[([f64; 4], Vec<(String, f64)>)], is_space: &dyn Fn(&str) -> bool) -> Vec<Word> {
    let mut out: Vec<Word> = Vec::new();
    for (li, (box_, toks)) in lines.iter().enumerate() {
        let h = (box_[3] - box_[1]).max(1.0);
        // Group tokens into words at the space token (the product's `is_space`).
        let mut groups: Vec<Vec<&(String, f64)>> = Vec::new();
        let mut cur: Vec<&(String, f64)> = Vec::new();
        for tk in toks {
            if is_space(&tk.0) {
                if !cur.is_empty() {
                    groups.push(std::mem::take(&mut cur));
                }
            } else {
                cur.push(tk);
            }
        }
        if !cur.is_empty() {
            groups.push(cur);
        }
        let mut ws: Vec<Word> = Vec::new();
        for g in &groups {
            let text: String = g.iter().map(|t| t.0.as_str()).collect::<String>();
            let text = text.trim().to_string();
            if text.is_empty() {
                continue;
            }
            let xs: Vec<f64> = g.iter().map(|t| t.1).collect();
            let (lo, hi) = (
                xs.iter().copied().fold(f64::MAX, f64::min),
                xs.iter().copied().fold(f64::MIN, f64::max),
            );
            let mut x0 = box_[0].max(lo - 0.35 * h);
            let mut x1 = box_[2].min(hi + 0.35 * h);
            if x1 <= x0 {
                x0 = lo - 0.3 * h;
                x1 = hi + 0.3 * h;
            }
            ws.push(Word {
                rect: [x0, box_[1], x1, box_[3]],
                text,
                line: li,
                pos: 0,
                n: 0,
            });
        }
        let n = ws.len();
        for (k, w) in ws.iter_mut().enumerate() {
            w.pos = k;
            w.n = n;
        }
        out.extend(ws);
    }
    out
}

/// The median of a slice (0 for an empty one).
fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let m = v.len() / 2;
    if v.len() % 2 == 1 {
        v[m]
    } else {
        0.5 * (v[m - 1] + v[m])
    }
}

/// Character classes of one character: (digit, alpha, upper, punctuation,
/// symbol, wide script) — the product's `_char_class`.
fn char_class(c: char) -> [f32; 6] {
    let digit = c.is_ascii_digit() || (c.is_numeric() && !c.is_alphabetic());
    let alpha = c.is_alphabetic();
    let upper = c.is_uppercase();
    // Unicode categories P* (punctuation) and S* (symbol) without the tables:
    // the ranges the model sees are ASCII punctuation, currency and math signs.
    let punct = c.is_ascii_punctuation()
        || matches!(c, '–' | '—' | '‘' | '’' | '“' | '”' | '…' | '·' | '•' | '¿' | '¡' | '«' | '»');
    let symbol = matches!(c, '+' | '<' | '=' | '>' | '|' | '~' | '^' | '`' | '°' | '±' | '×'
        | '÷' | 'µ' | '§' | '©' | '®' | '™' | '€' | '£' | '¥' | '¢')
        || (!alpha && !digit && !punct && !c.is_whitespace());
    let wide = (c as u32) > 0x2E7F;
    [
        digit as u8 as f32,
        alpha as u8 as f32,
        upper as u8 as f32,
        punct as u8 as f32,
        symbol as u8 as f32,
        wide as u8 as f32,
    ]
}

/// `[N, 6]` shares of digits, letters, capitals, punctuation and symbols, and
/// whether any character is of a wide script (the product's `_text_features`).
fn text_features(words: &[Word]) -> Vec<[f32; 6]> {
    words
        .iter()
        .map(|w| {
            let mut tot = [0.0f32; 6];
            let n = w.text.chars().count().max(1) as f32;
            for c in w.text.chars() {
                let cc = char_class(c);
                for k in 0..6 {
                    tot[k] += cc[k];
                }
            }
            for k in 0..5 {
                tot[k] /= n;
            }
            tot[5] = if tot[5] > 0.0 { 1.0 } else { 0.0 };
            tot
        })
        .collect()
}

/// Ink (dark pixels) of the page as a 0/1 crop with its origin, for the strip and
/// rule features.
struct Ink {
    w: usize,
    h: usize,
    px: Vec<u8>,
    ox: i64,
    oy: i64,
    /// Integral image: (h + 1) x (w + 1).
    ii: Vec<u32>,
}

impl Ink {
    fn new(gray: &Gray, x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        let ox = (x0.floor() as i64).max(0);
        let oy = (y0.floor() as i64).max(0);
        let ex = (x1.ceil() as i64).min(gray.w as i64);
        let ey = (y1.ceil() as i64).min(gray.h as i64);
        let w = (ex - ox).max(0) as usize;
        let h = (ey - oy).max(0) as usize;
        let mut px = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let p = gray.data[(oy as usize + y) * gray.w + ox as usize + x];
                px[y * w + x] = (p < 128) as u8;
            }
        }
        let mut ii = vec![0u32; (w + 1) * (h + 1)];
        for y in 0..h {
            let mut row = 0u32;
            for x in 0..w {
                row += px[y * w + x] as u32;
                ii[(y + 1) * (w + 1) + x + 1] = ii[y * (w + 1) + x + 1] + row;
            }
        }
        Self {
            w,
            h,
            px,
            ox,
            oy,
            ii,
        }
    }

    /// Mean ink of the box [x0, y0, x1, y1] in page px (the product's `strip`).
    fn strip(&self, x0: f64, y0: f64, x1: f64, y1: f64) -> f32 {
        let c0 = ((x0 - self.ox as f64).floor() as i64).clamp(0, self.w as i64) as usize;
        let r0 = ((y0 - self.oy as f64).floor() as i64).clamp(0, self.h as i64) as usize;
        let c1 = ((x1 - self.ox as f64).ceil() as i64).clamp(0, self.w as i64) as usize;
        let r1 = ((y1 - self.oy as f64).ceil() as i64).clamp(0, self.h as i64) as usize;
        let (cw, rh) = (c1.saturating_sub(c0), r1.saturating_sub(r0));
        if cw == 0 || rh == 0 {
            return 0.0;
        }
        let at = |r: usize, c: usize| self.ii[r * (self.w + 1) + c];
        let tot = at(r1, c1) + at(r0, c0);
        let tot = tot - at(r0, c1) - at(r1, c0);
        tot as f32 / (cw * rh) as f32
    }

    /// The horizontal ink rule in rows [y0, y1) covering at least 70% of the
    /// word's span [x0, x1): its run's (left, right) in page px (the product's
    /// `_rule`).
    fn rule(&self, x0: f64, x1: f64, y0: f64, y1: f64) -> Option<(f64, f64)> {
        let r0 = ((y0 as i64) - self.oy).clamp(0, self.h as i64) as usize;
        let r1 = ((y1.ceil() as i64) - self.oy).clamp(0, self.h as i64) as usize;
        let c0 = ((x0 as i64) - self.ox).clamp(0, self.w as i64) as usize;
        let c1 = ((x1.ceil() as i64) - self.ox).clamp(0, self.w as i64) as usize;
        if r1 <= r0 || c1.saturating_sub(c0) < 2 {
            return None;
        }
        let mut best = (0usize, 0.0f32);
        for r in r0..r1 {
            let mut s = 0u32;
            for c in c0..c1 {
                s += self.px[r * self.w + c] as u32;
            }
            let cover = s as f32 / (c1 - c0) as f32;
            if cover > best.1 {
                best = (r, cover);
            }
        }
        if best.1 < 0.7 {
            return None;
        }
        let j = best.0;
        let mid = (c0 + c1) / 2;
        // A three-row band: rules can be 1-2 px thick or slightly slanted.
        let band = |c: usize| -> u8 {
            let lo = j.saturating_sub(1);
            let hi = (j + 1).min(self.h - 1);
            (lo..=hi).map(|r| self.px[r * self.w + c]).max().unwrap_or(0)
        };
        if band(mid) == 0 {
            return None;
        }
        let mut left = None;
        for c in (0..mid).rev() {
            if band(c) == 0 {
                left = Some(c);
                break;
            }
        }
        let mut right = None;
        for c in (mid + 1)..self.w {
            if band(c) == 0 {
                right = Some(c);
                break;
            }
        }
        let a = left.map(|c| c + 1).unwrap_or(0);
        let b = right.unwrap_or(self.w);
        Some((
            (a as i64 + self.ox) as f64,
            (b as i64 + self.ox) as f64,
        ))
    }
}

/// `[N, N_FEAT_BASE]` features for the words of one table; `bbox` is the table's
/// box on `gray` (the page).
pub fn word_features(words: &[Word], gray: &Gray, bbox: [f64; 4]) -> Vec<f32> {
    let n = words.len();
    let mut f = vec![0.0f32; n * N_FEAT_BASE];
    if n == 0 {
        return f;
    }
    let mut x0 = Vec::with_capacity(n);
    let mut y0 = Vec::with_capacity(n);
    let mut x1 = Vec::with_capacity(n);
    let mut y1 = Vec::with_capacity(n);
    for w in words {
        x0.push(w.rect[0]);
        y0.push(w.rect[1]);
        x1.push(w.rect[2]);
        y1.push(w.rect[3]);
    }
    let hs: Vec<f64> = (0..n).map(|i| (y1[i] - y0[i]).max(1.0)).collect();
    let hm = median((0..n).map(|i| y1[i] - y0[i]).collect()).max(1.0);
    let [tx0, ty0, tx1, ty1] = bbox;
    let tw = (tx1 - tx0).max(1.0);
    let th = (ty1 - ty0).max(1.0);
    let mut set = |i: usize, k: usize, v: f64| f[i * N_FEAT_BASE + k] = v as f32;
    for i in 0..n {
        set(i, 0, (x0[i] - tx0) / tw);
        set(i, 1, (y0[i] - ty0) / th);
        set(i, 2, (x1[i] - tx0) / tw);
        set(i, 3, (y1[i] - ty0) / th);
        set(i, 4, (x0[i] - tx0) / hm / 50.0);
        set(i, 5, (y0[i] - ty0) / hm / 50.0);
        set(i, 6, (x1[i] - x0[i]) / hm / 20.0);
        set(i, 7, hs[i] / hm);
        let t = &words[i].text;
        set(i, 8, (t.chars().count() as f64 + 1.0).ln() / 4.0);
        set(i, 14, t.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) as u8 as f64);
        set(i, 15, t.ends_with(':') as u8 as f64);
        let denom = words[i].n.saturating_sub(1).max(1) as f64;
        set(i, 16, words[i].pos as f64 / denom);
        set(i, 17, (words[i].pos == 0) as u8 as f64);
        set(i, 18, (words[i].pos + 1 == words[i].n) as u8 as f64);
    }
    let tf = text_features(words);
    for i in 0..n {
        for k in 0..5 {
            set(i, 9 + k, tf[i][k] as f64);
        }
        set(i, 25, tf[i][5] as f64);
    }
    // Neighbour gaps, per line.
    let mut by_line: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for (i, w) in words.iter().enumerate() {
        by_line.entry(w.line).or_default().push(i);
    }
    for idx in by_line.values() {
        for (k, &i) in idx.iter().enumerate() {
            let h = hs[i];
            set(
                i,
                19,
                if k > 0 {
                    ((x0[i] - x1[idx[k - 1]]) / h).min(10.0) / 10.0
                } else {
                    1.0
                },
            );
            set(
                i,
                20,
                if k + 1 < idx.len() {
                    ((x0[idx[k + 1]] - x1[i]) / h).min(10.0) / 10.0
                } else {
                    1.0
                },
            );
        }
    }
    // Ink strips around each word, and the rule just below / above it.
    let m = hs.iter().copied().fold(0.0f64, f64::max);
    let ink = Ink::new(gray, tx0 - m, ty0 - m, tx1 + m, ty1 + m);
    if ink.w > 0 && ink.h > 0 {
        for i in 0..n {
            set(i, 21, ink.strip(x0[i], y0[i] - 0.45 * hs[i], x1[i], y0[i] - 0.1 * hs[i]) as f64);
            set(i, 22, ink.strip(x0[i], y1[i] + 0.1 * hs[i], x1[i], y1[i] + 0.45 * hs[i]) as f64);
            set(i, 23, ink.strip(x0[i] - 0.5 * hs[i], y0[i], x0[i] - 0.1 * hs[i], y1[i]) as f64);
            set(i, 24, ink.strip(x1[i] + 0.1 * hs[i], y0[i], x1[i] + 0.5 * hs[i], y1[i]) as f64);
        }
        for i in 0..n {
            set(i, 32, 1.0);
        }
        for (k, below) in [(0usize, true), (1usize, false)] {
            for i in 0..n {
                let (lo, hi) = if below {
                    (y1[i] + 0.05 * hs[i], y1[i] + 0.8 * hs[i])
                } else {
                    (y0[i] - 0.8 * hs[i], y0[i] - 0.05 * hs[i])
                };
                if let Some((a, b)) = ink.rule(x0[i], x1[i], lo, hi) {
                    set(i, 26 + 3 * k, 1.0);
                    set(i, 27 + 3 * k, ((x0[i] - a) / tw).min(1.0));
                    set(i, 28 + 3 * k, ((b - x1[i]) / tw).min(1.0));
                }
            }
        }
    }
    f
}

/// The model's `box` input: boxes in page px -> median line heights from the
/// table's top-left word corner.
pub fn norm_boxes(words: &[Word]) -> Vec<f32> {
    let n = words.len();
    let mut out = vec![0.0f32; n * 4];
    if n == 0 {
        return out;
    }
    let hm = median(words.iter().map(|w| w.rect[3] - w.rect[1]).collect()).max(1.0);
    let ox = words.iter().map(|w| w.rect[0]).fold(f64::MAX, f64::min);
    let oy = words.iter().map(|w| w.rect[1]).fold(f64::MAX, f64::min);
    for (i, w) in words.iter().enumerate() {
        out[i * 4] = ((w.rect[0] - ox) / hm) as f32;
        out[i * 4 + 1] = ((w.rect[1] - oy) / hm) as f32;
        out[i * 4 + 2] = ((w.rect[2] - ox) / hm) as f32;
        out[i * 4 + 3] = ((w.rect[3] - oy) / hm) as f32;
    }
    out
}

/// The model's `wid` input: hashed word ids in [1, n_vocab). Lower-cased, digits
/// folded to `0`; a word holding a letter outside the Latin script gets 0.
pub fn word_ids(words: &[Word], n_vocab: i32) -> Vec<i32> {
    let mut out = vec![0i32; words.len()];
    if n_vocab <= 1 {
        return out;
    }
    for (i, w) in words.iter().enumerate() {
        let s: String = w
            .text
            .chars()
            .map(|c| if c.is_ascii_digit() { '0' } else { c })
            .flat_map(|c| c.to_lowercase())
            .collect();
        if s.chars().any(|c| c.is_alphabetic() && !c.is_ascii()) {
            continue;
        }
        let mut h: u32 = 0xFFFF_FFFF;
        for b in s.as_bytes() {
            h ^= *b as u32;
            for _ in 0..8 {
                h = if h & 1 != 0 { (h >> 1) ^ 0xEDB8_8320 } else { h >> 1 };
            }
        }
        out[i] = (h % (n_vocab as u32 - 1)) as i32 + 1;
    }
    out
}

/// `tsr_split.onnx`'s separator maps for a table crop: (row, column, header
/// probabilities at 1/2 of the scaled crop, map px per page px, crop origin).
pub struct SplitMaps {
    pub w: usize,
    pub h: usize,
    /// Row separators, [h, w].
    pub row: Vec<f32>,
    /// Column separators, [h, w].
    pub col: Vec<f32>,
    /// Header probability, [h, w].
    pub head: Vec<f32>,
    pub scale: f64,
    pub ox: f64,
    pub oy: f64,
}

impl SplitMaps {
    /// Per word: the strongest mean of one separator map over a span — the
    /// product's `_band`, with `k` sample rows.
    fn band(&self, map: &[f32], h: usize, w: usize, a: &[f64], b: &[f64], lo: &[f64], hi: &[f64]) -> Vec<f32> {
        const K: usize = 8;
        if h == 0 || w == 0 {
            return vec![0.0; a.len()];
        }
        let mut out = vec![0.0f32; a.len()];
        for i in 0..a.len() {
            let c0 = (lo[i].floor().max(0.0) as usize).min(w);
            let mut c1 = (hi[i].ceil().max(0.0) as usize).min(w);
            if c1 <= c0 {
                c1 = (c0 + 1).min(w);
            }
            if c1 <= c0 {
                continue;
            }
            let mut best = 0.0f32;
            for k in 0..K {
                let t = (k as f64 + 0.5) / K as f64;
                let r = a[i] + (b[i] - a[i]) * t;
                if r < 0.0 || r >= h as f64 {
                    continue;
                }
                let r = r as usize;
                let mut s = 0.0f32;
                for c in c0..c1 {
                    s += map[r * w + c];
                }
                let v = s / (c1 - c0) as f32;
                if v > best {
                    best = v;
                }
            }
            out[i] = best;
        }
        out
    }
}

/// `[N, N_SPLIT]` separator features for the words of a table, from its maps:
/// a row separator just below / above the word, a column separator just left /
/// right of it, one through it, its mean header probability, and 1 (present).
pub fn split_features(words: &[Word], maps: Option<&SplitMaps>) -> Vec<f32> {
    let n = words.len();
    let mut f = vec![0.0f32; n * N_SPLIT];
    let Some(m) = maps else { return f };
    if n == 0 {
        return f;
    }
    let x0: Vec<f64> = words.iter().map(|w| (w.rect[0] - m.ox) * m.scale).collect();
    let x1: Vec<f64> = words.iter().map(|w| (w.rect[2] - m.ox) * m.scale).collect();
    let y0: Vec<f64> = words.iter().map(|w| (w.rect[1] - m.oy) * m.scale).collect();
    let y1: Vec<f64> = words.iter().map(|w| (w.rect[3] - m.oy) * m.scale).collect();
    let h: Vec<f64> = (0..n).map(|i| (y1[i] - y0[i]).max(1.0)).collect();
    let mut col_t = vec![0.0f32; m.w * m.h];
    for r in 0..m.h {
        for c in 0..m.w {
            col_t[c * m.h + r] = m.col[r * m.w + c];
        }
    }
    let rows: Vec<f64> = (0..n).map(|i| y0[i]).collect();
    let rows1: Vec<f64> = (0..n).map(|i| y1[i]).collect();
    let a: Vec<f64> = y1.iter().zip(&h).map(|(v, hh)| v - 0.1 * hh).collect();
    let b: Vec<f64> = y1.iter().zip(&h).map(|(v, hh)| v + 0.8 * hh).collect();
    let r0 = m.band(&m.row, m.h, m.w, &a, &b, &x0, &x1);
    let a: Vec<f64> = y0.iter().zip(&h).map(|(v, hh)| v - 0.8 * hh).collect();
    let b: Vec<f64> = y0.iter().zip(&h).map(|(v, hh)| v + 0.1 * hh).collect();
    let r1 = m.band(&m.row, m.h, m.w, &a, &b, &x0, &x1);
    let a: Vec<f64> = x0.iter().zip(&h).map(|(v, hh)| v - 2.0 * hh).collect();
    let b: Vec<f64> = x0.iter().zip(&h).map(|(v, hh)| v + 0.1 * hh).collect();
    let c0 = m.band(&col_t, m.w, m.h, &a, &b, &rows, &rows1);
    let a: Vec<f64> = x1.iter().zip(&h).map(|(v, hh)| v - 0.1 * hh).collect();
    let b: Vec<f64> = x1.iter().zip(&h).map(|(v, hh)| v + 2.0 * hh).collect();
    let c1 = m.band(&col_t, m.w, m.h, &a, &b, &rows, &rows1);
    let a: Vec<f64> = y0.iter().zip(&h).map(|(v, hh)| v + 0.3 * hh).collect();
    let b: Vec<f64> = y1.iter().zip(&h).map(|(v, hh)| v - 0.3 * hh).collect();
    let rthrough = m.band(&m.row, m.h, m.w, &a, &b, &x0, &x1);
    let a: Vec<f64> = x0.iter().zip(&h).map(|(v, hh)| v + 0.2 * hh).collect();
    let b: Vec<f64> = x1.iter().zip(&h).map(|(v, hh)| v - 0.2 * hh).collect();
    let cthrough = m.band(&col_t, m.w, m.h, &a, &b, &rows, &rows1);
    let head = m.band(&m.head, m.h, m.w, &y0, &y1, &x0, &x1);
    for i in 0..n {
        f[i * N_SPLIT] = r0[i];
        f[i * N_SPLIT + 1] = r1[i];
        f[i * N_SPLIT + 2] = c0[i];
        f[i * N_SPLIT + 3] = c1[i];
        f[i * N_SPLIT + 4] = rthrough[i];
        f[i * N_SPLIT + 5] = cthrough[i];
        f[i * N_SPLIT + 6] = head[i];
        f[i * N_SPLIT + 7] = 1.0;
    }
    f
}

/// The table crop `tsr_split.onnx` reads, and where it sits: (crop at 1/2 of the
/// scaled size, padded to 32, origin in page px). `None` for a crop too small.
pub fn split_crop(gray: &Gray, bbox: [f64; 4], line_h: f64) -> Option<(InkMap, usize, usize, f64, f64)> {
    const TEXT_PX: f64 = 12.0;
    const MAX_SIDE: f64 = 1024.0;
    const PAD: usize = 32;
    let m = 1.5 * line_h;
    let x0 = (bbox[0] - m).max(0.0);
    let y0 = (bbox[1] - m).max(0.0);
    let x1 = (bbox[2] + m).min(gray.w as f64);
    let y1 = (bbox[3] + m).min(gray.h as f64);
    let (cw, ch) = ((x1 - x0), (y1 - y0));
    if cw < 1.0 || ch < 1.0 {
        return None;
    }
    let mut s = TEXT_PX / line_h.max(1.0);
    if cw.max(ch) * s > MAX_SIDE {
        s = MAX_SIDE / cw.max(ch);
    }
    let nh = ((ch * s).round() as usize).max(1);
    let nw = ((cw * s).round() as usize).max(1);
    if nh.min(nw) < 16 {
        return None;
    }
    let mut crop = Gray::new(nw, nh);
    for y in 0..nh {
        let sy = (y0 as usize + (y as f64 / s) as usize).min(gray.h.saturating_sub(1));
        for x in 0..nw {
            let sx = (x0 as usize + (x as f64 / s) as usize).min(gray.w.saturating_sub(1));
            crop.data[y * nw + x] = gray.data[sy * gray.w + sx];
        }
    }
    let ph = nh.div_ceil(PAD) * PAD;
    let pw = nw.div_ceil(PAD) * PAD;
    let mut ink = InkMap {
        w: pw,
        h: ph,
        data: vec![0.0; pw * ph],
    };
    for y in 0..nh {
        for x in 0..nw {
            ink.data[y * pw + x] = 1.0 - crop.data[y * nw + x] as f32 / 255.0;
        }
    }
    Some((ink, nh, nw, x0, y0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(w: usize, h: usize) -> Gray {
        Gray {
            w,
            h,
            data: vec![255u8; w * h],
        }
    }

    /// A 3x3 table of words on a white page: features stay in the unit range and
    /// the box input is normalised by the median line height.
    #[test]
    fn features_of_a_grid() {
        let mut gray = page(300, 200);
        // Two horizontal rules and two vertical ones, so the strip features see ink.
        for x in 0..300 {
            gray.data[50 * 300 + x] = 0;
            gray.data[90 * 300 + x] = 0;
        }
        for y in 0..200 {
            gray.data[y * 300 + 100] = 0;
            gray.data[y * 300 + 200] = 0;
        }
        let mut lines = Vec::new();
        for r in 0..3 {
            let y = 20.0 + r as f64 * 40.0;
            let mut toks = Vec::new();
            for c in 0..3 {
                let x = 10.0 + c as f64 * 100.0;
                for (k, ch) in format!("c{c}").chars().enumerate() {
                    toks.push((ch.to_string(), x + k as f64 * 6.0));
                }
                toks.push((" ".to_string(), x + 20.0));
            }
            lines.push(([0.0, y, 300.0, y + 20.0], toks));
        }
        let words = words_of(&lines, &|t: &str| t.trim().is_empty());
        assert_eq!(words.len(), 9, "three words per line");
        let bbox = [0.0, 20.0, 300.0, 140.0];
        let f = word_features(&words, &gray, bbox);
        assert_eq!(f.len(), words.len() * N_FEAT_BASE);
        for &v in &f {
            assert!(v.is_finite() && v.abs() < 60.0, "feature out of range: {v}");
        }
        // The rule just below the first row's words is seen (feature 26).
        assert!(f[26] > 0.5, "rule below the first row: {}", f[26]);
        let b = norm_boxes(&words);
        assert_eq!(b.len(), words.len() * 4);
        assert!(b[0].abs() < 1e-6 && b[1].abs() < 1e-6, "first box at the origin");
        let ids = word_ids(&words, 4096);
        assert!(ids.iter().all(|&v| (1..4096).contains(&v)));
        let sp = split_features(&words, None);
        assert!(sp.iter().all(|&v| v == 0.0), "no maps -> zeros");
    }
}

// ---------------------------------------------------------------------------
// Relations -> cells, rows, columns -> markdown table (the product's `decode`
// and `table_html`).

/// The `pair` channels: same cell, same row, same column.
pub const SAME_CELL: usize = 0;
/// See [`SAME_CELL`].
pub const SAME_ROW: usize = 1;
/// See [`SAME_CELL`].
pub const SAME_COL: usize = 2;
/// The `tag` columns: header, outside the table.
pub const TAG_HEAD: usize = 0;
/// See [`TAG_HEAD`].
pub const TAG_OUT: usize = 1;
/// Columns of the refiner's text features.
pub const N_REFINE_TEXT: usize = 13;

/// How a cell's columns (and, for `Rel2`, rows) are found: the product's
/// `col_spans` option, from meta `tsr_rel_span`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColSpans {
    /// The columns whose band the cell covers by more than half.
    Geo,
    /// The run of columns around its own with a positive mean "same column"
    /// logit (a narrow group header over the columns it heads).
    Rel,
    /// `Rel` for columns, and the same for rows with the "same row" logits.
    Rel2,
}

/// One decoded table.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    /// (r0, r1, c0, c1, word indices), one per cell.
    pub cells: Vec<(usize, usize, usize, usize, Vec<usize>)>,
    pub n_head: usize,
    pub n_rows: usize,
    pub n_cols: usize,
    /// Words the model tagged as outside the table.
    pub outside: Vec<usize>,
}

/// One channel of `pair` as a row-major `n x n` matrix.
fn channel(pair: &[f32], n: usize, ch: usize) -> &[f32] {
    &pair[ch * n * n..(ch + 1) * n * n]
}

/// Mean logit between every two groups, by summing over their members (the
/// product's `_mean_logit`; diagonal 0).
fn mean_logit(l: &[f32], n: usize, groups: &[Vec<usize>]) -> Vec<f32> {
    let m = groups.len();
    let mut out = vec![0.0f32; m * m];
    for (i, gi) in groups.iter().enumerate() {
        for (j, gj) in groups.iter().enumerate() {
            if i == j {
                continue;
            }
            let mut s = 0.0f64;
            for &a in gi {
                for &b in gj {
                    s += l[a * n + b] as f64;
                }
            }
            out[i * m + j] = (s / (gi.len() * gj.len()) as f64) as f32;
        }
    }
    out
}

/// Average-linkage clustering of the items of an `n x n` logit matrix: merge the
/// two groups with the highest mean logit while it is positive.
fn cluster(l: &[f32], n: usize) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    loop {
        let (mut best, mut at) = (0.0f32, None);
        for i in 0..groups.len() {
            for j in i + 1..groups.len() {
                let mut s = 0.0f64;
                for &a in &groups[i] {
                    for &b in &groups[j] {
                        s += l[a * n + b] as f64;
                    }
                }
                let v = (s / (groups[i].len() * groups[j].len()) as f64) as f32;
                if v > best {
                    best = v;
                    at = Some((i, j));
                }
            }
        }
        let Some((i, j)) = at else { break };
        let gj = groups.remove(j);
        groups[i].extend(gj);
        groups[i].sort_unstable();
    }
    groups
}

/// `cluster` on each connected component of the positive pairs (the product's
/// `_cluster_sparse`): two groups with no positive pair never merge, so this is
/// the same result for far less work when the positives are sparse.
fn cluster_sparse(l: &[f32], n: usize) -> Vec<Vec<usize>> {
    // Union-find over positive pairs.
    let mut up: Vec<usize> = (0..n).collect();
    fn find(up: &mut Vec<usize>, mut x: usize) -> usize {
        while up[x] != x {
            up[x] = up[up[x]];
            x = up[x];
        }
        x
    }
    for i in 0..n {
        for j in i + 1..n {
            if l[i * n + j] > 0.0 {
                let (a, b) = (find(&mut up, i), find(&mut up, j));
                if a != b {
                    up[a.max(b)] = a.min(b);
                }
            }
        }
    }
    let mut comps: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for i in 0..n {
        let r = find(&mut up, i);
        comps.entry(r).or_default().push(i);
    }
    let mut out = Vec::new();
    for (_, members) in comps {
        if members.len() <= 2 {
            out.push(members);
            continue;
        }
        let mut sub = vec![0.0f32; members.len() * members.len()];
        for (a, &i) in members.iter().enumerate() {
            for (b, &j) in members.iter().enumerate() {
                sub[a * members.len() + b] = l[i * n + j];
            }
        }
        for g in cluster(&sub, members.len()) {
            out.push(g.iter().map(|&k| members[k]).collect());
        }
    }
    out
}

/// Cells, rows and columns from the model's outputs (the product's `decode`).
pub fn decode(pair: &[f32], tags: &[f32], words: &[Word], col_spans: ColSpans) -> Option<Table> {
    let n = words.len();
    if n == 0 || pair.len() < 3 * n * n || tags.len() < 2 * n {
        return None;
    }
    let outside: Vec<usize> = (0..n).filter(|&i| tags[i * 2 + TAG_OUT] > 0.0).collect();
    let keep: Vec<usize> = (0..n).filter(|&i| tags[i * 2 + TAG_OUT] <= 0.0).collect();
    if keep.len() < 2 {
        return None;
    }
    // Same-cell pairs between the kept words.
    let cell_ch = channel(pair, n, SAME_CELL);
    let mut sub = vec![0.0f32; keep.len() * keep.len()];
    for (a, &i) in keep.iter().enumerate() {
        for (b, &j) in keep.iter().enumerate() {
            sub[a * keep.len() + b] = cell_ch[i * n + j];
        }
    }
    let cells: Vec<Vec<usize>> = cluster_sparse(&sub, keep.len())
        .into_iter()
        .map(|g| g.iter().map(|&k| keep[k]).collect())
        .collect();
    let m = cells.len();
    if m == 0 {
        return None;
    }
    let cb: Vec<[f64; 4]> = cells
        .iter()
        .map(|c| {
            let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
            for &i in c {
                let w = &words[i];
                b[0] = b[0].min(w.rect[0]);
                b[1] = b[1].min(w.rect[1]);
                b[2] = b[2].max(w.rect[2]);
                b[3] = b[3].max(w.rect[3]);
            }
            b
        })
        .collect();
    let row_l = mean_logit(channel(pair, n, SAME_ROW), n, &cells);
    let col_l = mean_logit(channel(pair, n, SAME_COL), n, &cells);
    let mut rows = cluster_sparse(&row_l, m);
    let mut cols = cluster_sparse(&col_l, m);
    let ymid = |g: &Vec<usize>| -> f64 { median(g.iter().map(|&c| 0.5 * (cb[c][1] + cb[c][3])).collect()) };
    let xmid = |g: &Vec<usize>| -> f64 { median(g.iter().map(|&c| 0.5 * (cb[c][0] + cb[c][2])).collect()) };
    rows.sort_by(|a, b| ymid(a).total_cmp(&ymid(b)));
    cols.sort_by(|a, b| xmid(a).total_cmp(&xmid(b)));
    let rband: Vec<(f64, f64)> = rows
        .iter()
        .map(|g| (median(g.iter().map(|&c| cb[c][1]).collect()), median(g.iter().map(|&c| cb[c][3]).collect())))
        .collect();
    let cband: Vec<(f64, f64)> = cols
        .iter()
        .map(|g| (median(g.iter().map(|&c| cb[c][0]).collect()), median(g.iter().map(|&c| cb[c][2]).collect())))
        .collect();
    let mut row_of = vec![0usize; m];
    let mut col_of = vec![0usize; m];
    for (r, g) in rows.iter().enumerate() {
        for &c in g {
            row_of[c] = r;
        }
    }
    for (k, g) in cols.iter().enumerate() {
        for &c in g {
            col_of[c] = k;
        }
    }
    // Bands the extent covers by more than half, always including its own.
    let span = |lo: f64, hi: f64, bands: &[(f64, f64)], own: usize| -> (usize, usize) {
        let mut v: Vec<usize> = bands
            .iter()
            .enumerate()
            .filter(|(_, (a, b))| (hi.min(*b) - lo.max(*a)) > 0.5 * (b - a))
            .map(|(k, _)| k)
            .collect();
        v.push(own);
        v.sort_unstable();
        v.dedup();
        (v[0], *v.last().unwrap())
    };
    // A cell's mean logit with each group's cells, positive or not.
    let positive = |ml: &[f32], groups: &[Vec<usize>]| -> Vec<Vec<bool>> {
        (0..m)
            .map(|c| {
                groups
                    .iter()
                    .map(|g| {
                        let s: f64 = g.iter().map(|&k| ml[c * m + k] as f64).sum();
                        s / g.len() as f64 > 0.0
                    })
                    .collect()
            })
            .collect()
    };
    let pc = if col_spans != ColSpans::Geo {
        Some(positive(&col_l, &cols))
    } else {
        None
    };
    let pr = if col_spans == ColSpans::Rel2 {
        Some(positive(&row_l, &rows))
    } else {
        None
    };
    let rel_span = |pos: &Vec<bool>, own: usize| -> (usize, usize) {
        let mut lo = own;
        let mut hi = own;
        while lo > 0 && pos[lo - 1] {
            lo -= 1;
        }
        while hi + 1 < pos.len() && pos[hi + 1] {
            hi += 1;
        }
        (lo, hi)
    };
    let mut out: Vec<(usize, usize, usize, usize, Vec<usize>)> = Vec::with_capacity(m);
    for c in 0..m {
        let (r0, r1) = match &pr {
            Some(p) => {
                let mut pos = p[c].clone();
                pos[row_of[c]] = true;
                rel_span(&pos, row_of[c])
            }
            None => span(cb[c][1], cb[c][3], &rband, row_of[c]),
        };
        let (c0, c1) = match &pc {
            Some(p) => {
                let mut pos = p[c].clone();
                pos[col_of[c]] = true;
                rel_span(&pos, col_of[c])
            }
            None => span(cb[c][0], cb[c][2], &cband, col_of[c]),
        };
        out.push((r0, r1, c0, c1, cells[c].clone()));
    }
    // Header rows: the tagged head probability of each row's first cells.
    let mut head = vec![0.0f32; rows.len()];
    for (r0, _, _, _, ws) in &out {
        let v: f64 = ws.iter().map(|&i| tags[i * 2 + TAG_HEAD] as f64).sum::<f64>() / ws.len() as f64;
        head[*r0] = head[*r0].max(v as f32);
    }
    let mut n_head = 0;
    while n_head < rows.len() && head[n_head] > 0.0 {
        n_head += 1;
    }
    // A lone body cell away from the first column (a unit row such as
    // "(In millions)") spans the table, as a section row does.
    let nc = cols.len();
    let mut in_row: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for (k, (r0, r1, _, _, _)) in out.iter().enumerate() {
        for r in *r0..=*r1 {
            in_row.entry(r).or_default().push(k);
        }
    }
    for (r, ks) in in_row {
        if r < n_head || ks.len() != 1 || nc < 3 {
            continue;
        }
        let k = ks[0];
        let (r0, r1, c0, _, _) = out[k].clone();
        let has_alpha = out[k].4.iter().any(|&i| words[i].text.chars().any(|c| c.is_alphabetic()));
        if r0 == r1 && c0 > 0 && has_alpha {
            out[k] = (r0, r1, 0, nc - 1, out[k].4.clone());
        }
    }
    Some(Table {
        cells: out,
        n_head,
        n_rows: rows.len(),
        n_cols: cols.len(),
        outside,
    })
}

/// HTML for a decoded table (the product's `table_html`); the words the model put
/// outside come before it as text.
pub fn table_html(t: &Table, words: &[Word]) -> Option<String> {
    let (r_n, c_n) = (t.n_rows, t.n_cols);
    if r_n < 2 && c_n < 2 {
        return None;
    }
    let mut occ = vec![-1i32; r_n * c_n];
    // Anchors: (r0, c0) -> (rowspan, colspan, words), keyed by cell index.
    let mut anchors: Vec<Option<((usize, usize), (usize, usize), Vec<usize>)>> = vec![None; t.cells.len()];
    for (k, (r0, r1, c0, c1, ws)) in t.cells.iter().enumerate() {
        let (mut r1, mut c1) = (*r1, *c1);
        let overlaps = (*r0..=r1.min(r_n - 1))
            .any(|r| (*c0..=c1.min(c_n - 1)).any(|c| r * c_n + c < occ.len() && occ[r * c_n + c] >= 0));
        if overlaps {
            r1 = *r0;
            c1 = *c0;
            if occ[r0 * c_n + c0] >= 0 {
                let k0 = occ[r0 * c_n + c0] as usize;
                if let Some(a) = anchors[k0].as_mut() {
                    a.2.extend(ws.iter().copied());
                }
                continue;
            }
        }
        for r in *r0..=r1.min(r_n - 1) {
            for c in *c0..=c1.min(c_n - 1) {
                occ[r * c_n + c] = k as i32;
            }
        }
        anchors[k] = Some(((*r0, *c0), (r1 - r0 + 1, c1 - c0 + 1), ws.clone()));
    }
    let text = |ws: &[usize]| -> String {
        let mut idx: Vec<usize> = ws.to_vec();
        idx.sort_by(|&a, &b| {
            words[a]
                .line
                .cmp(&words[b].line)
                .then_with(|| words[a].rect[0].total_cmp(&words[b].rect[0]))
        });
        let t = idx.iter().map(|&i| words[i].text.as_str()).collect::<Vec<_>>().join(" ");
        // Leader dots between a label and its number are layout, not text.
        let trimmed = t.trim_end_matches(|c: char| c == '.' || c == '·' || c == '…' || c.is_whitespace());
        if trimmed.is_empty() {
            t
        } else {
            trimmed.to_string()
        }
    };
    let by_slot: std::collections::BTreeMap<(usize, usize), (usize, usize, Vec<usize>)> = anchors
        .into_iter()
        .flatten()
        .map(|(slot, span, ws)| (slot, (span.0, span.1, ws)))
        .collect();
    let mut out: Vec<String> = vec!["<table>".to_string()];
    for r in 0..r_n {
        let tag = if r < t.n_head { "th" } else { "td" };
        let mut cells: Vec<String> = Vec::new();
        for c in 0..c_n {
            match by_slot.get(&(r, c)) {
                Some((rs, cs, ws)) => {
                    let mut attr = String::new();
                    if *rs > 1 {
                        attr.push_str(&format!(" rowspan=\"{rs}\""));
                    }
                    if *cs > 1 {
                        attr.push_str(&format!(" colspan=\"{cs}\""));
                    }
                    cells.push(format!("<{tag}{attr}>{}</{tag}>", escape_html(&text(ws))));
                }
                None => {
                    if occ[r * c_n + c] < 0 {
                        cells.push(format!("<{tag}></{tag}>"));
                    }
                }
            }
        }
        out.push(format!("<tr>{}</tr>", cells.concat()));
    }
    out.push("</table>".to_string());
    let pre = if t.outside.is_empty() { String::new() } else { text(&t.outside) };
    Some(if pre.is_empty() {
        out.join("\n")
    } else {
        format!("{pre}\n\n{}", out.join("\n"))
    })
}

/// The five characters HTML needs escaped in text content.
fn escape_html(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => o.push_str("&amp;"),
            '<' => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            '"' => o.push_str("&quot;"),
            _ => o.push(c),
        }
    }
    o
}

#[cfg(test)]
mod decode_tests {
    use super::*;

    fn w(line: usize, pos: usize, n: usize, rect: [f64; 4], text: &str) -> Word {
        Word {
            rect,
            text: text.to_string(),
            line,
            pos,
            n,
        }
    }

    /// A 2x3 table: pair says which words share a cell / row / column, tags say
    /// which row is the header, and the decode has to reproduce the grid.
    #[test]
    fn decode_a_three_by_two_grid() {
        let mut words = Vec::new();
        for r in 0..3 {
            for c in 0..2 {
                let x = 10.0 + c as f64 * 100.0;
                let y = 10.0 + r as f64 * 30.0;
                words.push(w(r, c, 2, [x, y, x + 60.0, y + 20.0], &format!("r{r}c{c}")));
            }
        }
        let n = words.len();
        let mut pair = vec![-5.0f32; 3 * n * n];
        let mut set = |ch: usize, a: usize, b: usize, v: f32| pair[ch * n * n + a * n + b] = v;
        for a in 0..n {
            for b in 0..n {
                if a == b {
                    continue;
                }
                // Same row: same r. Same column: same c. Same cell: same word only.
                if a / 2 == b / 2 {
                    set(SAME_ROW, a, b, 4.0);
                }
                if a % 2 == b % 2 {
                    set(SAME_COL, a, b, 4.0);
                }
            }
        }
        let mut tags = vec![0.0f32; 2 * n];
        for a in 0..2 {
            tags[a * 2 + TAG_HEAD] = 5.0;
        }
        let t = decode(&pair, &tags, &words, ColSpans::Geo).expect("table");
        assert_eq!((t.n_rows, t.n_cols), (3, 2));
        assert_eq!(t.n_head, 1, "the first row is the header");
        assert_eq!(t.cells.len(), 6);
        for (r0, r1, c0, c1, ws) in &t.cells {
            assert_eq!((r0, r1, c0, c1), (r0, r0, c0, c0), "one slot per cell");
            assert_eq!(ws.len(), 1);
        }
        let html = table_html(&t, &words).expect("html");
        assert!(html.starts_with("<table>") && html.ends_with("</table>"));
        assert_eq!(html.matches("<tr>").count(), 3);
        assert_eq!(html.matches("<th>").count(), 2, "header row uses th");
        assert!(html.contains("r1c0"));
    }
}

// ---------------------------------------------------------------------------
// The model path: words -> features -> tsr_rel (+ tsr_split) -> decode -> HTML.

/// HTML for one table block, read by `tsr_rel.onnx` (the product's
/// `read_table`): `lines` are the block's lines with their tokens, `is_space`
/// tells which token is a space. `None` when the block is too small or the
/// relations do not describe a table.
///
/// The separator features (`tsr_split.onnx`) are fed when the model's `feat`
/// input is wider than [`N_FEAT_BASE`], exactly as the product decides it.
pub fn read_table(
    engine: &super::IndraEngine,
    gray: &Gray,
    lines: &[([f64; 4], Vec<(String, f64)>)],
    is_space: &dyn Fn(&str) -> bool,
    spans: ColSpans,
) -> Option<String> {
    let words = words_of(lines, is_space);
    if words.len() < 2 {
        return None;
    }
    let bbox = [
        words.iter().map(|w| w.rect[0]).fold(f64::MAX, f64::min),
        words.iter().map(|w| w.rect[1]).fold(f64::MAX, f64::min),
        words.iter().map(|w| w.rect[2]).fold(f64::MIN, f64::max),
        words.iter().map(|w| w.rect[3]).fold(f64::MIN, f64::max),
    ];
    let mut feat = word_features(&words, gray, bbox);
    let n = words.len();
    let want = engine
        .tsr_rel
        .input_dims("feat")
        .and_then(|d| d.last().copied().flatten())
        .unwrap_or(N_FEAT_BASE);
    if want > N_FEAT_BASE {
        let line_h = words.iter().map(|w| w.rect[3] - w.rect[1]).fold(0.0f64, f64::max);
        let maps = split_crop(gray, bbox, line_h).and_then(|(crop, nh, nw, ox, oy)| {
            let out = engine
                .tsr_split
                .run_inputs(vec![(
                    "x",
                    super::InData::F32(&[1, 1, crop.h, crop.w], &crop.data),
                )])
                .ok()?;
            let logits = out[0].as_float()?;
            // The graph halves the crop and pads it to 32: read its own extent.
            let shape = out[0].shape();
            let (ch, hh, ww) = (*shape.get(1)?, *shape.get(2)?, *shape.get(3)?);
            if ch < 3 {
                return None;
            }
            let vh = nh.div_ceil(2).min(hh);
            let vw = nw.div_ceil(2).min(ww);
            let mut row = vec![0.0f32; vh * vw];
            let mut col = vec![0.0f32; vh * vw];
            let mut head = vec![0.0f32; vh * vw];
            for y in 0..vh {
                for x in 0..vw {
                    let at = |c: usize| logits[(c * hh + y) * ww + x];
                    let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
                    row[y * vw + x] = sig(at(0));
                    col[y * vw + x] = sig(at(1));
                    head[y * vw + x] = sig(at(2));
                }
            }
            Some(SplitMaps {
                w: vw,
                h: vh,
                row,
                col,
                head,
                scale: (nh as f64 / (bbox[3] - bbox[1] + 3.0 * line_h)).max(0.0) * 0.5,
                ox,
                oy,
            })
        });
        let sf = split_features(&words, maps.as_ref());
        // Append the 8 separator columns (the model reads N_FEAT_BASE + N_SPLIT).
        let total = N_FEAT_BASE + N_SPLIT;
        let mut wide = vec![0.0f32; n * total];
        for i in 0..n {
            wide[i * total..i * total + N_FEAT_BASE]
                .copy_from_slice(&feat[i * N_FEAT_BASE..(i + 1) * N_FEAT_BASE]);
            wide[i * total + N_FEAT_BASE..(i + 1) * total]
                .copy_from_slice(&sf[i * N_SPLIT..(i + 1) * N_SPLIT]);
        }
        feat = wide;
    }
    if want < N_FEAT_BASE {
        let mut narrow = vec![0.0f32; n * want];
        for i in 0..n {
            narrow[i * want..(i + 1) * want].copy_from_slice(&feat[i * N_FEAT_BASE..i * N_FEAT_BASE + want]);
        }
        feat = narrow;
    }
    let fw = feat.len() / n.max(1);
    let bx = norm_boxes(&words);
    let n_vocab = engine
        .tsr_rel
        .has_input("wid")
        .then(|| 4096)
        .unwrap_or(0);
    let shape_feat = [1usize, n, fw];
    let shape_box = [1usize, n, 4];
    let shape_wid = [1usize, n];
    let mut ins = vec![
        ("feat", super::InData::F32(&shape_feat, &feat)),
        ("box", super::InData::F32(&shape_box, &bx)),
    ];
    let wid = word_ids(&words, n_vocab);
    if n_vocab > 0 {
        ins.push(("wid", super::InData::I32(&shape_wid, &wid)));
    }
    let out = engine.tsr_rel.run_inputs(ins).ok()?;
    let pair = out[0].as_float()?.clone();
    let mut tags = out[1].as_float()?.clone();
    // The refiner changes only the word tags (a header, a word outside the table);
    // rows, columns and cells keep the relations tsr_rel gave.
    let tfeat = refine_text_features(&words);
    let tshape = [1usize, n, N_REFINE_TEXT];
    let pair_shape = [1usize, 3, n, n];
    let tag_shape = [1usize, n, 2];
    let box_shape = [1usize, n, 4];
    let feat_shape = [1usize, n, fw];
    if let Ok(refined) = engine.tsr_refine.run_inputs(vec![
        ("pair", super::InData::View(&pair_shape, &pair)),
        ("tag", super::InData::View(&tag_shape, &tags)),
        ("box", super::InData::View(&box_shape, &bx)),
        ("feat", super::InData::View(&feat_shape, &feat)),
        ("tfeat", super::InData::View(&tshape, &tfeat)),
    ]) {
        if let Some(t) = refined.get(1).and_then(|x| x.as_float()) {
            if t.len() == tags.len() {
                tags = t.clone();
            }
        }
    }
    let t = decode(&pair, &tags, &words, spans)?;
    // A decode that is not really a table (one row or one column, or a quarter of
    // the words tagged as outside it) leaves the block to the geometric paths.
    if t.cells.len() < 2 || t.n_rows < 2 || t.n_cols < 2 || t.outside.len() * 4 > words.len() {
        return None;
    }
    table_html(&t, &words)
}

/// `tsr_refine.onnx`'s per-word text features: digits, shares, number form,
/// capitals, length, a trailing colon, a percent, a currency sign, brackets, a
/// dash or "n/a", a footnote mark (the product's `refine_text_features`).
pub fn refine_text_features(words: &[Word]) -> Vec<f32> {
    const DASHES: [&str; 10] = ["-", "–", "—", "−", "n/a", "na", "nd", "n.a.", "nr", "…"];
    const MARKS: [&str; 8] = ["*", "**", "***", "†", "‡", "§", "¶", "#"];
    let mut out = vec![0.0f32; words.len() * N_REFINE_TEXT];
    for (i, w) in words.iter().enumerate() {
        let s = w.text.trim();
        if s.is_empty() {
            continue;
        }
        let n = s.chars().count().max(1);
        let nd = s.chars().filter(|c| c.is_numeric()).count();
        let letters: Vec<char> = s.chars().filter(|c| c.is_alphabetic()).collect();
        let na = letters.len();
        let lower = s.to_lowercase();
        let is_num = {
            let t: String = s
                .chars()
                .filter(|c| !matches!(c, '(' | '[' | ')' | ']' | '$' | '€' | '£' | '¥' | '%' | ',' | '.' | ' ' | '+' | '-' | '−' | '–'))
                .collect();
            !t.is_empty() && t.chars().all(|c| c.is_numeric())
        };
        let base = i * N_REFINE_TEXT;
        out[base] = (nd > 0) as u8 as f32;
        out[base + 1] = nd as f32 / n as f32;
        out[base + 2] = na as f32 / n as f32;
        out[base + 3] = is_num as u8 as f32;
        out[base + 4] = (letters.first().is_some_and(|c| c.is_uppercase())) as u8 as f32;
        out[base + 5] =
            (letters.len() >= 2 && letters.iter().all(|c| c.is_uppercase())) as u8 as f32;
        out[base + 6] = ((n as f32 + 1.0).ln()) / 3.0;
        out[base + 7] = s.ends_with(':') as u8 as f32;
        out[base + 8] = s.contains('%') as u8 as f32;
        out[base + 9] = s.chars().any(|c| "$€£¥".contains(c)) as u8 as f32;
        out[base + 10] = s.chars().any(|c| "()[]".contains(c)) as u8 as f32;
        out[base + 11] = DASHES.contains(&lower.as_str()) as u8 as f32;
        out[base + 12] = (MARKS.contains(&s)
            || (n == 1 && s.chars().all(|c| c.is_alphabetic() && c.is_lowercase())))
            as u8 as f32;
    }
    out
}
