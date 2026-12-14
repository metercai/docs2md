//! Sideways text lines on an upright page (indra 1.2.0, C5): the port of the
//! product's `rot_gate.py`.
//!
//! The detector finds no line in text turned a quarter turn (an axis label, a
//! margin stamp, a vertical table header). After the upright read, ink that no
//! readable upright line and no picture covers is grouped; a group much taller
//! than wide is one candidate turned line. `rotcls.onnx` skips the candidates
//! that are not text at all, and then the recognizer itself decides: each
//! candidate is read on the page turned 90 and 270 degrees, and becomes a line
//! when one turn reads enough letters or digits at a high enough confidence and
//! the other does not (a rule, a dash or an "o" reads the same both ways).
//!
//! This module finds the candidates and decides them; the caller appends the
//! accepted ones to the page's lines.

use crate::l1::indra::preproc::{self, Gray};

/// A candidate group: at least this many times taller than wide.
pub const ROT_ASPECT: f64 = 2.5;
/// ... and at least this many median line heights tall.
pub const ROT_MIN_LEN: f64 = 2.0;
/// At most this many candidates per page (a bound on the cost).
pub const ROT_MAX: usize = 64;
/// The recognizer's confidence a turned reading needs.
pub const ROT_MIN_CONF: f64 = 0.9;
/// Letters or digits in an accepted turned line: a turned 1-2 character reading
/// is as likely a mark.
pub const ROT_MIN_CHARS: usize = 3;
/// The ink mask is made at a scale where the median line is this many pixels.
pub const MASK_LINE_H: f64 = 8.0;
/// `rotcls.onnx`'s input: the column turned a quarter turn, resized.
pub const CLS_H: usize = 16;
pub const CLS_W: usize = 64;
/// Columns whose turned-text probability is under this are skipped.
pub const ROT_CLS_MIN: f32 = 0.3;

/// Tall, narrow groups of ink that no readable line and no picture covers: the
/// candidates for a turned line, in page pixels.
///
/// `boxes` are the page's recognized line boxes with their confidences, as the
/// upright read left them; `pictures` the image boxes.
pub fn candidates(
    gray: &Gray,
    boxes: &[[f64; 4]],
    confs: &[f64],
    pictures: &[[f64; 4]],
    med_h: f64,
    min_conf: f64,
) -> Vec<[f64; 4]> {
    let f = (MASK_LINE_H / med_h.max(1.0)).min(1.0);
    let (mw, mh) = (
        ((gray.w as f64 * f).round() as usize).max(1),
        ((gray.h as f64 * f).round() as usize).max(1),
    );
    // Ink mask at the small scale: a pixel is ink when the page is dark there
    // (the product thresholds with Otsu; at this scale a fixed cut separates
    // text from paper the same way on the pages this runs on).
    let mut ink = vec![false; mw * mh];
    for y in 0..mh {
        let sy = ((y as f64) / f) as usize;
        for x in 0..mw {
            let sx = ((x as f64) / f) as usize;
            let px = gray.data[sy.min(gray.h - 1) * gray.w + sx.min(gray.w - 1)];
            ink[y * mw + x] = px < 128;
        }
    }
    // Erase the ink a readable line already explains, and the pictures.
    let pad = 0.25 * med_h * f;
    let erase = |ink: &mut Vec<bool>, b: &[f64; 4]| {
        let x0 = ((b[0] * f) - pad).floor().max(0.0) as usize;
        let y0 = ((b[1] * f) - pad).floor().max(0.0) as usize;
        let x1 = (((b[2] * f) + pad + 1.0).ceil() as usize).min(mw);
        let y1 = (((b[3] * f) + pad + 1.0).ceil() as usize).min(mh);
        for y in y0..y1 {
            for x in x0..x1 {
                ink[y * mw + x] = false;
            }
        }
    };
    for (i, b) in boxes.iter().enumerate() {
        if confs.get(i).copied().unwrap_or(1.0) >= min_conf {
            erase(&mut ink, b);
        }
    }
    for b in pictures {
        erase(&mut ink, b);
    }
    // Rule removal: a straight run of ink this many line heights long is a rule
    // (a table grid, a border), not text.
    let rule = (3.0 * med_h * f).max(2.0) as usize;
    for y in 0..mh {
        let mut run = 0usize;
        for x in 0..mw {
            if ink[y * mw + x] {
                run += 1;
            } else {
                if run >= rule {
                    for k in x - run..x {
                        ink[y * mw + k] = false;
                    }
                }
                run = 0;
            }
        }
    }
    for x in 0..mw {
        let mut run = 0usize;
        for y in 0..mh {
            if ink[y * mw + x] {
                run += 1;
            } else {
                if run >= rule {
                    for k in y - run..y {
                        ink[k * mw + x] = false;
                    }
                }
                run = 0;
            }
        }
    }
    // Join the glyphs of a turned line (stacked top to bottom), not neighbouring
    // columns: a 1 x 1.5 line-height vertical dilation (the product's `dilate`).
    let join = ((1.5 * med_h * f).round() as usize).max(1);
    let mut joined = ink.clone();
    for x in 0..mw {
        for y in 0..mh {
            if !ink[y * mw + x] {
                continue;
            }
            for k in 1..=join {
                if y + k < mh {
                    joined[(y + k) * mw + x] = true;
                }
            }
        }
    }
    ink = joined;
    // Connected groups of the remaining ink (8-connected).
    let mut label = vec![usize::MAX; mw * mh];
    let mut groups: Vec<[f64; 4]> = Vec::new();
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for y in 0..mh {
        for x in 0..mw {
            if !ink[y * mw + x] || label[y * mw + x] != usize::MAX {
                continue;
            }
            let id = groups.len();
            let (mut x0, mut y0, mut x1, mut y1) = (x, y, x, y);
            label[y * mw + x] = id;
            stack.push((x, y));
            while let Some((cx, cy)) = stack.pop() {
                x0 = x0.min(cx);
                y0 = y0.min(cy);
                x1 = x1.max(cx);
                y1 = y1.max(cy);
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let (nx, ny) = (cx as i32 + dx, cy as i32 + dy);
                        if nx < 0 || ny < 0 || nx >= mw as i32 || ny >= mh as i32 {
                            continue;
                        }
                        let (nx, ny) = (nx as usize, ny as usize);
                        if ink[ny * mw + nx] && label[ny * mw + nx] == usize::MAX {
                            label[ny * mw + nx] = id;
                            stack.push((nx, ny));
                        }
                    }
                }
            }
            groups.push([
                x0 as f64 / f,
                y0 as f64 / f,
                (x1 + 1) as f64 / f,
                (y1 + 1) as f64 / f,
            ]);
        }
    }
    let mut out: Vec<[f64; 4]> = groups
        .into_iter()
        .filter(|b| {
            let (w, h) = (b[2] - b[0], b[3] - b[1]);
            w > 0.0 && h >= ROT_ASPECT * w && h >= ROT_MIN_LEN * med_h
        })
        .collect();
    out.sort_by(|a, b| a[1].total_cmp(&b[1]).then(a[0].total_cmp(&b[0])));
    out.truncate(ROT_MAX);
    out
}

/// The `rotcls.onnx` input for one candidate: the column with 0.2 line heights
/// of context, turned a quarter turn, resized to 16x64, ink = 1 - gray/255.
pub fn cls_input(gray: &Gray, cand: [f64; 4], med_h: f64) -> Vec<f32> {
    let pad = 0.2 * med_h;
    let x0 = (cand[0] - pad).max(0.0);
    let y0 = (cand[1] - pad).max(0.0);
    let x1 = (cand[2] + pad).min(gray.w as f64);
    let y1 = (cand[3] + pad).min(gray.h as f64);
    let (cw, ch) = ((x1 - x0).max(1.0), (y1 - y0).max(1.0));
    let mut crop = Gray::new(cw as usize, ch as usize);
    for y in 0..crop.h {
        for x in 0..crop.w {
            let sx = (x0 as usize + x).min(gray.w - 1);
            let sy = (y0 as usize + y).min(gray.h - 1);
            crop.data[y * crop.w + x] = gray.data[sy * gray.w + sx];
        }
    }
    // Turned a quarter turn (the product's np.rot90(crop, 1)), then resized.
    let turned = preproc::rot90(&crop, 1);
    let small = preproc::resize_to(&turned, CLS_W, CLS_H);
    small
        .data
        .iter()
        .map(|&v| 1.0 - v as f32 / 255.0)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A page with one vertical ink block and one horizontal line of text: the
    /// block is a candidate, the line is not (it is covered by its box).
    #[test]
    fn finds_a_turned_column() {
        let (w, h) = (200usize, 300usize);
        let mut gray = Gray {
            w,
            h,
            data: vec![255u8; w * h],
        };
        // A turned line: glyph-sized blobs stacked top to bottom (3 px wide, 8 px
        // apart), as a rotated line of text looks on the page.
        for k in 0..6 {
            let y0 = 100 + k * 9;
            for y in y0..y0 + 6 {
                for x in 20..24 {
                    gray.data[y * w + x] = 0;
                }
            }
        }
        // A horizontal line of text at y=40..52, covered by its box.
        for y in 40..52 {
            for x in 100..150 {
                gray.data[y * w + x] = 0;
            }
        }
        let boxes = vec![[98.0, 38.0, 152.0, 54.0]];
        let confs = vec![0.95];
        let c = candidates(&gray, &boxes, &confs, &[], 12.0, 0.5);
        assert_eq!(c.len(), 1, "one turned column, the line is covered: {c:?}");
        let b = c[0];
        assert!(b[3] - b[1] >= 2.0 * 12.0, "the column's height: {b:?}");
        let inp = cls_input(&gray, b, 12.0);
        assert_eq!(inp.len(), CLS_H * CLS_W);
        assert!(inp.iter().any(|&v| v > 0.5), "the column's ink is in the input");
    }
}

impl super::IndraEngine {
    /// The sideways lines of a page (the product's `read_rotated`): candidate
    /// columns that `rotcls.onnx` calls text, read on the page turned 90 and 270
    /// degrees and kept when exactly one turn reads enough letters or digits at
    /// [`ROT_MIN_CONF`]. Returns `(box, text, conf)` per accepted line.
    pub fn rot_lines(
        &self,
        gray: &Gray,
        boxes: &[[f64; 4]],
        confs: &[f64],
        pictures: &[[f64; 4]],
        med_h: f64,
    ) -> Vec<([f64; 4], String, f64)> {
        let cands = candidates(gray, boxes, confs, pictures, med_h, 0.5);
        if cands.is_empty() {
            return Vec::new();
        }
        // rotcls.onnx: skip the columns that are not text at all (a border, a
        // bar, a piece of a figure).
        let mut keep: Vec<[f64; 4]> = Vec::new();
        for chunk in cands.chunks(16) {
            let mut inp = Vec::with_capacity(chunk.len() * CLS_H * CLS_W);
            for c in chunk {
                inp.extend(cls_input(gray, *c, med_h));
            }
            let n = chunk.len();
            let shape = [n, 1, CLS_H, CLS_W];
            let out = self
                .rotcls
                .run_inputs(vec![("x", super::InData::F32(&shape, &inp))]);
            let Ok(out) = out else { continue };
            let Some(logit) = out[0].as_float() else { continue };
            for (i, c) in chunk.iter().enumerate() {
                let p = 1.0 / (1.0 + (-logit.get(i).copied().unwrap_or(-8.0)).exp());
                if p >= ROT_CLS_MIN {
                    keep.push(*c);
                }
            }
        }
        let mut out: Vec<([f64; 4], String, f64)> = Vec::new();
        for c in keep {
            let mut reads: Vec<(String, f64)> = Vec::new();
            // 90 and 270 degrees: text reads in one direction only.
            for k in [1i32, 3] {
                let turned = preproc::rot90(gray, k);
                let tb = turn_box(c, k, gray.h, gray.w);
                let Some((text, conf)) = self.read_crop(&turned, tb, med_h) else {
                    reads.push((String::new(), 0.0));
                    continue;
                };
                reads.push((text, conf));
            }
            let good = |t: &str, c: f64| -> bool {
                c >= ROT_MIN_CONF
                    && t.chars().filter(|ch| ch.is_alphanumeric()).count() >= ROT_MIN_CHARS
            };
            let (a, b) = (&reads[0], &reads[1]);
            if good(&a.0, a.1) && !good(&b.0, b.1) {
                out.push((c, a.0.clone(), a.1));
            } else if good(&b.0, b.1) && !good(&a.0, a.1) {
                out.push((c, b.0.clone(), b.1));
            }
        }
        out
    }

    /// Read one crop of `turned` (a box on the turned page) with the base
    /// recognizer, as `recognize` reads a line: crop, pad, greedy decode.
    fn read_crop(&self, turned: &Gray, b: [f64; 4], med_h: f64) -> Option<(String, f64)> {
        let height = self.meta.rec_height.max(1) as usize;
        let ink = preproc::crop_line(
            turned,
            b,
            height,
            preproc::PAD_Y,
            preproc::PAD_X,
            4096,
            1,
            None,
        );
        let _ = med_h;
        let (arr, widths) = preproc::pad_batch(&[&ink], preproc::WIDTH_MULTIPLE);
        let shape = [1usize, 1, ink.h, arr.len() / ink.h.max(1)];
        let out = self
            .rec
            .get("base")?
            .run_fi("x", &shape, &arr, "widths", &[1], &widths)
            .ok()?;
        let ids = out[0].as_int()?;
        let vocab = &self.meta.vocab["base"];
        let mut text = String::new();
        let mut prev = i32::MIN;
        for &id in ids {
            if id != 0 && id != prev {
                text.push_str(&vocab.decode_seq(&[id]));
            }
            prev = id;
        }
        // The confidence: the mean over the kept steps when the export carries
        // one (our assets do), else 1.0 (the plain graph: the gate then leans on
        // the character count alone).
        let conf = out
            .get(1)
            .and_then(|t| t.as_float())
            .map(|c| c.iter().take(ids.len()).map(|&v| v as f64).sum::<f64>() / ids.len().max(1) as f64)
            .unwrap_or(1.0);
        Some((text, conf))
    }
}

/// A page box on the page turned by `np.rot90(page, k)` (k = 1 or 3), the
/// product's `_turn_box`.
fn turn_box(b: [f64; 4], k: i32, h: usize, w: usize) -> [f64; 4] {
    let (x0, y0, x1, y1) = (b[0], b[1], b[2], b[3]);
    let (h, w) = (h as f64, w as f64);
    if k == 1 {
        [y0, w - x1, y1, w - x0]
    } else {
        [h - y1, x0, h - y0, x1]
    }
}
