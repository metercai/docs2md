//! Math (indra 1.2.0, C5): formulas read by the model family instead of the text
//! layer — `math_span` / `math_span_img` (where the formulas are), `mathcls` (is a
//! line one), and the encoder-decoder that writes LaTeX (`math_enc`,
//! `math_dec_init`, `math_dec_step_kv`).
//!
//! The shapes are the product's (`math_meta.json`'s `config`):
//!
//! ```text
//! math_span      ids[B,T] + geo[B,T,4]      -> prob[B,T]      (per token: in a formula)
//! math_span_img  x[B,1,32,W] + widths[B]    -> prob[B,C]      (per column: in a formula)
//! mathcls        x[B,1,32,W] + widths[B]    -> p[B]           (is the line mathematics)
//! math_enc       x[B,1,64,W] + widths[B]    -> memory[B,T,192], mask[B,T]
//! math_dec_init  memory[B,T,192]            -> cross_k/cross_v [3,B,8,T,24]
//! math_dec_step  token[B], pos[], self_kv x3/x3, cross_kv x6, mask[B,T]
//!                                           -> logits[B,3819], new self_kv x6
//! ```
//!
//! Decoding is greedy with a growing self-attention cache (`max_tokens` 320),
//! started from [`BOS`] and stopped at [`EOS`]; the vocabulary is
//! `math_meta.json`'s `tokens` (3815 entries after the 4 specials).

/// The beginning-of-sequence token the decoder starts from.
pub const BOS: i32 = 1;
/// End of sequence: the decode stops on it.
pub const EOS: i32 = 2;
/// A reading replaces the line only at this mean token probability or more
/// (math.py `MATH_MIN_CONF`): on some print the model writes confident-looking
/// LaTeX that is wrong at low probability.
pub const MATH_MIN_CONF: f32 = 0.9;
/// A reading this far under MATH_MIN_CONF after 8 tokens stops decoding: it
/// would be rejected anyway (math.py `EARLY_STOP_MARGIN`).
pub const EARLY_STOP_MARGIN: f32 = 0.1;
/// A line is mathematics when `mathcls` says so above this probability
/// (math.py `MATH_MIN`).
pub const MATH_MIN: f32 = 0.5;
/// Specials before the LaTeX tokens (BOS, EOS, PAD, MASK).
pub const N_SPECIAL: usize = 4;

/// `math_meta.json`: the decoder's vocabulary and its limits.
#[derive(Debug, Clone)]
pub struct MathMeta {
    /// LaTeX tokens, in id order after the specials.
    pub tokens: Vec<String>,
    /// The most tokens one formula may decode to.
    pub max_tokens: usize,
    /// Attention layers and heads (the self-cache's shape).
    pub dec_layers: usize,
    pub dec_heads: usize,
    /// One head's dimension.
    pub head_dim: usize,
    /// The crop height the encoder expects (math_meta.json `config.height`).
    pub height: usize,
}

impl MathMeta {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let m: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| format!("math_meta.json: {e}"))?;
        let cfg = m.get("config").ok_or("math_meta.json: missing config")?;
        let num = |k: &str| cfg.get(k).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let tokens: Vec<String> = m
            .get("tokens")
            .and_then(|v| v.as_array())
            .ok_or("math_meta.json: missing tokens")?
            .iter()
            .map(|t| t.as_str().unwrap_or_default().to_string())
            .collect();
        let head_dim = 24; // dec_heads 8 over channels 192
        Ok(Self {
            tokens,
            max_tokens: num("max_tokens").max(1),
            dec_layers: num("dec_layers").max(1),
            dec_heads: num("dec_heads").max(1),
            head_dim: if num("dec_heads") > 0 { num("channels") / num("dec_heads") } else { head_dim },
            height: if num("height") > 0 { num("height") as usize } else { 64 },
        })
    }

    /// Tokens -> text, the product's `detokenize` (`math.py`): outside `$...$`
    /// they are joined with nothing (the `" "` token carries the spaces), inside
    /// they are joined with a space — the vocabulary is per character, so
    /// `\cdot` and `K` are two tokens and gluing them writes `\cdotK`, which is
    /// not a command at all.
    pub fn detok(&self, ids: &[i32]) -> String {
        let mut out = String::new();
        let mut math: Vec<&str> = Vec::new();
        let mut in_math = false;
        for &id in ids {
            if id < N_SPECIAL as i32 {
                continue;
            }
            let Some(t) = self.tokens.get((id as usize) - N_SPECIAL) else {
                continue;
            };
            if t == "$" {
                if in_math {
                    out.push('$');
                    out.push_str(&math.join(" "));
                    out.push('$');
                    math.clear();
                }
                in_math = !in_math;
            } else if in_math {
                math.push(t);
            } else {
                out.push_str(t);
            }
        }
        if in_math && !math.is_empty() {
            out.push('$');
            out.push_str(&math.join(" "));
            out.push('$');
        }
        out.split_whitespace().collect::<Vec<_>>().join(" ")
    }
}


/// `math_span.json`: the span tagger's character vocabulary, its threshold, and
/// the padding cells it packs lines with.
#[derive(Debug, Clone)]
pub struct SpanMeta {
    stoi: std::collections::HashMap<String, i32>,
    /// A character is in a formula when the tagger's probability is at this or more.
    pub threshold: f32,
    /// The model zeroes its padding: this many cells separate lines packed in one row.
    pub pack_gap: usize,
    /// The id a character outside the vocabulary takes (`<cat:?>`).
    unknown: i32,
}

impl SpanMeta {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let m: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| format!("math_span.json: {e}"))?;
        let itos = m
            .get("itos")
            .and_then(|v| v.as_array())
            .ok_or("math_span.json: missing itos")?;
        let mut stoi = std::collections::HashMap::new();
        for (i, t) in itos.iter().enumerate() {
            if let Some(s) = t.as_str() {
                stoi.insert(s.to_string(), i as i32);
            }
        }
        let unknown = *stoi.get("<cat:?>").unwrap_or(&0);
        Ok(Self {
            stoi,
            threshold: m.get("threshold").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32,
            pack_gap: m.get("pack_gap").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            unknown,
        })
    }

    /// A character's id: itself when the vocabulary has it, else its general
    /// category (`<cat:Ll>`, …). The category is approximated from the standard
    /// character predicates, which is what the model was trained on for the
    /// classes that matter here (letters, digits, punctuation, symbols, control).
    fn id_of(&self, c: char) -> i32 {
        let key = c.to_string();
        if let Some(&i) = self.stoi.get(&key) {
            return i;
        }
        let cat = char_category(c);
        self.stoi
            .get(&format!("<cat:{cat}>"))
            .copied()
            .unwrap_or(self.unknown)
    }
}

/// The general category name a character is mapped to (a subset: the classes the
/// span tagger distinguishes in practice).
fn char_category(c: char) -> &'static str {
    if c.is_control() {
        return "Cc";
    }
    if c.is_whitespace() {
        return "Zs";
    }
    if c.is_numeric() && !c.is_alphabetic() {
        return if c.is_ascii_digit() { "Nd" } else { "No" };
    }
    if c.is_alphabetic() {
        if c.is_uppercase() {
            return "Lu";
        }
        if c.is_lowercase() {
            return "Ll";
        }
        return "Lo";
    }
    if c.is_ascii_punctuation() {
        // Brackets and dashes have their own classes; the rest is "other punctuation".
        return match c {
            '(' | ')' | '[' | ']' | '{' | '}' => "Ps",
            '-' | '–' | '—' => "Pd",
            _ => "Po",
        };
    }
    "Sm"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meta_parses_and_detokenizes() {
        let bytes = include_bytes!("../../../assets/models/indra/math_meta.json");
        let m = MathMeta::parse(bytes).expect("math meta");
        assert!(m.tokens.len() > 3000, "vocabulary: {}", m.tokens.len());
        assert_eq!(m.max_tokens, 320);
        assert_eq!((m.dec_layers, m.dec_heads, m.head_dim), (3, 8, 24));
        // "x" then "=" then "1": the specials are skipped, the tokens joined.
        let ids = [BOS, 4 + 10, 4 + 11, EOS];
        let s = m.detok(&ids);
        assert!(!s.contains('\u{0}'), "no nulls");
    }
}

impl super::IndraEngine {
    /// LaTeX for a batch of formula crops (the product's `MathRec.read`, one
    /// loop for the whole batch): `math_enc` on the padded 64-row crops,
    /// `math_dec_init` for the cross-attention cache, then greedy steps from
    /// BOS to EOS with the self cache grown by each step's own keys and values.
    ///
    /// The self cache is one preallocated buffer per layer, written in place and
    /// read through a strided view (`InData::ViewStrided`), so a step costs its
    /// own new rows instead of a copy of the whole cache — the difference between
    /// minutes and seconds per page.
    /// LaTeX and the reading's mean token probability, per crop: the product's
    /// `MathRec.read` returns both, and `accept` requires the probability.
    pub fn math_read_batch(
        &self,
        crops: &[&crate::l1::indra::preproc::InkMap],
    ) -> Vec<Option<(String, f32)>> {
        let b = crops.len();
        let mut out: Vec<Option<(String, f32)>> = vec![None; b];
        if b == 0 {
            return out;
        }
        let n = self.math_meta.dec_layers;
        let (h, d) = (self.math_meta.dec_heads, self.math_meta.head_dim);
        let (arr, widths) = crate::l1::indra::preproc::pad_batch(crops, 8);
        let hh = crops[0].h.max(1);
        let wm = arr.len() / (b * hh).max(1);
        let x_shape = [b, 1, hh, wm];
        let Ok(enc) = self.math_enc.run_inputs(vec![
            ("x", super::InData::View(&x_shape, &arr)),
            ("widths", super::InData::I32(&[b], &widths)),
        ]) else {
            return out;
        };
        let Some(memory) = enc[0].as_float() else { return out };
        let mem_shape = enc[0].shape().to_vec();
        let Some(mask) = enc[1].as_float() else { return out };
        let mask_shape = enc[1].shape().to_vec();
        let t_mem = *mem_shape.get(1).unwrap_or(&0);
        let ch = *mem_shape.get(2).unwrap_or(&0);
        if t_mem == 0 || ch == 0 {
            return out;
        }
        let Ok(init) = self
            .math_dec_init
            .run_inputs(vec![("memory", super::InData::View(&[b, t_mem, ch], memory))])
        else {
            return out;
        };
        let Some(ck) = init[0].as_float() else { return out };
        let Some(cv) = init[1].as_float() else { return out };
        // [layers, B, heads, T, dim] -> one contiguous slice per layer (borrowed).
        let one = b * h * t_mem * d;
        let ck_l: Vec<&[f32]> = (0..n).map(|i| &ck[i * one..(i + 1) * one]).collect();
        let cv_l: Vec<&[f32]> = (0..n).map(|i| &cv[i * one..(i + 1) * one]).collect();
        let ck_shape = [b, h, t_mem, d];
        // The self cache: one buffer per layer, [b, h, pmax, d], written in place.
        let pmax = self.math_meta.max_tokens + 1;
        let mut sk: Vec<Vec<f32>> = (0..n).map(|_| vec![0.0f32; b * h * pmax * d]).collect();
        let mut sv: Vec<Vec<f32>> = (0..n).map(|_| vec![0.0f32; b * h * pmax * d]).collect();
        let names: Vec<(String, String, String, String)> = (0..n)
            .map(|i| {
                (
                    format!("self_k{i}"),
                    format!("self_v{i}"),
                    format!("cross_k{i}"),
                    format!("cross_v{i}"),
                )
            })
            .collect();
        let mut p = 0usize;
        let mut tokens = vec![BOS; b];
        let mut ids: Vec<Vec<i32>> = vec![Vec::new(); b];
        // Each step's probability for the class it chose: the product keeps the
        // mean over the line (`math.py` MATH_MIN_CONF) and refuses a low one.
        let mut probs: Vec<Vec<f32>> = vec![Vec::new(); b];
        // Inside a `$...$` span: a LaTeX command is legitimate there and a
        // malformed reading only outside (math.py `_text_like`).
        let mut in_math = vec![false; b];
        let mut done = vec![false; b];
        for step in 0..pmax - 1 {
            if done.iter().all(|&x| x) {
                break;
            }
            let pos = [step as i32];
            let sk_shape = [b, h, p, d];
            let tok_shape = [b];
            let mut ins: Vec<(&str, super::InData<'_>)> = Vec::with_capacity(15);
            ins.push(("token", super::InData::I32(&tok_shape, &tokens)));
            ins.push(("pos", super::InData::I32(&[], &pos)));
            // The cache as a contiguous [b,h,p,d] copy: a strided view is faster
            // but only correct if the graph reads it as a plain tensor, and the
            // readings drifted from the product's exact tokens with it.
            let mut skc: Vec<Vec<f32>> = Vec::with_capacity(n);
            let mut svc: Vec<Vec<f32>> = Vec::with_capacity(n);
            for i in 0..n {
                let mut a = vec![0.0f32; b * h * p * d];
                let mut c = vec![0.0f32; b * h * p * d];
                for row in 0..b {
                    for head in 0..h {
                        let src = ((row * h) + head) * pmax * d;
                        let dst = ((row * h) + head) * p * d;
                        if src + p * d <= sk[i].len() {
                            a[dst..dst + p * d].copy_from_slice(&sk[i][src..src + p * d]);
                            c[dst..dst + p * d].copy_from_slice(&sv[i][src..src + p * d]);
                        }
                    }
                }
                skc.push(a);
                svc.push(c);
            }
            for i in 0..n {
                ins.push((names[i].0.as_str(), super::InData::View(&sk_shape, &skc[i])));
                ins.push((names[i].1.as_str(), super::InData::View(&sk_shape, &svc[i])));
                ins.push((names[i].2.as_str(), super::InData::View(&ck_shape, ck_l[i])));
                ins.push((names[i].3.as_str(), super::InData::View(&ck_shape, cv_l[i])));
            }
            ins.push(("mask", super::InData::View(&mask_shape, mask)));
            let Ok(res) = self.math_dec_step.run_inputs(ins) else {
                break;
            };
            let Some(logits) = res[0].as_float() else { break };
            let vocab = *res[0].shape().last().unwrap_or(&0);
            if vocab == 0 {
                break;
            }
            for row in 0..b {
                if done[row] {
                    continue;
                }
                let base = row * vocab;
                let mut best = (0usize, f32::NEG_INFINITY);
                for k in 0..vocab {
                    let v = logits[base + k];
                    if v > best.1 {
                        best = (k, v);
                    }
                }
                let next = best.0 as i32;
                // p(chosen) = softmax over the row (best.1 is the max logit).
                let mut se = 0.0f32;
                for k in 0..vocab {
                    se += (logits[base + k] - best.1).exp();
                }
                probs[row].push(1.0 / se.max(1e-12));
                if next == EOS {
                    done[row] = true;
                } else {
                    ids[row].push(next);
                    tokens[row] = next;
                    // The product's two early exits (math.py `read`): a reading
                    // whose mean token probability is already far under
                    // MATH_MIN_CONF after 8 tokens is rejected whatever it goes
                    // on to write (EARLY_STOP_MARGIN), and one that writes a
                    // LaTeX command outside its `$...$` spans can never pass
                    // `accept_math` (`_text_like`) — both stop the decode, which
                    // is where the reader's time goes.
                    let p = &probs[row];
                    let mean = p.iter().sum::<f32>() / p.len() as f32;
                    if p.len() >= 8 && mean < MATH_MIN_CONF - EARLY_STOP_MARGIN {
                        done[row] = true;
                    } else if let Some(t) = self.math_meta.tokens.get((next as usize) - 4) {
                        if t == "$" {
                            in_math[row] = !in_math[row];
                        } else if !in_math[row]
                            && t.len() > 1
                            && t.starts_with('\\')
                            && t.as_bytes().get(1).is_some_and(|b| b.is_ascii_alphabetic())
                        {
                            done[row] = true;
                        }
                    }
                }
            }
            // Take this step's keys and values from what the graph returned.
            // The graph returns the WHOLE cache, [layers, B, heads, T, d], not
            // the step's slice: reading it as [B, heads, 1, d] keeps re-writing
            // the first step's keys into every slot, and the decoder then
            // repeats a character it already read ("increaseas incas…" where the
            // product reads "increases with the time complexity…"). Read the
            // returned T from its own shape and take its LAST step.
            for i in 0..n {
                let (Some(nk), Some(nv)) = (res[1 + i].as_float(), res[1 + n + i].as_float()) else {
                    break;
                };
                let ks = res[1 + i].shape().to_vec();
                let t_out = if ks.len() == 4 { ks[2] } else { 0 };
                if t_out == 0 {
                    continue;
                }
                for row in 0..b {
                    for head in 0..h {
                        let src = (((row * h) + head) * t_out + (t_out - 1)) * d;
                        let dst = ((row * h) + head) * pmax * d + p * d;
                        if src + d <= nk.len() {
                            sk[i][dst..dst + d].copy_from_slice(&nk[src..src + d]);
                        }
                        if src + d <= nv.len() {
                            sv[i][dst..dst + d].copy_from_slice(&nv[src..src + d]);
                        }
                    }
                }
            }
            p += 1;
        }
        for row in 0..b {
            if ids[row].is_empty() {
                continue;
            }
            let latex = self.math_meta.detok(&ids[row]).trim().to_string();
            if latex.is_empty() {
                continue;
            }
            let p = &probs[row];
            let mean = if p.is_empty() {
                0.0
            } else {
                p.iter().sum::<f32>() / p.len() as f32
            };
            out[row] = Some((latex, mean));
        }
        out
    }

    /// LaTeX for one formula crop: the batched read over one crop.
    pub fn math_read(&self, crop: &crate::l1::indra::preproc::InkMap) -> Option<String> {
        self.math_read_batch(&[crop])
            .pop()
            .flatten()
            .map(|(t, _p)| t)
    }

    /// LaTeX per line of a page (the product's `MathRec.read`): `mathcls` picks the
    /// lines that are mathematics, the encoder-decoder writes each one in batches
    /// of `batch`. `None` per line that is not mathematics or decodes to nothing.
    pub fn math_lines(
        &self,
        gray: &crate::l1::indra::preproc::Gray,
        boxes: &[[f64; 4]],
        min_p: f32,
        batch: usize,
    ) -> Vec<Option<String>> {
        use crate::l1::indra::preproc;
        let n = boxes.len();
        let mut out: Vec<Option<String>> = vec![None; n];
        if n == 0 {
            return out;
        }
        let h32 = self.meta.rec_height.max(1) as usize;
        let crops: Vec<preproc::InkMap> = boxes
            .iter()
            .map(|b| {
                preproc::crop_line(gray, *b, h32, preproc::PAD_Y, preproc::PAD_X, 4096, 1, None)
            })
            .collect();
        let mut flagged: Vec<bool> = vec![false; n];
        for chunk in (0..n).collect::<Vec<_>>().chunks(32) {
            let list: Vec<&preproc::InkMap> = chunk.iter().map(|&i| &crops[i]).collect();
            let (arr, widths) = preproc::pad_batch(&list, preproc::WIDTH_MULTIPLE);
            let h = list[0].h;
            let wm = arr.len() / (chunk.len() * h).max(1);
            let shape = [chunk.len(), 1, h, wm];
            let Ok(res) = self.mathcls.run_inputs(vec![
                ("x", super::InData::F32(&shape, &arr)),
                ("widths", super::InData::I32(&[chunk.len()], &widths)),
            ]) else {
                continue;
            };
            let Some(p) = res[0].as_float() else { continue };
            for (k, &i) in chunk.iter().enumerate() {
                flagged[i] = p.get(k).copied().unwrap_or(0.0) >= min_p;
            }
        }
        // The encoder reads 64 rows; the decoder writes the formulas, one loop
        // per batch of them.
        let h64 = 64usize;
        let sel: Vec<usize> = (0..n).filter(|&i| flagged[i]).collect();
        for chunk in sel.chunks(batch.max(1)) {
            let crops64: Vec<preproc::InkMap> = chunk
                .iter()
                .map(|&i| {
                    preproc::crop_line(
                        gray,
                        boxes[i],
                        h64,
                        preproc::PAD_Y,
                        preproc::PAD_X,
                        4096,
                        1,
                        None,
                    )
                })
                .collect();
            let refs: Vec<&preproc::InkMap> = crops64.iter().collect();
            let latex = self.math_read_batch(&refs);
            for (k, &i) in chunk.iter().enumerate() {
                out[i] = latex.get(k).cloned().flatten().map(|(t, _p)| t);
            }
        }
        out
    }
}

/// The accept head (`math_accept.json`): a learned decision on whether a reading
/// replaces the line, in place of the fixed `MATH_MIN_CONF` threshold.  Features
/// (`math.py accept`): the reading's mean token probability, the recognizer's
/// line confidence, whether `accept_math` passed, the share of characters inside
/// `$...$`, the character agreement with the draft, the word count,
/// `ok * conf`, and `in_table` — the last one only known after the layout step,
/// which is why a reading accepted here can be re-judged (and reverted) there.
#[derive(Debug, Clone)]
pub struct AcceptHead {
    w: Vec<f32>,
    mu: Vec<f32>,
    sd: Vec<f32>,
    tau: f32,
}

impl AcceptHead {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let m: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| format!("math_accept.json: {e}"))?;
        let vec_of = |k: &str| -> Result<Vec<f32>, String> {
            let arr = m[k]
                .as_array()
                .ok_or(format!("math_accept.json: no {k}"))?;
            Ok(arr.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect())
        };
        Ok(Self {
            w: vec_of("w")?,
            mu: vec_of("mu")?,
            sd: vec_of("sd")?,
            tau: m["tau"].as_f64().ok_or("math_accept.json: no tau")? as f32,
        })
    }

    /// `math.py _sig_draft` / `_sig_reading`: letters, digits and a few
    /// operators, LaTeX commands dropped from the reading.
    fn sig(text: &str, reading: bool) -> Vec<char> {
        let keep = |c: char| c.is_ascii_alphanumeric() || "+-=<>()/".contains(c);
        if !reading {
            return text.chars().filter(|c| keep(*c)).collect();
        }
        let mut out = Vec::with_capacity(text.len());
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\\' {
                while matches!(chars.peek(), Some(p) if p.is_ascii_alphabetic()) {
                    chars.next();
                }
                continue;
            }
            if keep(c) {
                out.push(c);
            }
        }
        out
    }

    /// `difflib.SequenceMatcher.ratio`, bounded by the LCS (the head weighs this
    /// feature at 0.85).
    fn ratio(a: &[char], b: &[char]) -> f32 {
        if a.is_empty() && b.is_empty() {
            return 1.0;
        }
        let (n, m) = (a.len(), b.len());
        let mut prev = vec![0u32; m + 1];
        let mut cur = vec![0u32; m + 1];
        for i in 1..=n {
            for j in 1..=m {
                cur[j] = if a[i - 1] == b[j - 1] {
                    prev[j - 1] + 1
                } else {
                    cur[j - 1].max(prev[j])
                };
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        2.0 * prev[m] as f32 / (n + m) as f32
    }

    /// Whether the reading replaces the line (`sigmoid(z) >= tau`).
    pub fn accepts(
        &self,
        conf: f32,
        rconf: f32,
        ok: bool,
        reading: &str,
        draft: &str,
        in_table: f32,
    ) -> bool {
        let parts: Vec<&str> = reading.split('$').collect();
        let inside: usize = parts.iter().skip(1).step_by(2).map(|p| p.chars().count()).sum();
        let total = reading.replace('$', "").chars().count().max(1);
        let agree = Self::ratio(&Self::sig(draft, false), &Self::sig(reading, true));
        let okf = if ok { 1.0f32 } else { 0.0 };
        let x = [
            conf,
            rconf,
            okf,
            inside as f32 / total as f32,
            agree,
            ((reading.split_whitespace().count() as f32) + 1.0).ln(),
            okf * conf,
            in_table,
        ];
        let mut z = self.w.first().copied().unwrap_or(0.0);
        for (k, v) in x.iter().enumerate() {
            let w = self.w.get(k + 1).copied().unwrap_or(0.0);
            let mu = self.mu.get(k).copied().unwrap_or(0.0);
            let sd = self.sd.get(k).copied().unwrap_or(1.0).max(1e-6);
            z += w * (v - mu) / sd;
        }
        1.0 / (1.0 + (-z).exp()) >= self.tau
    }
}

/// The read gate's learned logistic head (`math_gate.json`): which flagged
/// lines MathRec reads at all.  A line whose reading would not be used is not
/// read, so the head is a time filter, not a quality one — upstream lets every
/// flagged line through when the file is absent.
#[derive(Debug, Clone)]
pub struct GateHead {
    w: Vec<f32>,
    b: f32,
    z_min: f32,
}

impl GateHead {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let m: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| format!("math_gate.json: {e}"))?;
        let w = m["w"]
            .as_array()
            .ok_or("math_gate.json: no w")?
            .iter()
            .map(|v| v.as_f64().unwrap_or(0.0) as f32)
            .collect::<Vec<_>>();
        let b = m["b"].as_f64().ok_or("math_gate.json: no b")? as f32;
        let z_min = m["z_min"].as_f64().ok_or("math_gate.json: no z_min")? as f32;
        Ok(Self { w, b, z_min })
    }

    /// `math.py gate_features` (16): the classifier's probability, what the
    /// draft is made of, and the page's counts.
    fn features(
        prob: f32,
        draft: &str,
        n_flagged: usize,
        pmax: f32,
        n_cand: usize,
        source: &str,
    ) -> Vec<f32> {
        let d = draft;
        let n = d.chars().count().max(1) as f32;
        let cnt = |f: &dyn Fn(char) -> bool| d.chars().filter(|&c| f(c)).count() as f32;
        let ops = |c: char| "=+-*/<>^_∑∫√≤≥±×÷∂∞≈≠∈∀∃→←|".contains(c);
        vec![
            prob,
            (d.chars().count() as f32 + 1.0).ln(),
            cnt(&|c| c.is_ascii_digit()) / n,
            cnt(&|c| c.is_alphabetic()) / n,
            cnt(&|c| ops(c)) / n,
            cnt(&|c| "$€£¥%".contains(c)) / n,
            cnt(&|c| c == ' ') / n,
            d.split_whitespace().count() as f32,
            cnt(&|c| (0x36Fu32..0x400).contains(&(c as u32))) / n,
            f32::from(d.contains('=')),
            cnt(&|c| c.is_uppercase()) / n,
            (n_flagged as f32 + 1.0).ln(),
            pmax,
            (n_cand as f32 + 1.0).ln(),
            f32::from(source == "ocr"),
            f32::from(source == "text"),
        ]
    }

    /// Which of the flagged lines to read (`z >= z_min`).
    pub fn keep(&self, probs: &[f32], drafts: &[String], n_cand: usize, source: &str) -> Vec<bool> {
        if probs.is_empty() {
            return Vec::new();
        }
        let pmax = probs.iter().cloned().fold(f32::MIN, f32::max);
        probs
            .iter()
            .zip(drafts)
            .map(|(&p, d)| {
                let x = Self::features(p, d, probs.len(), pmax, n_cand, source);
                let z = self.b + self.w.iter().zip(&x).map(|(w, v)| w * v).sum::<f32>();
                z >= self.z_min
            })
            .collect()
    }
}

/// The product's `has_math` (math.py): the reading holds math when a `$...$`
/// span keeps a command, a superscript or a subscript once styling and spacing
/// commands are removed. A span of plain characters ("x = 2", "66 ± 5") reads
/// the same as plain text, so such a line must keep the recognizer's reading.
// ── prose splice (math.py `restore_accents` / `splice_prose`) ───────────────

/// A character without its accents, lower case (the product's `_fold`).
pub fn fold(c: char) -> char {
    let base = match c {
        'à'..='å' | 'ā' | 'ă' | 'ą' | 'À'..='Å' | 'Ā' | 'Ă' | 'Ą' => 'a',
        'è'..='ë' | 'ē' | 'ė' | 'ę' | 'ě' | 'È'..='Ë' | 'Ē' | 'Ė' | 'Ę' | 'Ě' => 'e',
        'ì'..='ï' | 'ī' | 'į' | 'ı' | 'Ì'..='Ï' | 'Ī' | 'Į' | 'İ' => 'i',
        'ò'..='ö' | 'ø' | 'ō' | 'ő' | 'Ò'..='Ö' | 'Ø' | 'Ō' | 'Ő' => 'o',
        'ù'..='ü' | 'ū' | 'ů' | 'ű' | 'Ù'..='Ü' | 'Ū' | 'Ů' | 'Ű' => 'u',
        'ñ' | 'ń' | 'ň' | 'Ñ' | 'Ń' | 'Ň' => 'n',
        'ç' | 'ć' | 'č' | 'Ç' | 'Ć' | 'Č' => 'c',
        'ý' | 'ÿ' | 'Ý' | 'Ÿ' => 'y',
        'š' | 'ś' | 'ş' | 'Š' | 'Ś' | 'Ş' => 's',
        'ž' | 'ź' | 'ż' | 'Ž' | 'Ź' | 'Ż' => 'z',
        'ğ' | 'Ğ' => 'g', 'ř' | 'Ř' => 'r', 'ť' | 'Ť' => 't', 'ď' | 'Ď' => 'd',
        'ł' | 'Ł' => 'l',
        _ => c,
    };
    base.to_lowercase().next().unwrap_or(base)
}

/// `fold` plus the look-alike letters of Cyrillic and Greek (alignment only).
fn look(c: char) -> char {
    match c {
        'а' => 'a', 'в' => 'b', 'е' => 'e', 'һ' => 'h', 'і' => 'i', 'ј' => 'j', 'к' => 'k',
        'м' => 'm', 'н' => 'h', 'о' => 'o', 'р' => 'p', 'с' => 'c', 'ѕ' => 's', 'т' => 't',
        'у' => 'y', 'х' => 'x', 'ь' => 'b', 'г' => 'r', 'ԁ' => 'd', 'ԛ' => 'q', 'ԝ' => 'w',
        'є' => 'e', 'α' => 'a', 'β' => 'b', 'ε' => 'e', 'η' => 'n', 'ι' => 'i', 'κ' => 'k',
        'ν' => 'v', 'ο' => 'o', 'ρ' => 'p', 'τ' => 't', 'υ' => 'u', 'χ' => 'x', 'ω' => 'w',
        'ϲ' => 'c', 'ϳ' => 'j', 'đ' => 'd', 'ð' => 'd', 'ħ' => 'h', 'ŧ' => 't', 'ø' => 'o',
        'œ' => 'a', 'æ' => 'a', 'ß' => 'b', 'þ' => 'p', 'ƿ' => 'p', 'ə' => 'e', 'ɛ' => 'e',
        'ɔ' => 'o',
        _ => fold(c),
    }
}

fn accented(c: char) -> bool {
    c.is_alphabetic() && fold(c) != c.to_lowercase().next().unwrap_or(c)
}

fn is_accent_span(span: &str) -> bool {
    let t = span.trim();
    t.starts_with('\\') && !t.contains(' ') && t.chars().filter(|c| c.is_alphabetic()).count() <= 8
}

/// Alignment units: (folded unit, byte start, byte end); LaTeX structure writes
/// none, a command is one opaque unit (or its Greek letter's look-alike).
fn units(text: &str) -> Vec<(char, usize, usize)> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = text[i..].chars().next().unwrap();
        if c == '\\' {
            let s = i;
            let mut j = i + 1;
            while j < b.len() && (b[j] as char).is_ascii_alphabetic() {
                j += 1;
            }
            let cmd = &text[s + 1..j];
            i = j.max(s + 1);
            match cmd {
                "mathrm" | "mathbf" | "mathit" | "text" | "operatorname" | "left" | "right"
                | "big" | "Big" | "bigl" | "bigr" | "quad" | "qquad" | "" => continue,
                _ => {
                    let g = cmd.strip_prefix("var").unwrap_or(cmd);
                    let u = greek(g).map(look).unwrap_or('\u{1}');
                    out.push((u, s, i));
                    continue;
                }
            }
        }
        if "{}^_~$".contains(c) || c.is_whitespace() {
            i += c.len_utf8();
            continue;
        }
        out.push((look(c), i, i + c.len_utf8()));
        i += c.len_utf8();
    }
    out
}

fn greek(n: &str) -> Option<char> {
    Some(match n {
        "alpha" => 'α', "beta" => 'β', "gamma" => 'γ', "delta" => 'δ', "epsilon" => 'ε',
        "zeta" => 'ζ', "eta" => 'η', "theta" => 'θ', "iota" => 'ι', "kappa" => 'κ',
        "lambda" => 'λ', "mu" => 'μ', "nu" => 'ν', "xi" => 'ξ', "pi" => 'π', "rho" => 'ρ',
        "sigma" => 'σ', "tau" => 'τ', "upsilon" => 'υ', "phi" => 'φ', "chi" => 'χ',
        "psi" => 'ψ', "omega" => 'ω',
        _ => return None,
    })
}

#[derive(Debug, Clone, Copy)]
enum Op {
    Equal(usize, usize, usize, usize),
    Other(usize, usize, usize, usize),
}

/// LCS alignment (the product uses difflib; the equal runs the splice reads are
/// the same on these short lines).
fn opcodes(a: &[char], b: &[char]) -> Vec<Op> {
    let (n, m) = (a.len(), b.len());
    let mut dp = vec![vec![0u32; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = if a[i] == b[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }
    let mut out: Vec<Op> = Vec::new();
    let mut cur: Option<(bool, usize, usize, usize, usize)> = None;
    let (mut i, mut j) = (0usize, 0usize);
    while i < n || j < m {
        let eq = i < n && j < m && a[i] == b[j];
        match &mut cur {
            Some((ce, _, a1, _, b1)) if *ce == eq => {
                if eq || i < n {
                    *a1 = i + 1;
                }
                if eq || j < m {
                    *b1 = j + 1;
                }
            }
            _ => {
                if let Some((ce, a0, a1, b0, b1)) = cur.take() {
                    out.push(if ce { Op::Equal(a0, a1, b0, b1) } else { Op::Other(a0, a1, b0, b1) });
                }
                cur = Some((eq, i, i, j, j));
                if let Some((_, _, a1, _, b1)) = &mut cur {
                    if eq || i < n {
                        *a1 = i + 1;
                    }
                    if eq || j < m {
                        *b1 = j + 1;
                    }
                }
            }
        }
        if eq {
            i += 1;
            j += 1;
        } else if i < n && (j == m || dp[i + 1][j] >= dp[i][j + 1]) {
            i += 1;
        } else {
            j += 1;
        }
    }
    if let Some((ce, a0, a1, b0, b1)) = cur {
        out.push(if ce { Op::Equal(a0, a1, b0, b1) } else { Op::Other(a0, a1, b0, b1) });
    }
    out
}

/// Whether MathRec may read a line with this text: its letters are mostly Latin,
/// or there are none (numbers, symbols). A letter of another script on its own
/// (a Greek variable) is a math symbol; runs of two or more count as text. The
/// product's `math.py latin_line`.
pub fn latin_line(text: &str) -> bool {
    let mut latin = 0usize;
    let mut other = 0usize;
    let mut run = 0usize;
    for c in text.chars().chain(std::iter::once(' ')) {
        if (c as u32) >= 0x300 && (c as u32) <= 0x36F {
            run += usize::from(run > 0); // a combining mark continues a word
            continue;
        }
        if c.is_alphabetic() && !is_latin(c) {
            run += 1;
            continue;
        }
        if run >= 2 {
            other += run;
        }
        run = 0;
        if c.is_alphabetic() {
            latin += 1;
        }
    }
    latin > other || other == 0
}

fn is_latin(c: char) -> bool {
    matches!(c as u32,
        0x0041..=0x005A | 0x0061..=0x007A | 0x00C0..=0x024F | 0x1E00..=0x1EFF | 0xFB00..=0xFB06)
}

/// MathRec's vocabulary writes this line's letters (at least `share` of them).
pub fn writes(text: &str, chars: &std::collections::HashSet<char>, share: f32) -> bool {
    let letters: Vec<char> = text.chars().filter(|c| c.is_alphabetic()).collect();
    if letters.is_empty() {
        return false;
    }
    let hit = letters.iter().filter(|c| chars.contains(c)).count();
    hit as f32 >= share * letters.len() as f32
}

/// `restore_accents`: the reading with the plain reading's accents put back.
pub fn restore_accents(reading: &str, draft: &str) -> String {
    if draft.trim().is_empty() {
        return reading.to_string();
    }
    let parts: Vec<&str> = reading.split('$').collect();
    let mut chars: Vec<Vec<char>> = parts.iter().map(|p| p.chars().collect()).collect();
    let pos: Vec<(usize, usize)> = (0..parts.len())
        .step_by(2)
        .flat_map(|k| (0..chars[k].len()).map(move |i| (k, i)))
        .filter(|&(k, i)| chars[k][i].is_alphabetic())
        .collect();
    let b: Vec<char> = draft.chars().filter(|c| c.is_alphabetic()).collect();
    if pos.is_empty() || b.is_empty() {
        return reading.to_string();
    }
    let af: Vec<char> = pos.iter().map(|&(k, i)| fold(chars[k][i])).collect();
    let bf: Vec<char> = b.iter().map(|&c| fold(c)).collect();
    for op in opcodes(&af, &bf) {
        let (a0, a1, b0, _b1) = match op {
            Op::Equal(a0, a1, b0, b1) => (a0, a1, b0, b1),
            Op::Other(a0, a1, b0, b1) if a1 - a0 == b1 - b0 && a1 - a0 <= 2 => (a0, a1, b0, b1),
            _ => continue,
        };
        for t in 0..(a1 - a0) {
            let (k, i) = pos[a0 + t];
            let c = b[b0 + t];
            if accented(c) {
                chars[k][i] = c;
            }
        }
    }
    chars.iter().map(|p| p.iter().collect::<String>()).collect::<Vec<_>>().join("$")
}

/// `splice_prose`: the reading's prose (outside `$…$`) taken from the plain
/// reading, when the alignment is sure enough; otherwise `today`.
pub fn splice_prose(reading: &str, draft: &str) -> String {
    let today = restore_accents(reading, draft);
    if draft.trim().is_empty() || !draft.chars().any(|c| c.is_alphabetic()) || !reading.contains('$') {
        return today;
    }
    let parts: Vec<&str> = reading.split('$').collect();
    let tparts: Vec<&str> = today.split('$').collect();
    if parts.len() != tparts.len() || parts.len() % 2 == 0 {
        return today;
    }
    let acc = draft.chars().any(accented);
    let mut segs: Vec<(bool, String, String)> = Vec::new();
    for (k, (p, t)) in parts.iter().zip(tparts.iter()).enumerate() {
        if k % 2 == 1 {
            if acc && is_accent_span(p) {
                let (rp, rt) = (format!("${p}$"), format!("${t}$"));
                match segs.last_mut().filter(|s: &&mut (bool, String, String)| s.0) {
                    Some(last) => {
                        last.1.push_str(&rp);
                        last.2.push_str(&rt);
                    }
                    None => segs.push((true, rp, rt)),
                }
                continue;
            }
            segs.push((false, p.to_string(), t.to_string()));
            continue;
        }
        match segs.last_mut().filter(|s: &&mut (bool, String, String)| s.0) {
            Some(last) => {
                last.1.push_str(p);
                last.2.push_str(t);
            }
            None => segs.push((true, p.to_string(), t.to_string())),
        }
    }
    if !segs.iter().any(|s| s.0 && s.1.chars().any(|c| c.is_alphabetic())) {
        return today;
    }
    let mut us: Vec<(char, usize)> = Vec::new();
    for (n, (prose, text, _)) in segs.iter().enumerate() {
        if !*prose {
            us.extend(units(text).into_iter().map(|(u, _, _)| (u, n)));
            continue;
        }
        let mut rest = text.as_str();
        loop {
            match rest.find('$') {
                Some(a) => {
                    us.extend(rest[..a].chars().filter(|c| !c.is_whitespace()).map(|c| (look(c), n)));
                    match rest[a + 1..].find('$') {
                        Some(len) => {
                            us.push(('\0', n));
                            rest = &rest[a + 1 + len + 1..];
                        }
                        None => {
                            us.extend(
                                rest[a + 1..]
                                    .chars()
                                    .filter(|c| !c.is_whitespace())
                                    .map(|c| (look(c), n)),
                            );
                            break;
                        }
                    }
                }
                None => {
                    us.extend(rest.chars().filter(|c| !c.is_whitespace()).map(|c| (look(c), n)));
                    break;
                }
            }
        }
    }
    let du = units(draft);
    let a: Vec<char> = us.iter().map(|u| u.0).collect();
    let b: Vec<char> = du.iter().map(|u| u.0).collect();
    let mut start = vec![0usize; us.len()];
    let mut end = vec![0usize; us.len()];
    let mut hit = vec![false; us.len()];
    for op in opcodes(&a, &b) {
        match op {
            Op::Equal(a0, a1, b0, _) => {
                for i in a0..a1 {
                    start[i] = b0 + i - a0;
                    end[i] = b0 + i - a0 + 1;
                    hit[i] = true;
                }
            }
            Op::Other(a0, a1, b0, b1) => {
                let kinds: Vec<bool> = (a0..a1).map(|i| segs[us[i].1].0).collect();
                let cut = (1..kinds.len()).find(|&i| kinds[i] != kinds[0]);
                let mid = match cut {
                    Some(c) if kinds[c..].iter().all(|&k| k == kinds[c]) => {
                        let n_p = if kinds[0] { c } else { kinds.len() - c };
                        let take = n_p.min(b1.saturating_sub(b0));
                        Some(if kinds[0] { b0 + take } else { b1.saturating_sub(take) })
                    }
                    _ => None,
                };
                for i in a0..a1 {
                    let r = i - a0;
                    match mid {
                        None => {
                            start[i] = b0 + r * (b1 - b0) / (a1 - a0).max(1);
                            end[i] = b0 + (r + 1) * (b1 - b0) / (a1 - a0).max(1);
                        }
                        Some(mid) if kinds[0] => {
                            let c = cut.unwrap_or(0);
                            if r < c {
                                start[i] = (b0 + r).min(mid);
                                end[i] = (b0 + r + 1).min(mid);
                            } else {
                                start[i] = mid;
                                end[i] = b1;
                            }
                        }
                        Some(mid) => {
                            let c = cut.unwrap_or(0);
                            let q = r.saturating_sub(c);
                            if r < c {
                                start[i] = b0;
                                end[i] = mid;
                            } else {
                                start[i] = (mid + q).min(b1);
                                end[i] = (mid + q + 1).min(b1);
                            }
                        }
                    }
                }
            }
        }
    }
    let prose_ids: Vec<usize> = (0..us.len()).filter(|&i| segs[us[i].1].0).collect();
    if prose_ids.is_empty()
        || (prose_ids.iter().filter(|&&i| hit[i]).count() as f32) < SPLICE_MIN_LINE * prose_ids.len() as f32
    {
        return today;
    }
    let mut out = String::new();
    for (n, (prose, text, t)) in segs.iter().enumerate() {
        if !*prose {
            out.push('$');
            out.push_str(t);
            out.push('$');
            continue;
        }
        let ids: Vec<usize> = prose_ids.iter().copied().filter(|&i| us[i].1 == n).collect();
        let (lo, hi) = if ids.is_empty() {
            (0, 0)
        } else {
            (start[ids[0]], end[ids[ids.len() - 1]])
        };
        let sub: String = if hi > lo && hi <= du.len() {
            draft[du[lo].1..du[hi - 1].2].to_string()
        } else {
            String::new()
        };
        let have: std::collections::HashSet<char> = t.chars().collect();
        if !sub.chars().any(|c| c.is_alphabetic() && (c as u32) > 127 && !have.contains(&c)) {
            out.push_str(t);
            continue;
        }
        if (ids.iter().filter(|&&i| hit[i]).count() as f32) < SPLICE_MIN_SEG * ids.len().max(1) as f32
            || !(0.5..=2.0).contains(&((hi - lo) as f32 / ids.len().max(1) as f32))
        {
            return today;
        }
        out.push_str(if sub.is_empty() { text } else { &sub });
    }
    out
}

const SPLICE_MIN_SEG: f32 = 0.5;
const SPLICE_MIN_LINE: f32 = 0.6;

pub fn has_math(text: &str) -> bool {
    let mut parts = text.split('$');
    let _ = parts.next();
    for span in parts.step_by(2) {
        let b: Vec<char> = span.chars().collect();
        let mut i = 0;
        while i < b.len() {
            if b[i] == '\\' {
                let mut j = i + 1;
                while j < b.len() && b[j].is_ascii_alphabetic() {
                    j += 1;
                }
                let name: String = b[i + 1..j].iter().collect();
                let style = matches!(
                    name.as_str(),
                    "mathrm" | "mathbf" | "mathit" | "mathsf" | "mathtt" | "mathcal" | "mathbb"
                        | "boldsymbol" | "textbf" | "textit" | "textrm" | "text" | "operatorname"
                        | "quad" | "qquad"
                );
                let symbol = matches!(
                    name.as_str(),
                    "pm" | "mp" | "times" | "cdot" | "div" | "leq" | "geq" | "le" | "ge" | "neq"
                        | "ne" | "approx" | "sim" | "simeq" | "equiv" | "rightarrow" | "leftarrow"
                        | "to" | "uparrow" | "downarrow" | "circ" | "degree" | "ldots" | "cdots"
                        | "dots" | "prime" | "bullet" | "star" | "ast" | "mid" | "vert"
                );
                if style || symbol {
                    i = j;
                    continue;
                }
                return true;
            }
            if matches!(b[i], '^' | '_') {
                return true;
            }
            i += 1;
        }
    }
    false
}

#[cfg(test)]
mod read_tests {
    use crate::l1::indra::preproc::InkMap;

    /// The whole math stack runs end to end on this runtime: a 64-row ink map
    /// goes through the encoder, the cross-attention init and the greedy loop,
    /// and comes back as text (the content is whatever the model makes of a
    /// synthetic crop; what is checked is that the graphs and the cache plumbing
    /// work and the loop terminates).
    #[test]
    fn decodes_a_synthetic_crop() {
        let e = super::super::IndraEngine::init().expect("indra init");
        let (w, h) = (64usize, 64usize);
        let mut data = vec![0.0f32; w * h];
        // A diagonal stroke and a vertical one: something with ink.
        for i in 0..40 {
            data[(10 + i) * w + 10 + i] = 1.0;
            data[(10 + i) * w + 40] = 1.0;
        }
        let crop = InkMap { w, h, data };
        let out = e.math_read(&crop);
        assert!(out.is_some(), "the decode started and returned text");
        println!("math read: {:?}", out);
    }
}


/// One character of a line with its box, for the span tagger.
#[derive(Debug, Clone)]
pub struct SpanChar {
    pub ch: char,
    pub rect: [f64; 4],
}

impl super::IndraEngine {
    /// The formula spans of a page's lines, as `(start, end)` runs of characters
    /// (the product's `SpanTagger.spans`): `math_span.onnx` reads each line's
    /// characters and their geometry and says which of them are mathematics.
    pub fn math_spans(&self, lines: &[Vec<SpanChar>]) -> Vec<Vec<(usize, usize)>> {
        const BATCH: usize = 16;
        let mut out: Vec<Vec<(usize, usize)>> = vec![Vec::new(); lines.len()];
        let todo: Vec<usize> = (0..lines.len()).filter(|&j| !lines[j].is_empty()).collect();
        for part in todo.chunks(BATCH) {
            let t = part.iter().map(|&j| lines[j].len()).max().unwrap_or(0);
            if t == 0 {
                continue;
            }
            let mut ids = vec![0i32; part.len() * t];
            let mut geo = vec![0.0f32; part.len() * t * 4];
            let mut lens: Vec<usize> = Vec::with_capacity(part.len());
            for (r, &j) in part.iter().enumerate() {
                let cs = &lines[j];
                lens.push(cs.len());
                // The line's median height and the median vertical centre: the
                // geometry is relative to them, in line heights (the product's
                // `encode`).
                let mut hs: Vec<f64> = cs.iter().map(|c| (c.rect[3] - c.rect[1]).max(1.0)).collect();
                hs.sort_by(|a, b| a.total_cmp(b));
                let mh = hs[hs.len() / 2].max(1.0);
                let mut mids: Vec<f64> = cs.iter().map(|c| 0.5 * (c.rect[1] + c.rect[3])).collect();
                mids.sort_by(|a, b| a.total_cmp(b));
                let mc = mids[mids.len() / 2];
                for (i, c) in cs.iter().enumerate() {
                    ids[r * t + i] = self.span_meta.id_of(c.ch);
                    let gap = if i == 0 { 0.0 } else { c.rect[0] - cs[i - 1].rect[2] };
                    let g = [
                        (c.rect[3] - c.rect[1]) / mh,
                        (0.5 * (c.rect[1] + c.rect[3]) - mc) / mh,
                        (c.rect[2] - c.rect[0]) / mh,
                        gap / mh,
                    ];
                    for k in 0..4 {
                        geo[(r * t + i) * 4 + k] = (g[k] as f32).clamp(-5.0, 5.0);
                    }
                }
            }
            let id_shape = [part.len(), t];
            let geo_shape = [part.len(), t, 4];
            let Ok(res) = self.math_span.run_inputs(vec![
                ("ids", super::InData::I32(&id_shape, &ids)),
                ("geo", super::InData::F32(&geo_shape, &geo)),
            ]) else {
                continue;
            };
            let Some(prob) = res[0].as_float() else { continue };
            let cols = *res[0].shape().last().unwrap_or(&1);
            if cols == 0 || prob.len() < part.len() * cols {
                continue;
            }
            for (r, &j) in part.iter().enumerate() {
                let n = lens[r];
                let mut start: Option<usize> = None;
                for i in 0..=n {
                    let v = if i < n { prob[r * cols + i] } else { 0.0 };
                    if v >= self.span_meta.threshold && start.is_none() {
                        start = Some(i);
                    } else if v < self.span_meta.threshold {
                        if let Some(s0) = start {
                            out[j].push((s0, i));
                            start = None;
                        }
                    }
                }
            }
        }
        out
    }

    /// A line's text with its formula spans read by the math family: each run the
    /// tagger found is cropped from the page and decoded, and its characters are
    /// replaced by `$…$`. `None` when the line has no span the model reads.
    pub fn math_inline_line(
        &self,
        gray: &crate::l1::indra::preproc::Gray,
        line_box: [f64; 4],
        chars: &[SpanChar],
    ) -> Option<String> {
        let spans = self.math_spans(std::slice::from_ref(&chars.to_vec()));

        let spans = spans.into_iter().next()?;
        if spans.is_empty() {
            return None;
        }
        let mut text = String::new();
        let mut at = 0usize;
        let mut changed = false;
        for (s0, s1) in spans {
            if s0 >= s1 || s1 > chars.len() {
                continue;
            }
            for c in &chars[at..s0] {
                text.push(c.ch);
            }
            let x0 = chars[s0].rect[0];
            let x1 = chars[s1 - 1].rect[2];
            let crop_box = [x0, line_box[1], x1, line_box[3]];
            let crop = crate::l1::indra::preproc::crop_line(
                gray,
                crop_box,
                64,
                crate::l1::indra::preproc::PAD_Y,
                crate::l1::indra::preproc::PAD_X,
                4096,
                1,
                None,
            );
            match self.math_read(&crop) {
                Some(latex) if !latex.trim().is_empty() => {
                    text.push_str(&format!("${}$", latex.trim()));
                    changed = true;
                }
                _ => {
                    for c in &chars[s0..s1] {
                        text.push(c.ch);
                    }
                }
            }
            at = s1;
        }
        for c in &chars[at..] {
            text.push(c.ch);
        }
        changed.then_some(text)
    }
}

impl super::IndraEngine {
    /// `math_span_img.onnx`'s mean formula probability per line (the image-side
    /// span head): the graph reads a 32-row band of the line and answers, per
    /// column, whether that column is mathematics. The mean over the columns is
    /// how much of the line is a formula — no per-character boxes needed, which
    /// is what a scanned page gives us.
    /// `mathcls`'s probability that a line holds math — the product's
    /// `MathRec.flags` (`math.py`): the recognizer's crop (height 32, the
    /// recognizers' own rule), `x[B,1,32,W]` + `widths[B]`, one probability
    /// per line, flagged above `MATH_MIN` (0.5). This is the line classifier
    /// the product selects with; `math_line_score` below is the span tagger
    /// (`math_span_img`), a different model with a different job.
    pub fn math_flags(
        &self,
        gray: &crate::l1::indra::preproc::Gray,
        boxes: &[[f64; 4]],
    ) -> Vec<f32> {
        use crate::l1::indra::preproc;
        let n = boxes.len();
        let mut out = vec![0.0f32; n];
        if n == 0 {
            return out;
        }
        let h32 = self.meta.rec_height.max(1) as usize;
        let crops: Vec<preproc::InkMap> = boxes
            .iter()
            .map(|b| preproc::crop_line(gray, *b, h32, preproc::PAD_Y, preproc::PAD_X, 4096, 1, None))
            .collect();
        for chunk in (0..n).collect::<Vec<_>>().chunks(32) {
            let list: Vec<&preproc::InkMap> = chunk.iter().map(|&i| &crops[i]).collect();
            let (arr, widths) = preproc::pad_batch(&list, preproc::WIDTH_MULTIPLE);
            let h = list[0].h;
            let wm = arr.len() / (chunk.len() * h).max(1);
            let shape = [chunk.len(), 1, h, wm];
            let Ok(res) = self.mathcls.run_inputs(vec![
                ("x", super::InData::View(&shape, &arr)),
                ("widths", super::InData::I32(&[chunk.len()], &widths)),
            ]) else {
                continue;
            };
            let Some(p) = res[0].as_float() else { continue };
            for (k, &i) in chunk.iter().enumerate() {
                out[i] = p.get(k).copied().unwrap_or(0.0) as f32;
            }
        }
        out
    }

    /// Inline-math column runs per line, in PAGE x: the span tagger marks the
    /// columns that hold a formula (threshold, `min_cols`, `merge_cols` from
    /// `math_span_img.json`, which our port fixes at the shipped values), and
    /// each run is mapped back through `crop_line`'s padding and scale. The
    /// product's `SpanImgTagger.spans` + `page_x`.
    pub fn span_runs(
        &self,
        gray: &crate::l1::indra::preproc::Gray,
        boxes: &[[f64; 4]],
    ) -> Vec<Vec<(f64, f64)>> {
        use crate::l1::indra::preproc;
        const HEIGHT: usize = 32; // math_span_img.json "height"
        const STRIDE: usize = 4; // "stride": the graph pools the columns by 4
        const THRESHOLD: f32 = 0.5;
        const MIN_COLS: usize = 2;
        const MERGE_COLS: usize = 1;
        let n = boxes.len();
        let mut out: Vec<Vec<(f64, f64)>> = vec![Vec::new(); n];
        if n == 0 {
            return out;
        }
        let crops: Vec<preproc::InkMap> = boxes
            .iter()
            .map(|b| preproc::crop_line(gray, *b, HEIGHT, preproc::PAD_Y, preproc::PAD_X, 4096, 1, None))
            .collect();
        for chunk in (0..n).collect::<Vec<_>>().chunks(32) {
            let list: Vec<&preproc::InkMap> = chunk.iter().map(|&i| &crops[i]).collect();
            let (arr, widths) = preproc::pad_batch(&list, preproc::WIDTH_MULTIPLE);
            let h = list[0].h;
            let wm = arr.len() / (chunk.len() * h).max(1);
            let shape = [chunk.len(), 1, h, wm];
            let Ok(res) = self.math_span_img.run_inputs(vec![
                ("x", super::InData::View(&shape, &arr)),
                ("widths", super::InData::I32(&[chunk.len()], &widths)),
            ]) else {
                continue;
            };
            let Some(p) = res[0].as_float() else { continue };
            let cols_all = *res[0].shape().last().unwrap_or(&0);
            if cols_all == 0 || p.len() < chunk.len() * cols_all {
                continue;
            }
            for (k, &j) in chunk.iter().enumerate() {
                let crop_w = crops[j].w;
                let cols = (crop_w / STRIDE).max(1).min(cols_all);
                let row = &p[k * cols_all..k * cols_all + cols];
                // Runs at or above the threshold; short gaps joined; short runs dropped.
                let mut runs: Vec<(usize, usize)> = Vec::new();
                let mut start: Option<usize> = None;
                let trailing = (row.len(), &0.0f32);
                for (i, &v) in row.iter().enumerate().chain(std::iter::once(trailing)) {
                    if v >= THRESHOLD {
                        if start.is_none() {
                            start = Some(i);
                        }
                    } else if let Some(a) = start.take() {
                        match runs.last_mut() {
                            Some(last) if a - last.1 <= MERGE_COLS => last.1 = i,
                            _ => runs.push((a, i)),
                        }
                    }
                }
                // Crop pixels -> page x (`page_x`).
                let [x0, y0, x1, y1] = boxes[j];
                let hgt = (y1 - y0).max(1.0);
                let ix0 = (x0 - preproc::PAD_X as f64 * hgt).floor();
                let cw = (x1 + preproc::PAD_X as f64 * hgt).ceil() - ix0;
                let f = cw / crop_w.max(1) as f64;
                out[j] = runs
                    .into_iter()
                    .filter(|&(a, b)| b - a >= MIN_COLS)
                    .map(|(a, b)| {
                        (
                            ix0 + (a * STRIDE) as f64 * f,
                            ix0 + (b * STRIDE) as f64 * f,
                        )
                    })
                    .collect();
            }
        }
        out
    }

    pub fn math_line_score(
        &self,
        gray: &crate::l1::indra::preproc::Gray,
        boxes: &[[f64; 4]],
    ) -> Vec<f32> {
        use crate::l1::indra::preproc;
        let n = boxes.len();
        let mut out = vec![0.0f32; n];
        if n == 0 {
            return out;
        }
        let h32 = self.meta.rec_height.max(1) as usize;
        let crops: Vec<preproc::InkMap> = boxes
            .iter()
            .map(|b| preproc::crop_line(gray, *b, h32, preproc::PAD_Y, preproc::PAD_X, 4096, 1, None))
            .collect();
        for chunk in (0..n).collect::<Vec<_>>().chunks(32) {
            let list: Vec<&preproc::InkMap> = chunk.iter().map(|&i| &crops[i]).collect();
            let (arr, widths) = preproc::pad_batch(&list, preproc::WIDTH_MULTIPLE);
            let h = list[0].h;
            let wm = arr.len() / (chunk.len() * h).max(1);
            let shape = [chunk.len(), 1, h, wm];
            let Ok(res) = self.math_span_img.run_inputs(vec![
                ("x", super::InData::View(&shape, &arr)),
                ("widths", super::InData::I32(&[chunk.len()], &widths)),
            ]) else {
                continue;
            };
            let Some(p) = res[0].as_float() else { continue };
            let cols = *res[0].shape().last().unwrap_or(&1);
            if cols == 0 || p.len() < chunk.len() * cols {
                continue;
            }
            for (k, &i) in chunk.iter().enumerate() {
                let row: f64 = p[k * cols..(k + 1) * cols].iter().map(|&v| v as f64).sum::<f64>()
                    / cols as f64;
                out[i] = row as f32;
            }
        }
        out
    }
}

#[cfg(test)]
mod splice_tests {
    use super::*;

    /// MathRec writes Latin letters and LaTeX: prose around a formula loses its
    /// accents and letters of other scripts. The splice takes them back.
    #[test]
    fn prose_comes_back_from_the_plain_reading() {
        let out = splice_prose("molumdur $x$", "məlumdur x");
        assert!(out.contains("məlumdur"), "{out}");
        assert!(out.contains("$x$"), "{out}");
    }

    #[test]
    fn accents_are_restored() {
        assert_eq!(restore_accents("duvodu", "důvodu"), "důvodu");
    }

    #[test]
    fn all_math_keeps_the_reading() {
        let reading = "$x^{2}$ + 3";
        assert_eq!(splice_prose(reading, "x 2 + 3"), reading);
    }

    /// The line filter: mostly-Latin or nothing at all passes; a phrase of
    /// another script does not, while a lone Greek variable does.
    #[test]
    fn latin_line_matches_the_product_rule() {
        assert!(latin_line("F = ma"));
        assert!(latin_line("x = 2 + 3"));
        assert!(latin_line("Τ = 2")); // a lone Greek letter is a variable
        assert!(!latin_line("где σ есть напряжение"));
    }

    /// One formula replaces the characters inside its span and leaves a space on
    /// each side, so downstream it stays a word of its own.
    #[test]
    fn splice_run_replaces_only_the_span() {
        use crate::l1::indra::markdown::Tok;
        use crate::l1::indra::rec;
        let mut line = rec::Line {
            text: "a + b = c".into(),
            conf: 1.0,
            group: "base".into(),
            xs: vec![],
            toks: (0..9).map(|k| Tok::Ch('x', k as f64 * 10.0)).collect(),
        };
        crate::l1::indra::splice_run(&mut line, 20.0, 40.0, "$y$");
        let text: String = line
            .toks
            .iter()
            .map(|t| match t {
                Tok::Ch(c, _) => *c,
                Tok::Id(..) => ' ',
            })
            .collect();
        assert!(text.contains("$y$"), "{text}");
        // The characters outside the span are still there.
        assert_eq!(text.chars().filter(|c| *c == 'x').count(), 6, "{text}");
    }
}
