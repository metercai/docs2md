//! L0 math: read formulas out of a digital page's **text layer** as LaTeX, with
//! no model (pdf-inspector 1.27's `extract_math_latex_in_regions_mem`).
//!
//! This is the U5 item of `.hermes/plans/2026-12-10-indra-1.2.0-upgrade-plan.md`.
//! It only ever *rewrites text it finds exactly once* in the L0 markdown: the
//! source string comes from the same extractor that produced the markdown, so an
//! exact, unique match is the guard against touching anything else. A region the
//! math reader does not pass (`MathGate::Pass`) is left as plain text, as is a
//! region whose text is not found verbatim.
//!
//! Two shapes are rewritten:
//!
//! * **display** — a whole line that reads as a formula (symbols and short
//!   variables, few long words) or that is set in math faces, as `$$…$$`; its
//!   region is grown past the baseline so the limits of a `∑`/`∫` on the next
//!   band are read with it;
//! * **inline** — a run of math-face glyphs inside a prose line as `$…$`, with
//!   the short text-face items between two math runs (`=`, `+`, `,`) kept.
//!
//! Everything else is left alone: a page's prose is set in the same TeX text
//! face as its formulas, so "set in a math *font*" alone would turn whole
//! paragraphs into LaTeX — the shape test is what keeps prose out.

use std::collections::HashSet;

use pdf_inspector::extractor::{extract_text_with_positions_mem_pages, PositionFrame};
use pdf_inspector::math::{extract_math_latex_in_regions_mem, MathGate};
use pdf_inspector::types::ItemType;

/// A line is a formula when it is short, mostly symbols/digits, and carries an
/// operator. Prose that happens to contain `=` or `<` must not qualify: the
/// math reader would turn it into LaTeX and drop the word spaces.
fn math_ish(text: &str) -> bool {
    let t = text.trim();
    let n = t.chars().count();
    if n < 2 || n > 160 {
        return false;
    }
    let letters = t.chars().filter(|c| c.is_alphabetic()).count();
    let digits = t.chars().filter(|c| c.is_ascii_digit()).count();
    let words = t.split_whitespace().count();
    let has_op = t.chars().any(|c| {
        "∑∫√±×÷≤≥≈∈∉⊂⊆∪∩→∞∂∇∝≪≫·⋅−".contains(c) || matches!(c, '=' | '^' | '+')
    });
    let looks_assignment = t.contains('=') && words <= 6;
    has_op && (looks_assignment || letters * 5 <= n * 2) && letters + digits < n && words <= 8
}
/// A display formula's shape, for lines too long for [`math_ish`]: it carries an
/// operator and almost no long words. `log P(z) = log |P(z)| + iθ(P(z)),` is a
/// formula; `the probability mass function P(z) is now complex-valued,` is not.
///
/// Returns the number of long words (four letters or more) when the shape holds.
/// A formula set in the page's *text* face (Times, Nimbus) has none: `n = m_1 +
/// m_2 + · · · + m_ℓ` is all single letters and operators.
fn formula_shape(text: &str) -> Option<usize> {
    let t = text.trim();
    let n = t.chars().count();
    if n < 2 || n > 200 {
        return None;
    }
    let words: Vec<&str> = t.split_whitespace().collect();
    if words.is_empty() {
        return None;
    }
    let long = words.iter().filter(|w| w.chars().filter(|c| c.is_alphabetic()).count() >= 4).count();
    let has_op = t.chars().any(|c| {
        "∑∫√±×÷≤≥≈∈∉⊂⊆∪∩→∞∂∇∝≪≫·⋅−".contains(c) || matches!(c, '=' | '^' | '+' | '<' | '>')
    });
    (has_op && long * 4 <= words.len()).then_some(long)
}

/// Whether a font is one TeX (or a mathematical) face sets its formulas in.
/// The text faces (`cmr`, `lmr`, Times) are deliberately **not** here: a TeX
/// page's prose is set in them, and its formulas are not distinguished by them.
fn is_math_face(font: &str) -> bool {
    let lower = font.to_ascii_lowercase();
    // Subset tags ("ABCDEF+CMMI10") are noise here.
    let f = lower.split('+').next_back().unwrap_or(&lower);
    const PREFIXES: [&str; 15] = [
        "cmmi", "cmsy", "cmex", "cmmib", "cmbsy", "msam", "msbm", "eufm", "eusm", "eurm", "eufb",
        "rsfs", "txmi", "txsy", "txex",
    ];
    const PARTS: [&str; 14] = [
        "math",
        "symbol",
        "stix",
        "xits",
        "asana",
        "esint",
        "newtxmath",
        "newpxmath",
        "pxmi",
        "pxsy",
        "pxex",
        "mtmi",
        "mtsy",
        "kp--m",
    ];
    PREFIXES.iter().any(|p| f.starts_with(p)) || PARTS.iter().any(|p| f.contains(p))
}

/// One positioned run of text from the text layer.
#[derive(Clone)]
struct Run {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    size: f64,
    text: String,
    /// Set in a math face (not merely in the page's text face).
    math: bool,
}

impl Run {
    fn chars(&self) -> usize {
        self.text.trim().chars().count()
    }
}

/// One visual line: its box and the runs on it, left to right.
struct Line {
    x1: f64,
    y0: f64,
    x0: f64,
    y1: f64,
    size: f64,
    runs: Vec<Run>,
}

impl Line {
    /// The line's text, as the markdown extractor joins its runs.
    fn text(&self) -> String {
        self.runs
            .iter()
            .map(|r| r.text.trim())
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Share of the line's characters set in a math face.
    fn math_share(&self) -> f64 {
        let total: usize = self.runs.iter().map(|r| r.chars()).sum();
        if total == 0 {
            return 0.0;
        }
        let math: usize = self.runs.iter().filter(|r| r.math).map(|r| r.chars()).sum();
        math as f64 / total as f64
    }
}

/// A region to read, with the markdown text it stands for.
struct Candidate {
    rect: [f32; 4],
    /// Source text, as it appears in the markdown.
    src: String,
    /// `$$…$$` (display) or `$…$` (inline).
    display: bool,
}

/// Group the page's runs into visual lines (top to bottom, left to right).
fn lines_of(items: &[pdf_inspector::types::TextItem]) -> Vec<Line> {
    let mut runs: Vec<Run> = items
        .iter()
        .filter(|it| matches!(it.item_type, ItemType::Text) && !it.text.trim().is_empty())
        .map(|it| Run {
            x0: it.x as f64,
            y0: it.y as f64,
            x1: (it.x + it.width) as f64,
            y1: (it.y + it.height) as f64,
            size: it.font_size as f64,
            text: it.text.clone(),
            math: is_math_face(&it.font),
        })
        .collect();
    runs.sort_by(|a, b| b.y0.total_cmp(&a.y0).then_with(|| a.x0.total_cmp(&b.x0)));
    let mut lines: Vec<Line> = Vec::new();
    for r in runs {
        let band = 0.5 * (r.y1 - r.y0).max(1.0);
        match lines.last_mut() {
            Some(l) if (r.y0 - l.y0).abs() < band => {
                l.x0 = l.x0.min(r.x0);
                l.y0 = l.y0.min(r.y0);
                l.x1 = l.x1.max(r.x1);
                l.y1 = l.y1.max(r.y1);
                l.size = l.size.max(r.size);
                l.runs.push(r);
            }
            _ => lines.push(Line {
                x0: r.x0,
                y0: r.y0,
                x1: r.x1,
                y1: r.y1,
                size: r.size,
                runs: vec![r],
            }),
        }
    }
    for l in &mut lines {
        l.runs.sort_by(|a, b| a.x0.total_cmp(&b.x0));
    }
    // Split a "line" that spans two columns: a gap wider than three em is the
    // gutter, and a region over both columns comes back as interleaved glyphs.
    let mut out: Vec<Line> = Vec::with_capacity(lines.len());
    for l in lines {
        let mut cur: Vec<Run> = Vec::new();
        let mut last_x = f64::MIN;
        let size = l.size;
        for r in l.runs {
            if !cur.is_empty() && r.x0 - last_x > 3.0 * r.size.max(6.0) {
                out.push(split_line(&cur, size));
                cur = Vec::new();
            }
            last_x = r.x1;
            cur.push(r);
        }
        if !cur.is_empty() {
            out.push(split_line(&cur, size));
        }
    }
    out
}

/// A line rebuilt from `runs`, keeping the parent's vertical band and font size.
fn split_line(runs: &[Run], parent_size: f64) -> Line {
    let mut x0 = f64::MAX;
    let mut x1 = f64::MIN;
    let mut y0 = f64::MAX;
    let mut y1 = f64::MIN;
    let mut size: f64 = 0.0;
    for r in runs {
        x0 = x0.min(r.x0);
        x1 = x1.max(r.x1);
        y0 = y0.min(r.y0);
        y1 = y1.max(r.y1);
        size = size.max(r.size);
    }
    Line {
        x0,
        y0,
        x1,
        y1,
        size: if size > 0.0 { size } else { parent_size },
        runs: runs.to_vec(),
    }
}

/// Display candidates: whole lines that read as formulas.
fn display_candidates(lines: &[Line]) -> Vec<Candidate> {
    let mut out = Vec::new();
    for l in lines {
        let text = l.text();
        let share = l.math_share();
        // A line is a formula when it is shaped like one *and* either the page set
        // it in math faces or it carries no prose word at all: a formula set in the
        // page's text face (Times) is all single letters and operators, while
        // `if x = 0, then` would still be prose.
        let formula = math_ish(&text)
            || formula_shape(&text).is_some_and(|long| share >= 0.2 || long == 0);
        if !formula {
            continue;
        }
        // A formula carries structure; plain prose set in a TeX text face does not.
        if !text.chars().any(|c| "=^_+−-≤≥∈∑∫".contains(c)) {
            continue;
        }
        // Grow past the baseline so the limits / superscript band of a large
        // operator are read with the line. Only for a line set in math faces:
        // growing a prose line would pull the neighbouring line's words in and
        // dilute the region below the reader's math-face share.
        let grow = if share >= 0.4 { 0.7 * l.size } else { 0.0 };
        out.push(Candidate {
            rect: [
                (l.x0 - 0.5) as f32,
                (l.y0 - grow) as f32,
                (l.x1 + 0.5) as f32,
                (l.y1 + grow) as f32,
            ],
            src: text,
            display: true,
        });
    }
    out
}

/// Inline candidates: runs of math-face glyphs inside a prose line, keeping a
/// short text-face item (`=`, `+`, `,`) that sits between two math runs.
fn inline_candidates(lines: &[Line]) -> Vec<Candidate> {
    let mut out = Vec::new();
    for l in lines {
        let text = l.text();
        let whole = math_ish(&text)
            || formula_shape(&text).is_some_and(|long| l.math_share() >= 0.2 || long == 0);
        if whole {
            continue;
        }
        let runs = &l.runs;
        let mut i = 0;
        while i < runs.len() {
            if !runs[i].math {
                i += 1;
                continue;
            }
            let start = i;
            let mut end = i;
            let mut j = i + 1;
            while j < runs.len() {
                if runs[j].math {
                    end = j;
                    j += 1;
                    continue;
                }
                // A short text-face item between two math runs is part of the
                // formula (`=` is set in the text face by TeX); a word is not.
                if runs[j].chars() <= 2
                    && j + 1 < runs.len()
                    && runs[j + 1].math
                    && !runs[j].text.trim().chars().all(|c| c.is_alphabetic())
                {
                    end = j;
                    j += 1;
                    continue;
                }
                break;
            }
            let group = &runs[start..=end];
            let src = group
                .iter()
                .map(|r| r.text.trim())
                .filter(|t| !t.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            let chars: usize = group.iter().map(|r| r.chars()).sum();
            // Enough to be a formula, and it carries structure (not a lone symbol
            // the page repeats everywhere, which could never match uniquely).
            if (3..=120).contains(&chars) && runs[start..=end].iter().any(|r| r.math) {
                let x0 = group.iter().fold(f64::MAX, |a, r| a.min(r.x0));
                let x1 = group.iter().fold(f64::MIN, |a, r| a.max(r.x1));
                out.push(Candidate {
                    rect: [(x0 - 0.5) as f32, l.y0 as f32, (x1 + 0.5) as f32, l.y1 as f32],
                    src,
                    display: false,
                });
            }
            i = end + 1;
        }
    }
    out
}

/// Rewrite the formulas of one L0 page as LaTeX. `markdown` is the page markdown
/// `p.markdown` produced for the same bytes, `page_h` the visible page box height
/// (PDF points) used to flip the y axis.
///
/// Returns the (possibly) rewritten markdown. Every failure path returns the
/// input unchanged: a math miss is never a page failure.
/// Whether a page's markdown carries any sign of a formula: the sub/superscript
/// markup a TeX layout produces, or one of the operators that only mathematics
/// uses. Plain prose (a contract, a white paper) does not, so it skips the pass.
fn has_math_signal(markdown: &str) -> bool {
    markdown.contains("<sub>")
        || markdown.contains("<sup>")
        || markdown
            .chars()
            .any(|c| "∑∏∫√≤≥≈∈∉⊂⊆∪∩∞∂∇±×÷·⋅−≠→∥⟨⟩".contains(c))
}
pub fn rewrite_page(bytes: &[u8], page0: u32, markdown: &str, page_h: f64) -> String {
    if page_h <= 0.0 || markdown.trim().is_empty() {
        return markdown.to_string();
    }
    // Cheap pre-check: a page whose text layer carries no math signal cannot have
    // a formula to rewrite, and re-extracting its positioned text would be paid
    // on every L0 page of every document (a legal PDF, a white paper).
    if !has_math_signal(markdown) {
        return markdown.to_string();
    }
    let page_set = HashSet::from([page0 + 1]); // positioned API is 1-based
    let Ok(items) = extract_text_with_positions_mem_pages(bytes, Some(&page_set)) else {
        return markdown.to_string();
    };
    let lines = lines_of(&items);
    if lines.is_empty() {
        return markdown.to_string();
    }
    // Display first: an inline candidate inside a display line would fight it for
    // the same source text.
    let mut cands = display_candidates(&lines);
    let display_src: Vec<String> = cands.iter().map(|c| c.src.clone()).collect();
    cands.extend(inline_candidates(&lines).into_iter().filter(|c| {
        !display_src
            .iter()
            .any(|d| d.contains(c.src.trim()) || c.src.trim().contains(d.trim()))
    }));
    if cands.is_empty() {
        return markdown.to_string();
    }
    // The reader wants a top-left origin: flip y about the page height.
    let rects: Vec<[f32; 4]> = cands
        .iter()
        .map(|c| {
            [
                c.rect[0],
                (page_h as f32) - c.rect[3],
                c.rect[2],
                (page_h as f32) - c.rect[1],
            ]
        })
        .collect();
    let Ok(pages) =
        extract_math_latex_in_regions_mem(bytes, &[(page0, rects)], PositionFrame::Sheet)
    else {
        return markdown.to_string();
    };
    let mut out = markdown.to_string();
    for pr in &pages {
        for (i, region) in pr.regions.iter().enumerate() {
            let latex = region.latex.trim();
            if region.gate != MathGate::Pass {
                continue;
            }
            let Some(cand) = cands.get(i) else { continue };
            // A formula reads back about as long as its source; far longer means
            // the region held a two-column jumble and the reader reproduced it as
            // interleaved superscripts.
            if latex.is_empty() || prose_word(latex) {
                continue;
            }
            if latex.chars().count() > 2 * cand.src.chars().count() + 40 {
                continue;
            }
            let src = cand.src.trim();
            if src.is_empty() {
                continue;
            }
            let wrapped = if cand.display {
                format!("$${latex}$$")
            } else {
                format!("${latex}$")
            };
            if let Some(next) = replace_unique(&out, src, &wrapped) {
                out = next;
            }
        }
    }
    out
}

/// Whether a LaTeX string is really prose in disguise. The math reader reads
/// *every* glyph in its region, so `application of the triangle inequality` comes
/// back as one unspaced run; replacing a line with that would lose the spaces and
/// leave nonsense. Two signs are refused:
///
/// * a run of four or more letters outside any `{…}` group — real math in that
///   position is single-letter variables (`\text{…}` and `\mathrm{…}` hold their
///   words inside braces, and a command's own name follows a backslash);
/// * a bare stop word of three letters (`for`, `and`, …), which a formula almost
///   never carries.
fn prose_word(latex: &str) -> bool {
    const STOP: [&str; 24] = [
        "for", "and", "the", "all", "with", "where", "such", "that", "when", "this", "from", "are",
        "was", "were", "have", "has", "not", "but", "its", "can", "will", "let", "then", "any",
    ];
    let mut depth = 0usize;
    let mut prev_backslash = false;
    let mut run = String::new();
    let check = |run: &str, depth: usize, prev_backslash: bool| -> bool {
        let bare = !prev_backslash && depth == 0;
        let lower = run.to_ascii_lowercase();
        (bare && run.len() >= 4)
            || (!prev_backslash && lower.len() >= 3 && STOP.contains(&lower.as_str()))
    };
    for c in latex.chars().chain(std::iter::once(' ')) {
        if c.is_ascii_alphabetic() {
            run.push(c);
            continue;
        }
        if !run.is_empty() && check(&run, depth, prev_backslash) {
            return true;
        }
        match c {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            _ => {}
        }
        prev_backslash = c == '\\';
        run.clear();
    }
    false
}

/// `markdown` with the sub/superscript markup and all whitespace removed, plus —
/// for every byte of that view — the byte it came from in the markdown, so a match
/// found in the view can be replaced over its markdown span (taking any `<sub>`
/// tags inside the formula with it).
fn squeeze(markdown: &str) -> (String, Vec<usize>) {
    const TAGS: [&str; 4] = ["<sub>", "</sub>", "<sup>", "</sup>"];
    let mut view = String::with_capacity(markdown.len());
    let mut map: Vec<usize> = Vec::with_capacity(markdown.len());
    let mut i = 0;
    while i < markdown.len() {
        let rest = &markdown[i..];
        if let Some(tag) = TAGS.iter().find(|t| rest.starts_with(*t)) {
            i += tag.len();
            continue;
        }
        let Some(ch) = rest.chars().next() else { break };
        if ch.is_whitespace() {
            i += ch.len_utf8();
            continue;
        }
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        for b in 0..s.len() {
            map.push(i + b);
        }
        view.push(ch);
        i += s.len();
    }
    (view, map)
}

/// Replace the one place `src` occurs in `out` — compared with whitespace, the
/// sub/superscript markup and the Unicode sub/superscript characters ignored —
/// with `wrapped`.
///
/// `None` when `src` does not occur exactly once (a formula the page prints twice
/// could be either occurrence, and a prose phrase that happens to squeeze to the
/// same characters is not a formula), nor when the match lands wide of it —
/// swallowing a paragraph, straddling an earlier conversion, or crossing a
/// paragraph break.
fn replace_unique(out: &str, src: &str, wrapped: &str) -> Option<String> {
    let needle: String = src.chars().filter(|c| !c.is_whitespace()).collect();
    if needle.is_empty() || needle.chars().count() > 160 {
        return None;
    }
    let (view, map) = squeeze(out);
    let mut hits = view.match_indices(needle.as_str());
    let (at, _) = hits.next()?;
    if hits.next().is_some() {
        return None;
    }
    let start = *map.get(at)?;
    let end = match map.get(at + needle.len()) {
        Some(b) => *b,
        None => out.len(),
    };
    if start >= end || end > out.len() || !out.is_char_boundary(start) || !out.is_char_boundary(end)
    {
        return None;
    }
    let span = &out[start..end];
    if span.len() > 3 * needle.len() + 60 || span.contains('$') || span.contains("\n\n") {
        return None;
    }
    let mut out2 = String::with_capacity(out.len() + wrapped.len());
    out2.push_str(&out[..start]);
    out2.push_str(wrapped);
    out2.push_str(&out[end..]);
    Some(out2)
}

/// Count the formulas a page's text layer yields, for logging/diagnostics.
pub fn count_formulas(bytes: &[u8], page0: u32, page_h: f64, markdown: &str) -> usize {
    let out = rewrite_page(bytes, page0, markdown, page_h);
    out.matches("$$").count() / 2
}
