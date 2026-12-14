//! The Indra L1 engine (port of indra-ocr 1.1.2): 8 ONNX models + 3 n-gram LM
//! tables embedded under assets/models/indra/. P0 delivers the skeleton:
//! model loading, the rten session wrapper, npz/n-gram LM parsing, and the
//! vocab/meta table. The pipeline (det -> rec -> order -> layout ->
//! markdown) lands in P1-P6.
//!
//! rten 0.27 imports ONNX INT64 tensors as Int32 (onnx_loader.rs:350), so
//! the rec model's widths/ids/topi I/O is handled as i32 throughout.

pub mod det;
pub mod layer_fusion;
pub mod lm;
pub mod markdown;
pub mod npz;
pub mod math;
pub mod order;
pub mod rot;
pub mod table_verify;
pub mod tsr;
pub mod preproc;
pub mod rec;
pub mod rtl;
pub mod vocab;

use std::collections::HashMap;
use std::sync::OnceLock;

use rten::Model;

use crate::l1::indra::math::MATH_MIN_CONF;
use rten_tensor::prelude::*;

/// The embedded model blobs (feature `embed-models`, default ON).
///
/// With `--no-default-features --features indra` the blobs are NOT compiled
/// into the binary; [`Assets::from_dir`] then loads the same files from a
/// model directory shipped next to the executable (the packaged release).
pub(crate) mod embedded {
    #[cfg(feature = "embed-models")]
    pub const META: &[u8] = include_bytes!("../../../assets/models/indra/meta.json");
    #[cfg(feature = "embed-models")]
    pub const LM: &[u8] = include_bytes!("../../../assets/models/indra/lm.npz");
    #[cfg(feature = "embed-models")]
    pub const LM_CJK: &[u8] = include_bytes!("../../../assets/models/indra/lm_cjk.npz");
    #[cfg(feature = "embed-models")]
    pub const LM_WORLD: &[u8] = include_bytes!("../../../assets/models/indra/lm_world.npz");
    #[cfg(feature = "embed-models")]
    pub const DET: &[u8] = include_bytes!("../../../assets/models/indra/det.onnx");
    #[cfg(feature = "embed-models")]
    pub const REC: &[u8] = include_bytes!("../../../assets/models/indra/rec.onnx");
    #[cfg(feature = "embed-models")]
    pub const REC_CJK: &[u8] = include_bytes!("../../../assets/models/indra/rec_cjk.onnx");
    #[cfg(feature = "embed-models")]
    pub const REC_RTL: &[u8] = include_bytes!("../../../assets/models/indra/rec_rtl.onnx");
    #[cfg(feature = "embed-models")]
    pub const REC_WORLD: &[u8] = include_bytes!("../../../assets/models/indra/rec_world.onnx");
    #[cfg(feature = "embed-models")]
    pub const ORDER: &[u8] = include_bytes!("../../../assets/models/indra/order.onnx");
    #[cfg(feature = "embed-models")]
    pub const ORIENT: &[u8] = include_bytes!("../../../assets/models/indra/orient.onnx");
    #[cfg(feature = "embed-models")]
    pub const SCRIPT: &[u8] = include_bytes!("../../../assets/models/indra/script.onnx");
    /// indra 1.2.0: the printed/handwritten classifier on a line band (C3).
    #[cfg(feature = "embed-models")]
    pub const HW: &[u8] = include_bytes!("../../../assets/models/indra/hw.onnx");
    /// indra 1.2.0: the handwriting recognizer the classifier routes to (C3).
    #[cfg(feature = "embed-models")]
    pub const REC_HW: &[u8] = include_bytes!("../../../assets/models/indra/rec_hw.onnx");
    /// indra 1.2.0 table structure (C4): separator maps of a table crop.
    #[cfg(feature = "embed-models")]
    pub const TSR_SPLIT: &[u8] = include_bytes!("../../../assets/models/indra/tsr_split.onnx");
    /// indra 1.2.0 table structure (C4): word-pair relations (same cell / row /
    /// column) of the words of a table block.
    #[cfg(feature = "embed-models")]
    pub const TSR_REL: &[u8] = include_bytes!("../../../assets/models/indra/tsr_rel.onnx");
    /// indra 1.2.0 table structure (C4): refines those relations with the
    /// separator features.
    #[cfg(feature = "embed-models")]
    pub const TSR_REFINE: &[u8] = include_bytes!("../../../assets/models/indra/tsr_refine.onnx");
    /// indra 1.2.0 math (C5): span detection, line classification, and the
    /// encoder-decoder that writes LaTeX.
    #[cfg(feature = "embed-models")]
    pub const MATH_META: &[u8] = include_bytes!("../../../assets/models/indra/math_meta.json");
    #[cfg(feature = "embed-models")]
    pub const MATH_SPAN: &[u8] = include_bytes!("../../../assets/models/indra/math_span.onnx");
    #[cfg(feature = "embed-models")]
    pub const MATH_SPAN_JSON: &[u8] =
        include_bytes!("../../../assets/models/indra/math_span.json");
    #[cfg(feature = "embed-models")]
    pub const MATH_SPAN_IMG: &[u8] =
        include_bytes!("../../../assets/models/indra/math_span_img.onnx");
    #[cfg(feature = "embed-models")]
    pub const MATHCLS: &[u8] = include_bytes!("../../../assets/models/indra/mathcls.onnx");
    #[cfg(feature = "embed-models")]
    pub const MATH_ENC: &[u8] = include_bytes!("../../../assets/models/indra/math_enc.onnx");
    #[cfg(feature = "embed-models")]
    pub const MATH_DEC_INIT: &[u8] =
        include_bytes!("../../../assets/models/indra/math_dec_init.onnx");
    #[cfg(feature = "embed-models")]
    pub const MATH_DEC_STEP: &[u8] =
        include_bytes!("../../../assets/models/indra/math_dec_step_kv.onnx");
    /// indra 1.2.0 rotation gate (C5): is a tall ink column turned text?
    #[cfg(feature = "embed-models")]
    pub const ROTCLS: &[u8] = include_bytes!("../../../assets/models/indra/rotcls.onnx");
    /// The table-shape policy the relations are checked against (43 features).
    #[cfg(feature = "embed-models")]
    pub const TABLE_VERIFY: &[u8] = include_bytes!("../../../assets/models/indra/table_verify.json");
    /// The math read gate (16 features): which flagged lines are read at all.
    #[cfg(feature = "embed-models")]
    pub const MATH_GATE_JSON: &[u8] = include_bytes!("../../../assets/models/indra/math_gate.json");
    /// The math accept head (8 features): whether a reading replaces the line.
    #[cfg(feature = "embed-models")]
    pub const MATH_ACCEPT_JSON: &[u8] =
        include_bytes!("../../../assets/models/indra/math_accept.json");
}

/// One model asset, in the order the engine loads it: (field, file name).
const ASSET_FILES: [(&str, &str); 29] = [
    ("meta", "meta.json"),
    ("lm", "lm.npz"),
    ("lm_cjk", "lm_cjk.npz"),
    ("lm_world", "lm_world.npz"),
    ("det", "det.onnx"),
    ("rec", "rec.onnx"),
    ("rec_cjk", "rec_cjk.onnx"),
    ("rec_rtl", "rec_rtl.onnx"),
    ("rec_world", "rec_world.onnx"),
    ("order", "order.onnx"),
    ("orient", "orient.onnx"),
    ("script", "script.onnx"),
    ("hw", "hw.onnx"),
    ("rec_hw", "rec_hw.onnx"),
    ("tsr_split", "tsr_split.onnx"),
    ("tsr_rel", "tsr_rel.onnx"),
    ("tsr_refine", "tsr_refine.onnx"),
    ("table_verify", "table_verify.json"),
    ("rotcls", "rotcls.onnx"),
    ("math_meta", "math_meta.json"),
    ("math_span", "math_span.onnx"),
    ("math_span_json", "math_span.json"),
    ("math_span_img", "math_span_img.onnx"),
    ("mathcls", "mathcls.onnx"),
    ("math_enc", "math_enc.onnx"),
    ("math_dec_init", "math_dec_init.onnx"),
    ("math_dec_step", "math_dec_step_kv.onnx"),
    ("math_gate_json", "math_gate.json"),
    ("math_accept_json", "math_accept.json"),
];

/// The 14 Indra model assets as `'static` byte slices — either the
/// `include_bytes!`-embedded blobs (default build) or files read from a model
/// directory (packaged release: `--no-default-features --features indra`).
///
/// The directory bytes are leaked: the engine keeps them for the life of the
/// process (the models are loaded once and never freed), so a `'static` slice
/// is the honest lifetime and it keeps `LazyLm`'s `&'static [u8]` contract.
pub struct Assets {
    pub meta: &'static [u8],
    pub lm: &'static [u8],
    pub lm_cjk: &'static [u8],
    pub lm_world: &'static [u8],
    pub det: &'static [u8],
    pub rec: &'static [u8],
    pub rec_cjk: &'static [u8],
    pub rec_rtl: &'static [u8],
    pub rec_world: &'static [u8],
    pub order: &'static [u8],
    pub orient: &'static [u8],
    pub script: &'static [u8],
    pub hw: &'static [u8],
    pub rec_hw: &'static [u8],
    pub tsr_split: &'static [u8],
    pub tsr_rel: &'static [u8],
    pub tsr_refine: &'static [u8],
    pub table_verify: &'static [u8],
    pub math_gate_json: &'static [u8],
    pub math_accept_json: &'static [u8],
    pub rotcls: &'static [u8],
    pub math_meta: &'static [u8],
    pub math_span: &'static [u8],
    pub math_span_json: &'static [u8],
    pub math_span_img: &'static [u8],
    pub mathcls: &'static [u8],
    pub math_enc: &'static [u8],
    pub math_dec_init: &'static [u8],
    pub math_dec_step: &'static [u8],
}

impl Assets {
    /// The compiled-in blobs. Only available with the `embed-models` feature.
    #[cfg(feature = "embed-models")]
    pub fn embedded() -> Self {
        Self {
            meta: embedded::META,
            lm: embedded::LM,
            lm_cjk: embedded::LM_CJK,
            lm_world: embedded::LM_WORLD,
            det: embedded::DET,
            rec: embedded::REC,
            rec_cjk: embedded::REC_CJK,
            rec_rtl: embedded::REC_RTL,
            rec_world: embedded::REC_WORLD,
            order: embedded::ORDER,
            orient: embedded::ORIENT,
            script: embedded::SCRIPT,
            hw: embedded::HW,
            rec_hw: embedded::REC_HW,
            tsr_split: embedded::TSR_SPLIT,
            tsr_rel: embedded::TSR_REL,
            tsr_refine: embedded::TSR_REFINE,
            table_verify: embedded::TABLE_VERIFY,
            math_gate_json: embedded::MATH_GATE_JSON,
            math_accept_json: embedded::MATH_ACCEPT_JSON,
            rotcls: embedded::ROTCLS,
            math_meta: embedded::MATH_META,
            math_span: embedded::MATH_SPAN,
            math_span_json: embedded::MATH_SPAN_JSON,
            math_span_img: embedded::MATH_SPAN_IMG,
            mathcls: embedded::MATHCLS,
            math_enc: embedded::MATH_ENC,
            math_dec_init: embedded::MATH_DEC_INIT,
            math_dec_step: embedded::MATH_DEC_STEP,
        }
    }

    /// Load all 14 assets from `dir` (the packaged layout: `models/indra/`).
    /// Every file is required; the first missing one names itself in the error.
    pub fn from_dir(dir: &std::path::Path) -> Result<Self, String> {
        let mut bytes: Vec<&'static [u8]> = Vec::with_capacity(ASSET_FILES.len());
        for (field, name) in ASSET_FILES {
            let path = dir.join(name);
            let data = std::fs::read(&path)
                .map_err(|e| format!("model {field}: read {}: {e}", path.display()))?;
            bytes.push(Box::leak(data.into_boxed_slice()));
        }
        let mut it = bytes.into_iter();
        let mut next = || it.next().expect("one slice per ASSET_FILES entry");
        Ok(Self {
            meta: next(),
            lm: next(),
            lm_cjk: next(),
            lm_world: next(),
            det: next(),
            rec: next(),
            rec_cjk: next(),
            rec_rtl: next(),
            rec_world: next(),
            order: next(),
            orient: next(),
            script: next(),
            hw: next(),
            rec_hw: next(),
            tsr_split: next(),
            tsr_rel: next(),
            tsr_refine: next(),
            table_verify: next(),
            rotcls: next(),
            math_meta: next(),
            math_span: next(),
            math_span_json: next(),
            math_span_img: next(),
            mathcls: next(),
            math_enc: next(),
            math_dec_init: next(),
            math_dec_step: next(),
            math_gate_json: next(),
            math_accept_json: next(),
        })
    }
}

/// One output tensor in the element type rten 0.27 actually produces
/// (ONNX float32 -> Float, ONNX int64/int32 -> Int).
#[derive(Debug)]
pub enum Tensor {
    Float { shape: Vec<usize>, data: Vec<f32> },
    Int { shape: Vec<usize>, data: Vec<i32> },
}

impl Tensor {
    pub fn as_float(&self) -> Option<&Vec<f32>> {
        match self {
            Tensor::Float { data, .. } => Some(data),
            _ => None,
        }
    }
    pub fn as_int(&self) -> Option<&Vec<i32>> {
        match self {
            Tensor::Int { data, .. } => Some(data),
            _ => None,
        }
    }
    pub fn shape(&self) -> &[usize] {
        match self {
            Tensor::Float { shape, .. } | Tensor::Int { shape, .. } => shape,
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Tensor::Float { data, .. } => data.len(),
            Tensor::Int { data, .. } => data.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn value_to_tensor(v: &rten::Value) -> Result<Tensor, String> {
    match v {
        rten::Value::FloatTensor(t) => Ok(Tensor::Float {
            shape: t.shape().to_vec(),
            data: t.iter().copied().collect(),
        }),
        rten::Value::Int32Tensor(t) => Ok(Tensor::Int {
            shape: t.shape().to_vec(),
            data: t.iter().copied().collect(),
        }),
        rten::Value::Int8Tensor(t) => Ok(Tensor::Int {
            shape: t.shape().to_vec(),
            data: t.iter().map(|x| *x as i32).collect(),
        }),
        rten::Value::UInt8Tensor(t) => Ok(Tensor::Int {
            shape: t.shape().to_vec(),
            data: t.iter().map(|x| *x as i32).collect(),
        }),
        other => Err(format!("unsupported output value: {:?}", other.dtype())),
    }
}

/// A loaded rten model plus its input/output node ids (name-ordered).
pub struct Session {
    pub model: Model,
    pub inputs: Vec<(String, rten::NodeId)>,
    pub outputs: Vec<(String, rten::NodeId)>,
}

impl Session {
    pub fn load(bytes: &[u8]) -> Result<Self, String> {
        let model = Model::load(bytes.to_vec()).map_err(|e| format!("rten load: {e}"))?;
        let inputs: Vec<(String, rten::NodeId)> = model
            .input_ids()
            .iter()
            .map(|id| {
                let name = model
                    .node_info(*id)
                    .and_then(|i| i.name().map(|s| s.to_string()))
                    .unwrap_or_else(|| "in0".into());
                (name, *id)
            })
            .collect();
        let outputs: Vec<(String, rten::NodeId)> = model
            .output_ids()
            .iter()
            .map(|id| {
                let name = model
                    .node_info(*id)
                    .and_then(|i| i.name().map(|s| s.to_string()))
                    .unwrap_or_else(|| "out0".into());
                (name, *id)
            })
            .collect();
        Ok(Self {
            model,
            inputs,
            outputs,
        })
    }

    fn input_id(&self, name: &str) -> Result<rten::NodeId, String> {
        self.inputs
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, id)| *id)
            .ok_or_else(|| {
                format!(
                    "input '{name}' not found (have {:?})",
                    self.inputs
                        .iter()
                        .map(|(n, _)| n.as_str())
                        .collect::<Vec<_>>()
                )
            })
    }

    /// Run with one float input.
    pub fn run_f(&self, input: &str, shape: &[usize], data: &[f32]) -> Result<Vec<Tensor>, String> {
        let id = self.input_id(input)?;
        let t = rten_tensor::Tensor::from_data(shape, data.to_vec());
        let outs = self
            .model
            .run(
                vec![(id, t.view().into())],
                &self.outputs.iter().map(|(_, i)| *i).collect::<Vec<_>>(),
                None,
            )
            .map_err(|e| format!("rten run: {e}"))?;
        self.collect(outs)
    }

    /// Run with a float + an int input (the rec models: x + widths).
    pub fn run_fi(
        &self,
        float_in: &str,
        float_shape: &[usize],
        float_data: &[f32],
        int_in: &str,
        int_shape: &[usize],
        int_data: &[i32],
    ) -> Result<Vec<Tensor>, String> {
        let fid = self.input_id(float_in)?;
        let iid = self.input_id(int_in)?;
        let ft = rten_tensor::Tensor::from_data(float_shape, float_data.to_vec());
        let it = rten_tensor::Tensor::from_data(int_shape, int_data.to_vec());
        let outs = self
            .model
            .run(
                vec![(fid, ft.view().into()), (iid, it.view().into())],
                &self.outputs.iter().map(|(_, i)| *i).collect::<Vec<_>>(),
                None,
            )
            .map_err(|e| format!("rten run: {e}"))?;
        self.collect(outs)
    }

    /// Whether the model declares an input of this name. A model that takes
    /// `thumbs` needs them fed; one that does not must not be given them.
    pub fn has_input(&self, name: &str) -> bool {
        self.inputs.iter().any(|(n, _)| n == name)
    }

    /// The fixed dimensions of an input, when the model fixes them all: `thumbs`
    /// declares `[1, N, 1, th, tw]`, and the two sizes are what the thumbnails
    /// are built at (the product reads them off the model the same way).
    pub fn input_dims(&self, name: &str) -> Option<Vec<Option<usize>>> {
        let (_, id) = self.inputs.iter().find(|(n, _)| n == name)?;
        let shape = self.model.node_info(*id)?.shape()?;
        Some(
            shape
                .into_iter()
                .map(|d| match d {
                    rten::Dimension::Fixed(v) => Some(v),
                    rten::Dimension::Symbolic(_) => None,
                })
                .collect(),
        )
    }

    /// Run the model on an arbitrary set of inputs, by name. `run_fi` covers the
    /// two-input shape most graphs here have; this one exists for a graph that
    /// grew a third (`order.onnx` in 1.2.0 reads `thumbs` and `has_img` too).
    pub fn run_inputs(&self, ins: Vec<(&str, InData<'_>)>) -> Result<Vec<Tensor>, String> {
        // The tensors are owned here and only borrowed into the feed, so they
        // outlive the call (rten reads them for the run only).
        let mut owned = Vec::with_capacity(ins.len());
        let mut ids = Vec::with_capacity(ins.len());
        for (name, data) in ins {
            ids.push(self.input_id(name)?);
            owned.push(match data {
                InData::F32(s, d) => Owned::F32(rten_tensor::Tensor::from_data(s, d.to_vec())),
                InData::I32(s, d) => Owned::I32(rten_tensor::Tensor::from_data(s, d.to_vec())),
                InData::View(s, d) => Owned::View(rten_tensor::TensorView::from_data(s, d)),
                InData::ViewStrided(s, st, d) => Owned::ViewStrided(
                    rten_tensor::TensorView::from_data_with_strides(s, d, st)
                        .map_err(|e| format!("strided view: {e}"))?,
                ),
            });
        }
        let feed: Vec<(rten::NodeId, _)> = ids
            .iter()
            .zip(owned.iter())
            .map(|(id, t)| match t {
                Owned::F32(x) => (*id, x.view().into()),
                Owned::I32(x) => (*id, x.view().into()),
                Owned::View(x) => (*id, x.view().into()),
                Owned::ViewStrided(x) => (*id, x.view().into()),
            })
            .collect();
        let _ = &feed;
        let outs = self
            .model
            .run(
                feed,
                &self.outputs.iter().map(|(_, i)| *i).collect::<Vec<_>>(),
                None,
            )
            .map_err(|e| format!("rten run: {e}"))?;
        self.collect(outs)
    }

    fn collect(&self, outs: Vec<rten::Value>) -> Result<Vec<Tensor>, String> {
        let mut r = Vec::with_capacity(outs.len());
        for o in &outs {
            r.push(value_to_tensor(o)?);
        }
        Ok(r)
    }
}

/// One named input tensor for `Session::run_inputs`: f32 or i32, with its shape.
pub enum InData<'a> {
    F32(&'a [usize], &'a [f32]),
    I32(&'a [usize], &'a [i32]),
    /// A borrowed f32 tensor of this shape: read in place, no copy.
    View(&'a [usize], &'a [f32]),
    /// A borrowed f32 tensor with explicit strides — a window into a larger buffer
    /// (the math decoder's KV cache), so a growing prefix costs nothing to feed.
    ViewStrided(&'a [usize], &'a [usize], &'a [f32]),
}

/// An input tensor the caller owns for the duration of one run.
enum Owned<'a> {
    F32(rten_tensor::Tensor<f32>),
    I32(rten_tensor::Tensor<i32>),
    /// A borrowed f32 tensor: no copy, the caller's slice lives through the run.
    View(rten_tensor::TensorView<'a, f32>),
    /// A borrowed f32 tensor with explicit strides (a window into a larger buffer).
    ViewStrided(rten_tensor::TensorView<'a, f32>),
}

/// D (plan 0.3.4): an embedded n-gram LM that parses on first use. The npz
/// bytes stay `include_bytes!`-embedded (the binary and its deployment model
/// are unchanged); what moves is the *parse* — the heap tables (sorted
/// key/value Vecs) are built only for the languages a document actually
/// uses, instead of all three at `init`. Parsing is deterministic (same
/// bytes -> same tables), so a lazily parsed LM is bit-identical to the
/// one `init` used to build eagerly.
pub struct LazyLm {
    bytes: &'static [u8],
    parsed: OnceLock<lm::NgramLm>,
}
impl LazyLm {
    pub fn new(bytes: &'static [u8]) -> Self {
        Self {
            bytes,
            parsed: OnceLock::new(),
        }
    }
    /// Parse on first call. The assets are embedded at compile time and
    /// validated by the `lm` unit tests, so a parse failure here means a
    /// corrupted binary (same class as the recognizer `panic!`s below).
    pub fn get(&self) -> &lm::NgramLm {
        self.parsed.get_or_init(|| {
            let arr = npz::parse_npz(self.bytes).expect("embedded lm.npz: npz parse");
            lm::NgramLm::from_arrays(&arr).expect("embedded lm.npz: from_arrays")
        })
    }
}

/// The Indra engine. P0: models loaded and queryable; the ocr_page pipeline
/// lands in P1-P6.
/// Replace the characters of one line that sit inside `[x0, x1]` with a formula
/// reading, keeping a space on each side so the formula stays a word of its own.
/// The product's `math_span_img.splice`: it also keeps every replaced character
/// as an empty token at its x (so cell and column cuts do not move); our token
/// stream rebuilds those gaps from the remaining characters, so the run's
/// characters are dropped and the LaTeX is spread over the same span.
fn splice_run(line: &mut rec::Line, x0: f64, x1: f64, latex: &str) {
    let inside = |t: &markdown::Tok| {
        let x = match t {
            markdown::Tok::Ch(_, x) => *x,
            markdown::Tok::Id(_, x) => *x,
        };
        x0 <= x && x <= x1
    };
    let mut out: Vec<markdown::Tok> = Vec::with_capacity(line.toks.len() + latex.len());
    let left: Vec<markdown::Tok> = line.toks.iter().filter(|t| !inside(t)).cloned().collect();
    let mut wrote = false;
    for t in left {
        let x = match t {
            markdown::Tok::Ch(_, x) => x,
            markdown::Tok::Id(_, x) => x,
        };
        if x > x1 && !wrote {
            out.push(markdown::Tok::Ch(' ', x0));
            let n = latex.chars().count().max(1) as f64;
            let step = (x1 - x0).max(1.0) / n;
            for (k, c) in latex.chars().enumerate() {
                out.push(markdown::Tok::Ch(c, x0 + step * (k as f64 + 0.5)));
            }
            out.push(markdown::Tok::Ch(' ', x1));
            wrote = true;
        }
        out.push(t);
    }
    if !wrote {
        out.push(markdown::Tok::Ch(' ', x0));
        let n = latex.chars().count().max(1) as f64;
        let step = (x1 - x0).max(1.0) / n;
        for (k, c) in latex.chars().enumerate() {
            out.push(markdown::Tok::Ch(c, x0 + step * (k as f64 + 0.5)));
        }
        out.push(markdown::Tok::Ch(' ', x1));
    }
    line.toks = out;
    line.text = line
        .toks
        .iter()
        .map(|t| match t {
            markdown::Tok::Ch(c, _) => *c,
            markdown::Tok::Id(..) => ' ',
        })
        .collect();
}

pub struct IndraEngine {
    pub meta: vocab::Meta,
    /// Parsed on first use per language (D, plan 0.3.4): `lms["base"].get()`
    /// parses `lm.npz` only when a base-group batch is recognized.
    pub lms: HashMap<String, LazyLm>,
    pub det: Session,
    pub rec: HashMap<String, Session>,
    pub order: Session,
    pub orient: Session,
    pub script: Session,
    /// indra 1.2.0's handwriting classifier (`hw.onnx`): per line band, the
    /// probability it is handwritten.
    pub hw_cls: Session,
    /// indra 1.2.0's handwriting recognizer (`rec_hw.onnx`), read on
    /// `rec_hw_height` x `rec_hw_window` crops.
    pub rec_hw: Session,
    /// indra 1.2.0 table structure (C4): separator maps, word relations, and the
    /// relation refiner.
    pub tsr_split: Session,
    pub tsr_rel: Session,
    pub tsr_refine: Session,
    /// `table_verify.json`: the table-shape policy (43 features, logistic).
    pub table_verify: Vec<u8>,
    /// `math_gate.json`: the read gate (16 features, logistic).
    pub math_gate_json: Vec<u8>,
    /// `math_accept.json`: the accept head (8 features, logistic).
    pub math_accept_json: Vec<u8>,
    /// indra 1.2.0's rotation gate (`rotcls.onnx`): is a tall ink column
    /// turned text worth a recognizer read?
    pub rotcls: Session,
    /// indra 1.2.0 math (C5): span heads, the line classifier, and the
    /// encoder/decoder that writes LaTeX.
    pub math_meta: math::MathMeta,
    pub math_span: Session,
    /// `math_span.json`: the span tagger's character vocabulary and threshold.
    pub span_meta: math::SpanMeta,
    pub math_span_img: Session,
    pub mathcls: Session,
    pub math_enc: Session,
    pub math_dec_init: Session,
    pub math_dec_step: Session,
    /// Route line bands to `rec_hw` when `hw.onnx` calls them handwritten.
    /// Off unless `[l1] hw_route` asks for it: measured on OPB the routing costs
    /// more than it gains today (see the config field's doc).
    pub hw_route: bool,
    /// Read sideways text lines (the rot gate); see `[l1] sideways`.
    pub sideways: bool,
    /// Join a table's header band to the table below it; see
    /// `[l1] merge_table_headers`.
    pub merge_table_headers: bool,
    /// The local table post-filter (`[l1] table_postfilter`).
    pub table_postfilter: bool,
    /// The false-table verifier (`table_verify.json`): the OCR set and, when
    /// the file carries one, the text-layer set.
    pub table_verify_head: Option<(table_verify::TableVerifier, Option<table_verify::TableVerifier>)>,
    /// Read mathematics lines with the math family; see `[l1] math_ocr`.
    pub math_ocr: bool,
    /// The accept head (`math_accept.json`): whether a reading replaces a line.
    pub math_accept_head: Option<math::AcceptHead>,
    /// The math read gate (`math_gate.json`): which flagged lines are read.
    /// `None` when `[l1] math_read_gate` is off (or the file is missing).
    pub math_gate_head: Option<math::GateHead>,
}

/// `assemble` output: (texts, confs, tidy'd boxes, reading order, markdown,
/// the same-block matrix used to group lines into blocks — `[]` when the
/// order model ran no grid head — the per-line Chandra block-class logits
/// `cls` of shape `[n_lines, 10]`, `[]` when the order model emitted none).
type Assembled = (
    Vec<String>,
    Vec<f64>,
    Vec<[f64; 4]>,
    Vec<usize>,
    String,
    Vec<f32>,
    Vec<f32>,
);

impl IndraEngine {
    /// Load every model from the **embedded** assets (feature `embed-models`).
    ///
    /// Kept as the stable test/engine entry point: the p1–p9 gates call this.
    /// A packaged (thin) build has no embedded blobs, so `init()` there returns
    /// the error from [`Assets::embedded`] being compiled out — such builds must
    /// use [`IndraEngine::init_with`] with a model directory.
    pub fn init() -> Result<Self, String> {
        Self::init_with(None)
    }

    /// Turn the handwriting routing on or off (`[l1] hw_route`); see
    /// [`IndraEngine::hw_route`].
    pub fn set_hw_route(&mut self, on: bool) {
        self.hw_route = on;
    }

    /// Load every model from `dir` when given (`Some(models/indra)`, the
    /// packaged layout), else from the embedded blobs. The n-gram LMs are
    /// `LazyLm`s (D, plan 0.3.4): their bytes are resolved here, the tables
    /// parse on first use — a pure-English document never pays for the
    /// cjk/world table builds.
    pub fn init_with(dir: Option<&std::path::Path>) -> Result<Self, String> {
        let a = match dir {
            Some(d) => Assets::from_dir(d)?,
            None => {
                #[cfg(feature = "embed-models")]
                {
                    Assets::embedded()
                }
                #[cfg(not(feature = "embed-models"))]
                {
                    return Err(
                        "this build has no embedded models (feature `embed-models` off): \
                         pass [l1] indra_model_dir (or --models-dir) pointing at the \
                         models/indra directory shipped with the package"
                            .to_string(),
                    );
                }
            }
        };
        let meta = vocab::Meta::parse(a.meta)?;
        let lms = [
            ("base", a.lm),
            ("cjk", a.lm_cjk),
            ("world", a.lm_world),
        ]
        .into_iter()
        .map(|(name, b)| (name.to_string(), LazyLm::new(b)))
        .collect();
        Ok(Self {
            meta,
            lms,
            det: Session::load(a.det)?,
            rec: [
                ("base", a.rec),
                ("cjk", a.rec_cjk),
                ("rtl", a.rec_rtl),
                ("world", a.rec_world),
            ]
            .into_iter()
            .map(|(name, b)| -> Result<_, String> { Ok((name.to_string(), Session::load(b)?)) })
            .collect::<Result<HashMap<_, _>, _>>()?,
            order: Session::load(a.order)?,
            orient: Session::load(a.orient)?,
            script: Session::load(a.script)?,
            hw_cls: Session::load(a.hw)?,
            rec_hw: Session::load(a.rec_hw)?,
            tsr_split: Session::load(a.tsr_split)?,
            tsr_rel: Session::load(a.tsr_rel)?,
            tsr_refine: Session::load(a.tsr_refine)?,
            table_verify: a.table_verify.to_vec(),
            math_gate_json: a.math_gate_json.to_vec(),
            math_accept_json: a.math_accept_json.to_vec(),
            rotcls: Session::load(a.rotcls)?,
            math_meta: math::MathMeta::parse(a.math_meta)?,
            math_gate_head: math::GateHead::parse(a.math_gate_json).ok(),
            math_accept_head: math::AcceptHead::parse(a.math_accept_json).ok(),
            table_postfilter: true,
            table_verify_head: table_verify::TableVerifier::load(a.table_verify).ok(),
            math_span: Session::load(a.math_span)?,
            span_meta: math::SpanMeta::parse(a.math_span_json)?,
            math_span_img: Session::load(a.math_span_img)?,
            mathcls: Session::load(a.mathcls)?,
            math_enc: Session::load(a.math_enc)?,
            math_dec_init: Session::load(a.math_dec_init)?,
            math_dec_step: Session::load(a.math_dec_step)?,
            hw_route: false,
            sideways: false,
            math_ocr: true,
            merge_table_headers: false,
        })
    }

    /// OCR one page image (product `Pipeline.__call__`, `turn=True`):
    /// preview -> skew -> orientation -> turn -> detect -> recognize ->
    /// assemble (gutter/split -> tidy -> reading order -> blocks -> markdown
    /// with the table post-filter applied).
    pub fn ocr_page(
        &mut self,
        gray: &preproc::Gray,
        rc: &crate::config::RouteConfig,
    ) -> Result<super::OcrPage, String> {
        self.ocr_page_with_layer(gray, rc, None)
    }

    /// `ocr_page` with the page's usable text layer (plan 0.3.2 T4): covered
    /// lines are read from the exact PDF characters instead of the OCR guess;
    /// uncovered lines keep the OCR result. `None` runs the plain pipeline
    /// (byte-identical to `ocr_page`).
    pub fn ocr_page_with_layer(
        &mut self,
        gray: &preproc::Gray,
        rc: &crate::config::RouteConfig,
        layer: Option<&super::LayerPage>,
    ) -> Result<super::OcrPage, String> {
        #[cfg(feature = "stage-timing")]
        let __pre = std::time::Instant::now();
        let small = preproc::preview(gray, preproc::PREVIEW_SIDE);
        let a = preproc::estimate_skew(&small, 800);
        // The orientation model reads the page straightened by its row angle
        // (a tilted page could read as turned).
        let probs = if a.abs() >= preproc::DESKEW_MIN {
            self.orientation_probs(&preproc::rotate_page(&small, a))?
        } else {
            self.orientation_probs(&small)?
        };
        // An unsure orientation is not taken on trust: the product compares the
        // readings of a few long lines as the page stands and turned (three ways
        // when the sideways mass says so, two ways when it looks upside down).
        let k = match &probs {
            None => 0,
            Some(p) => {
                let mut k = 0usize;
                for i in 1..p.len() {
                    if p[i] > p[k] {
                        k = i;
                    }
                }
                if (p[k] as f64) <= preproc::ORIENT_MIN {
                    let sideways = p.get(1).copied().unwrap_or(0.0)
                        + p.get(3).copied().unwrap_or(0.0)
                        + p.get(preproc::VERTICAL as usize).copied().unwrap_or(0.0);
                    if sideways >= preproc::SIDEWAYS_MASS {
                        self.read_turn(gray, a, &small)?
                    } else {
                        0
                    }
                } else if k == 2 {
                    self.read_half_turn(gray, a, &small)?
                } else {
                    k as i32
                }
            }
        };
        #[cfg(feature = "stage-timing")]
        crate::stagems::add("preproc", __pre.elapsed().as_millis());
        self.read(gray, k, a, &small, rc, layer)
    }

    /// orient.onnx quarter-turn choice (product `orientation`): argmax over the
    /// class probabilities, 0 when no turn is more likely than ORIENT_MIN.
    fn orientation_probs(&self, gray: &preproc::Gray) -> Result<Option<Vec<f32>>, String> {
        let ink = preproc::orient_input(gray, preproc::ORIENT_SIDE);
        let outs = self
            .orient
            .run_f(
                "x",
                &[1, 1, preproc::ORIENT_SIDE, preproc::ORIENT_SIDE],
                &ink.data,
            )
            .map_err(|e| format!("orient run: {e}"))?;
        let p = outs[0]
            .as_float()
            .cloned()
            .ok_or_else(|| "orient output is not float".to_string())?;
        Ok(Some(p))
    }

    /// Mean recognition confidence of the longest `SIDEWAYS_LINES` lines of the
    /// page turned by `k` quarter turns — the product's `conf(img, longest(img))`.
    fn turn_conf(&self, gray: &preproc::Gray, k: i32, a: f64, small: &preproc::Gray) -> f64 {
        let (img, _k, _a) = preproc::turn(gray, k, a, small);
        let (boxes, _pics) = det::detect(&self.det, &img, self.meta.det_long_side as usize, true);
        if boxes.is_empty() {
            return 0.0;
        }
        let mut widths: Vec<(f64, usize)> = boxes
            .iter()
            .enumerate()
            .map(|(i, b)| (b[2] - b[0], i))
            .collect();
        widths.sort_by(|x, y| y.0.total_cmp(&x.0));
        let sel: Vec<[f64; 4]> = widths
            .iter()
            .take(preproc::SIDEWAYS_LINES)
            .map(|&(_, i)| boxes[i])
            .collect();
        let mut sum = 0.0f64;
        for b in &sel {
            let line = rec::recognize(self, &img, &[*b], false);
            sum += line.first().map(|l| l.conf as f64).unwrap_or(0.0);
        }
        sum / sel.len() as f64
    }

    /// `read_half_turn`: 2 when the page reads surer turned half round.
    fn read_half_turn(
        &self,
        gray: &preproc::Gray,
        a: f64,
        small: &preproc::Gray,
    ) -> Result<i32, String> {
        let up = self.turn_conf(gray, 0, a, small);
        let down = self.turn_conf(gray, 2, a, small);
        Ok(if down > up { 2 } else { 0 })
    }

    /// `read_turn`: the page as it stands, a quarter turn each way, whichever
    /// reads surest.
    fn read_turn(
        &self,
        gray: &preproc::Gray,
        a: f64,
        small: &preproc::Gray,
    ) -> Result<i32, String> {
        let mut best = (0.0f64, 0i32);
        for k in [0, 3, 1] {
            let c = self.turn_conf(gray, k, a, small);
            if c > best.0 {
                best = (c, k);
            }
        }
        Ok(best.1)
    }

    /// Product `_read`: turn the page, detect, recognize, assemble, then map
    /// the line boxes back onto the page as it is (deskew and vertical turn
    /// undone). The L1→L2 serial metric chain (plan §2.1) is evaluated as
    /// the pipeline advances — after det, after the script pre-pass, after
    /// rec, after assemble — and the first hit stops the pipeline (saving
    /// the later stages) and tags the (possibly partial) output
    /// `escalate_l2` for the orchestrator.
    fn read(
        &mut self,
        gray: &preproc::Gray,
        k: i32,
        a: f64,
        small: &preproc::Gray,
        rc: &crate::config::RouteConfig,
        layer: Option<&super::LayerPage>,
    ) -> Result<super::OcrPage, String> {
        // The display (render) size, captured before `turn` shadows `gray`
        // with the worked frame — the layer's point map needs it.
        let render_wh = (gray.w, gray.h);
        #[cfg(feature = "stage-timing")]
        let __turn = std::time::Instant::now();
        let (gray, _k, skew) = preproc::turn(gray, k, a, small);
        #[cfg(feature = "stage-timing")]
        crate::stagems::add("preproc", __turn.elapsed().as_millis());
        #[cfg(feature = "stage-timing")]
        let __det = std::time::Instant::now();
        let (mut boxes, pictures) =
            det::detect(&self.det, &gray, self.meta.det_long_side as usize, true);
        #[cfg(feature = "stage-timing")]
        crate::stagems::add("det", __det.elapsed().as_millis());
        let vertical = k == preproc::VERTICAL;

        // [det] stage: a near-image page (fewer line boxes than
        // det_min_lines) escalates before any recognition — the whole rec
        // pass is saved.
        if let Some(tag) = crate::route::chain_det(boxes.len(), rc) {
            return Ok(super::OcrPage {
                lines: Vec::new(),
                md: Some(String::new()),
                blocks: Vec::new(),
                escalate_l2: Some(tag),
            });
        }

        // Script pre-pass (crops + per-line script routing), computed ONCE:
        // the chain reads its metrics before any recognition, and
        // recognize_groups reuses the same crops (no second pass).
        #[cfg(feature = "stage-timing")]
        let __scr = std::time::Instant::now();
        let rs = rec::route_script(self, &gray, &boxes, vertical);
        #[cfg(feature = "stage-timing")]
        crate::stagems::add("script", __scr.elapsed().as_millis());
        let loaded: Vec<String> = self.rec.keys().cloned().collect();
        let loaded: Vec<&str> = loaded.iter().map(|s| s.as_str()).collect();
        if let Some(tag) = crate::route::chain_script(&rs.metrics(&loaded)) {
            return Ok(super::OcrPage {
                lines: Vec::new(),
                md: Some(String::new()),
                blocks: Vec::new(),
                escalate_l2: Some(tag),
            });
        }

        #[cfg(feature = "stage-timing")]
        let __rec = std::time::Instant::now();
        let mut lines = rec::recognize_groups(self, &rs, &boxes, &gray);
        #[cfg(feature = "stage-timing")]
        crate::stagems::add("rec", __rec.elapsed().as_millis());
        if lines.is_empty() {
            // Boxes were detected but nothing could be read: the conf
            // criterion is undefined (mean conf of zero lines), treat the
            // page as the chars criterion firing.
            return Ok(super::OcrPage {
                lines: Vec::new(),
                md: Some(String::new()),
                blocks: Vec::new(),
                escalate_l2: Some(crate::route::TAG_CHARS),
            });
        }

        // T4 (plan 0.3.2): fuse the page's text layer onto the detected
        // lines — a covered line is read from the exact PDF characters
        // (conf 1.0, no OCR) instead of the recognizer's guess; an
        // uncovered line keeps its OCR reading. No-op when the page has no
        // usable layer (layer_fusion off, a pure scan, or a rotated page).
        if let Some(layer) = layer.filter(|l| l.fuse_text) {
            let (fused, _lost) = layer_fusion::fuse_lines(layer, &boxes, k, skew, &gray, render_wh);
            for (i, f) in fused.into_iter().enumerate() {
                if let Some(f) = f {
                    let toks: Vec<markdown::Tok> = f
                        .tokens
                        .iter()
                        .map(|(c, x)| markdown::Tok::Ch(*c, *x))
                        .collect();
                    lines[i].text = markdown::decode_tokens(&toks, &self.meta.vocab["base"], false);
                    lines[i].conf = 1.0;
                    lines[i].toks = toks;
                }
            }
        }

        // C5: sideways lines (an axis label, a margin stamp, a vertical table
        // header) that no upright line covers. Each is read on the page turned a
        // quarter turn and kept when exactly one turn reads text; they join the
        // page's lines, so order and markdown need nothing new.
        if self.sideways {
            let med_h = {
                let mut hs: Vec<f64> = boxes.iter().map(|b| (b[3] - b[1]).max(1.0)).collect();
                hs.sort_by(|a, b| a.total_cmp(b));
                hs.get(hs.len() / 2).copied().unwrap_or(12.0)
            };
            let confs: Vec<f64> = lines.iter().map(|l| l.conf as f64).collect();
            let extra = self.rot_lines(&gray, &boxes, &confs, &pictures, med_h);
            if !extra.is_empty() {
                let mut bx = boxes.clone();
                let mut ls = lines.clone();
                for (b, text, conf) in extra {
                    bx.push(b);
                    let toks = vec![markdown::Tok::Ch(' ', b[0])];
                    ls.push(rec::Line {
                        text,
                        conf: conf as f32,
                        group: "base".to_string(),
                        xs: vec![],
                        toks,
                    });
                }
                boxes = bx;
                lines = ls;
            }
        }

        // [rec] stage: mean line conf below rec_hard_conf escalates before
        // the order model and markdown assembly (the former G3 conf
        // criterion, now without the char-count precondition). The partial
        // L1 output is kept as the low-confidence fallback.
        let mean_conf: f32 = lines.iter().map(|l| l.conf).sum::<f32>() / lines.len() as f32;
        if let Some(tag) = crate::route::output_gate(usize::MAX, mean_conf, rc) {
            let page = self.partial_page(&gray, &boxes, &lines, vertical, skew);
            return Ok(page.with_escalate(Some(tag)));
        }

        #[cfg(feature = "stage-timing")]
        let __asm = std::time::Instant::now();
        let (texts, confs, boxes, order, md, same, cls) = self.assemble(
            &gray,
            &boxes,
            &lines,
            vertical,
            pictures,
            layer.map(|l| l.fuse_text).unwrap_or(false),
        )?;
        #[cfg(feature = "stage-timing")]
        crate::stagems::add("assemble", __asm.elapsed().as_millis());

        // [assemble] stage: the output-level char gate (former G3
        // min_chars) on the assembled markdown.
        if let Some(tag) = crate::route::output_gate(md.chars().count(), mean_conf, rc) {
            let page = self.full_page(
                &gray, &boxes, &texts, &confs, &order, &md, &same, &cls, vertical, skew,
            );
            return Ok(page.with_escalate(Some(tag)));
        }

        Ok(self.full_page(
            &gray, &boxes, &texts, &confs, &order, &md, &same, &cls, vertical, skew,
        ))
    }

    /// The chain's early-exit page (rec stage): the recognized lines mapped
    /// back onto the page as it is, WITHOUT the order model, blocks, or
    /// markdown (they would cost as much as the stages the chain just
    /// saved).
    fn partial_page(
        &self,
        gray: &preproc::Gray,
        boxes: &[[f64; 4]],
        lines: &[rec::Line],
        vertical: bool,
        skew: f64,
    ) -> super::OcrPage {
        let n = boxes.len();
        let wh = (gray.w, gray.h);
        let olines: Vec<super::OcrLine> = (0..n)
            .map(|i| {
                let mut b = boxes[i];
                if skew != 0.0 {
                    b = preproc::unrotate_box(b, skew, wh);
                }
                let b = if vertical {
                    let wpx = gray.h as f64;
                    [wpx - b[3], b[0], wpx - b[1], b[2]]
                } else {
                    b
                };
                super::OcrLine {
                    text: lines[i].text.clone(),
                    conf: ((lines[i].conf as f32) * 10000.0).round() / 10000.0,
                    top: b[1] as f32,
                    left: b[0] as f32,
                    width: (b[2] - b[0]) as f32,
                    height: (b[3] - b[1]) as f32,
                }
            })
            .collect();
        super::OcrPage {
            lines: olines,
            md: Some(String::new()),
            blocks: Vec::new(),
            escalate_l2: None,
        }
    }

    /// A fully assembled page (reading order, blocks, markdown) with the
    /// line boxes mapped back onto the page as it is (deskew and vertical
    /// turn undone).
    fn full_page(
        &self,
        gray: &preproc::Gray,
        boxes: &[[f64; 4]],
        texts: &[String],
        confs: &[f64],
        order: &[usize],
        md: &str,
        same: &[f32],
        cls: &[f32],
        vertical: bool,
        skew: f64,
    ) -> super::OcrPage {
        // Lines in reading order, boxes rounded to 0.1 (product Line), then
        // mapped back onto the page as it is.
        let mut line_boxes: Vec<[f64; 4]> = order
            .iter()
            .map(|&i| {
                [
                    (boxes[i][0] * 10.0).round() / 10.0,
                    (boxes[i][1] * 10.0).round() / 10.0,
                    (boxes[i][2] * 10.0).round() / 10.0,
                    (boxes[i][3] * 10.0).round() / 10.0,
                ]
            })
            .collect();
        let wh = (gray.w, gray.h);
        if skew != 0.0 {
            // Boxes back on the page as turned, before the deskew.
            for b in line_boxes.iter_mut() {
                *b = preproc::unrotate_box(*b, skew, wh);
            }
        }
        if vertical {
            // Back on the page as it is: (x, y) -> (W - y, x).
            let wpx = gray.h as f64;
            for b in line_boxes.iter_mut() {
                *b = [wpx - b[3], b[0], wpx - b[1], b[2]];
            }
        }
        let olines: Vec<super::OcrLine> = order
            .iter()
            .enumerate()
            .map(|(pos, &i)| {
                let b = line_boxes[pos];
                super::OcrLine {
                    text: texts[i].clone(),
                    conf: ((confs[i] as f32) * 10000.0).round() / 10000.0,
                    top: b[1] as f32,
                    left: b[0] as f32,
                    width: (b[2] - b[0]) as f32,
                    height: (b[3] - b[1]) as f32,
                }
            })
            .collect();
        // Structured blocks (E2): one per same-block group, in reading order,
        // in the same page space as the lines (deskew/turn already undone).
        // The label is the group's argmax Chandra class (cls summed over the
        // group's lines, as `page_blocks` does) mapped through CHANDRA_TO_OPB;
        // `text` when the order model emitted no class head.
        let pos_of: Vec<usize> = {
            let mut v = vec![0usize; order.len()];
            for (p, &i) in order.iter().enumerate() {
                v[i] = p;
            }
            v
        };
        let groups: Vec<Vec<usize>> = if same.is_empty() {
            order.iter().map(|&i| vec![i]).collect()
        } else {
            markdown::split_blocks(&order, &same)
        };
        let has_cls = !cls.is_empty();
        let pw = gray.w as f64;
        let ph = gray.h as f64;
        let blocks: Vec<super::Block> = groups
            .iter()
            .map(|g| {
                let (mut x0, mut y0, mut x1, mut y1) = (
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                );
                for &i in g {
                    let b = line_boxes[pos_of[i]];
                    x0 = x0.min(b[0]);
                    y0 = y0.min(b[1]);
                    x1 = x1.max(b[2]);
                    y1 = y1.max(b[3]);
                }
                let text = g
                    .iter()
                    .map(|&i| texts[i].as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                let label = if has_cls {
                    crate::blocks::chandra_to_opb(markdown::block_class(g, &cls))
                } else {
                    crate::blocks::TEXT
                };
                super::Block {
                    label,
                    bbox: crate::blocks::normalize_bbox(x0, y0, x1, y1, pw, ph),
                    text,
                }
            })
            .collect();
        super::OcrPage {
            lines: olines,
            md: Some(md.to_string()),
            blocks,
            escalate_l2: None,
        }
    }

    /// Product `assemble`: lines -> split at wide gaps (SPLIT_GAP) -> tidy ->
    /// reading order -> blocks -> markdown.  The table post-filter (new Rust
    /// logic, plan §1.5) demotes full-page low-confidence tables to plain
    /// joined text before the markdown is built.
    fn assemble(
        &self,
        gray: &preproc::Gray,
        boxes_in: &[[f64; 4]],
        lines: &[rec::Line],
        vertical: bool,
        pictures: Vec<[f64; 4]>,
        from_layer: bool,
    ) -> Result<Assembled, String> {
        // A right-to-left page: reading order and markdown work on the page
        // mirrored left to right, so the first column is the right one.
        let mut letters = 0usize;
        let mut n_rtl = 0usize;
        for ln in lines {
            for c in ln.text.chars() {
                if order::is_py_alpha(c) {
                    letters += 1;
                    if rtl::is_rtl(c) {
                        n_rtl += 1;
                    }
                }
            }
        }
        let page_rtl = n_rtl > letters - n_rtl;
        let width = gray.w as f64;
        let geo = |b: [f64; 4]| -> [f64; 4] {
            if page_rtl {
                [width - b[2], b[1], width - b[0], b[3]]
            } else {
                b
            }
        };
        let geo_vec = |bs: &[[f64; 4]]| -> Vec<[f64; 4]> { bs.iter().map(|b| geo(*b)).collect() };

        // The math reader works on the DETECTED LINE, not on the pieces the
        // split below makes: a formula is one line, and a wide gap inside it
        // (a fraction, a matrix) must not cut it in two. This is the product's
        // `MathRec.read(gray, boxes)` run before line splitting, so an accepted
        // reading replaces the line's tokens and the split sees one piece.
        let mut line_vec: Vec<rec::Line> = lines.to_vec();
        // (line, reading, its conf, the recognizer's text, its tokens, its conf):
        // a reading the accept head may take back once the layout says the line
        // is inside a table (math.py `pend` / `back`).
        let mut pending: Vec<(usize, String, f32, String, Vec<markdown::Tok>, f32)> = Vec::new();
        if self.math_ocr {
            // The product selects with `mathcls` (a line classifier) at
            // MATH_MIN = 0.5, not with the span tagger: the span model peaks at
            // 0.40 on these pages, so nothing was ever selected and the reader
            // never ran.
            let score = self.math_flags(&gray, boxes_in);
            // Policy difference from the product, measured: the product offers
            // MathRec only lines whose reading is mostly Latin or that its own
            // vocabulary writes; we let mathcls decide alone. Measured on 104
            // arithmetic-heavy pages the product's filter costs 0.26 text points
            // (45.85 vs 46.11) because CJK/other-script maths lines lose their
            // whole-line reading while inline runs cannot read a whole line.
            let mut sel: Vec<usize> =
                (0..line_vec.len()).filter(|&i| score[i] > math::MATH_MIN).collect();
            // The read gate (`math_gate.json`): a flagged line whose reading
            // would not be used is not read at all — a time filter only.
            if let Some(head) = &self.math_gate_head {
                if !sel.is_empty() {
                    let probs: Vec<f32> = sel.iter().map(|&i| score[i]).collect();
                    let drafts: Vec<String> =
                        sel.iter().map(|&i| line_vec[i].text.clone()).collect();
                    let src = if sel.iter().all(|&i| line_vec[i].conf >= 1.0) {
                        "text"
                    } else {
                        "ocr"
                    };
                    let keep = head.keep(&probs, &drafts, line_vec.len(), src);
                    sel = sel
                        .iter()
                        .zip(keep)
                        .filter(|(_, k)| *k)
                        .map(|(&i, _)| i)
                        .collect();
                }
            }
            let h64 = self.math_meta.height.max(1);
            let crops: Vec<preproc::InkMap> = sel
                .iter()
                .map(|&i| {
                    preproc::crop_line(
                        &gray,
                        boxes_in[i],
                        h64,
                        preproc::PAD_Y,
                        preproc::PAD_X,
                        4096,
                        1,
                        None,
                    )
                })
                .collect();
            let mut readings: Vec<Option<(String, f32)>> = vec![None; line_vec.len()];
            for (chunk, idx) in crops.chunks(16).zip(sel.chunks(16)) {
                let refs: Vec<&preproc::InkMap> = chunk.iter().collect();
                for (k, out) in self.math_read_batch(&refs).into_iter().enumerate() {
                    readings[idx[k]] = out;
                }
            }
            for (i, r) in readings.into_iter().enumerate() {
                let Some((t, p)) = r else { continue };
                let t = t.trim();
                if t.is_empty() || line_vec[i].text.contains('$') {
                    continue;
                }
                // The product's gates (math.py `accept`): with the accept head
                // the decision is learned — the layout's `in_table` is not known
                // yet, so an accepted reading is re-judged after it (see the
                // revert below); without the head, the fixed threshold.
                let has = crate::l1::indra::math::has_math(t);
                let draft = line_vec[i].text.clone();
                let accepted = match &self.math_accept_head {
                    Some(h) => h.accepts(p, line_vec[i].conf, has, t, &draft, 0.0),
                    None => p >= MATH_MIN_CONF && has,
                };
                if !accepted {
                    continue;
                }
                // An accepted reading keeps the plain reading's prose: MathRec
                // writes LaTeX and Latin letters, so text around the formula
                // loses accented letters and letters of other scripts.
                let spliced = math::splice_prose(t, &draft);
                // One token per character, spread over the line's own x range:
                // the reading keeps the line's geometry, so no grid moves
                // downstream, and the split finds no gap inside the formula.
                let b = boxes_in[i];
                let n = spliced.chars().count().max(1) as f64;
                let step = (b[2] - b[0]) / n;
                let toks: Vec<markdown::Tok> = spliced
                    .chars()
                    .enumerate()
                    .map(|(k, c)| markdown::Tok::Ch(c, b[0] + step * (k as f64 + 0.5)))
                    .collect();
                pending.push((
                    i,
                    spliced.clone(),
                    p,
                    draft,
                    line_vec[i].toks.clone(),
                    line_vec[i].conf,
                ));
                line_vec[i].text = spliced;
                line_vec[i].conf = 1.0;
                line_vec[i].toks = toks;
            }

            // Inline math (the product's `_read_span_img`): a line MathRec did
            // not read whole keeps its own reading, but the span tagger marks the
            // columns that hold a formula, MathRec reads each run, and a
            // confident single-formula reading replaces the recognizer's
            // characters there. Without this a prose line with an embedded
            // formula keeps whatever the recognizer made of the formula.
            if !vertical {
                let others: Vec<usize> = (0..line_vec.len())
                    .filter(|i| !sel.contains(i))
                    .filter(|&i| {
                        !line_vec[i].toks.is_empty()
                            && line_vec[i].text.chars().any(|c| c.is_alphabetic())
                    })
                    .collect();
                if !others.is_empty() {
                    let oboxes: Vec<[f64; 4]> = others.iter().map(|&i| boxes_in[i]).collect();
                    let runs = self.span_runs(&gray, &oboxes);
                    let mut jobs: Vec<(usize, [f64; 4])> = Vec::new();
                    for (k, &li) in others.iter().enumerate() {
                        for (x0, x1) in &runs[k] {
                            if x1 - x0 >= 1.0 {
                                jobs.push((li, [*x0, boxes_in[li][1], *x1, boxes_in[li][3]]));
                            }
                        }
                    }
                    if !jobs.is_empty() {
                        let crops: Vec<preproc::InkMap> = jobs
                            .iter()
                            .map(|(_, b)| {
                                preproc::crop_line(
                                    &gray,
                                    *b,
                                    self.math_meta.height.max(1),
                                    preproc::PAD_Y,
                                    preproc::PAD_X,
                                    4096,
                                    1,
                                    None,
                                )
                            })
                            .collect();
                        let refs: Vec<&preproc::InkMap> = crops.iter().collect();
                        for ((li, b), read) in jobs.iter().zip(self.math_read_batch(&refs)) {
                            let Some((text, conf)) = read else { continue };
                            let t = text.trim();
                            // A run's reading must be exactly one formula, and the
                            // line keeps its own prose around it.
                            if conf < math::MATH_MIN_CONF
                                || t.matches('$').count() != 2
                                || !(t.starts_with('$') && t.ends_with('$'))
                                || !math::has_math(t)
                            {
                                continue;
                            }
                            splice_run(&mut line_vec[*li], b[0], b[2], t);
                        }
                    }
                }
            }
        }
        let lines = &line_vec[..];
        // Text-layer labels split a line at wide gaps; do the same (SPLIT_GAP).
        let toks: Vec<Vec<markdown::Tok>> = lines.iter().map(|l| l.toks.clone()).collect();
        let space_id = self.space_id();
        let vocab = &self.meta.vocab["base"];
        let cuts = markdown::gutter_cuts(boxes_in, &toks, space_id);
        let mut nb: Vec<[f64; 4]> = Vec::new();
        let mut nrec: Vec<(String, f64, Vec<markdown::Tok>)> = Vec::new();
        for (i, b) in boxes_in.iter().enumerate() {
            for (bx, tx, tk) in markdown::split_line(
                *b,
                &lines[i].toks,
                markdown::SPLIT_GAP,
                cuts.get(i).map(|v| v.as_slice()),
                space_id,
                vocab,
                page_rtl,
            ) {
                nb.push(bx);
                nrec.push((tx, lines[i].conf as f64, tk));
            }
        }
        let mut boxes = nb;
        markdown::tidy_lines(&mut boxes, &mut nrec, page_rtl, space_id);
        let mut texts: Vec<String> = nrec.iter().map(|r| r.0.clone()).collect();
        let mut confs: Vec<f64> = nrec.iter().map(|r| r.1).collect();
        let mut rec_toks: Vec<Vec<markdown::Tok>> = nrec.iter().map(|r| r.2.clone()).collect();

        let ord = self.reading_order_with_image(
            &geo_vec(&boxes),
            &texts,
            (gray.w as f64, gray.h as f64),
            Some(gray),
        )?;
        let (mut order, mut cls, mut same) = match (ord.cls, ord.same) {
            (Some(c), Some(s)) => (ord.order, c, s),
            _ => (ord.order, Vec::new(), Vec::new()),
        };
        if vertical && !same.is_empty() {
            // The order model saw no vertical pages: turned, their columns of
            // short lines look like one table read row by row across tiers.
            // Blocks and order come from XY-cut instead, without grid classes.
            let f32b: Vec<[f32; 4]> = boxes
                .iter()
                .map(|b| [b[0] as f32, b[1] as f32, b[2] as f32, b[3] as f32])
                .collect();
            let blocks = order::xycut_blocks(&f32b, 1.0);
            order = blocks.iter().flatten().copied().collect();
            let n = boxes.len();
            same = vec![-1.0f32; n * n];
            for b in &blocks {
                for &i in b {
                    for &j in b {
                        same[j * n + i] = 1.0;
                    }
                }
            }
            for &c in &order::GRID_CLASSES {
                for i in 0..n {
                    cls[i * order::N_BLOCK_CLASSES + c] = -1e4;
                }
            }
        }

        // The table heads learned one line per cell, but the detector can join
        // cells: with table_heads on the product re-splits table lines and
        // re-runs the order model.  This build runs the product default
        // (table_heads=False, no tab head), so the branch never fires.

        if !same.is_empty() {
            let gboxes = geo_vec(&boxes);
            // math.py `back`: a reading accepted before the layout is judged
            // again for the pieces the layout put inside a table — `in_table` is
            // the head's strongest feature there, and a formula reading on a
            // numeric table line is usually wrong.  A line's reading is one
            // token per character, so it survived the split as a single piece
            // whose text is the reading: matching on that text finds it.
            if let Some(head) = &self.math_accept_head {
                if !pending.is_empty() {
                    let groups = markdown::split_blocks(&order, &same);
                    let mut in_tbl = vec![false; texts.len()];
                    for blk in &groups {
                        if markdown::block_class(blk, &cls) == markdown::TABLE {
                            for &i in blk {
                                if i < in_tbl.len() {
                                    in_tbl[i] = true;
                                }
                            }
                        }
                    }
                    for (_, reading, conf, draft, dtoks, dconf) in &pending {
                        let Some(i) = texts.iter().position(|t| t == reading) else {
                            continue;
                        };
                        if !in_tbl.get(i).copied().unwrap_or(false) {
                            continue;
                        }
                        let has = crate::l1::indra::math::has_math(reading);
                        if !head.accepts(*conf, *dconf, has, reading, draft, 1.0) {
                            texts[i] = draft.clone();
                            confs[i] = *dconf as f64;
                            rec_toks[i] = dtoks.clone();
                        }
                    }
                }
            }
            // Inside tables, labels split cells at smaller gaps (CELL_GAP) —
            // every line, as the product computes cells for all of them.
            let cells: markdown::Cells = (0..boxes.len())
                .map(|i| {
                    markdown::split_line(
                        boxes[i],
                        &rec_toks[i],
                        markdown::CELL_GAP,
                        None,
                        space_id,
                        vocab,
                        page_rtl,
                    )
                    .into_iter()
                    .map(|(bx, tx, _)| (geo(bx).to_vec(), tx))
                    .collect()
                })
                .collect();
            let spans = match self.meta.tsr_rel_span.as_str() {
                "rel" => tsr::ColSpans::Rel,
                "rel2" => tsr::ColSpans::Rel2,
                _ => tsr::ColSpans::Geo,
            };
            let tsr_cb = |blk: &[usize]| -> Option<String> {
                let lines: Vec<([f64; 4], Vec<(String, f64)>)> = blk
                    .iter()
                    .filter_map(|&i| {
                        let toks = rec_toks.get(i)?;
                        let mut out: Vec<(String, f64)> = Vec::with_capacity(toks.len());
                        for t in toks {
                            match t {
                                markdown::Tok::Ch(c, x) => out.push((c.to_string(), *x)),
                                markdown::Tok::Id(id, x) => {
                                    out.push((vocab.decode_seq(&[*id]), *x))
                                }
                            }
                        }
                        Some((gboxes[i].map(f64::from), out))
                    })
                    .collect();
                let is_space = |t: &str| t.chars().all(|c| c.is_whitespace()) || t.is_empty();
                tsr::read_table(self, gray, &lines, &is_space, spans)
            };
            let f32g: Vec<[f32; 4]> = gboxes
                .iter()
                .map(|b| [b[0] as f32, b[1] as f32, b[2] as f32, b[3] as f32])
                .collect();
            let block_groups: Vec<Vec<usize>> = markdown::split_blocks_for_tables(
                &order,
                &same,
                &gboxes,
                &cls,
                self.merge_table_headers,
            );
            // The false-table verifier (upstream `table_verify.py`): a TABLE
            // block the model calls a false table loses the class and its table
            // HTML, so it is written as text / a header / a list instead of a
            // table the page does not have.  The text-layer weight set is used
            // when the page's lines came from the layer (`from_layer`).
            let mut cls = cls;
            let mut dropped: Vec<Vec<usize>> = Vec::new();
            if let Some((ocr_v, layer_v)) = &self.table_verify_head {
                let ver = if from_layer {
                    layer_v.as_ref().unwrap_or(ocr_v)
                } else {
                    ocr_v
                };
                let n_tables = block_groups
                    .iter()
                    .filter(|b| markdown::block_class(b, &cls) == markdown::TABLE)
                    .count();
                for blk in &block_groups {
                    if markdown::block_class(blk, &cls) != markdown::TABLE {
                        continue;
                    }
                    // The block's HTML as written: the table model's when it
                    // read one (`tsr` = 1), else the geometric table.
                    let tsr_html = tsr_cb(blk);
                    let (html, tsr) = match &tsr_html {
                        Some(h) => (h.clone(), 1.0),
                        None => (
                            markdown::block_markdown(blk, &f32g, &texts, &cls, Some(&cells)),
                            0.0,
                        ),
                    };
                    let mut f = table_verify::block_features(
                        blk,
                        &boxes,
                        &texts,
                        &cls,
                        &html,
                        Some(&gray),
                        n_tables,
                        false,
                        None,
                    );
                    f.insert("tsr".into(), tsr);
                    let false_table = match ver.decided(&f) {
                        Some(d) => d,
                        None => {
                            let bb = [
                                blk.iter()
                                    .map(|&i| boxes[i][0])
                                    .fold(f64::INFINITY, f64::min),
                                blk.iter()
                                    .map(|&i| boxes[i][1])
                                    .fold(f64::INFINITY, f64::min),
                                blk.iter()
                                    .map(|&i| boxes[i][2])
                                    .fold(f64::NEG_INFINITY, f64::max),
                                blk.iter()
                                    .map(|&i| boxes[i][3])
                                    .fold(f64::NEG_INFINITY, f64::max),
                            ];
                            let (rh, rv) = table_verify::ruling(&gray, bb);
                            f.insert("rule_h".into(), rh);
                            f.insert("rule_v".into(), rv);
                            ver.p_false(&f) >= ver.threshold
                        }
                    };
                    if let Ok(dir) = std::env::var("D2M_TV_DEBUG") {
                        let _ = std::fs::create_dir_all(&dir);
                        let _ = std::fs::write(format!("{dir}/gray.pgm"), {
                            let mut buf = format!("P2\n{} {}\n255\n", gray.w, gray.h);
                            for &v in &gray.data {
                                buf.push_str(&format!("{v} "));
                            }
                            buf
                        });
                        let _ = std::fs::write(
                            format!("{dir}/boxes.json"),
                            serde_json::to_vec(&boxes).unwrap_or_default(),
                        );
                        let _ = std::fs::write(
                            format!("{dir}/texts.json"),
                            serde_json::to_vec(&texts).unwrap_or_default(),
                        );
                        let _ = std::fs::write(
                            format!("{dir}/cls.json"),
                            serde_json::to_vec(&cls).unwrap_or_default(),
                        );
                        let feats: Vec<String> = f
                            .iter()
                            .map(|(k, v)| format!("\"{k}\":{v}"))
                            .collect();
                        let _ = std::fs::write(
                            format!("{dir}/block_{}.json", blk[0]),
                            format!(
                                "{{\"blk\":{},\"tsr\":{},\"p_false\":{},\"n_tables\":{},\"html\":{},\"f\":{{{}}}}}",
                                serde_json::to_string(blk).unwrap_or_default(),
                                tsr,
                                ver.p_false(&f),
                                n_tables,
                                serde_json::to_string(&html).unwrap_or_default(),
                                feats.join(",")
                            ),
                        );
                    }
                    if false_table {
                        for &i in blk {
                            cls[i * order::N_BLOCK_CLASSES + markdown::TABLE] = -1e4;
                        }
                        dropped.push(blk.clone());
                    }
                }
            }
            let has_caption = block_groups
                .iter()
                .any(|b| markdown::block_class(b, &cls) == markdown::CAPTION);
            // The local table post-filter (`table_postfilter`): the product has
            // no such heuristic — its false-table filter is the verifier — so
            // the two are alternatives, not a chain.
            let keep = if self.table_postfilter {
                markdown::table_postfilter(
                    &block_groups,
                    &gboxes,
                    &cls,
                    &confs.iter().map(|&c| c as f32).collect::<Vec<_>>(),
                    (gray.w * gray.h) as f64,
                    has_caption,
                )
            } else {
                vec![true; block_groups.len()]
            };
            let pics: Option<Vec<[f64; 4]>> = if vertical || pictures.is_empty() {
                None
            } else {
                Some(geo_vec(&pictures))
            };
        // indra 1.2.0's table model: a table block's words (token text and
            // x) go to tsr_rel, whose HTML replaces the geometric table when it
            // reads one. `None` (the 1.1.2 behaviour) when it does not.
            let md = markdown::page_markdown(
                &gboxes,
                &texts,
                &order,
                &cls,
                &same,
                // Keep page headers/footers: the OmniParseBench protocol (and
                // the published Indra row, which reaches text 68.0 only with
                // `--keep-furniture`) counts them as content. Dropping them
                // costs text on exactly the form/report pages that carry them.
                true,
                Some(&cells),
                None,
                pics.as_deref(),
                Some(&keep),
                Some(&|blk: &[usize]| {
                    if dropped.iter().any(|d| d.as_slice() == blk) {
                        None
                    } else {
                        tsr_cb(blk)
                    }
                }),
                self.merge_table_headers,
            );
            Ok((texts, confs, boxes, order, md, same, cls))
        } else {
            let md = texts.join("\n");
            Ok((texts, confs, boxes, order, md, same, cls))
        }
    }

    /// The base vocab's space token class id (product `vocab.index.get(" ")`).
    fn space_id(&self) -> i32 {
        self.meta.vocab["base"]
            .chars
            .iter()
            .position(|c| c == " ")
            .map(|p| (p + 1) as i32)
            .unwrap_or(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> IndraEngine {
        IndraEngine::init().expect("indra init (all ONNX + 3 LM + meta)")
    }

    #[test]
    fn all_models_load_with_expected_io() {
        let e = engine();
        assert_eq!(
            e.det
                .inputs
                .iter()
                .map(|(n, _)| n.as_str())
                .collect::<Vec<_>>(),
            vec!["x"]
        );
        assert_eq!(
            e.det
                .outputs
                .iter()
                .map(|(n, _)| n.as_str())
                .collect::<Vec<_>>(),
            vec!["out"]
        );
        for g in ["base", "cjk", "rtl", "world"] {
            let s = &e.rec[g];
            assert_eq!(
                s.inputs.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
                vec!["x", "widths"]
            );
            let onames: Vec<&str> = s.outputs.iter().map(|(n, _)| n.as_str()).collect();
            // indra 1.2.0 exports logits only; the beam's blank/top-k inputs
            // are derived with one softmax per step (rec.rs).
            assert_eq!(onames, vec!["ids", "lengths", "logits"]);
        }
        // indra 1.2.0's order model reads line thumbnails too (C1); the 1.1.2
        // one took only features and mask.
        assert_eq!(
            e.order
                .inputs
                .iter()
                .map(|(n, _)| n.as_str())
                .collect::<Vec<_>>(),
            vec!["feats", "mask", "thumbs", "has_img"]
        );
        assert_eq!(
            e.orient
                .inputs
                .iter()
                .map(|(n, _)| n.as_str())
                .collect::<Vec<_>>(),
            vec!["x"]
        );
        assert_eq!(
            e.script
                .inputs
                .iter()
                .map(|(n, _)| n.as_str())
                .collect::<Vec<_>>(),
            vec!["x", "widths"]
        );
    }

    // Smoke inferences with fixed inputs; gate = outputs come back with the
    // declared shapes and sane element ranges.
    #[test]
    fn det_runs() {
        let e = engine();
        // 1x1x8x8 (the det model is fully convolutional on a 1024-scaled page;
        // any H/W works at smoke level). Output is [1, 3, h, w] of raw LOGITS:
        // channel 0 is sigmoided in decode (P2), channels 1/2 are top/bottom
        // box offsets. Smoke gate: all channels finite.
        let data = vec![0.5f32; 64];
        let out = e.det.run_f("x", &[1, 1, 8, 8], &data).expect("det run");
        assert_eq!(&out[0].shape()[..2], &[1, 3]);
        let t = out[0].as_float().unwrap();
        assert!(t.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn rec_runs() {
        let e = engine();
        // base rec expects [B,1,96,W]; widths in [0,W].
        let w = 64usize;
        let data = vec![0.0f32; 96 * w];
        let out = e.rec["base"]
            .run_fi("x", &[1, 1, 96, w], &data, "widths", &[1], &[w as i32])
            .expect("rec run");
        let names: Vec<&str> = vec!["ids", "lengths", "logits"];
        for (t, n) in out.iter().zip(names) {
            assert_eq!(t.shape()[0], 1, "{n}");
        }
        // zero input -> no non-blank tokens expected; at minimum ids are valid
        // classes and lengths stays within [0, W].
        let ids = out[0].as_int().expect("ids int");
        assert!(ids.iter().all(|&i| (0..=552).contains(&i)));
        let lengths = out[1].as_int().expect("lengths int");
        assert!((0..=w as i32).contains(&lengths[0]));
    }

    #[test]
    fn script_runs() {
        let e = engine();
        // script shares the rec input contract: [B,1,32,W] + widths.
        let w = 32usize;
        let data = vec![0.0f32; 32 * w];
        let out = e
            .script
            .run_fi("x", &[1, 1, 32, w], &data, "widths", &[1], &[w as i32])
            .expect("script run");
        assert_eq!(out[0].shape(), &vec![1, 4]);
        // softmax over 4 script groups.
        let p = out[0].as_float().unwrap();
        assert!(p.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn orient_runs() {
        let e = engine();
        let n = 768 * 768;
        let data = vec![0.0f32; n];
        let out = e
            .orient
            .run_f("x", &[1, 1, 768, 768], &data)
            .expect("orient run");
        assert_eq!(out[0].shape(), &vec![1, 5]);
    }

    /// C4: the three table-structure graphs load and run on this runtime, with
    /// the shapes the product feeds them (`table_rel.py`): tsr_rel over
    /// `feat[n,41] + box[n,4] + wid[n]`, tsr_split over a table crop, and
    /// tsr_refine over the relations plus its text features.
    #[test]
    fn tsr_models_run() {
        let e = IndraEngine::init().expect("indra init");
        let n = 3usize;
        let feat = vec![0.0f32; n * 41];
        let bx = vec![0.0f32, 0.0, 10.0, 10.0, 10.0, 0.0, 20.0, 10.0, 0.0, 10.0, 10.0, 20.0];
        let wid = vec![1i32, 2, 3];
        let outs = e
            .tsr_rel
            .run_inputs(vec![
                ("feat", InData::F32(&[1, n, 41], &feat)),
                ("box", InData::F32(&[1, n, 4], &bx)),
                ("wid", InData::I32(&[1, n], &wid)),
            ])
            .expect("tsr_rel run");
        let pair = outs[0].as_float().expect("tsr_rel pair");
        let tags = outs[1].as_float().expect("tsr_rel tag");
        assert_eq!(pair.len(), 3 * n * n, "pair [3, n, n]");
        assert_eq!(tags.len(), n * 2, "tag [n, 2]");

        let crop = vec![0.5f32; 64 * 64];
        let sp = e
            .tsr_split
            .run_inputs(vec![("x", InData::F32(&[1, 1, 64, 64], &crop))])
            .expect("tsr_split run");
        let logits = sp[0].as_float().expect("tsr_split logits");
        assert_eq!(logits.len() % 3, 0, "3 separator channels");

        let tfeat = vec![0.0f32; n * 13];
        let rp = e
            .tsr_refine
            .run_inputs(vec![
                ("pair", InData::F32(&[1, 3, n, n], pair)),
                ("tag", InData::F32(&[1, n, 2], tags)),
                ("box", InData::F32(&[1, n, 4], &bx)),
                ("feat", InData::F32(&[1, n, 41], &feat)),
                ("tfeat", InData::F32(&[1, n, 13], &tfeat)),
            ])
            .expect("tsr_refine run");
        assert_eq!(rp.len(), 2, "pair_out, tag_out");
    }

    #[test]
    fn order_runs() {
        let e = engine();
        let n = 2usize;
        let feats = vec![0.1f32; n * 16];
        // ONNX mask is bool; rten 0.27 imports BOOL as i32 (0/1).
        let mask = vec![1i32; n];
        let fid = e.order.input_id("feats").unwrap();
        let mid = e.order.input_id("mask").unwrap();
        let ft = rten_tensor::Tensor::from_data(&[1, n, 16], feats);
        let mt = rten_tensor::Tensor::from_data(&[1, n], mask);
        // Without a page image the thumbnails are zeros and has_img is 0 (the
        // product does the same), so the graph runs and the heads come back.
        let dims = e.order.input_dims("thumbs").expect("thumbs dims");
        let (th, tw) = (dims[3].unwrap(), dims[4].unwrap());
        let tt = rten_tensor::Tensor::from_data(&[1, n, 1, th, tw], vec![0.0f32; n * th * tw]);
        let ht = rten_tensor::Tensor::from_data(&[1, n], vec![0.0f32; n]);
        let oids: Vec<rten::NodeId> = e.order.outputs.iter().map(|(_, i)| *i).collect();
        let outs = e
            .order
            .model
            .run(
                vec![
                    (fid, ft.view().into()),
                    (mid, mt.view().into()),
                    (e.order.input_id("thumbs").unwrap(), tt.view().into()),
                    (e.order.input_id("has_img").unwrap(), ht.view().into()),
                ],
                &oids,
                None,
            )
            .expect("order run");
        let t0 = value_to_tensor(&outs[0]).unwrap();
        assert_eq!(t0.shape()[0], 1);
    }
}
