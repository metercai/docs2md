//! Configuration for docs2md (serde, all fields defaulted, unknown fields
//! rejected so a typo in the config file is a loud error, not a silent
//! mis-route).
//!
//! The config is the single source that locates the external pieces:
//!
//! * the layout model (external ONNX, not embedded — the optional
//!   `--blocks` relabeling only; it takes part in no routing decision)
//! * the VLM service (an OpenAI-compatible llama-server, e.g. `docs2md-l2d`
//!   — the end of the cascade)
//!
//! Everything else (L0 native extraction, L1 Indra, L2 embedded
//! PP-OCRv6-small) is self-contained in the binary.

use serde::Deserialize;
use std::path::PathBuf;

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub l0: L0Config,
    pub l1: L1Config,
    pub l2: L2Config,
    /// Deprecated: the VLM gate's criteria live in `[l2]` now (L2 IS the VLM).
    /// A config that still carries `[l3]` keeps working; the values override
    /// `[l2] min_chars` / `[l2] hard`.
    #[serde(default)]
    pub l3: Option<L3Config>,
    pub route: RouteConfig,
    pub output: OutputConfig,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct L0Config {
    /// Render DPI for needs-ocr pages (shared by the L2 send and the
    /// optional `--blocks` layout relabel).
    pub dpi: u32,
    /// C1b render-side cap: the longest rendered side (pixels) for
    /// needs-ocr pages. 0 disables the cap (the v0.3.3 behaviour). The
    /// effective dpi is the strictest of the dpi, the 100 MP pixel budget
    /// and this cap.
    pub max_render_side: u32,
}
impl Default for L0Config {
    fn default() -> Self {
        Self {
            dpi: 200,
            max_render_side: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct L1Config {
    /// External PP-DocLayout ONNX path (the ~130MB layout model is not
    /// embedded). Used ONLY by the optional `--blocks` L0 relabel (decision
    /// D) — it never participates in tier routing. When absent or
    /// unreadable, the relabel is skipped.
    pub layout_model: Option<PathBuf>,
    /// Layout detector input size (pixels on the long edge).
    pub layout_target_size: u32,
    /// Directory holding the 12 Indra model files (`meta.json`, 3 `lm*.npz`,
    /// 8 `*.onnx`). When set, they are read from disk instead of the embedded
    /// blobs — required for the packaged release
    /// (`--no-default-features --features indra`, no weights in the binary).
    #[serde(default)]
    pub indra_model_dir: Option<PathBuf>,
}
impl Default for L1Config {
    fn default() -> Self {
        Self {
            layout_model: None,
            layout_target_size: 800,
            indra_model_dir: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct L2Config {
    /// Base URL of the VLM service (an OpenAI-compatible llama-server,
    /// typically launched by `docs2md-l2d`) — the L3 end of the cascade.
    /// When empty, the VLM leg is off: a weak or invalid L2 (PP-OCRv6)
    /// result keeps the local best-effort text with a note (plan G —
    /// no empty page).
    pub base_url: String,
    /// Model name passed in the chat-completion body (llama-server often
    /// serves a single model; leave empty to let it default).
    pub model: Option<String>,
    /// Prompt prefix sent before the page image.
    pub prompt: String,
    pub max_tokens: u32,
    pub timeout_secs: u64,
    /// Probe `{base_url}/health` at startup; if it fails, L2 is treated as
    /// unavailable (L1 fallback) instead of failing every page.
    pub health_check: bool,
    /// Max seconds to keep polling `/health` before giving up. llama-server
    /// answers 503 `{"error":{"message":"Loading model"}}` while the GGUF is
    /// still loading, so a single probe right after service start is too
    /// early; we retry within this budget instead.
    #[serde(default = "default_health_wait")]
    pub health_wait_secs: u64,
    /// Bearer token for an endpoint that requires authentication
    /// (`Authorization: Bearer <token>`); also settable per call with
    /// `--vlm-token`. Keep it in this file (chmod 600) or pass the flag —
    /// it is never logged and never echoed back on errors.
    #[serde(default)]
    pub token: Option<String>,
    /// A local reading below this many characters goes to the VLM (an empty
    /// page hits here; the mean-confidence-of-an-empty-page trap with it).
    #[serde(default = "default_l2_min_chars")]
    pub min_chars: usize,
    /// A local reading whose mean line confidence is below this goes to the VLM.
    #[serde(default = "default_l2_hard")]
    pub hard: f32,
}

fn default_l2_min_chars() -> usize {
    30
}

fn default_l2_hard() -> f32 {
    0.5
}

fn default_health_wait() -> u64 {
    30
}
impl Default for L2Config {
    fn default() -> Self {
        Self {
            base_url: String::new(),
            model: None,
            prompt: "OCR:".into(),
            max_tokens: 4096,
            timeout_secs: 120,
            health_check: true,
            health_wait_secs: default_health_wait(),
            token: None,
            min_chars: 30,
            hard: 0.5,
        }
    }
}

/// L2→L3 criteria (plan §2.2, decision F): a weak or invalid PP-OCRv6
/// (L2) result escalates the page to the L3 VLM. Operational parameters,
/// therefore configurable (Task 7 calibrates them on the L2 pages).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct L3Config {
    /// Kept for old configs: a reading below this many characters goes to the
    /// VLM. Prefer `[l2] min_chars` — L2 is the VLM now.
    pub min_chars: usize,
    /// Kept for old configs: a reading below this mean line confidence goes to
    /// the VLM. Prefer `[l2] hard`.
    pub hard: f32,
}
impl Default for L3Config {
    fn default() -> Self {
        Self {
            min_chars: 30,
            hard: 0.5,
        }
    }
}

/// L1→L2 serial metric chain thresholds (plan §2.1, calibrated on the
/// 623-page fixture corpus; operational parameters, therefore configurable
/// and not hardcoded). The chain is evaluated as the indra pipeline
/// advances — after det, after the script pre-pass, after rec, after
/// assemble — and the first hit stops the pipeline and escalates the page
/// to L2 (PP-OCRv6).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ChainConfig {
    /// [det] fewer line boxes than this => L2 (a near-image page; saves the
    /// whole recognition pass).
    pub det_min_lines: usize,
    /// [rec] mean line conf below this => L2 (unreliable reading; the former
    /// G3 `hard_conf`, now without the char-count precondition).
    pub rec_hard_conf: f32,
    /// [assemble] output characters below this => L2 (almost nothing read;
    /// the former G3 `min_chars`).
    pub min_chars: usize,
}
impl Default for ChainConfig {
    fn default() -> Self {
        Self {
            det_min_lines: 3,
            rec_hard_conf: 0.5,
            min_chars: 60,
        }
    }
}

/// RouteConfig's `parallel_threads` default: 8 (page-level parallelism).
///
/// Measured on the 415-page patent document (2026-12-09): 4 workers 87.6 s,
/// 8 workers 59.4 s (1.48x), 16 workers 56.8 s (diminishing). The default is
/// clamped by the page count, so single-page inputs stay one worker, and each
/// worker builds its own engine (memory scales with the worker count).
fn default_threads() -> usize {
    8
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RouteConfig {
    pub chain: ChainConfig,
    /// Number of page-level worker threads for the L1/L2 pass. `8` (the
    /// default) splits the pages across worker threads, each with its own L1
    /// engine and PDFium document (render is stateless, so this is safe);
    /// output is reassembled in page order, so the markdown is unaffected.
    /// `1` is the original serial loop (v0.3.0 behavior). Both the serde
    /// and `Default` impls must agree — see the unit test below.
    #[serde(default = "default_threads")]
    pub parallel_threads: usize,

}
impl Default for RouteConfig {
    fn default() -> Self {
        Self {
            chain: ChainConfig::default(),
            parallel_threads: 8,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OutputConfig {
    /// Emit an HTML comment marker before each page that needed OCR.
    pub page_markers: bool,
    /// Write a provenance/quality summary to stderr at the end.
    pub summary: bool,
}
impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            page_markers: true,
            summary: true,
        }
    }
}

impl Config {
    /// Load from a TOML file; a missing file yields the all-default config.
    pub fn load(path: &std::path::Path) -> Result<Self, ConfigError> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw =
            std::fs::read_to_string(path).map_err(|e| ConfigError::Read(path.to_path_buf(), e))?;
        let cfg: Config =
            toml::from_str(&raw).map_err(|e| ConfigError::Parse(path.to_path_buf(), e))?;
        Ok(cfg)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("cannot read config {0}: {1}")]
    Read(std::path::PathBuf, #[source] std::io::Error),
    #[error("cannot parse config {0}: {1}")]
    Parse(std::path::PathBuf, #[source] toml::de::Error),
}

#[cfg(test)]
mod tests {
    use super::*;

    // The hand-written `Default for RouteConfig` and the serde per-field
    // defaults must agree: `Config::load` on a missing file goes through
    // the former, parsing a toml that omits a field through the latter.
    // (C4 pinned coverage_gate + cov_theta; 0.3.3 P0 extends the pin to
    // every field — a missing per-field `#[serde(default = ...)]` or a
    // drift in either impl now fails the build, e.g. the parallel_threads
    // 1-vs-4 divergence.)
    #[test]
    fn route_defaults_agree_serde_and_default() {
        let d = RouteConfig::default();
        let s: RouteConfig = toml::from_str("").unwrap();
        assert_eq!(d, s, "RouteConfig: Default impl must equal serde defaults");
        assert_eq!(d.parallel_threads, 8, "parallel_threads 8 (2026-12-09 L5)");
        // The routing/quality switches are constants now (src/tuning.rs), so
        // they cannot drift between the two impls: only real knobs live here.
    }

    // L2 is the VLM now: its gate criteria live in [l2] (min_chars / hard),
    // and an old config's [l3] section is still accepted as a deprecated
    // alias (an Option, absent by default — a bare `[l3]` no longer forces
    // the VLM gate's values onto every config).
    // Every field must be defaulted, both by the `Default` impls and by the
    // serde per-field defaults: `Config::load` on a missing file returns
    // `Config::default`, and an empty file must parse to exactly the same
    // value — otherwise "runs with no config" and "runs with an empty config"
    // would differ. This is the test that keeps the tool config-free.
    #[test]
    fn an_empty_config_equals_the_default() {
        let d = Config::default();
        let s: Config = toml::from_str("").expect("empty toml parses");
        assert_eq!(d.l0, s.l0, "[l0]");
        assert_eq!(d.l1, s.l1, "[l1]");
        assert_eq!(d.l2, s.l2, "[l2]");
        assert_eq!(d.route, s.route, "[route]");
        assert_eq!(d.output, s.output, "[output]");
        assert!(d.l3.is_none() && s.l3.is_none(), "[l3] absent by default");
        // And the file-less path is the same value.
        let missing = std::path::Path::new("/nonexistent/docs2md-none.toml");
        let from_file = Config::load(missing).expect("missing file = defaults");
        assert_eq!(from_file.l2, d.l2);
        assert_eq!(from_file.route.parallel_threads, d.route.parallel_threads);
    }

    #[test]
    fn l2_gate_defaults_and_deprecated_l3_alias() {
        let cfg: Config = toml::from_str("").unwrap();
        assert_eq!(cfg.l2.min_chars, 30, "[l2] min_chars defaults to 30");
        assert!((cfg.l2.hard - 0.5).abs() < f32::EPSILON, "[l2] hard 0.5");
        assert!(cfg.l3.is_none(), "[l3] is absent unless the file has it");
        assert!(
            crate::tuning::SCANS_TO_VLM,
            "scans_to_vlm is a frozen constant, on (2026-12-13)"
        );

        // A config that still carries [l3] keeps parsing, and its values are
        // what `Engine::vlm_thresholds` reads (they override [l2]'s).
        let old: Config = toml::from_str("[l3]\nmin_chars = 40\nhard = 0.6\n").unwrap();
        let l3 = old.l3.expect("[l3] parsed");
        assert_eq!(l3.min_chars, 40);
        assert!((l3.hard - 0.6).abs() < f32::EPSILON);

        // `[route] scans_to_l2` is gone: a config that still sets it must fail
        // loudly rather than silently route scans to a local engine that no
        // longer exists in the cascade.
        assert!(toml::from_str::<Config>("[route]\nscans_to_l2 = true\n").is_err());
    }
}
