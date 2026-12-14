//! docs2md CLI.
//!
//! ```text
//! docs2md [options] <input> [output.md]
//!
//! options:
//!   -c, --config <path>   config file (default: $DOCS2MD_CONFIG or ./docs2md.toml)
//!   -o, --out <path>      output markdown (default: <input>.md)
//!       --pages 1,5,9     process only these 1-based pages (PDF only)
//!       --no-markers      omit the per-page <!-- page:N --> markers
//!       --blocks <path>   also write structured layout blocks as JSON
//!   -V, --version         print version
//! ```

use std::path::{Path, PathBuf};

const VERSION: &str = env!("CARGO_PKG_VERSION");

struct Args {
    config: Option<PathBuf>,
    /// Where the Markdown goes. `None` = stdout (the pipe-friendly default,
    /// the same shape `anydoc` has): `docs2md in.docx | pbcopy`.
    out: Option<String>,
    pages: Option<Vec<u32>>,
    no_markers: bool,
    blocks: Option<PathBuf>,
    models_dir: Option<PathBuf>,
    /// `--vlm-url`: the L2 VLM endpoint, overriding `[l2] base_url`.
    vlm_url: Option<String>,
    /// `--vlm-token`: bearer token for an endpoint that requires auth,
    /// overriding `[l2] token`.
    vlm_token: Option<String>,
    input: PathBuf,
}

fn parse_args() -> Result<Args, String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args {
        config: None,
        out: None,
        pages: None,
        no_markers: false,
        blocks: None,
        models_dir: None,
        vlm_url: None,
        vlm_token: None,
        input: PathBuf::new(),
    };
    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "-V" | "--version" => {
                println!("docs2md {VERSION}");
                std::process::exit(0);
            }
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            "-c" | "--config" => {
                a.config = Some(PathBuf::from(val(&raw, &mut i, "-c/--config")?));
            }
            "-o" | "--out" => {
                a.out = Some(val(&raw, &mut i, "-o/--out")?);
            }
            "--pages" => {
                let v = val(&raw, &mut i, "--pages")?;
                a.pages = Some(parse_pages(&v)?);
            }
            "--no-markers" => {
                a.no_markers = true;
            }
            "--models-dir" => {
                a.models_dir = Some(PathBuf::from(val(&raw, &mut i, "--models-dir")?));
            }
            "--blocks" => {
                let v = val(&raw, &mut i, "--blocks")?;
                a.blocks = Some(PathBuf::from(v));
            }
            "--vlm-url" => {
                a.vlm_url = Some(val(&raw, &mut i, "--vlm-url")?);
            }
            "--vlm-token" => {
                a.vlm_token = Some(val(&raw, &mut i, "--vlm-token")?);
            }
            other => {
                if a.input.as_os_str().is_empty() {
                    a.input = PathBuf::from(other);
                } else {
                    a.out = Some(other.to_string());
                }
            }
        }
        i += 1;
    }
    if a.input.as_os_str().is_empty() {
        return Err("missing input (usage: docs2md [options] <input> [output.md])".into());
    }
    Ok(a)
}
fn val(raw: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    raw.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_pages(s: &str) -> Result<Vec<u32>, String> {
    s.split(',')
        .map(|p| {
            p.trim()
                .parse::<u32>()
                .map_err(|e| format!("bad page '{p}': {e}"))
        })
        .collect()
}

fn print_help() {
    println!("docs2md {VERSION} — documents → Markdown (L0 native / L1 Indra / L2 VLM)");
    println!();
    println!("Usage: docs2md [options] <input> [output.md]");
    println!();
    println!("Input: PDF (L0 native text → L1 Indra → L2 VLM), or Word (doc/docx),");
    println!("       PowerPoint (ppt/pptx), Excel (xls/xlsx/xlsb), OpenDocument");
    println!("       (odt/odp/ods), RTF, EPUB, CSV — those convert in L0 via anydoc.");
    println!();
    println!("Output: Markdown on stdout, unless -o/--out (or the second positional)");
    println!("        names a file. Logs and progress always go to stderr.");
    println!();
    println!("Options:");
    println!("  -c, --config <path>   config file (default: $DOCS2MD_CONFIG or ./docs2md.toml)");
    println!("  -o, --out <path>      write the markdown to <path> instead of stdout");
    println!("      --vlm-url <url>  L2 VLM endpoint (overrides [l2] base_url)");
    println!("      --vlm-token <t>  bearer token, if the endpoint needs auth ([l2] token)");
    println!("      --pages 1,5,9     process only these 1-based pages (PDF only)");
    println!("      --no-markers      omit per-page <!-- page:N --> markers");
    println!("      --blocks <path>   also write structured layout blocks as JSON");
    println!("      --models-dir <d>  load the weights from <d> instead of the binary");
    println!("  -V, --version         print version");
    println!("  -h, --help            print this help");
}

fn main() {
    // rten's pool defaults to the physical core count, idling the SMT
    // siblings. Default it to the logical core count instead; an explicit
    // RTEN_NUM_THREADS always wins (we only set it when unset, and rten
    // reads it lazily at first inference).
    if std::env::var_os("RTEN_NUM_THREADS").is_none() {
        if let Ok(n) = std::thread::available_parallelism() {
            std::env::set_var("RTEN_NUM_THREADS", n.get().to_string());
        }
    }

    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    let config_path = docs2md::resolve_config_path(args.config.as_ref());
    let mut cfg = match docs2md::config::Config::load(&config_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    if args.no_markers {
        cfg.output.page_markers = false;
    }
    // --models-dir: load the weights from disk instead of the embedded blobs
    // (the packaged layout). The directory holds `indra/`, unless the config
    // already names the model directory itself.
    if let Some(dir) = &args.models_dir {
        if cfg.l1.indra_model_dir.is_none() {
            cfg.l1.indra_model_dir = Some(dir.join("indra"));
        }
    }
    // --vlm-url: the L2 VLM endpoint, so a caller (an agent, a shell
    // one-liner) can point at a service without writing a config file. The
    // model name stays the service's business (`[l2] model` is for a
    // llama-server that serves several GGUFs; the endpoint is all a caller
    // should have to know).
    if let Some(url) = &args.vlm_url {
        cfg.l2.base_url = url.clone();
    }
    if let Some(token) = &args.vlm_token {
        cfg.l2.token = Some(token.clone());
    }
    if !config_path.as_os_str().is_empty() && config_path.exists() {
        eprintln!("[config] {}", config_path.display());
    }

    let bytes = match std::fs::read(&args.input) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: cannot read {}: {e}", args.input.display());
            std::process::exit(1);
        }
    };

    let mut engine = match docs2md::Engine::new(cfg) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    // D: an explicit --blocks also requests the optional L0 layout relabel
    // (a no-op unless [l1].layout_model points at a model that loads).
    if args.blocks.is_some() {
        engine.set_blocks_requested(true);
    }

    let result = match engine.convert_any(&bytes, Some(&args.input), args.pages.as_deref()) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };

    // Default: the Markdown goes to stdout, so `docs2md file.docx | pbcopy`
    // and `docs2md file.pdf | head` work the way every other converter does.
    // `-o/--out <path>` (or the legacy second positional) writes a file.
    match &args.out {
        None => {
            print!("{}", result.markdown);
            use std::io::Write;
            let _ = std::io::stdout().flush();
        }
        Some(out_path) => {
            if let Some(parent) = Path::new(out_path).parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(parent);
                }
            }
            if let Err(e) = std::fs::write(out_path, &result.markdown) {
                eprintln!("error: cannot write {out_path}: {e}");
                std::process::exit(1);
            }
        }
    }

    // --blocks <path>: structured layout blocks (the E1/E2 output surface),
    // one JSON object per page. Shape: {"page": N, "tier": "...", "blocks":
    // [{"label": "text|heading|table|...", "bbox": [x0,y0,x1,y1], "text":
    // "..."}]} — bbox normalized to [0,1] y-down, the same coordinate space
    // the layout judge consumes. L2-vlm pages carry an empty block list.
    if let Some(blocks_path) = &args.blocks {
        let pages_json: Vec<serde_json::Value> = result
            .pages
            .iter()
            .map(|p| {
                serde_json::json!({
                    "page": p.page,
                    "tier": p.tier,
                    "blocks": p.blocks.iter().map(|b| {
                        serde_json::json!({
                            "label": b.label,
                            "bbox": b.bbox,
                            "text": b.text,
                        })
                    }).collect::<Vec<_>>(),
                })
            })
            .collect();
        let doc = serde_json::json!({
            "input": args.input.display().to_string(),
            "pages": pages_json,
        });
        if let Some(parent) = blocks_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        match std::fs::write(blocks_path, serde_json::to_string_pretty(&doc).unwrap()) {
            Ok(()) => eprintln!(
                "[blocks] {} ({} pages)",
                blocks_path.display(),
                result.pages.len()
            ),
            Err(e) => {
                eprintln!("error: cannot write {}: {e}", blocks_path.display());
                std::process::exit(1);
            }
        }
    }

    match &args.out {
        Some(path) => eprintln!(
            "[done] {} → {} ({} pages)",
            args.input.display(),
            path,
            result.pages.len()
        ),
        None => eprintln!(
            "[done] {} → stdout ({} pages)",
            args.input.display(),
            result.pages.len()
        ),
    }
    if result.pages.iter().any(|p| p.note.is_some()) {
        let flagged: Vec<String> = result
            .pages
            .iter()
            .filter(|p| p.note.is_some())
            .map(|p| format!("p{} [{}]", p.page, p.tier))
            .collect();
        eprintln!(
            "[warn] {} page(s) need a higher-tier OCR model (L2 unavailable): {}",
            flagged.len(),
            flagged.join(", ")
        );
    }
}
