# docs2md

**English** | [简体中文](README.zh-CN.md)

## 1. Overview

`docs2md` converts a document into GitHub-Flavored Markdown with one
self-contained Rust binary. A PDF is read page by page at the cheapest tier that
can actually read it — native text layer (L0, no models), an embedded OCR
pipeline (L1, Indra OCR 1.2.0 on `rten`), or an optional external VLM (L2) —
while Word, PowerPoint, Excel, OpenDocument, RTF, EPUB and CSV go through a
direct container parser. The goal: structure-preserving Markdown close to the
best dedicated engine on each class, with no Python, no ONNX Runtime and no
service to deploy, at a cost that stays predictable — L0 pages ~0.05–0.08 s and
~21 MB RSS, and no page is ever silently dropped.

## 2. Pipeline

```
bytes ──► document type (content first, name only for signature-less CSV)
          │
          ├─ Word / PowerPoint / Excel / ODF / RTF / EPUB / CSV
          │     └─ anydoc front end (vendored, pure Rust) ──► Markdown
          │
          └─ PDF ──► usable text layer?
                     ├─ yes ──► L0  pdf-inspector in-process, zero models
                     │            (structural gates reroute: coverage,
                     │             borderless table, formula layer, multi-col)
                     └─ no / rerouted ──► PDFium render (200 dpi)
                            ├─ L2 VLM (only if an endpoint is configured)
                            └─ L1  embedded Indra OCR 1.2.0 on rten:
                                   det → script → rec → order → blocks
                                   → tables → math → GFM
```

`docs2md` is composed of three readers behind one per-page router: the
pdf-inspector crate for L0 text extraction, the vendored anydoc crate for
non-PDF containers, and the ported Indra 1.2.0 pipeline for L1 (all 29 weights
embedded in the binary, 110 MiB; `--features` can build thin: 16 MB binary +
`models/`). L2 is a plain OpenAI-compatible HTTP call (`--vlm-url` /
`--vlm-token`), inert when unset. No Python and no ONNX Runtime anywhere.
Configuration is 21 optional keys (`config.example.toml`); quality trade-offs
are compiled constants with their measurements (`src/tuning.rs`).

Dependency surface compared with the projects it builds on:

| | **docs2md** | **anydoc 0.2.5** | **pdf-inspector 1.27** | **Indra OCR 1.2.0** |
|---|---|---|---|---|
| artifact | Rust binary (126.4 MiB, weights embedded) | Rust crate + Node/Python/WASM bindings | Rust crate/CLI + Python/Node/WASM bindings | Python package + CLI |
| runtime | `libpdfium` only (and only for PDF rendering) | none beyond the Rust std/crates (zip, quick-xml, cfb, csv, flate2, encoding_rs) | pure extraction by default; optional OCR needs PDFium + ONNX Runtime | Python 3.11, onnxruntime, numpy, opencv-headless, pypdfium2, huggingface_hub |
| models | Indra 1.2.0, 29 files / 110 MiB, embedded or `models/` | none | none by default; optional OCR downloads models | downloaded from HuggingFace on first use |
| formats | PDF (L0/L1/L2) + Office/ODF/RTF/EPUB/CSV via anydoc | doc/docx/odt/rtf/epub/slides/sheets/csv (PDF front end removed in our vendored copy) | PDF | PDF / images |
| network | none unless a VLM is configured | none | none unless optional OCR model download | model download on first use |

So: anydoc carries no models, pdf-inspector's default path carries no models
(OCR is opt-in and brings its own PDFium + ONNX Runtime), and Indra OCR is a
Python stack with ONNX Runtime and five runtime dependencies. docs2md is the
only one of the four that ships text extraction, container parsing and OCR in a
single executable, at the cost of embedding the weights and needing `libpdfium`
for the PDF render path.

## 3. Benchmarks

### 3.1 Quality

**vs pdf-inspector 1.27** — `opendataloader-bench`, 200 PDFs, its own evaluator
(0–1, higher is better):

| Metric | docs2md 0.4.1 | pdf-inspector 1.27 |
|---|---:|---:|
| **Overall** | **0.8827** | 0.8750 |
| Reading order (NID) | **0.9262** | 0.9150 |
| Tables (TEDS) | 0.8107 | **0.8140** |
| Headings (MHS) | **0.7929** | 0.7880 |

Overall and reading order lead; tables and headings are within 0.3–0.5 points.
The table gap is structural: 3 of the 42 table documents have no text layer at
all (TEDS 0.000) — a class only a VLM can read.

**vs Indra OCR 1.2.0** — Full OmniParseBench (2,937 pages, 16,288 tests,
`omni-parse-bench` 1.7.0, dataset commit `d70182b9`, `opb grade`, headers and
footers kept, 200 dpi):

| Version and settings | Headline | Text | Tables | Layout |
|---|---:|---:|---:|---:|
| **docs2md 0.4.1** | **73.4** | **63.7** | 66.6 | 89.7 |
| Indra OCR 1.2.0, math enabled (published) | 78.9 | 68.0 | **75.9** | **92.7** |
| Indra OCR 1.2.0, `--no-math` (published) | 71.6 | 45.7 | 76.0 | 93.0 |

Against `--no-math`: **+1.8 headline** (text +18.0, tables −9.4, layout −3.3).
Against math-enabled: **−5.5** (tables −9.3, text −4.3, layout −3.0). Native
Indra 1.2.0 run locally over the same 2,937 pages with `--math
--keep-furniture` reproduces the published text/tables scores: **67.96 /
75.86** vs 68.0 / 75.9. The remaining gap to upstream is concentrated in
tables (`tables_derived` multi-row headers; the header band is shown not to be
a port difference) and the conservative formula reader (0.9 confidence floor +
accept head); the full line-by-line audit and per-suite attribution is
[`docs/port-vs-upstream.md`](docs/port-vs-upstream.md).

### 3.2 Performance

Same machine (x86_64, 64 cores), release builds. "Per page" is wall time per
page/document; "Peak RSS" is the process maximum resident set size.

| | Per page | Peak RSS |
|---|---:|---:|
| **docs2md** — L0 text page (1-page PDF, cold process) | **0.05–0.08 s** | **21 MB** |
| **docs2md** — L1 OCR page (scan, cold process) | **1.4–2.6 s** | **0.43–0.51 GB** |
| **docs2md** — 200 ODL docs, sequential | 0.77 s/doc | median 21 MB / p90 0.51 GB / max 0.96 GB |
| **pdf-inspector 1.27** — 200 ODL docs in one process | **0.019 s/doc** (3.86 s total) | 37 MB cold single doc / 173 MB over 200 docs |
| **Indra OCR 1.2.0** — 10 OPB pages, 1 core, models loaded | 0.93 s/page (single cold page: 4.8 s) | 898 MB (cold single page: 670 MB) |

Methodology and other measurements:

* **pdf-inspector 1.27** measured via `pdf_inspector.extract_pages_markdown_bytes`
  and `process_pdf_bytes` (pure extraction, in-process Python loop, no OCR).
  Their published speed is 0.470 s/page on an Apple M4 Pro used by their own
  harness; on this machine the pure extraction path is much faster.
* **Indra OCR 1.2.0** measured with `indra-ocr --dpi 200 --math` on OPB pages;
  the full 2,937-page corpus at 16 cores runs in **3 min 50 s** (0.078 s/page
  wall). Single-page cold runs pay model load (~4.8 s, 670 MB).
* **docs2md** full OmniParseBench corpus: **37 min** at 8 documents in flight ⇒
  0.76 s/page wall. Parallel page workers (`[route] parallel_threads`, default
  8) scale throughput at a memory cost: on a 20-page mixed document, 1 worker =
  1.07 GB / 20.3 s, 4 = 2.44 GB / 13.0 s, 8 = 3.06 GB / 11.5 s.
* Non-PDF formats (docx/xlsx/pptx/epub/csv) convert in **1–6 ms/file** at
  22 MB RSS.

## 4. Install and use

```sh
# one binary, weights embedded (Rust build, no Python)
cargo build --release
# → target/release/docs2md

# Markdown on stdout, logs on stderr (pipe-friendly)
docs2md report.pdf > report.md
docs2md contract.docx -o contract.md
docs2md scan.pdf --vlm-url http://127.0.0.1:8080 --vlm-token "$VLM_TOKEN"
```

```sh
scripts/package.sh                  # host archive: binary + libpdfium + docs2md.toml
scripts/package.sh --thin           # 16 MB binary + models/ directory
scripts/package.sh --platform linux-arm64 --target aarch64-unknown-linux-gnu
```

Things to know:

* **`libpdfium` is the only runtime library** (PDFium is dlopen-only and cannot
  be linked statically). The loader searches `$PDFIUM_LIB_PATH`, then the
  binary's own directory (the packaged layout — nothing to set), then
  `./target/pdfium/<slug>/{lib,bin}`, then the system loader. Non-PDF inputs
  and the L0 text path need no PDFium at all. Per-OS layouts:
  [`docs/deployment-paths.md`](docs/deployment-paths.md).
* **No configuration is required.** `docs2md file` runs the default pipeline
  (native text → embedded OCR; a unit test pins that an empty config equals the
  default). `config.example.toml` documents the 21 keys; unknown keys are a
  hard error; `--config` / `$DOCS2MD_CONFIG` / `./docs2md.toml` are the lookup
  order.
* **VLM tier is opt-in.** `--vlm-url` or `[l2] base_url` enables L2 for pages
  with no text layer, chains that stopped early, or weak readings; with neither
  set, L2 is inert and such pages keep their local output with an annotation.
* **Other useful flags:** `--pages 1,5,9`, `--no-markers`, `--blocks out.json`,
  `--models-dir <dir>`, `-o/--out`. Exit code 0 on success, 1 on conversion
  failure, 2 on bad invocation. Full contract for agents: [`SKILL.md`](SKILL.md).
* **Tests / benchmarks:** `cargo test --lib` (146), `cargo test --test formats`
  (10), `cargo test --test cli-blocks` (3), `scripts/opb48_eval.sh` (gate),
  `scripts/bench_opendataloader.sh`, `scripts/bench_opb_full.sh`.

## 5. Related projects

* [anydoc](https://github.com/firecrawl/anydoc) — Firecrawl's Rust converter for
  Word/PowerPoint/Excel/ODF/RTF/EPUB/CSV to GFM; vendored here as the
  multi-format front end (MIT).
* [pdf-inspector](https://github.com/firecrawl/pdf-inspector) — Rust PDF
  classification and text extraction; the L0 reader, linked as a crate.
* [Indra OCR](https://github.com/datalab-to/indra) — Python OCR pipeline
  (ONNX Runtime) with the v1.2.0 weights; the reference for the L1 port.
* [rten](https://github.com/robertknight/rten) — pure-Rust ONNX inference
  runtime used by L1.
* [opendataloader-bench](https://github.com/opendataloader-project/opendataloader-bench)
  — the 200-PDF structure benchmark used against pdf-inspector.
* [OmniParseBench](https://github.com/datalab-to/omni_parse_bench) — the 2,937-page
  / 16,288-test benchmark used against Indra OCR.

## License

MIT for the project. Vendored components keep their own licenses:
`crates/ocr/` (rusto-rs, MIT), `vendor/anydoc` (MIT), `vendor/rten`
(MIT/Apache-2.0). Model weights follow their respective licenses (see
`assets/models/indra/SOURCE.md`).
