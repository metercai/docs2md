# docs2md

[English](README.md) | **简体中文**

## 1. 概述

`docs2md` 用一个自包含的 Rust 二进制把文档转换成 GitHub 风格的 Markdown。PDF 按页选择能读懂该页的最便宜的一层：原生文本层（L0，零模型）、内嵌 OCR 管线（L1，基于 `rten` 的 Indra OCR 1.2.0），或可选的外部 VLM（L2）；Word、PowerPoint、Excel、OpenDocument、RTF、EPUB 和 CSV 则直接走容器解析器。目标是：在每个类别上都拿到接近最强专用引擎的结构化 Markdown，同时不需要 Python、不需要 ONNX Runtime、不需要部署服务，成本可预期——L0 页面约 0.05–0.08 秒、约 21 MB RSS，且任何页面都不会被悄悄丢掉。

## 2. 管线

```
字节流 ──► 判断文档类型（内容优先；只有无签名的 CSV 才看文件名）
          │
          ├─ Word / PowerPoint / Excel / ODF / RTF / EPUB / CSV
          │     └─ anydoc 前端（vendored，纯 Rust） ──► Markdown
          │
          └─ PDF ──► 有可用文本层吗？
                     ├─ 有 ──► L0 进程内 pdf-inspector，零模型
                     │          （结构门会把页改道：文本层覆盖不足、
                     │            无框线表、带公式的文本层、多栏）
                     └─ 没有 / 被改道 ──► PDFium 渲染（200 dpi）
                            ├─ L2 VLM（只有配置了端点才生效）
                            └─ L1 基于 rten 的内嵌 Indra OCR 1.2.0：
                                   det → script → rec → order → blocks
                                   → tables → math → GFM 表格
```

`docs2md` 由三个读取器组成，统一挂在逐页路由之下：L0 文本抽取用 pdf-inspector crate，非 PDF 容器用 vendored 的 anydoc crate，L1 用移植的 Indra 1.2.0 管线（29 个权重全部内嵌在二进制里，共 110 MiB；`--features` 可构建瘦身版：16 MB 二进制 + `models/`）。L2 就是一次 OpenAI 兼容的 HTTP 调用（`--vlm-url` / `--vlm-token`），未配置时不生效。整个项目没有 Python，也没有 ONNX Runtime。配置共 21 个可选键（`config.example.toml`）；质量取舍是编译期常量，连同测量依据一起记录在 `src/tuning.rs`。

与它所依赖的项目对比依赖面：

| | **docs2md** | **anydoc 0.2.5** | **pdf-inspector 1.27** | **Indra OCR 1.2.0** |
|---|---|---|---|---|
| 产物形态 | Rust 二进制（126.4 MiB，权重内嵌） | Rust crate + Node/Python/WASM 绑定 | Rust crate/CLI + Python/Node/WASM 绑定 | Python 包 + CLI |
| 运行时依赖 | 只需 `libpdfium`（且只有 PDF 渲染用） | 除 Rust 标准库/crate 外无（zip、quick-xml、cfb、csv、flate2、encoding_rs） | 默认纯抽取；可选 OCR 需要 PDFium + ONNX Runtime | Python 3.11、onnxruntime、numpy、opencv-headless、pypdfium2、huggingface_hub |
| 模型 | Indra 1.2.0，29 个文件 / 110 MiB，内嵌或 `models/` | 无 | 默认无；可选 OCR 时下载模型 | 首次使用时从 HuggingFace 下载 |
| 格式 | PDF（L0/L1/L2）+ 经 anydoc 支持 Office/ODF/RTF/EPUB/CSV | doc/docx/odt/rtf/epub/slides/sheets/csv（我们 vendored 的副本去掉了 PDF 前端） | PDF | PDF / 图片 |
| 网络 | 只有配置了 VLM 才会联网 | 无 | 无（除非可选 OCR 下载模型） | 首次使用时下载模型 |

所以：anydoc 不带模型，pdf-inspector 默认路径不带模型（OCR 需显式开启并自带 PDFium + ONNX Runtime），Indra OCR 是带 ONNX Runtime 和五个运行时依赖的 Python 栈。四个项目中只有 docs2md 把文本抽取、容器解析和 OCR 放进同一个可执行文件，代价是内嵌权重，以及 PDF 渲染路径需要 `libpdfium`。

## 3. 基准测试

### 3.1 质量

**对比 pdf-inspector 1.27** —— `opendataloader-bench`，200 篇 PDF，用它自己的评测器（0–1，越大越好）：

| 指标 | docs2md 0.4.1 | pdf-inspector 1.27 |
|---|---:|---:|
| **Overall** | **0.8827** | 0.8750 |
| 阅读顺序（NID） | **0.9262** | 0.9150 |
| 表格（TEDS） | 0.8107 | **0.8140** |
| 标题（MHS） | **0.7929** | 0.7880 |

综合与阅读顺序领先；表格和标题在 0.3–0.5 分以内。表格差距是结构性的：42 篇表格文档中有 3 篇完全没有文本层（TEDS 0.000），这类页面只有 VLM 能读。

**对比 Indra OCR 1.2.0** —— 全量 OmniParseBench（2,937 页、16,288 条测试，`omni-parse-bench` 1.7.0，数据集 commit `d70182b9`，`opb grade`，保留页眉页脚，200 dpi）：

| 版本与设置 | 总分 | 文本 | 表格 | 版面 |
|---|---:|---:|---:|---:|
| **docs2md 0.4.1** | **73.4** | **63.7** | 66.6 | 89.7 |
| Indra OCR 1.2.0，开启数学（官方公布） | 78.9 | 68.0 | **75.9** | **92.7** |
| Indra OCR 1.2.0，`--no-math`（官方公布） | 71.6 | 45.7 | 76.0 | 93.0 |

对比 `--no-math`：总分 **+1.8**（文本 +18.0，表格 −9.4，版面 −3.3）。
对比开启数学版：**−5.5**（表格 −9.3，文本 −4.3，版面 −3.0）。在本机用原生 Indra 1.2.0 对同一批 2,937 页运行 `--math --keep-furniture`，复现了官方文本/表格分数：**67.96 / 75.86**，对应 68.0 / 75.9。与上游的剩余差距集中在表格（`tables_derived` 的多行表头；已证明表头带不是移植差异）和保守的公式读取器（0.9 置信度下限 + accept head）；逐行审计与分套件归因见 [`docs/port-vs-upstream.md`](docs/port-vs-upstream.md)。

### 3.2 性能

同一台机器（x86_64，64 核），release 构建。“Per page”为每页/每文档的实际耗时，“Peak RSS”为进程峰值常驻内存。

| | Per page | Peak RSS |
|---|---:|---:|
| **docs2md** —— L0 文本页（单页 PDF，冷进程） | **0.05–0.08 s** | **21 MB** |
| **docs2md** —— L1 OCR 页（扫描页，冷进程） | **1.4–2.6 s** | **0.43–0.51 GB** |
| **docs2md** —— 200 篇 ODL 文档，顺序处理 | 0.77 s/doc | 中位 21 MB / p90 0.51 GB / 最大 0.96 GB |
| **pdf-inspector 1.27** —— 单进程处理 200 篇 ODL 文档 | **0.019 s/doc**（共 3.86 s） | 单文档冷启动 37 MB / 200 篇 173 MB |
| **Indra OCR 1.2.0** —— 10 页 OPB，单核，模型已加载 | 0.93 s/page（单页冷启动：4.8 s） | 898 MB（单页冷启动：670 MB） |

方法与其它测量：

* **pdf-inspector 1.27** 通过 `pdf_inspector.extract_pages_markdown_bytes` 与 `process_pdf_bytes` 实测（纯抽取，Python 进程内循环，不用 OCR）。其官方公布速度为 Apple M4 Pro 上自家 harness 的 0.470 s/page；在本机上纯抽取路径快得多。
* **Indra OCR 1.2.0** 用 `indra-ocr --dpi 200 --math` 在 OPB 页面上实测；全量 2,937 页在 16 核下耗时 **3 分 50 秒**（0.078 s/page wall）。单页冷启动需要加载模型（约 4.8 s、670 MB）。
* **docs2md** 全量 OmniParseBench：8 个文档并发时 **37 分钟**，即 0.76 s/page wall。并行页 worker（`[route] parallel_threads`，默认 8）以内存换吞吐：在 20 页混合文档上，1 个 worker = 1.07 GB / 20.3 s，4 个 = 2.44 GB / 13.0 s，8 个 = 3.06 GB / 11.5 s。
* 非 PDF 格式（docx/xlsx/pptx/epub/csv）转换耗时 **1–6 ms/文件**，RSS 22 MB。

## 4. 安装与使用

```sh
# 单个二进制，权重内嵌（Rust 构建，无 Python）
cargo build --release
# → target/release/docs2md

# Markdown 输出到 stdout，日志输出到 stderr（对管道友好）
docs2md report.pdf > report.md
docs2md contract.docx -o contract.md
docs2md scan.pdf --vlm-url http://127.0.0.1:8080 --vlm-token "$VLM_TOKEN"
```

```sh
scripts/package.sh                  # 本机包：二进制 + libpdfium + docs2md.toml
scripts/package.sh --thin           # 16 MB 二进制 + models/ 目录
scripts/package.sh --platform linux-arm64 --target aarch64-unknown-linux-gnu
```

注意事项：

* **`libpdfium` 是唯一的运行时库**（PDFium 只支持 dlopen，无法静态链接）。加载器按以下顺序查找：`$PDFIUM_LIB_PATH` → 可执行文件所在目录（打包布局，无需任何设置） → `./target/pdfium/<slug>/{lib,bin}` → 系统加载器。非 PDF 输入和 L0 文本路径完全不需要 PDFium。各系统的目录布局见 [`docs/deployment-paths.md`](docs/deployment-paths.md)。
* **不需要任何配置。** `docs2md file` 就跑默认管线（原生文本 → 内嵌 OCR；有单测保证空配置等于默认配置）。`config.example.toml` 记录了 21 个键；未知键直接报错；查找顺序为 `--config` / `$DOCS2MD_CONFIG` / `./docs2md.toml`。
* **VLM 层是可选的。** `--vlm-url` 或 `[l2] base_url` 会为没有文本层的页面、提前中止的链式读数或低质量读数启用 L2；两者都没设置时 L2 不生效，这些页面保留本地输出并附上注释。
* **其它常用参数：** `--pages 1,5,9`、`--no-markers`、`--blocks out.json`、`--models-dir <dir>`、`-o/--out`。退出码：0 成功，1 转换失败，2 参数错误。面向 agent 的完整契约见 [`SKILL.md`](SKILL.md)。
* **测试 / 基准：** `cargo test --lib`（146）、`cargo test --test formats`（10）、`cargo test --test cli-blocks`（3）、`scripts/opb48_eval.sh`（门禁）、`scripts/bench_opendataloader.sh`、`scripts/bench_opb_full.sh`。

## 5. 相关项目

* [anydoc](https://github.com/firecrawl/anydoc) —— Firecrawl 的 Rust 转换器，把 Word/PowerPoint/Excel/ODF/RTF/EPUB/CSV 转成 GFM；本项目将其 vendored 作为多格式前端（MIT）。
* [pdf-inspector](https://github.com/firecrawl/pdf-inspector) —— Rust 实现的 PDF 分类与文本抽取，作为 L0 读取器以 crate 方式引入。
* [Indra OCR](https://github.com/datalab-to/indra) —— Python OCR 管线（ONNX Runtime）及其 v1.2.0 权重，是 L1 移植的参照。
* [rten](https://github.com/robertknight/rten) —— L1 使用的纯 Rust ONNX 推理运行时。
* [opendataloader-bench](https://github.com/opendataloader-project/opendataloader-bench) —— 用于对比 pdf-inspector 的 200 篇 PDF 结构基准。
* [OmniParseBench](https://github.com/datalab-to/omni_parse_bench) —— 用于对比 Indra OCR 的 2,937 页 / 16,288 条测试基准。

## License

项目采用 MIT 许可证。vendored 组件保留各自许可证：`crates/ocr/`（rusto-rs，MIT）、`vendor/anydoc`（MIT）、`vendor/rten`（MIT/Apache-2.0）。模型权重遵循各自许可证（见 `assets/models/indra/SOURCE.md`）。
