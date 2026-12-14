# 发布产物与嵌入契约

> 版本：docs2md v0.4.1 · 目标：**同一份代码既可作 CLI 二进制直接跑，也可作为 lib 嵌进宿主应用**；
> 部署只需关心两件事——PDFium 动态库、模型目录（见 `deployment-paths.md`）。

---

## 1. 发布产物矩阵

| 产物 | 平台 | 形态 | 体积（实测） | 谁需要 |
|---|---|---|---|---|
| `docs2md-<ver>-<slug>/` + `.tar.gz`\*（**默认**） | linux-x64 / linux-arm64 / mac-x64 / mac-arm64 / win-x64 / win-arm64 | **打包发行（权重内嵌）**：`docs2md[.exe]` + `libpdfium.so|.dylib|pdfium.dll` + `docs2md.toml` + `README.md` | 目录 134 MB、tar.gz 114 MB（二进制 127 MiB + 库 7.7 MB） | 直接运行：解包即用，无需环境变量 |
| `docs2md-<ver>-<slug>/` + `.tar.gz`（`--thin`） | 同上 | 权重外置：`docs2md[.exe]` + 库 + `models/indra/` + `docs2md.toml` | 目录 134 MB（二进制 16 MB + 模型 110 MiB） | 想单独替换/共享权重 |
| `docs2md` **rlib**（`cargo add docs2md`） | 同上 | **lib 嵌入**：`Engine` + `Config` | 跟随宿主；默认 feature 含权重 | 把转换能力嵌进自己的应用 |

\* `slug` 与 `cargo xtask fetch-pdfium` 的目录名一致；Windows 出 `.zip`。出包脚本：`scripts/package.sh`
（自动按 `uname` 选 slug、库名、可执行后缀与压缩格式）。

GitHub Release（`.github/workflows/release.yml`，push `v*` tag 触发，或 `workflow_dispatch` 重建已有 tag）
直接调用 `scripts/package.sh --no-build` 出包，当前矩阵为 4 个原生/交叉构建：
**linux-x64、linux-arm64、mac-arm64、win-x64**；mac-x64 与 win-arm64 用同一脚本在对应主机上构建。
资产名形如 `docs2md-0.4.1-linux-x64.tar.gz` / `.sha256`（Windows 为 `.zip`），并附 `SHA256SUMS.txt`。

### 1.1 打包发行的目录内容（`scripts/package.sh` 产出）

默认（权重内嵌）：

```
docs2md-0.4.1-linux-x64/
  docs2md                          127 MiB，权重在二进制内
  libpdfium.so                     7.7 MB（与可执行同目录 → 命中发现链 #2）
  docs2md.toml                     只复述默认值 + VLM 端点占位
  README.md                        发现链与用法（包里自带）
```

`--thin`（权重外置，二进制 16 MB）：

```
docs2md-0.4.1-linux-x64/
  docs2md                          16 MB
  libpdfium.so                     7.7 MB
  models/indra/                    110 MiB（29 个文件）
  docs2md.toml                     [l1] indra_model_dir="models/indra"
  README.md
```

### 1.2 六个平台的 slug 与库名

| slug | 库名 | 可执行 | 归档 |
|---|---|---|---|
| `linux-x64` / `linux-arm64` | `libpdfium.so` | `docs2md` | `.tar.gz` |
| `mac-x64` / `mac-arm64` | `libpdfium.dylib` | `docs2md` | `.tar.gz` |
| `win-x64` / `win-arm64` | `pdfium.dll` | `docs2md.exe` | `.zip` |

```sh
scripts/package.sh                                  # 本机平台，权重内嵌
scripts/package.sh --thin                           # 权重外置
scripts/package.sh --platform linux-arm64 --target aarch64-unknown-linux-gnu
```

库的发现顺序（`deployment-paths.md` 有完整表格）：`$PDFIUM_LIB_PATH` →
**可执行文件所在目录**（即本包布局）→ `./target/pdfium/<slug>`（开发布局）→ 系统加载器。

---

## 2. 作为 lib 嵌入：契约

```rust
// Cargo.toml: docs2md = { path = "…", default-features = false, features = ["indra"] }  // 瘦嵌入，权重外置
//              或 docs2md = "…"                                                          // 默认：权重内嵌

use docs2md::config::Config;

// 1) 可选但推荐：在第一次转换前钉死 PDFium（进程级单例，先加载者生效）
docs2md::Pdfium::load_from_path("/opt/myapp/lib/libpdfium.so")?;

// 2) 配置（绝对路径）
let mut cfg = Config::default();
cfg.l1.indra_model_dir = Some("/opt/myapp/share/docs2md/models/indra".into());
cfg.l1.model_dir       = Some("/opt/myapp/share/docs2md/models".into());

// 3) 转换（Engine 不是 Sync；并行请每个 worker 自建一个，见 run_pages 的实现）
let mut engine = docs2md::Engine::new(cfg)?;
let doc = engine.convert(&pdf_bytes, None)?;   // None = 全部页；Some(&[1,3]) = 指定 1-based 页
for p in &doc.pages {
    println!("p{} tier={} chars={} note={:?}", p.page, p.tier, p.chars, p.note);
}
let md = doc.markdown;
```

| 类型 | 用途 |
|---|---|
| `docs2md::Engine` | 一次构造、多次 `convert`；内部持有 L1/L2/L3 与 PDFium 文档 |
| `docs2md::config::Config` | 全部可调项（dpi、路由阈值、并行度、模型目录、L3 服务） |
| `docs2md::DocResult` / `PageRecord` | 全文 markdown + 每页 `tier` / `chars` / `note` / `blocks` |
| `docs2md::Pdfium` | `firecrawl_pdfium::Pdfium` 的再导出：`load_from_path` / `load_from_directory` / `instance` / `loaded_from` |

**Feature 组合**：

| 组合 | 权重点 | 用途 |
|---|---|---|
| 默认（`indra` + `embed-models`） | 内嵌 103 MB | 单文件、无模型文件的场景 |
| `--no-default-features --features indra` | 无 | 宿主应用自带模型目录（打包发行的二进制就是这种） |
| `--features stage-timing` | 无 | 每页分阶段耗时打到 stderr（仅诊断，默认不带） |

**调用方必须保证**：PDFium 已可加载（见下）；瘦构建时两个模型目录存在；一个进程内 PDFium 只加载一次；
同一 `Engine` 不要跨线程并发调用（要并行就每线程一个 `Engine`，与 CLI 的 `parallel_threads` 做法一致）。

---

## 3. 依赖检索逻辑（部署只需要记这一张表）

### 3.1 PDFium（`firecrawl-pdfium` 0.1.0，进程级单例，首个命中即用）

| # | 位置 | lib 嵌入时的含义 | 备注 |
|---|---|---|---|
| 1 | `$PDFIUM_LIB_PATH`（文件或目录） | 部署脚本设置 | 显式，失败不回退 |
| 2 | **宿主可执行文件同目录** `<dir>/<平台库名>` | 与宿主二进制放一起即可 | 推荐默认做法 |
| 3 | `./target/pdfium/<slug>/{lib,bin}/<平台库名>` | 相对 **CWD**，仅开发布局 | 生产勿依赖 |
| 4 | 系统加载器裸名 | Linux `LD_LIBRARY_PATH`/rpath、macOS `DYLD_*`/rpath、Windows DLL 搜索 | |

平台库名：Linux `libpdfium.so`、macOS `libpdfium.dylib`、Windows `pdfium.dll`。

### 3.2 模型（只在瘦构建/显式配置时使用）

| 配置 | 目录内容 | 缺失时行为 |
|---|---|---|
| `[l1] indra_model_dir` | 12 个文件直属该目录（`meta.json` 等） | 该页降级 `L1→L2(l1-unavailable)` + note，不 panic |
| CLI 等价开关 | `--models-dir <dir>` 一次设置两者（`<dir>/indra` 与 `<dir>`） | |

**相对路径按进程 CWD 解析** —— 库嵌入时最常见的"跑起来说缺模型"原因，一律用绝对路径。

---

## 4. 部署检查清单（5 条）

1. `ldd docs2md`（或 `otool -L` / `dumpbin /dependents`）只应出现 libc/libm/libgcc —— 没有 Python、没有 ONNX Runtime；
2. PDFium 能被发现：`$PDFIUM_LIB_PATH`、或与可执行同目录、或显式 `Pdfium::load_from_path`；
3. 瘦构建时两个模型目录齐备（`indra_model_dir` 下直接看到 `meta.json`）；
4. 首次转换后检查每页 `tier`：出现 `L1->L2(l1-unavailable)` 说明 L1 模型没加载到；
5. 需要 L3（VLM）时，`[l2] base_url` 指向 `docs2md-l2d`，否则弱页只保留本地最佳文本 + note。
