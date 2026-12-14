# 部署路径：libpdfium.so 与模型文件的放置规则

> 适用版本：docs2md v0.4.1（`embed-models` + `--models-dir` 之后）
> 结论先行：**PDFium 与模型都由应用自己定位并传入**。作为 CLI 时有内建发现链；
> **作为 lib 嵌入宿主应用时，推荐在启动时显式调用 `docs2md::Pdfium::load_from_path(...)`
> 并给 `Config` 设置绝对路径**，不要依赖当前工作目录。

---

## 1. PDFium 的发现顺序（`firecrawl-pdfium` 0.1.0，进程级单例）

`Pdfium::load()` 按以下顺序解析，**第一个命中即用，之后不再重试**（PDFium 有进程级全局状态，
一个进程只能加载一份）：

| # | 位置 | 说明 |
|---|---|---|
| 1 | `$PDFIUM_LIB_PATH` | **文件或目录**都接受（目录则拼 `平台库名`）。显式配置，失败即报错、不会回退 |
| 2 | **宿主可执行文件所在目录** | `std::env::current_exe()` 的父目录 + 平台库名。**lib 嵌入时这就是宿主二进制所在目录** |
| 3 | `./target/pdfium/<slug>/{lib,bin}/<平台库名>` | 相对**当前工作目录**，只服务于 `cargo xtask fetch-pdfium` 的开发布局；生产环境不要依赖 |
| 4 | 系统加载器（裸名 `dlopen`） | Linux `LD_LIBRARY_PATH`/rpath、macOS `DYLD_*`/rpath、Windows 的 DLL 搜索路径 |

`<平台库名>`：Linux `libpdfium.so`、macOS `libpdfium.dylib`、Windows `pdfium.dll`。
`<slug>`：`linux-x64` / `linux-arm64` / `mac-x64` / `mac-arm64` / `win-x64` / `win-arm64`
（与 `cargo xtask fetch-pdfium` 的目录名一致）。

**库模式推荐用法**（可控、无歧义）：

```rust
// 启动时最先执行，早于任何渲染/转换
docs2md::Pdfium::load_from_path("/opt/myapp/lib/libpdfium.so")?;   // 或 load_from_directory(dir)
let mut engine = docs2md::Engine::new(cfg)?;
```

`docs2md::Pdfium` 是 `firecrawl_pdfium::Pdfium` 的再导出；`load_from_path` 是幂等的
（同一路径重复调用返回同一实例，不同路径返回 `AlreadyLoaded`），`Pdfium::instance()` 可查是否已加载，
`Pdfium::loaded_from()` 可查实际路径（便于诊断）。

---

## 2. 各 OS 的放置位置

### Linux

| 方式 | 做法 |
|---|---|
| 推荐 | 库文件与宿主 ELF 同目录（发现链 #2），或显式 `Pdfium::load_from_path` |
| 或 | `PDFIUM_LIB_PATH=/opt/app/lib/libpdfium.so`（启动脚本/setenv 里设） |
| 或 | 放进 `/usr/local/lib` 并 `ldconfig`，或宿主二进制设 `RPATH=$ORIGIN/lib`，用发现链 #4 |
| 注意 | `./target/pdfium` 是开发布局；打包发行时不要依赖 CWD |

### macOS

| 方式 | 做法 |
|---|---|
| 推荐 | `Contents/MacOS/libpdfium.dylib`（**与主可执行同目录**，命中 #2） |
| 或 | `Contents/Frameworks/libpdfium.dylib` + 给主可执行设 `LC_RPATH=@executable_path/../Frameworks`，走 #4 |
| 或 | 显式 `Pdfium::load_from_path(".../Contents/Frameworks/libpdfium.dylib")`（最稳） |
| 注意 | 分发前对 dylib 与 App 做签名/公证；`install_name` 保持文件名即可（按裸名 `dlopen`） |

### Windows

| 方式 | 做法 |
|---|---|
| 推荐 | `pdfium.dll` 与宿主 `.exe` 同目录（Windows 的 `LoadLibrary` 默认先搜应用目录 → #2） |
| 或 | `PDFIUM_LIB_PATH=C:\App\pdfium.dll` |
| 或 | 放进 `PATH` 中的目录（#4） |
| 注意 | 位数/运行时需与宿主一致（x64 / arm64）；MSVC 运行库随 PDFium 发行包提供说明 |

---

## 3. 模型文件的放置

模型是**两套目录**，都由 `Config` 指定（CLI 上是 `--models-dir` / `docs2md.toml`）：

| 字段 | 内容 | 何时需要 |
|---|---|---|
| `[l1] indra_model_dir` | 29 个文件：`meta.json`、3 个 `lm*.npz`、20 个 `*.onnx`、5 个判定头 `.json` | **默认构建不需要**（`embed-models` 已编入）；`--no-default-features --features indra` 的瘦构建**必需** |

库模式推荐显式绝对路径（避免 CWD 漂移）：

```rust
let mut cfg = docs2md::config::Config::default();
cfg.l1.indra_model_dir = Some("/opt/myapp/share/docs2md/models/indra".into());
```

- 相对路径按**进程当前工作目录**解析——库嵌入时这是最常见的"跑起来却说缺模型"的原因。
- 完整构建（默认 `embed-models`）下这两个字段为 `None` 时用内嵌权重，**不需要任何模型文件**。
- 瘦构建（`--no-default-features --features indra`）下必须设置，否则首个 OCR 页会降级为
  `L1→L2(l1-unavailable)` 并附 note（不会 panic，但读不出字）。

---

## 4. 三种部署形态的对照

| 形态 | 二进制 | 需要放置的文件 | 定位方式 |
|---|---|---|---|
| 单文件构建（默认） | `docs2md`（~119 MB，权重内嵌） | `libpdfium.so` / `.dylib` / `.dll` | 与可执行同目录，或 `PDFIUM_LIB_PATH` |
| 打包发行（`scripts/package.sh`） | `docs2md`（~16 MB，无权重） | 上述库 + `models/indra/` | 包内 `docs2md.toml` 指向相对路径，从包目录运行 |
| **lib 嵌入宿主应用** | 宿主二进制 | 上述库 +（瘦构建时）模型目录 | **推荐**：`Pdfium::load_from_path(...)` + `Config` 绝对路径；否则走 #2（宿主二进制目录） |

目录布局示例（Linux，lib 嵌入）：

```
/opt/myapp/
  bin/myapp                     # 宿主可执行
  bin/libpdfium.so              # 命中发现链 #2（或显式 load_from_path）
  share/docs2md/models/indra/*.onnx|*.npz|meta.json
```

---

## 5. 排错清单

| 现象 | 原因 | 处理 |
|---|---|---|
| `PDFium shared library not found; searched: …` | 四个位置都没有；错误信息里列出了它搜过的路径 | 按 §2 放置，或设 `PDFIUM_LIB_PATH`，或 `load_from_path` |
| `AlreadyLoaded { loaded_from, requested }` | 进程里已加载过另一份 PDFium | 统一成同一路径（同一进程只能一份） |
| 中文/扫描页全是 `L1->L2-vlm(l1-unavailable)` | 瘦构建未设 `indra_model_dir` | 设 `[l1] indra_model_dir` 指向 29 个文件所在目录 |
| `model meta: read …/meta.json: No such file` | `indra_model_dir` 指到了错误的层级（多一层或少一层 `indra`） | 该目录下应当**直接**能看到 `meta.json` |
| 同一二进制在 A 机器正常、B 机器找不到模型 | 用了相对路径，CWD 不同 | 改成绝对路径（或 `--models-dir` 传绝对路径） |
