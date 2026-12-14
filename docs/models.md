# 模型清单与内嵌策略

内嵌（`include_bytes!`）是本项目的默认形态，因为它**消除**环境依赖：没有模型目录、
没有路径配置、没有 fetch 步骤，拷贝一个可执行文件就能跑。代价是二进制体积。
本文把体积算清楚：哪些字节在，哪些真正会被加载，以及在什么构建里可以省掉。

## 1. 清单（`assets/models/`，共 139 MiB / 46 个文件；默认构建内嵌 109.4 MiB）

### 1.1 Indra 1.2.0（L1 主力）——29 个文件，109.4 MiB

> 版本核对（v1.2.0 = 36 个文件、v1.1.0 = 22 个，两者不是一一对应）与逐字节比对
> （**29/29 = v1.2.0**）：见 [`SOURCE.md`](../../assets/models/indra/SOURCE.md)；
> 与原生实现的差异审计：见 [`../port-vs-upstream.md`](../port-vs-upstream.md)。

| 文件 | 体积 | 作用 | 何时用到 |
|---|---:|---|---|
| `lm.npz` | 14.97 | 拉丁语种 n-gram LM（解码约束） | 每页 rec |
| `lm_cjk.npz` | 18.08 | CJK LM | 有 CJK 行时 |
| `lm_world.npz` | 11.10 | 其他脚本 LM | 有 world 行时 |
| `math_dec_step_kv.onnx` | 12.69 | 公式解码（增量步 + KV cache） | 公式行 |
| `math_enc.onnx` | 9.43 | 公式视觉编码器 | 公式行 |
| `rec_cjk.onnx` | 9.70 | CJK 识别器 | 有 CJK 行时 |
| `rec_world.onnx` | 5.37 | world 识别器 | 有 world 行时 |
| `tsr_rel.onnx` | 5.37 | 表格单元格关系 | 表格页 |
| `rec_hw.onnx` | 4.84 | 手写识别器 | `hw_route`（默认关） |
| `rec.onnx` | 4.81 | 基础识别器 | 每页 rec |
| `rec_rtl.onnx` | 4.59 | RTL 识别器 | 有 RTL 行时 |
| `order.onnx` | 2.89 | 阅读顺序 | 每页 |
| `tsr_split.onnx` | 1.45 | 表格行列切分 | 表格页 |
| `math_dec_init.onnx` | 1.29 | 公式解码（首步） | 公式行 |
| `math_span_img.onnx` | 0.51 | 行内公式检测（图像分支） | 公式页 |
| `tsr_refine.onnx` | 0.45 | 表格单元格精修 | 表格页 |
| `det.onnx` | 0.37 | 行检测 | 每页 |
| `orient.onnx` | 0.35 | 页面方向 | 每页 |
| `math_span.onnx` | 0.27 | 行内公式检测 | 公式页 |
| `meta.json` | 0.20 | 字典/字符集元数据 | 每页 |
| `hw.onnx` | 0.18 | 手写判定头 | `hw_route`（默认关） |
| `script.onnx` | 0.18 | 逐行脚本分类 | 每页 |
| `mathcls.onnx` | 0.18 | 公式行分类 | 公式页 |
| `rotcls.onnx` | 0.06 | 竖排/转向判定 | 每页 |
| `math_meta.json` | 0.03 | 公式模型元数据 | 公式页 |
| `math_span.json` / `math_gate.json` / `table_verify.json` | 0.01×3 | 三个学习式判定头（16/43/8 维） | 各自门控开时 |
| `math_accept.json` | <0.01 | 公式接受头 | 公式行 |

### 1.2 PP-OCRv6-small（**已删除**）——曾为 3 个文件 29.8 MiB

| 文件 | 体积 | 作用 | 何时用到 |
|---|---:|---|---|
PP-OCRv6 从路由上消失（L2 是 VLM）之后，它只剩 `[l1] use_indra = false` 的回滚用途；
那条路径同样被删除（Indra 已内嵌、是唯一 L1 引擎，不存在"关掉它"的情形），
因此**引擎、权重、`ppocr` feature、`[l1] tier` / `[l1] model_dir` 一并移除**，
`assets/models/small/` 已从仓库删除。

## 2. 谁真的会被读进内存

| 配置 | 会加载的模型 |
|---|---|
| 默认（`math_ocr`、`table_*` 全开） | Indra 全部 29 个 |
| 纯拉丁文档 | 拉丁 rec/LM + det/order/orient/script/rotcls；`rec_cjk/rtl/world/hw` 与 `lm_cjk/lm_world` **只为分类器可能分到该脚本的行**保留 |
| 一次性 `--blocks` 布局重标注 | 额外加载 `rusto::layout`（外部模型，不内嵌） |

即：体积里 **约 54 MiB 只在非拉丁/手写/公式页上才有用**，而一个部署通常只处理一类文档。

## 3. 结论：内嵌要不要保留

**要，默认保留。** 内嵌正是"减少环境依赖"的手段：用户拿到的是一个可执行文件，
没有 `models/` 目录、没有 `--models-dir`、没有下载步骤；同时它让每次启动零 I/O
（模型字节直接在 .rodata 里，rten 从内存建图）。把权重挪到磁盘只会在"体积"上赢，
在"依赖"上输——磁盘形态本来就已经存在（打包发布），不需要成为默认。

真正该做的是**让内嵌的内容可裁剪**，而不是取消内嵌。

## 4. 已有的三种形态（实测体积，release）

| 构建 | 命令 | 体积 |
|---|---|---:|
| 单文件（L0/L1/L2 权重内嵌） | `cargo build --release` | **127 MiB / 133 MB** |
| 打包发布（不带权重） | `cargo build --release --no-default-features --features indra` + `models/` | ~16 MB + 110 MiB 目录 |

## 5. 还可再省的空间（未实现，需决策）

把"非拉丁脚本"的识别器与 LM 也做成可选 feature（例如 `multiscript`，默认开）：

| 可裁剪内容 | 体积 |
|---|---:|
| `rec_cjk` + `rec_world` + `rec_rtl` + `rec_hw` | 24.5 MiB |
| `lm_cjk` + `lm_world` | 29.2 MiB |
| `hw.onnx`（手写判定，`hw_route` 默认关） | 0.2 MiB |
| 合计 | **≈ 54 MiB** |

只处理拉丁文文档的部署可以做到 **127 → 约 73 MiB**，
代价是 CJK/阿拉伯/手写文档的识别质量掉回基础识别器。

不建议按"公式/表格"再切：`math_*` 24 MiB 与 `tsr_*` 7 MiB 是全量评测里
text/tables 两族的主要来源，砍掉等于放弃对标分数。

## 6. 复现

```bash
# 清单
du -sh assets/models/*; ls -l assets/models/indra

# 体积
cargo build --release && ls -l target/release/docs2md   # 127 MiB
```
