# 配置文件：21 个键，以及为什么只剩这些

配置文件仍然**可选**：不带文件、不带参数，默认路径就能跑（L0 文本层 / L1 Indra OCR）。
经过两轮收缩，可配置项从 49 项降到 **21 项**（另加 2 个弃用别名）。规则很简单：

> **只有"部署事实"和"开销旋钮"可配；质量相关的取舍是常量。**

质量取舍的每一次结论都来自两套基准的实测（`docs/benchmarks.md`），把它们暴露成配置项
只会产生"没人测过的组合"。要重做 A/B，改 `src/tuning.rs` 里的一行常量并重编译。

## 1. 现在可配的 21 项

### 1.1 L0 — 渲染（2）

| 键 | 默认 | 为什么必须可配 |
|---|---|---|
| `[l0] dpi` | 200 | 200 是评测口径；小字号扫描件需要更高 DPI，代价是时间与内存 |
| `[l0] max_render_side` | 4096 | 防止超大幅面（海报/图纸）按 DPI 渲染时吃掉几 GB |

### 1.2 L1 — 模型位置（3）

| 键 | 默认 | 为什么必须可配 |
|---|---|---|
| `[l1] indra_model_dir` | 无（内嵌） | 瘦构建（`--no-default-features --features indra`）没有内嵌权重，只能从磁盘读；嵌入构建也允许覆盖 |
| `[l1] layout_model` | 无 | 130 MB 版式模型不进仓库，仅 `--blocks` 重标注用 |
| `[l1] layout_target_size` | 800 | 跟随所选版式模型的输入尺寸 |

### 1.3 L2 — VLM 服务（10）

| 键 | 默认 | 说明 |
|---|---|---|
| `[l2] base_url` | 空 | 端点（也可用 `--vlm-url` 单次覆盖）。**空 = 整级不生效** |
| `[l2] model` | 无 | 只有服务端同时挂多个 GGUF 时才需要 |
| `[l2] token` | 无 | 需要验权的端点：`Authorization: Bearer <token>`（也可 `--vlm-token`）；不写日志、不回显 |
| `[l2] prompt` | `"OCR:"` | 图像前的提示词前缀 |
| `[l2] max_tokens` | 4096 | 回答上限 |
| `[l2] timeout_secs` | 120 | 单页请求超时 |
| `[l2] health_check` | true | 启动探活；失败即视为无 VLM |
| `[l2] health_wait_secs` | 30 | 穿过 llama-server 的 503 "Loading model" 窗口 |
| `[l2] min_chars` | 30 | 本地读数少于这么多字符 ⇒ 值得一次 VLM 调用 |
| `[l2] hard` | 0.5 | 本地平均行置信低于此 ⇒ 同理 |

### 1.4 Route — 并行度与"读数不完整"判据（4）

| 键 | 默认 | 说明 |
|---|---|---|
| `[route] parallel_threads` | 8 | **唯一需要按机器调的旋钮**。每个 worker 自带一份权重：实测 1 worker 1.07 GB / 4 worker 2.44 GB / 8 worker 3.06 GB；同一份 20 页文档 20.3 s / 13.0 s / 11.5 s |
| `[route.chain] det_min_lines` | 3 | 行框太少 ⇒ 近图片页 |
| `[route.chain] rec_hard_conf` | 0.5 | 平均行置信低 ⇒ 读数不可靠 |
| `[route.chain] min_chars` | 60 | 输出字符太少 ⇒ 几乎没读到 |

链命中意味着**管线提前停止、读数是局部的**，这才是送 VLM 的理由（不是"分数低"）。

### 1.5 Output（2）

| 键 | 默认 | 说明 |
|---|---|---|
| `[output] page_markers` | true | `<!-- page:N -->`（`--no-markers` 覆盖） |
| `[output] summary` | true | 收尾的 provenance 摘要（stderr） |

### 1.6 弃用别名（保留解析，不建议使用）

| 键 | 说明 |
|---|---|
| `[l3] min_chars` / `[l3] hard` | 若存在则覆盖 `[l2]` 的同名项（旧配置兼容） |

## 2. 已经固化为常量的（`src/tuning.rs`）

| 常量 | 值 | 证据（摘要） |
|---|---|---|
| `MATH_OCR` | on | 公式读者；OPB-48 text 0.5606→0.6742 |
| `MATH_READ_GATE` | on | 只省时间：40m00s→36m26s |
| `MATH_ACCEPT_HEAD` | on | 全量 tables 65.5→66.0，headline 72.0→72.2 |
| `TABLE_VERIFY` | on | 假表过滤；ODL TEDS 0.8017→0.8123 |
| `TABLE_POSTFILTER` | on | 本地表格后滤（与上者是替代关系） |
| `COVERAGE_GATE` / `COV_THETA` / `COV_MIN_LAYER` | on / 0.6 / 200 | 文本层覆盖不足 ⇒ 改道 L1 |
| `TABLE_GATE` | on | 无框线表改道 L1 |
| `MATH_GATE` | on | 公式页改道 L1 |
| `SCANS_TO_VLM` | on | 无文本层页直跳 VLM（无端点时 no-op） |
| `LAYER_FUSION` | on | 文本层融合：69.57→71.5 |
| `LAYER_CHARS` | on | 字符级层 + 词间隙：71.5→71.7 |
| `LAYER_FUSION_MATH_ONLY` | off | 融合全页更好（作用域开关） |
| `TABLE_KEEP_MATH` | on | 原生表 vs L1 公式：present +63 |
| `MATH_LATEX` | on | L0 文本层公式：math 0.1322→0.1495 |
| `HEADING_SIZE_RATIO` / `HEADING_BOLD_FRAC` | 1.2 / 0.5 | L0 标题判定 |

以及**整段删除**的判据（不是关闭，是删掉代码）：

| 曾经 | 为什么删 |
|---|---|
| `[route.chain] cjk_line_frac` / `cjk_direct_line_frac` | 100 页中文 gold：Indra + `rec_cjk` 0.6289 vs 第二个引擎 0.4836；混合页同向 +1.9 |
| `[route.chain] unsure_line_frac` | 质量中性、耗时 2× |
| `[l1] use_indra` / `tier` / `model_dir` | Indra 是唯一 L1 引擎；PP-OCRv6 已彻底移除 |
| `[l1] hw_route` / `sideways` | 实测为负（手写 −8/408；旋转 0…−1） |
| `[l1] merge_table_headers` | 全量 table_cell −1 |
| `[route] structure_gate` | pdf-inspector 多栏信号在表单上误触发 |
| `[route] layer_fusion_tables` | 表格族 0.4500→0.3833 |

## 2.1 免配置可用性（已验证）

* 每个字段都有默认值：`Config::default()`（无文件）与 `toml::from_str("")`（空文件）
  **逐字段相等**，由单测 `an_empty_config_equals_the_default` 钉住；`Config::load` 在
  文件不存在时直接返回默认值。
* 实测三种形态都跑通：不带 `-c`、`-c` 指向空文件、`-c` 指向缺失路径。
* 唯一"必须给"的东西是**外部资源**，不是配置键：`libpdfium.so`（PDF 用；多格式前端不需要），
  以及瘦构建时的模型目录（嵌入构建连这个也不用）。

## 3. 结论：配置文件还要不要

**要，但只承载上面 21 项。** 理由：

1. **部署事实只能外部给**：瘦构建的模型目录、外置版式模型、VLM 端点、内存/速度预算
   ——与机器和数据有关，写死在代码里会让一个二进制无法适配两种部署。
2. **质量取舍不该是选项**：默认值都有 gate 证据，改动只会变差；配置项只是把
   "没人测过的组合"变成可能。
3. **零配置可用**：默认路径不需要任何文件（这也是 SKILL/agent 场景的用法）。

如果你希望**连 `parallel_threads` / `dpi` 也不可配**，那就只剩模型路径与 VLM 端点
（6 项）——可以做到，但会失去"按机器内存调并行度"这唯一需要现场决策的旋钮。

## 4. 复现

```bash
# 当前 21 项
grep -n "pub .*:" src/config.rs

# 常量的取值与证据
sed -n 1,120p src/tuning.rs

# 示例配置可被解析（deny_unknown_fields：多余的键是硬错误）
target/release/docs2md -c config.example.toml /dev/null 2>&1 | head -3
```
