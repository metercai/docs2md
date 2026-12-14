# 读取分级（L0/L1/L2-VLM）与 L2 的定位

> 适用版本：docs2md 0.4.1+（**PP-OCRv6 已从路由路径移除**）。本文回答一个问题：
> **现在的 L2 就是 VLM**，什么时候跳过去、不配 VLM 时怎么办，以及旧的
> L2（PP-OCRv6）为什么被移除。

---

## 1. 各级职责

| 级 | 引擎 | 进入条件 | 现状（全量 OPB 2,937 页） |
|---|---|---|---:|
| **L0** | pdf-inspector 1.27（零模型） | 页面有可用文本层，且 S0 四个门都没改道 | 356 页（12.1%） |
| **L1** | Indra 1.2.0 管线（纯 Rust/rten） | `needs_ocr`（无文本层）或 S0 改道（覆盖/无框线表/公式/多栏） | 2,568 页（87.4%） |
| **L2** | 外部 VLM（`[l2] base_url`，OpenAI 兼容 llama-server） | 见 §2 的三个入口；**未配置 `base_url` 时整级不存在** | 本地 0 页（未配置） |

PP-OCRv6 已彻底移除：引擎、权重、`ppocr` feature、`[l1] use_indra` / `tier` / `model_dir`
都不在了（L1 只有 Indra，且已内嵌）。`crates/ocr` 留下来只为 `--blocks` 的版式模型运行时。

---

## 2. 三个 VLM 入口

L2（VLM）不是无条件兜底，只有三处会走：

| # | 入口 | 判据（配置项） | 典型页面 |
|---|---|---|---|
| 1 | **无文本层直跳** | `[route] scans_to_vlm`（默认 `true`）**且** `[l2] base_url` 已配置，且该页 `extract_layer_gated` 拿不到任何文本层 | 手写、劣质扫描、图片型表格、合成副本 |
| 2 | **链提前停止** | Indra 串行指标链命中（`[route.chain]`：`det_min_lines`、`cjk_direct_line_frac`、`rec_hard_conf`、`min_chars`） | 页面几乎就是一张图；读数中途失控 |
| 3 | **完整但弱** | 链未命中，但 `[l2] min_chars=30`（字符不足）或 `hard=0.5`（平均行置信不足）；**仅在 VLM 已配置时咨询** | 极稀疏/极低置信的完整读数 |

第 2 个入口的关键点：**链命中意味着管线提前返回，那次的 L1 文本在构造上就是不完整的**，
所以它必须离开 L1；没有 VLM 时它保留局部文本并打标注（`L1(chain:<tag>)(l2-unavailable)`），
有 VLM 时交给 VLM 补完。

第 3 个入口只在 `base_url` 已配置时求值：不配 VLM 时一个"完整但弱"的读数就是最终结果，
标注只会白增字节。

tier 字符串（`PageRecord.tier`）：

| tier | 含义 |
|---|---|
| `L2-vlm(first)` | 无文本层页由 VLM 直接读 |
| `L2-vlm(chain:<tag>)` / `L2-vlm(gate:<tag>)` | 链命中 / 弱读数交给 VLM 并成功 |
| `L1(chain:<tag>)(l2-unavailable)` | 链命中但没有 VLM：保留局部 L1 文本并加注 |
| `L2-vlm(<label>)(low-conf)` | 本地与 VLM 都没读出东西（不静默空页） |
| `L1->L2-vlm(l1-unavailable)` / `(l1-failed)` | L1 引擎加载失败 / 单页失败 |

---

## 3. 为什么移除 L2-PP-OCRv6

### 3.1 设计预期（CJK）被实测否定

**当初的假设**：Indra 的识别器对 CJK 差，所以 CJK 页应当升级到 PP-OCRv6。

| 100 页中文 OmniDocBench（1-NED） | 分数 |
|---|---:|
| Indra + `rec_cjk` 识别组（L1） | **0.6289** |
| PP-OCRv6-small | 0.4836 |

**77/100 页变差，整体 −14.5 分。** CJK 的质量不是由第二个引擎补的，而是由 L1 自己的
`cjk` 识别组补的；数字页面的 CJK 更由 L0 的精确文本层覆盖。

### 3.2 没有 CJK 入口后，它只剩"读空重试"

关闭 `cjk_line_frac` / `cjk_direct_line_frac` 后，它只由"平均行置信 < 0.5 / 输出字符 < 60"
触发。全量里落进去的 13 页全是无文本层的扫描页/合成副本。

**净收益实测**（10 页可测、47 条测试；L2 开 vs 关＝保留 L1 输出）：

| | 通过 / 47 |
|---|---:|
| L2 开 | 2 |
| L2 关（保留 L1） | 2 |

逐页 `large_format` +1、`olmo_old_scans_math-1_pg131` −1，其余持平；关掉后 10 页仍全部有输出。

### 3.3 整类切给它也是负的

把 330 页"无文本层"困难页（1,525 条测试）整体先给 PP-OCRv6（旧的 `scans_to_l2`）：
**618 vs 709 = −91**（`olmo_old_scans` −10、`olmo_old_scans_math` −5、
`frbench_handwriting` +6、`synth_copies` +3）。逐页取优（oracle）天花板也只有
**+32 条 = +0.20 分**，且益损在同一套件内交错（`olmo_old_scans_math` +22/−38），
字符数、字符比值都不可分。

**结论**：PP-OCRv6 在路由上既无质量角色也无 oracle 空间，留着只是多一次重试与一份权重。
这类页面（手写、劣质扫描、图像型表格）需要的是**看得见像素的 VLM**，不是另一个 OCR 引擎。

---

## 4. 开关与回滚

| 配置 | 默认 | 作用 |
|---|---|---|
| `[l2] base_url` | 空 | 空 = 无 VLM：三个入口中的 #1/#3 不生效，#2 退化为"保留局部文本 + 标注" |
| `[l2] min_chars` / `hard` | 30 / 0.5 | 入口 #3 的两个判据 |
| `[l2] health_check` / `health_wait_secs` | true / 30 | 启动探活；失败即视为无 VLM（不逐页报错） |
| `scans_to_vlm`（常量） | **true** | 入口 #1；无 `base_url` 时是 no-op。质量开关已固化为常量，见 `docs/config.md` |
| `[route.chain]` | 见 `config.example.toml` | 入口 #2 的判据（链本身不耗算力，只读管线中间量） |
| `[l3]`（旧节） | — | **已弃用**，仍被解析：其 `min_chars` / `hard` 覆盖 `[l2]` 的同名项 |

对两套公开基准的影响（本机未配置 VLM，实测）：

| 基准 | 变更前 | 变更后 |
|---|---:|---:|
| 全量 OPB headline（text / tables / layout） | 72.2（60.6 / 66.0 / 90.0） | 72.2（60.6 / 66.0 / 90.0） |
| opendataloader-bench（NID / TEDS / MHS） | 0.8786（0.9225 / 0.8124 / 0.7824） | 0.8786（0.9225 / 0.8124 / 0.7824） |
| OPB-48 门禁 | 0.7326 | 0.7326 GATE PASS |

逐页差异只有两处：15 页的 tier 字符串改写（13 页原 L2 页 + 2 页 table-keep 的块来源改为
L0 文本层），以及 `large_format-odot_SP1311-12_p1` 少 1 条 text 测试（该页此前由 PP-OCRv6
读出，现在保留 L1 的局部读数）——移除 PP 的唯一可见代价。

---

## 5. 后续（需 VLM 服务才能验证）

| # | 动作 | 代价 | 影响 |
|---|---|---|---|
| 1 | 配 `[l2] base_url` 后跑全量，量 #1 入口在 330 页困难集上的真实增益 | 1 次全量（~36 分钟）+ 需 VLM | 手写 0.04、老扫描 0.12、图像表 TEDS 0 是唯一还有大幅空间的地方 |
| 2 | VLM 产出的表格/公式做后处理（复用 `table_verify` / math 接受头的判据） | 半天 | VLM 直接吐 markdown，结构质量取决于提示词；先用现有门禁量基线 |
| 3 | PP-OCRv6 降级为可选 feature（默认构建不打包） | 半天（打包脚本 + 发布文档） | 减少体积；代价是回滚路径与 `table_gate` 的 PP 分支需要 feature 门控 |
