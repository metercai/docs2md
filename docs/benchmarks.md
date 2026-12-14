# docs2md：工作链路、特点与两套公开基准对标

本文记录 docs2md 0.4.1 的读取链路、它的工程特点，以及它在两套公开基准上的成绩与对标：

* **opendataloader-bench**（200 篇 PDF）—— 与 **pdf-inspector 1.27** 对比；
* **Full OmniParseBench**（2,937 页 / 16,288 条测试，`omni-parse-bench` 1.7.0，数据集 commit `d70182b9`）—— 与 **Indra OCR 1.2.0** 对比。

所有数字都由本仓库的脚本在本地复现，命令见文末「复现」。凡标注"对方公布"的行来自对方仓库/README，本地未重跑。

---

## 1. 工作链路

docs2md 把一个页面看成"需要多少模型"的问题，按 **L0 → L1 → L2** 三级路由，
每一级只用它必须用的模型；原生文本已能读好的页面不渲染、不推理。

```
PDF 字节
  │
  ├─ pdf-inspector 1.27（纯 C/Rust，零模型）
  │     · 页面是否有可用文本层（needs_ocr）
  │     · 是否有表格 / 分栏（has_table / has_columns）
  │
  ├─ L0 原生路径（零模型、零渲染）
  │     · 文本层直接出 markdown（保留页眉页脚）
  │     · U5 公式：文本层区域 → LaTeX（`extract_math_latex_in_regions_mem`）
  │     · 块标签：用 markdown 的 `#/##` 行回标 HEADING
  │
  ├─ S0 路由门（一次 PDFium 文本 pass，零模型、零渲染）
  │     · coverage_gate：L0 输出覆盖 < 60% 的层字符 → L1
  │     · table_gate：层字符几何是无框线网格 → L1
  │     · math_gate：层内 Greek/运算符 ≥ 1% → L1（公式读者）
  │     · structure_gate：多栏（默认关）
  │
  ├─ L1 Indra 1.2.0 管线（纯 Rust / rten，无 ONNX Runtime、无 Python）
  │     · 预处理：preview → 倾斜估计 → 方向判定 → 转正/去斜
  │     · det（行检测）→ script（按行分流 base/cjk/rtl/world/hw）→ rec
  │     · 文本层融合（可选，见下）
  │     · order（带行缩略图）→ 块类（cls）→ 同块（same）
  │     · 表格：tsr_split / tsr_rel / tsr_refine → HTML（含 colspan/rowspan）
  │     · 公式：mathcls 选行 → 编码-解码 → 行内 `$…$`（≥0.9 平均置信才替换）
  │     · gutter / SPLIT_GAP 切分 → tidy → 分块 → page_markdown
  │     · 表格后滤；**L1 没读到表时保留 L0 原生表**（但若 L1 带公式则用 L1）
  │
  └─ L2 外部 VLM（`[l2] base_url`，OpenAI 兼容；PP-OCRv6 已移出路由）
        · 入口：无文本层页（`scans_to_vlm`）/ L1 串行指标链提前停止 /
          完整但弱（`[l2] min_chars`、`hard`）；未配置 VLM 时整级不生效
```

### 关键设计点

* **零模型优先**：可文本书面页走 L0，不渲染、不推理（这也是 opendataloader-bench
  200 篇里 ~0.72 s/doc 的原因：只有结构页才付模型代价）。
* **一切路由信号都是免费的**：S0 的三个门只用一次 PDFium 文本 pass，
  不渲染、不跑模型；因此"要不要读这一页"的判断本身不增加成本。
* **逐页决策、逐页可解释**：每页都打印 tier 与原因
  （`S0 reroute: table page — L1` / `L1 found no table — keeping the native one` …）。
* **文本层融合**：L1 页面若有文本层，用 PDFium 逐字符 `loose_bounds`
  把字形位置与字符映射到 det 行框上（几何仍信 det），得到"精确字符 + 模型结构"；
  词间隙按行内中位字符前进量判定，避免把单词拼成 `B a c k`。
  遇到 pdf-inspector 标为表格的页默认不融合（会伤表格族）。
* **同一页的两种读法保留优胜者**：L0 表 vs L1 表、L0 文本 vs L1 公式，
  规则明确、有 gold 证据（见 `route.native_table_keep` / `route.table_keep_math`）。
* **纯 Rust 单一可执行文件**：模型经 rten 直接跑 ONNX，不依赖 ONNX Runtime / Python；
  默认构建把权重 `include_bytes!` 进二进制（约 119 MB 权重），
  发布构建 `--no-default-features --features indra` 为 ~16 MB 可执行文件 + 旁边 `models/` 目录。
* **确定性**：同样的 PDF、同样的配置 → 逐字节相同的 markdown（无随机性、无采样，
  回归语料按逐字节/编辑距离对比），便于黄金门禁与 A/B。
* **可输出结构**：`--blocks out.json` 给出每页的块（bbox、标签、文本）与行信息，
  便于下游做版面/检索；`--no-markers` 关闭分页标记。

---

## 2. opendataloader-bench（200 篇 PDF）：docs2md vs pdf-inspector 1.27

评测器：opendataloader-bench 自带 evaluator（markdown 结构比对）。
指标：**overall**（综合）、**NID**（阅读顺序，越大越好）、**TEDS**（表格结构）、
**MHS**（标题层级）；**speed** 为单进程逐文档墙钟均值。

| | docs2md 0.4.1 | pdf-inspector 1.27（对方公布） | 差 |
|---|---:|---:|---:|
| **overall** | **0.8827** | 0.875 | **+0.0077** |
| NID（阅读顺序） | **0.9262** | 0.915 | **+0.0112** |
| TEDS（表格） | 0.8107 | **0.814** | −0.0033 |
| MHS（标题层级） | **0.7929** | 0.788 | **+0.0049** |
| speed | 0.72 s/doc | **0.47 s/doc** | +0.25 s/doc |

判读：

* **综合与阅读顺序领先**。NID 是"块顺序"指标，领先 0.7 个点说明三级路由没有把
  块顺序搞乱——L0 的文本层顺序与 L1 的 order 模型在各自页面上都给出了正确的读序。
* **表格（TEDS）落后 0.17 个点**（假表校验器上线后从 −1.2 收到 −0.17）：42 篇表格文档里有 3 篇我们 TEDS=0.000
  （图片型表格：没有任何文本层可供 TSR 使用），这部分是当前架构的硬边界；
  反过来，带文本层的表格页我们靠 TSR 的 colspan/rowspan 拿到接近 1.0 的分
  （多篇 0.99+，见 `prediction/docs2md/evaluation.json` 的逐文档分数）。
* **标题层级（MHS）落后 0.5 个点**：主要是"标题被写成正文"的页（L0 靠 `#` 行、
  L1 靠块分类），属已知缺口。
* **速度慢 0.25 s/doc**：pdf-inspector 几乎只做文本层抽取；
  我们为结构页付了渲染 + 模型代价（这也是它质量更高的来源）。在 200 篇上总墙钟 143.7 s。

同一份评测里其它引擎的对照（本地 evaluator 输出，供定位）：

| 引擎 | overall | NID | TEDS | MHS | s/doc |
|---|---:|---:|---:|---:|---:|
| opendataloader-hybrid | 0.9066 | 0.9337 | 0.9276 | 0.8208 | 0.46 |
| nutrient | 0.8851 | 0.9250 | 0.7081 | 0.8190 | 0.01 |
| docling 2.84 | 0.8817 | 0.8984 | 0.8871 | 0.8240 | 0.76 |
| **docs2md 0.4.1** | **0.8827** | **0.9262** | 0.8107 | 0.7929 | 1.0 |
| opendataloader-hybrid-hydrogen | 0.8768 | 0.9260 | 0.7958 | 0.7685 | 5.07 |
| marker | 0.8608 | 0.8897 | 0.8076 | 0.7956 | 53.93 |

---

## 3. Full OmniParseBench（2,937 页 / 16,288 条）：docs2md vs Indra OCR 1.2.0

固定口径：`omni-parse-bench` **1.7.0**、数据集 commit **d70182b9**、`opb grade`、
保留页眉页脚、200 dpi、auto 模式；覆盖 2,937/2,937 页、16,288 条测试，`coverage 1.000`。
headline = text / tables / layout 三族均值。

| Version and settings | headline | text | tables | layout |
|---|---:|---:|---:|---:|
| **docs2md 0.4.1** | **73.4** | **63.7** | 66.6 | 89.7 |
| Indra OCR 1.2.0，math enabled（对方公布） | 78.9 | 68.0 | **75.9** | **92.7** |
| Indra OCR 1.2.0，`--no-math`（对方公布） | 71.6 | 45.7 | 76.0 | 93.0 |

判读（三档比较）：

1. **对 `--no-math`：总分领先 0.6 分（72.2 vs 71.6），但结构完全不同** ——
   text **+14.9**（60.6 vs 45.7），tables **−10.0**，layout −3.0。
   也就是说：**公式读者让我们在文本族上大幅超过"关掉数学"的原生 Indra**，
   而表格族仍差约 10 个点。这是一笔"用表格换文本"的交易，分数恰好抵消。
2. **对 math-enabled：差 6.7 分**，构成为 tables −9.9、layout −2.7、text −7.4。
   Indra 打开了数学时的 text 68.0 说明它自己的公式读者比我们更强
   （我们的 `mathcls` 选行 + 0.9 平均置信阈值偏保守，且拒读后不回退到别的读法）。
3. **layout 落后 2.9 分**：整页版面的块顺序/块边界仍是我们与原生实现的最后一段差距
   （端点层 det/rec/order/TSR 的数学部分已与上游逐字节一致，见内部 QA 记录）。

分数构成（我们，按测试族的通过数）：

| 族 | 通过 / 总数 | 通过率 |
|---|---:|---:|
| text（present / order / repeat） | 5,415 / 8,499 | 63.7% |
| tables（table_cell） | 3,589 / 5,386 | 66.6% |
| layout（layout_kind） | 2,156 / 2,403 | 89.7% |

### 3.1 路由变更：移除 L2-PP-OCRv6，L2 改指 VLM

PP-OCRv6 已从路由路径移除（`docs/routing.md` 的测量：CJK 上 0.6289 vs 0.4836、
整类困难页 −91、oracle 天花板 +0.2 分、实际净收益 0）。现在 **L2 就是 VLM**：
无文本层页（`[route] scans_to_vlm`）、串行链提前停止的页、以及完整但弱的读数
（`[l2] min_chars` / `hard`）三处入口；**未配置 `[l2] base_url` 时整级不生效**。

本机未配置 VLM，因此这次变更在基准上是 no-op：全量 OPB headline **72.2 不变**
（text 60.6 / tables 66.0 / layout 90.0 逐项相同），opendataloader-bench
**0.8786 / 0.9225 / 0.8124 / 0.7824 逐项不变**，OPB-48 门禁 0.7326 不变。
（其后的权重升级到 indra v1.2.0 又把全量推到 72.4、OPB-48 推到 0.7382，见 §3.2。）
逐页只有两处差异：15 页的 tier 字符串改写（13 页原 L2 页 + 2 页 table-keep 的块来源），
以及 `large_format-odot_SP1311-12_p1` 少 1 条 text 测试（该页此前由 PP-OCRv6 读出，
现在保留 L1 的局部读数）——这是移除 PP 的必然代价，也是它唯一的可见代价。

### 3.2 权重升级：indra v1.2.0 的全部 29 个文件

审计发现"旧识别权重更好"其实是我们移植里的 bug（beam 搜索拿到的是概率而非对数概率，
只在 v1.2.0 的 3 输出识别器上触发，会把重读行抹成空行）。修复后 v1.2.0 全面领先：

| 组合 | OPB-48 | 全量 OPB |
|---|---:|---:|
| v1.1.0 识别器（bug 休眠） | 0.7326 | 72.2（60.6 / 66.0 / 90.0） |
| v1.2.0 权重，修复前 | 0.7052 | 71.2（61.2 / 63.7 / 88.6） |
| **v1.2.0 权重，修复后** | **0.7382** | **72.4（61.7 / 65.8 / 89.7）** |
| + 保留页眉页脚 | 0.7382 | 72.8（63.0 / 65.8 / 89.7） |
| + 行内公式 + prose splice | 0.7382 | 73.0（63.6 / 65.8 / 89.6） |
| **+ 转向校验（现状）** | 0.7382 | **73.4（63.7 / 66.6 / 89.7）** |

根因、与上游的全部差异、以及同页对照见 [`port-vs-upstream.md`](port-vs-upstream.md)。

逐套件（我们 vs `--no-math` 的关键对照物件）：

| 套件 | 测试数 | 我们的通过 | 说明 |
|---|---:|---:|---|
| `tables_derived` | 5,427 | 3,733 | 出版方标记的表格，最难 |
| `olmo_arxiv_math` | 3,272 | 2,092 | 公式族，文本层融合的主战场 |
| `synth_copies` | 1,881 | 1,307 | 合成扫描件 |
| `olmo_table_tests` | 718 | 503 | 表格结构 |
| `multiling_finepdfs` | 676 | 583 | 多语种（非拉丁脚本） |
| `olmo_old_scans_math` | 450 | 136 | 劣质扫描 + 手写风格公式（硬边界） |
| `handwriting_samples` | 324 | 56 | 手写（需专门权重，当前不在范围内） |

---

## 4. 一句话定位

* 对 **pdf-inspector**：**综合与阅读顺序更好**（0.8786 / 0.9228 vs 0.875 / 0.915），
  以 0.25 s/doc 的速度代价换来结构页的表格 HTML 与标题层级；
  表格结构 TEDS 只差 0.31 点（0.8109 vs 0.814；图片型表格仍是硬边界）。
* 对 **Indra OCR 1.2.0**：总分高于它的 `--no-math`（72.2 vs 71.6），
  但用**纯 Rust 单文件、无 ONNX Runtime/Python** 的实现，在**文本族上反超 14.9 分**、
  在表格族落后 10.6 分；与 math-enabled 版差 7.0 分（公式读者与版面是剩余差距）。

---

## 5. 复现

```bash
# 构建（纯 Rust，无外部运行时）
cargo build --release                     # 权重嵌入：单文件
cargo build --release --no-default-features --features indra   # 16 MB + models/

# opendataloader-bench（200 篇）
ODL_BENCH=/tmp/odl-bench scripts/bench_opendataloader.sh
#   → prediction/docs2md/evaluation.json（overall / NID / TEDS / MHS / speed）

# Full OmniParseBench（2,937 页 / 16,288 条）
OPB_DATASET=/tmp/opb_d701 OPB_PY=/tmp/opb17/bin/python scripts/bench_opb_full.sh
#   → run/unit_tests/summary.json（headline + 三族）
```

被测引擎的环境：x86_64、64 核、8 路页面并行；opendataloader-bench 的速度是单进程
逐文档墙钟（与评测器自身的 speed 口径一致）。

---

## 6. 已知边界（不做隐藏）

1. **图片型表格**：无文本层 → TEDS=0（opendataloader-bench 9 篇）。图像表格识别需要
   看得见像素的读者：路由上已接 **L2-VLM**（`[route] scans_to_vlm`），本机未配置 VLM 时为 0。
2. **手写**（`handwriting_samples` 324 条、`frbench_handwriting` 84 条）：需要专门的手写权重
   或 VLM；同理，配 `[l2] base_url` 后由 L2-VLM 承接，纯本地引擎不在范围内。
3. **劣质扫描 + 数学**（`olmo_old_scans_math`）：OCR 本身就读不对字符，公式读者无源可用。
4. **表头归属**：表格 HTML 的 `<th>` 带来自 TSR 的列跨度；当三条表头行被模型读成一格时，
   gold 的多级表头路径对不上（`tables_derived` 里约 800 条 `wrong heading/column`）。
   这是当前表格族最大的单一缺口，属模型侧。
5. **数学读者偏保守**：平均置信 < 0.9 即拒读；`math_accept_head` 会在 layout 之后对表格块
   片段按 `in_table=1` 重判并回退，但 `present` 仍有约 1,294 条 `equation not found`。
