# 我们的 Indra 移植 vs 原生 indra-ocr 1.2.0

> 起因：用 v1.1.0 的识别权重反而比 v1.2.0 分数高，这不合常理。审计结果：**是我们移植里
> 的一个 bug**，不是模型的性质。修好之后 v1.2.0 权重全面更好（全量 72.4 vs 72.2，
> OPB-48 0.7382 vs 0.7326）。本文记录根因、证据，以及与上游仍存的全部差异。

## 1. 根因：LM 束搜索拿到的是概率，不是对数概率

* 位置：`src/l1/indra/rec.rs` 的 3 输出分支（`ids, lengths, logits`）里，我们自己对
  logits 做 softmax，然后把 **概率**填进 `blank_v` / `topv_v`；而 `beam_search`
  (`src/l1/indra/lm.rs`) 按上游 `ctc.py` / `lm.py` 的契约，把这两个数组当作
  **对数概率**：它用 `b0 > ln(0.999)` 判定"这一步几乎肯定是 blank"，用
  `v >= ln(cand_floor)` 过滤候选，并把各步相加。
* 后果：概率 ≥ 0 > `ln(0.999)` ≈ −0.001，**每一步都被判成"确定是 blank"**，束搜索不展开
  任何候选，返回空前缀 → 该行文本变成 `""`，而 `conf` 仍然是从贪心结果算出的高置信度，
  于是这一行被"成功地读成空"。
* 触发条件：只有走 **beam 重读**的行受害，即贪心置信落在 `[0.5, 0.9/0.95)` 的行；
  且只有 3 输出的导出会走这条路 —— **正是 v1.2.0 的 `rec*.onnx`**。我们内嵌的 v1.1.0
  识别器是 6 输出（`conf/blank/topv/topi` 由模型直接给出，本来就是对数概率），
  所以这个 bug 在旧权重下完全休眠。
* 于是"旧权重更好"是一个假象：新权重每页有若干行被这条路径抹成空行。

修复（`rec.rs`）：合成 blank/topv 时取对数（`ln p`，`p=0` → `−∞`），`conf` 仍保留
峰值概率；`blank_v` 改成始终是 `P(blank)` 的对数（原来只在 argmax==0 时才赋值）。

### 修复后的实测

| 组合 | OPB-48 | 全量 OPB |
|---|---:|---:|
| v1.1.0 识别器（bug 休眠） | 0.7326 | 72.2（60.6 / 66.0 / 90.0） |
| **v1.2.0 权重 + 修复前** | 0.7052 | 71.2 |
| **v1.2.0 权重 + 修复后** | **0.7382** | **72.4（61.7 / 65.8 / 89.7）** |
| 再修复"丢弃页眉页脚"（现状） | 0.7382 | **72.8（63.0 / 65.8 / 89.7）** |

指标对比（修复后 vs 旧的 72.2）：text **+1.1**（60.6→61.7，+94 条）、tables **−0.2**
（66.0→65.8，−11 条）、layout **−0.3**（90.0→89.7，−6 条），headline **+0.2**。
OPB-48 上 tables 0.6167→0.6333。ODL：overall 0.8786→**0.8828**（NID 0.9262、TEDS 0.8109、
MHS 0.7929）。

行动：**29 个权重全部换成 v1.2.0**（不再保留 v1.1.0 的 5 个），见
`assets/models/indra/SOURCE.md`。

## 1.1 原生能否复现官方 README 的分数？——能（text/tables 逐项吻合）

用原生 `indra-ocr 1.2.0` 在本机跑**全部 2,937 页**（`--dpi 200 --math`，16 核，3 分 50 秒），
md 直接喂同一个 OPB 记分器（不含 blocks，故 layout 一栏对它为 0）：

| 原生 indra 1.2.0 | text | tables |
|---|---:|---:|
| 默认（丢页眉页脚） | 66.54 | 75.86 |
| **`--keep-furniture`** | **67.96** | **75.86** |
| 官方 README 公布 | 68.0 | 75.9 |

**结论：text 与 tables 完全复现**（68.0 / 75.9），前提是 `--keep-furniture` —— OmniParseBench
的评测口径把页眉页脚算作内容，官方那一行就是带这个开关跑的。layout 92.7 无法在 md 模式复现：
它需要每页的 `blocks`（原生 json 模式 + 一个把行框转 block 的适配器），我们仓库里没有那个适配器。

顺带发现的我们的问题：我们把 `keep_furniture` **硬编码成 false**，等于主动丢掉 gold 里的
页眉页脚。改成 true 后：全量 text 61.7 → **63.0**、headline 72.4 → **72.8**；ODL overall
0.8786 → **0.8828**（MHS 0.7829 → 0.7929）。这一条已修（`mod.rs`），是"10 个差异"里
**已经消除**的一条。

## 1.2 仍存的差异对得分的影响（按套件归因）

同一批 2,937 页、同一个记分器（无 blocks），逐套件 text / tables：

| 套件（text 条数） | 原生 | 我们 | 差 | 对应差异 |
|---|---:|---:|---:|---|
| `olmo_arxiv_math`（2,830） | 67.3 | 60.8 | **−6.5** | 行内公式未切分、数学选行过宽、`splice_prose` 缺失 |
| `tables_derived`（184） | 89.1 | 73.4 | **−15.7** | 表头带/`table_heads`、TSR 细节 |
| `tiny_plans`（351） | 92.3 | 76.6 | −15.7 | 小字号行的 det/crop 边界 |
| `forms_filled`（77） | 92.2 | 77.9 | −14.3 | 表单密集行的分组 |
| `rotation_skew`（312） | 83.0 | 76.9 | −6.1 | 缺 `read_turn`/`read_half_turn` |
| `multiling_finepdfs`（465） | 81.5 | 80.4 | −1.1 | `rec_xscale`（RTL）—— 这套语料里影响不大 |
| **tables**：`tables_derived`（4,757） | 76.6 | 65.7 | **−10.9** | TSR 表头/合并策略 |
| **tables**：`olmo_table_tests`（580） | 75.9 | 65.7 | **−10.2** | 同上 |

（我们 `multilingual` 64.0 vs 原生 46.7、`large_format` +4.3 等少数套件是我们更好。）

**读法**：差异的影响不是均匀的 —— 表格（−10.9 / −10.2）与公式族（−6.5，条数最多）是主要
失分点；`rec_xscale` 在这套语料里只值约 1 个点；`keep_furniture` 已经修掉（值 +1.3 text）。
因此"修哪个最值"的排序与 §5 一致：先表头带/TSR，再行内公式，然后才是 RTL 与大页 tiling。

## 1.3 本轮修掉的（1/1b）与试过回退的（7）

| 改动 | 结果 |
|---|---|
| `rec_xscale_<group>`（RTL 裁剪拉宽 1.5×） | `multiling_finepdfs` text 80.43 → **80.65** |
| `pad_batch` 最小宽度 32（窄裁剪/单字符单元格） | `tiny_plans` text 76.64 → **76.92** |
| 合计（全量） | text 5,354 → **5,356**（+2），headline 72.827 → **72.834**；ODL 0.8828 不变 |
| 数学选行过滤（差异 7） | 行内公式 + splice 就位后重测：104 页 arxiv text 46.11 → 45.85，**仍然为负**，因此保留我们的策略（mathcls 单独决定），差异在代码里注明为**有意的策略差异** |
| 3 大页 tiling | 0.75 缩放的重叠分块检测 + core 过滤 + 片段合并，触发条件同上游（>4096 px 且中位行高 <9 px） | 612 页大页里**无一触发**（字号正常），实现就位、行为不变 |
| 5 手写路由（上游规则） | base 组先过 `hw.onnx`，命中行改用 `rec_hw`（hw 高度/窗口、mask_rules） | **移植完成、默认关**：68 页手写页 text 3.74 → 1.56（负），按测量留在 `HW_ROUTE=false` |
| 4 转向校验（`read_turn` / `read_half_turn`） | `orientation_probs` + 三种转向各读 8 条最长行比置信 | `rotation_skew` text 78.85 → **79.81**；全量 tables 65.8 → **66.6**（此前被误转的页读正了） |
| 2 行内公式（`math_span_img` 的列级 run + 逐 run 读 + splice） | **已实现**（`span_runs` + `splice_run`：阈值 0.5、`min_cols` 2、`merge_cols` 1、stride 4，run 的读数必须整段是一个公式且 `has_math`） | **已修**：104 页 arxiv text 45.85 → 46.11；全量 text 63.0 → **63.6**，headline 72.8 → **73.0** |
| 6 `splice_prose` + `restore_accents` | **已实现并接线**（对齐用 LCS 代替 difflib，`fold`/`look` 表覆盖拉丁-1 与常见西里尔/希腊形近字母） | 行内公式落地前实测为零（无作用点）；现在与行内公式一起生效。单测覆盖上游 docstring 的三例 |

## 1.4 表头带：试过的三个方向（都还没修好）

`tables` 差 9.3 分，其中约 8 分集中在 78 页的**表头单元格单字符**上
（例：`tables_derived-PMC5697379.1_doc-p3` 我们 `<th>6</th>`、上游 `<th>%</th>`；
OPB 的表头路径是严格的，heading 串里一个字符不同，其下 12 条 `*_head_*` 全挂）。

已排除／已试：

| 方向 | 结论 |
|---|---|
| `table_heads`（上游的表格头带开关） | 上游默认也是关，**不是差异** |
| 框几何 | 与上游同一位置、同一尺寸（21.5×15 pt 级），**不是分割问题** |
| `crop_line` 公式 | 与上游逐项一致（pad_y 窗口公式、out_w、AREA/LINEAR 选择） |
| 短行改用窗口-1 裁剪（`SHORT_LINE_RESCUE`） | **实测更差**：40 页表格 71.25 → 40.00，base 识别器依赖 tall 窗口的上下文；常量为 false |
| **输入像素（`D2M_CROP_DEBUG` 转储后逐像素比对）** | **两边几乎相同**：同一个框（31–32 × 63–64 px）、同一块渲染内容，ink 均值 238.1 vs 238.5，字形图案逐行一致 |
| `pad_batch` 最小宽度 32 | 已修（另见 §1.3），对本页无效 |

**试过的"新方法"（表头行整行重读再按列回填）**：把含 1–2 字符单元格的行按整行重读、再按 x 回填到各格。
结果**更差也更慢**：同一页 `Variables` 被读成 `Variable`（整行重读把字距挤掉了一个字母），`%` 仍是 `6`，
且每页从 2.1 s 涨到 28 s（每行一次 det+script+rec）。**已回退**。原因：整行重读的 CTC x 分布与单元格 x 并不严格对齐，
按 x 切片会串字；要可靠做法需要把"单元格↔列"的对齐做在 TSR 的网格里而不是事后按 x 切。

**第二次尝试（按"行内词数对齐"而不是按 x 切）**：仍然只替换 1–2 字符的单元格，但把整行读数的
**词**按顺序配给该行非空单元格（要求词数相等才改）。这次 `Variables` 保住了（结构对齐正确），
但 `%` 仍是 `6` —— 整行读也读成 `6`，说明这个字形被表格线压住，换上下文救不回来；
而且每行一次 det+script+rec 让该页从 2.1 s 涨到 14 s。**中性 + 高代价，再次回退**。

**结论（已用 `D2M_CROP_DEBUG` 验证）**：同一个框的裁剪像素与上游几乎一致
（31–32 × 63–64 px、ink 均值 238.1 vs 238.5、图案逐行相同），因此表头单元格的 `%`→`6` /
`𝑁`→`N` **不是裁剪或渲染差异**，而是这种"半格 + 表格线 + 噪声"退化裁剪上的**解码分叉**：
上游的读数恰好与 gold 一致，我们的没有。这一类的胜率差异不是照抄移植能补的，
需要更强的表头处理（例如把表头行整行读一次再对齐到单元格）——那是新方法，不是差异补齐。

`preproc::crop_line` 保留 `D2M_CROP_DEBUG=<dir>` 的 PGM 转储（无该环境变量时零开销），
后续任何裁剪级比对都可以直接复用它。

## 2. 与上游的一致性（已逐字节/逐公式核对）

* **检测**：`det_post.decode`（sigmoid 0.5、4-连通、最小面积 2、x 向 ±0.15·lh 扩张、
  grow 0）、`page_to_input`、自适应二次检测（9 px / 12 px / 2048）与 `picture_boxes`
  与 `det_post.py:120-176` / `pipeline.py:241-256` 一致。
* **识别输入**：`crop_line`（pad_y=(w(1+2p)−1)/2、PAD_X .3 / PAD_Y .2、`ch>h` 时 AREA、
  `out_w=clamp(8,4096)`、ink=1−g/255 + 深底反相）与 `rec_preproc.py:100-135` 一致；
  高窗口 `rec_window=3`、base 96 行、hw 144 行与图一致。
* **识别解码**：贪心 + 平均峰值置信、`MIN_CONF<=conf<gate` 时 beam 重读、beam 8、
  候选下限 3e-3、α .5 / β 1.5、并列时保留先到者 —— 与 `pipeline.py:855-871` / `ctc.py` 一致
  （**修好 §1 之后**）。
* **脚本分流**：4 类 softmax 的 argmax + `ROUTE_SURE 0.95`（严格 `>`）、UNSURE 双读、
  竖排页强制 cjk —— 与 `pipeline.py:1074-1108` 一致。
* **顺序/分块/表格**：`layout_post` 的 join_lines / split_blocks / rows / merge_wrapped /
  table_html / heads_plausible / furniture 丢弃都是逐函数移植；order 模型含 1.2.0 的
  `thumbs`/`has_img`；TSR 三模型 + 上游 `table_verify.py` 的 43 维判定逐块等价
  （历史上做过 5 块决策全同、42/43 特征逐值相同的验证）。
* **数学**：读门（16 维）、接受头（8 维 + `in_table` 重判）、编码-解码（含 KV cache）、
  批量切分参数与上游一致。

## 3. 仍然存在的差异（按影响排序）

| # | 差异 | 上游 | 我们 | 影响 |
|---|---|---|---|---|
| ~~1~~ | ~~`rec_xscale_<group>` 未实现~~ | 按组把裁剪横向拉宽（`rec_preproc.py:138-155`；`meta.json` 里 `rec_xscale_rtl: 1.5`） | **已实现**（`preproc::widen` + `meta.rec_xscale`，token x 也按缩放后宽度折算） | **已修**：`multiling_finepdfs` text 80.43 → 80.65 |
| 1b | `pad_batch` 无最小宽度 | 批次宽度下限 32（`MIN_BATCH_WIDTH`，`rec_preproc.py:130-141`） | **已实现**（`preproc::MIN_BATCH_WIDTH`） | **已修**：`tiny_plans` text 76.64 → 76.92；窄裁剪（单个 `%`、两位数单元格）不再被喂进过窄张量 |
| 2 | 行内公式切分未实现 | 用 `math_span_img.json`（height 32 / stride 4 / threshold .5 / min_cols 2 / merge_cols 1）切列级 run 再拼接 | 只算整行逐列均值，且这个均值目前**没有调用方**；文本层 tagger（`math_inline_line`）也无调用方 | 正文里夹公式的行不会被行内替换（`$…$` 只在整行公式上） |
| ~~3~~ | ~~大页检测分块~~ | >4096 px 且行高 <9 px 时切块检测（`pipeline.py:600-687`） | **已实现**（`det::detect_tiled`：0.75 缩放、1024 输入、128 重叠、core 取心、边缘片段按同排相接合并） | 本语料 612 页 >4096 px，但都是正常字号（中位行高 ≫9 px），**触发条��不成立**，故实测不变；对海报/图纸类语料才有意义 |
| 4 | `read_turn` / `read_half_turn` | 侧向文字兜底（SIDEWAYS_MASS 0.8，`pipeline.py:1403-1448`） | 只有 orient argmax>0.95 的整页转向；侧向行门（`sideways`）实测为负后删除 | 90°/180° 扫描页里的侧向字段可能漏读 |
| ~~5~~ | ~~手写路由~~ | 每页都跑 `hw.onnx` 判定行（`pipeline.py:812-828`），只从 base 组挑 | **已按上游规则移植**（base 组先行、hw 高度/窗口、掩掉表格线），**但默认关闭**：实测 68 页手写套件 text 3.74 → **1.56** | 记录在 `rec.rs::HW_ROUTE`；打开是一行常量 |
| ~~6~~ | ~~`splice_prose` / `restore_accents`~~ | 公式接受后把散文部分与被替换字符还原（`math.py:207-305`） | **已实现**（见 §1.3） |
| 7 | 数学选行条件 | 只考虑"以拉丁为主"或 MathRec 词表内的行（`pipeline.py:920-928`） | mathcls>0.5 即读（CJK/RTL 行也读） | **试过上游的过滤，为负已回退**：全量 text 63.0 → 62.9（`olmo_arxiv_math` −0.25、`olmo_old_scans_math` −0.46）。原因是上游的过滤与它的 `splice_prose` 配套——只有散文被还原后，少读几行才划算；我们先补 `splice_prose`（差异 6）再重试 |
| 8 | `layout_post` 的 `table_heads` / `tab` | 用表格头带做判定 | 恒 `None`（等于上游默认路径） | 无（等价默认） |
| 9 | 文档层 | 上游有 `document.py`（可文本书面页走文本层、`split_blocks`/`block_class` 全套） | 我们在 L0 用 pdf-inspector + 自己的文本层融合；仅 L1 用 Indra | 理论上等价路径，实测同页 17 块决策全同（2026-12 复核） |
| ~~10~~ | ~~家具（页眉页脚）~~ | `--keep-furniture` | ~~硬编码 `false`~~ → **已改为保留** | **已修**：text +1.3、headline +0.4、ODL +0.42 |

另外两处**我们多出来**的东西（上游没有，均为 A/B 有增益的）：学习式公式读门/接受头之外的
本地表格后滤（`table_postfilter`）、以及文本层融合（`layer_fusion` + 字符级层）。
它们只在 L0/L1 交界处生效，不改变 Indra 的内部判定。

## 4. 原生 vs 移植的同页对照（51 页子集，OPB 记分）

同一批页（15 页是历次 A/B 里出现差异的、36 页是同套件对照），`blocks=[]` 故 layout 恒 0：

| 引擎 | text | tables |
|---|---:|---:|
| 原生 indra 1.2.0（v1.2.0 权重） | 64.85 | 91.18 |
| 原生 indra 1.2.0（只 rec 用 v1.1.0） | **66.67** | 92.65 |
| 原生 indra 1.2.0（5 个都用 v1.1.0） | 64.85 | 92.65 |
| 我们（修复前，v1.1.0 权重） | 62.42 | 61.76 |

读法：
1. **原生也偏好旧 rec**（修复前我们得到的"旧更好"与原生同向）——但原生在两套权重之间
   只差 1.8 text，我们差 1.0 headline，量级由 §1 的 bug 放大。
2. **tables 的 30 点差距不是模型**：逐页核对全是"表头带"问题（例：
   `tables_derived-PMC5697379.1_doc-p3` 我们 0.00、原生 1.00，12 条 `t1_head_*` 全挂在
   表头路径上；那一页我们的 `<th>%</th>` 被读成 `<th>6</th>`，一个字符毁掉整组表头测试）。
   这正好对应 `tables_derived` 里约 800 条 `wrong heading/column` 的已知缺口。
3. 该子集偏向表格页，绝对分差不代表全量；全量上我们 text 61.7 vs 上游 68.0（math-enabled）。

## 5. 后续（按性价比）

1. **`rec_xscale`**（1 天）：读 `meta.json` 的 `rec_xscale_<group>` 并在 `crop_line` 之后
   横向缩放；直接影响 `multiling_finepdfs` 的 RTL 页。
2. **表头带**（模型侧/规则侧）：把 `table_heads` 接上，或让表头行的识别失败不连坐整组
   cell 测试（需要上游的判分细节，属评测口径）。
3. **行内公式**（1 天）：调用方接上 `math_span_img` 的列级 run + 拼接。
4. **大页分块检测**（半天）：`det` 前的 tiling。
5. 手写路由若回归，需先按 §3-5 的差异（只从 base 组挑行）改对，再谈阈值。

## 6. 复现

```bash
# 原生（两套权重）
/tmp/indra120/bin/indra-ocr --model-dir /tmp/up120     --out out120     --dpi 200 --math <pdfs...>
/tmp/indra120/bin/indra-ocr --model-dir /tmp/up_onlyrec --out out_onlyrec --dpi 200 --math <pdfs...>

# 我们
DOCS2MD_CONFIG=/tmp/all120.toml scripts/bench_opb_full.sh --work /tmp/opb14
```
