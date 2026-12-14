# 质量案例清单（回归用）

> 来源：2026-12-08/09 的 OPB-48 与 2623 页语料评测（见 `.hermes/qa/`、`.hermes/plans/`）。
> 每个案例都写清"谁对、依据是什么、如何复现"。**跨引擎 dice 不是质量指标**——案例 1 就是反例。

## 案例 1 · L0 原生文本优于 OCR（小升初简历）

- 文档：`小升初-五一小学-蔡现霖-简历V3`（9 页，89% L0）
- 现象：与 indra 的字符比 0.29、dice 0.42 —— 数字上"差很多"
- 真相：docs2md 的 L0 输出是干净的
  `姓名 蔡现霖 性别 男 出生年月 2010.08.02 民族 汉 教育ID号 16117832 …`；
  indra 在同页 OCR 出 `I 도변`、空表格、重复单元格
- 结论：**docs2md 更接近真值**，低 dice 来自 indra 的错误输出把分母撑大
- 复现：`target/release/docs2md --no-markers -o /tmp/x.md <fixture>小升初….pdf`
  与 `/tmp/d2m-review/corpus-indra.jsonl` 中同页 md 对比

## 案例 2 · 两行表头必须合并（已修复：I1-a）

- 页：`tables_derived-PMC10011611.1_doc-p3`（OPB-48）
- 修复前：表头被拆成两行，值所在列的标题是第二行的 `(%)`
  → 8 条测试报 `not under the headings 'Valid UMIs (%)'`
- 修复后：`<tr><th>Valid barcodes (%)</th><th>Valid UMIs (%)</th><th>Sequencing saturation (%)</th>…</tr>`
  → 该页 8 条全部通过
- 触发条件：第一行填满整行 + 第二行是"续行"（全为词组、无纯数字单元格）
- 修复点：`src/l1/indra/markdown.rs::merged_header`（单测 `table_two_row_header_merges_into_one_header`）

## 案例 3 · 两级表头 + 行分组（**表头已修复；行分组不可达**）

- 页：`tables_derived-PMC10011635.1_doc-p8`（12 条 tables 失败）
- gold 结构：列标题是**两级**（`["Serum metabolites (Mean ± SD)", "HF female"]`），
  行侧还有 **rowspan 分组**（`"Offspring at weaning"` 覆盖多行）
- 现状：docs2md 出的是扁平网格（每行一个 `<tr>`、行组标签只出现一次，无 `rowspan`）
  → 测试报 `not in the row groups 'Off…'`
- **已修复（I2-b）**：`nested_header()` 输出两级表头（分组标题保留 colspan、子标签单独一行 `<th>`、
  单列分组 `rowspan="2"`），单测 `table_nested_header_keeps_group_colspan`；OPB 不变、语料 dice ≥0.9997。
- **行分组不可达**：行组标签（"Offspring at birth/weaning"）在所有引擎的输出里都不存在；
  同一页 Python indra 也只有 2/14 通过、失败原因相同。gold 的信息超出 scan-OCR 可恢复范围。
- 结论：本页 12 条应记为"不可达样本"，不再通过表格启发式追。

## 案例 4 · 中文页必须走 PP-OCRv6（不许回流 L1）

- 语料：2623 页里 841 页（32%）由 `chain:cjk` 改道 PP-OCRv6
- 若把这些页交回 Indra 的 base 识别器（rusto 的 indraocr 预设即如此），
  中文页 dice 掉到 0.195（见 `.hermes/qa/2026-12-08-full-corpus-evaluation.md` §4.2）
- 结论：`cjk_direct_line_frac` 的收紧（L5/L3 阈值实验）必须先过本案例，
  不得为了省时延把中文页交回 L1

## 使用方式

改动涉及表格/路由/融合时，按上述 4 例逐条手查 + 跑 `scripts/opb48_eval.sh`（官方指标门禁）
与 `cargo test --test p8-gate`；任一条退化即回退。
