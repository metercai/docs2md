# 这些权重是哪个版本（逐文件核对）

本目录 29 个文件，**全部等于 v1.2.0**（逐字节）。核对对象是 HF 仓库
`datalab-to/indra-ocr` 的两个 tag：

| tag | commit | 文件数（该 tag 全部） |
|---|---|---:|
| **v1.2.0** | `b49cce01` | **36** |
| **v1.1.0** | `a1283c4b` | **22** |

**没有 v1.1.2 这个 tag**：项目文档里说的 "1.1.2" 是 `indra_ocr` 这个 **pip 包**的版本号，
它随包下载的权重就是 **v1.1.0** tag 的文件。所以"1.1.2 的权重" = v1.1.0 的权重。

## 1. 两个版本**不是一一对应**的

* v1.2.0 比 v1.1.0 多 **14 个文件**：`hw.onnx`、`rec_hw.onnx`、`rotcls.onnx`、
  `tsr_split/rel/refine.onnx`、`math_span.onnx`、`math_span.json`、`math_span_img.onnx`、
  `math_span_img.json`、`math_gate.json`、`math_accept.json`、`table_verify.json`。
* 两版**共有的 22 个**里，有 **9 个内容不同**：
  `rec.onnx`、`rec_cjk.onnx`、`rec_rtl.onnx`、`rec_world.onnx`、`lm.npz`、
  `order.onnx`、`math_enc.onnx`、`math_dec_init.onnx`、`mathcls.onnx`。
* 两版**完全相同**的关键文件：`meta.json`（字符集/字典）、`config.json`、`det.onnx`、
  `orient.onnx`、`script.onnx`、`lm_cjk.npz`、`lm_world.npz`、`math_meta.json`。

## 2. 本目录的 29 个文件是 v1.2.0 的模型集（去掉打包件）

v1.2.0 的 36 个里我们只收模型，跳过 7 个非模型文件：`config.json`、
`model.safetensors`（HF 打包用）、`README.md`、`LICENSE`、`.gitattributes`、
`math_dec_step.onnx`（旧版堆叠 cache 解码器，已被 `math_dec_step_kv.onnx` 取代）、
`math_span_img.json`（见 §4）。

**逐字节比对（sha256）**：**29 / 29 与 v1.2.0 完全一致**。

> 2026-12 曾保留 5 个 v1.1.0 文件（`rec*.onnx` + `lm.npz`），理由是它们当时分数更高。
> 2026-12-14 审计发现那是我们移植里的一个 bug（beam 搜索把概率当对数概率用，只在 3 输出的
> v1.2.0 识别器上触发），修好后 v1.2.0 全面领先：OPB-48 0.7382 vs 0.7326、全量 72.4 vs 72.2。
> 详见 `docs/port-vs-upstream.md`。

## 3. 为什么这 5 个保留 v1.1.0（混用是安全的，但不是免费的）

**混用安全的前提**：两版的 `meta.json` 与 `config.json` 逐字节相同 —— 字符表、
输入高度、输出宽度这些"识别器 I/O 契约"没变，所以 v1.1.0 的 `rec.onnx` 配 v1.2.0 的
`meta.json` 是可直接替换的（`rec_runs` 单测也钉住了 I/O 形状）。

**为什么仍然用 v1.1.0 的识别器**：v1.2.0 的更差，实测：

| 口径 | v1.1.0 识别器（现状） | v1.2.0 识别器 |
|---|---:|---:|
| 全量 OPB（2,937 页 / 16,288 条） | **72.2**（text 60.6 / tables 66.0 / layout 90.0） | 71.2（text 61.2 / tables 63.7 / layout 88.6） |
| OPB-48 门禁 | **0.7326**（0.6742 / 0.6167 / 0.9070） | 0.7052（0.6818 / 0.5500 / 0.8837） |

逐文件定位（OPB-48）：

| 只把这一个文件换成 v1.2.0 | overall |
|---|---:|
| `rec.onnx` | 0.7052 ← 与"换全部 5 个"完全相同 |
| `lm.npz` | 0.7326（逐位不变） |
| `rec_rtl.onnx` + `rec_world.onnx` | 0.7326（逐位不变） |

即：差异全部来自基础识别器 `rec.onnx`；v1.2.0 在文本上 +0.6 分，在表格上 −2.3 分、
版式 −1.4 分，净 −1.0（−163 条测试）。其余 4 个文件在这套语料上不触发。

## 3.1 只有 `rec.onnx` 必须旧、还是 5 个都得旧？

答案：**OPB-48 上只有 `rec.onnx` 需要旧；全量上"5 个都旧"比"只旧 rec"高 0.08 分。**

| 组合（其余 24 个始终是 v1.2.0） | OPB-48 | 全量 OPB |
|---|---:|---:|
| 5 个全旧（现状） | **0.7326** | **72.2**（60.6 / 66.0 / 90.0） |
| 只 `rec.onnx` 旧，`rec_cjk`/`rec_rtl`/`rec_world`/`lm.npz` 用 v1.2.0 | **0.7326**（完全相同） | 72.1（60.3 / 66.1 / 89.9） |
| 5 个全用 v1.2.0 | 0.7052 | 71.2 |

全量上"只旧 rec"的差异：text **−25**、tables **+8**、layout −2（共 57 页受影响，
集中在 `multiling_finepdfs` 的非拉丁脚本、`synth_copies` 合成扫描、`tiny_plans` 小字号——
这些正是 `rec_cjk`/`rec_rtl`/`rec_world`/`lm.npz` 起作用的地方）。

所以严格说：**不是"必须"，是"最好"**——保持 5 个旧版比只保 rec 高 0.08 分，
而把 4 个升到 v1.2.0 也几乎没有代价。当前选择是前者（分数优先）。

## 3.2 36 个 v1.2.0 文件里，哪些没用、为什么

| 没进本目录的文件 | 体积 | 为什么不用 | 是否验证 |
|---|---:|---|---|
| `config.json` | — | HF 打包元数据，参数已在 `meta.json` / `math_meta.json` 里按需读取 | 已核对：内容是 Hub 的推理配置，不含我们需要的权重参数 |
| `model.safetensors` | 大 | 非 ONNX 权重（给 transformers 用），与我们走 ONNX 无关 | 已核对：与 `rec.onnx` 同源参数的另一种序列化，本项目不加载 |
| `math_dec_step.onnx` | — | 旧版"堆叠 cache"解码器步，已被 `math_dec_step_kv.onnx` 取代 | 上游注释明写"same tokens as math_dec_step_kv，下载时跳过" |
| `math_span_img.json` | <1 KB | 只用于列级 run 切分；我们只取逐列概率均值（见 §4） | 已核对取值与代码常量一致（threshold 0.5 = `MATH_MIN`） |
| `README.md` / `LICENSE` / `.gitattributes` | — | 文档与打包件 | 不适用 |

## 3.3 反过来：目录里 29 个是否都"被用到"？

**不是。有 3 个模型当前不可达**（合计 **5.08 MiB**）：

| 文件 | 体积 | 曾经的入口 | 现状 |
|---|---:|---|---|
| `rec_hw.onnx` | 4.84 | 手写行路由（`[l1] hw_route`） | 该开关实测为负（手写套件 −8/408）后删除 → `ScriptRoute.hw` 恒为 false → `rec_hw` 永不执行 |
| `hw.onnx` | 0.18 | 手写判定头，只服务上面的路由 | 同上 |
| `rotcls.onnx` | 0.06 | 竖排/转向行（`[l1] sideways`） | 该开关实测 0…−1 后删除 → `if self.sideways` 恒假 → 该模型与 `rot.rs` 永不执行 |

它们仍会在 `init` 时 `Session::load`（占内存、占二进制/发布包），只是永不推理。
**清理动作待做**：删模型 + 删 `hw_lines` / `rec` 的 `"hw"` 分组 / `rot.rs` / 三个 `Session` 字段，
`ASSET_FILES` 29 → 26。这是纯删除（两条路径都恒假），但有约 300 行代码牵连，
因此单列为一个改动，不与本次版本核对混在一起。

## 4. `math_span_img.json` 为什么没进目录

上游用它配置列级公式 run 的切分（`height 32`、`stride 4`、`threshold 0.5`、
`min_cols 2`、`merge_cols 1`）。我们的移植只取该模型的**逐列概率均值**作为行级信号
（`math.rs` 的 `math_flags`），不做 run 切分，所以那几个参数没有意义；
`threshold 0.5` 与代码里的 `MATH_MIN` 一致。这是一个**已知的简化**，不是缺文件。

## 5. 复核

```bash
# 文件清单与内容（HF 的 lfs.oid 就是 sha256）
for f in $(ls assets/models/indra); do
  ours=$(sha256sum assets/models/indra/$f | cut -d' ' -f1)
  for rev in v1.1.0 v1.2.0; do
    up=$(curl -s "https://huggingface.co/api/models/datalab-to/indra-ocr/tree/$rev" \
      | python3 -c "import json,sys;d=json.load(sys.stdin);print(next((e['lfs']['oid'] for e in d if e['path']=='$f' and e.get('lfs')),''))")
    [ "$ours" = "$up" ] && echo "$f == $rev"
  done
done
```

## 6. 升级到 v1.2.0 识别器的前提

先修掉 v1.2.0 识别器在表格页上的退化（tables −2.3 分不是路由能补的），否则换上去只会
让 headline 从 72.2 掉到 71.2。当前结论：**保留 v1.1.0 的 5 个识别器/LM，其余全部 v1.2.0**。
