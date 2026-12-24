# HotpotQA 多跳检索评测报告

> **被测系统**：`ragbench-gpu` 集群网关（`POST /api/v1/queries`）
> **评测器**：`src/multihop_eval.py` + `scripts/eval_multihop.py`
> **测试集**：`data/hotpot/`（200 题 + 1999 篇语料）
> **报告整理时间**：2026-10-10 ｜ **判分口径**：`scorer_version = 2`

---

## 0. 结论摘要

| # | 结论 | 依据 |
|---|---|---|
| 1 | 最优配置是 **`l2` / 2 轮**，v2 口径答对率 **0.865** | §4、§9 |
| 2 | **检索是主要短板**：`answer_recall = 0.795`，理论上限约 0.97 | §8 |
| 3 | 表面"答错"的题里 **约四分之三是判分假阴性**，真实生成错误仅约 9/200 | §7 |
| 4 | 200 题样本下 **±2.5pt 属于噪声**，配置间小差异不可作为结论 | §5、§8 |
| 5 | **多跳确实有用**：单跳上限 0.61，2 轮提升到 0.865 | §4 |
| 6 | 判分口径 v2 修复了 Markdown 造成的假阴性，净翻正 7 条（同批回答） | §9 |

---

## 1. 测试集

### 1.1 来源

上游为 HuggingFace `hotpotqa/hotpot_qa`（**distractor** 配置）。该 split 的分布：

| split | 总数 | type=bridge | type=comparison | level |
|---|---|---|---|---|
| validation（本报告使用） | 7405 | 5918 | 1487 | 全部 `hard` |
| train（仅作对比） | 90447 | 72991 | 17456 | easy 17972 / medium 56814 / hard 15661 |

**只保留 `type == "bridge"`**：本评测用子串匹配判断答案对错，而 `comparison` 型问题的 gold answer 是
`yes` / `no`，`normalize` 之后 `"no"` 会成为 `"not"` / `"know"` 的子串，判分直接失效。

生成脚本：`scripts/make_hotpot_eval.py`（需要独立环境 `work/hotpot-venv`，因为 `datasets` 与项目
venv 的 `transformers` 版本冲突）。

### 1.2 规模与形态

| 项 | 值 |
|---|---|
| 题目数 | 200 |
| 题型 | 全部 `bridge` |
| 难度标注 | 全部 `hard` |
| 每题支撑文档数 | 恒为 2 |
| 语料文档数 | 1999（唯一标题 1999，即一标题一篇） |
| 文档字符数 | min 92 / median 537 / max 8311 |
| 超过 512 字符的文档 | 1072 篇（会被切成多 chunk） |
| 切分参数 | `text_chunk_size = 512`，`text_chunk_overlap = 128` |
| 切分后 chunk 总数 | 约 3477 |

### 1.3 关键设计：题库是"并集"，不是"每题 10 篇"

语料取 200 题各自 10 段候选项的**并集去重**。因此每道题是在 **1999 篇里检索**，而真正相关的只有
**2 篇**（`supporting_titles` 标注）——即 **2 篇正确证据 vs 1997 篇干扰**。若每题只看自己那 10 段，
检索过于简单，第二跳就失去意义。

副作用：一道题的干扰项可能是另一道题的正确答案（例如 `a-kiss-for-corliss-00006.md` 会干扰
`Kiss and Tell` 那条题）。

### 1.4 题目字段（`data/hotpot/questions.jsonl`）

| 字段 | 含义 |
|---|---|
| `id` | HotpotQA 原始 id |
| `question` | 发给网关的问题 |
| `gold_answer` | 标准答案（来自上游 `answer`），用于 `answer_correct` |
| `bridge_marker` | 第一条支撑句（桥接句），用于 `bridge_hit` |
| `answer_marker` | 含 `gold_answer` 的支撑句，用于 `answer_hit` |
| `supporting_titles` | 该题依赖的文档标题（恒 2 个） |
| `type` / `level` | 上游标注（全 `bridge` / 全 `hard`） |

`bridge_marker` / `answer_marker` **不是上游字段**，是本仓库为评测造出来的锚点。

---

## 2. 运行环境与数据准备

| 项 | 值 |
|---|---|
| 集群命名空间 | `ragbench-gpu` |
| 访问方式 | `kubectl port-forward svc/ragbench-gpu-ragbench-gateway 18001:8000` |
| 网关依赖 | embedding-text `:50051`、retrieval `:50052`、reranker `:50054`、media_preprocess `:50055` |
| Embedding 模型 | `jinaai/jina-embeddings-v5-omni-nano-retrieval`，revision `1aaf4d00`，dim 768 |
| 生成模型 | `deepseek-flash` |
| pipeline_revision | `ragbench-single-round-v1` |

**入库过程**

1. 删除网关里 57 篇旧的**合成**语料（`case_*`）。它们在 HotpotQA 查询下会排进 top-3（分数约 0.42），
   属于检索污染；删除可逆（`scripts/make_multihop_eval.py` 可重新生成）。
2. 上传 HotpotQA 语料：1964 篇新增（已有 35 篇重合），**1964/1964 成功，0 失败，耗时 338s**。
3. 合计入库 1999 篇。Markdown 加粗、标题等都在正文里，不影响 marker（marker 匹配的是引用正文）。

---

## 3. 评测配置

| 项 | 值 |
|---|---|
| 配置组合 | 轮数 `max_rounds ∈ {1,2,3}` × 停止策略 `stop_policy ∈ {l1,l2,l3}` = **9 组** |
| 每题每配置一次请求 | 9 × 200 = **1800 条有效结果** |
| `top_k` | 5（判分只看这 5 条 citation） |
| 并发 | 12 |
| 主 run 实际发出请求 | 1800 |
| `l3` 重跑请求 | 600（主 run 的 l3 批次损坏，见 §5.2） |
| v2 口径重跑 | 200（仅 `l2/2轮`，见 §9） |

### 3.1 指标定义

| 指标 | 定义 | 对应环节 |
|---|---|---|
| `bridge_recall` | `bridge_marker` 出现在任一 citation 正文里的题目比例 | 检索 |
| `answer_recall` | `answer_marker` 出现在任一 citation 正文里的题目比例 | 检索 |
| `answer_accuracy` | `gold_answer` 出现在生成答案里的题目比例 | 生成 |
| `single_hop_solvable` | `max_rounds=1` 时的 `answer_recall`，题集难度体检 | 题集 |
| `avg_hops` | 平均实际跳数（轮数 = 1 时为 0，不走多跳循环） | 策略 |
| `stop_reasons` | 每跳触发停止的原因（见下） | 策略 |
| `errors` | 请求失败被剔除的条数（**不进 recall / 正确率分母**） | 基础设施 |

匹配方式：两边都做 `normalize()`（转小写 + 去掉所有空白），然后判断 marker / gold 是否为子串。
**句子级、后端无关**，不看文档 id 或 chunk id。

停止原因：`converged`（本跳无新证据）、`score_saturation`（rerank 分数达阈值）、
`evidence_sufficient`（L3 的 LLM 裁判判定证据已够）、`max_rounds`（达轮数上限）。

---

## 4. 结果：九配置总表（v1 口径）

`single_hop_solvable = 0.61`

| policy | 轮数 | cases | err | bridge_recall | answer_recall | answer_accuracy | avg_hops | p50 (ms) | p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| l1 | 1 | 200 | 0 | 0.820 | 0.610 | 0.675 | 0 | 14822 | 20284 |
| l1 | 2 | 200 | 12 | 0.814 | 0.798 | 0.803 | 2 | 29483 | 60178 |
| l1 | 3 | 200 | 0 | 0.775 | 0.800 | 0.810 | 2.95 | 43749 | 44740 |
| l2 | 1 | 200 | 0 | 0.820 | 0.610 | 0.695 | 0 | 14770 | 15553 |
| **l2** | **2** | 200 | 0 | 0.830 | 0.800 | **0.835** | 2 | 29213 | 30489 |
| l2 | 3 | 200 | 0 | 0.810 | 0.800 | 0.815 | 2.3 | 29727 | 44725 |
| l3 | 1 | 200 | 0 | 0.820 | 0.610 | 0.680 | 0 | 14755 | 15456 |
| l3 | 2 | 200 | 0 | 0.845 | 0.750 | 0.790 | 1.5 | 26940 | 29989 |
| l3 | 3 | 200 | 0 | 0.820 | 0.745 | 0.810 | 1.69 | 27941 | 44280 |

> 注：`l3` 三行来自独立的干净重跑（`multihop_hotpot200-l3`），已替换主 run 中损坏的 l3 批次。

### 4.1 停止原因分布

| 配置 | 停止原因（题数） |
|---|---|
| l1 / 2 轮 | `max_rounds` 179，`converged` 9 |
| l1 / 3 轮 | `max_rounds` 136，`converged` 64 |
| l2 / 2 轮 | `max_rounds` 187，`converged` 13 |
| l2 / 3 轮 | `score_saturation` 128，`max_rounds` 43，`converged` 29 |
| l3 / 2 轮 | `evidence_sufficient` 100，`max_rounds` 92，`converged` 8 |
| l3 / 3 轮 | `evidence_sufficient` 103，`score_saturation` 58，`max_rounds` 22，`converged` 17 |

---

## 5. 逐配置解读

1. **单跳（轮数 = 1）**：答对 0.675 ~ 0.695，`answer_recall` 0.61，与 `single_hop_solvable` 一致——
   约 39% 的题确实需要第二跳。
2. **两跳是性价比最高的点**：`l2/2轮` 答对 0.835（v2 口径 0.865），p50 约 29s。
3. **加到 3 轮基本不涨、还变慢**：`l2/3轮` 有 128/200 是"分数饱和"提前停；`l1/3轮` 平均跳数 2.95、
   p50 43.7s，答对率反而没有提升。
4. **`l3` 跳数最少但准确率不更高**：`l3/2轮` 平均跳数 1.5（100/200 被 LLM 判"证据够"提前停），
   答对 0.790——提前停省了时间，但没有换来更准。

### 5.1 基础设施错误

只有 `l1/2轮` 残留 12 条 `RERANK_TIMEOUT (HTTP 504)`（约 0.7%，集中在一段 4 秒突发）。
这些样本被排除在分母之外。

### 5.2 一次必须记住的踩坑

主 run 的 `l3` 批次出现了 **398/400 条 `HTTP 503`**，导致 `l3/2轮`、`l3/3轮` 的汇总在极少数成功样本上
算出 1.0 / 0.0 这种无意义数字。**只看汇总表而不看 `err` 列会直接得出错误结论**。已用干净重跑替换。

---

## 6. 深挖：`l2 / 2 轮`（200 题）

### 6.1 交叉表（v1 口径）

| bridge_hit | answer_hit | answer_correct | 题数 |
|---|---|---|---|
| T | T | T | 125 |
| T | T | **F** | 22 |
| T | F | T | 16 |
| F | T | T | 10 |
| F | F | T | 16 |
| T | F | F | 3 |
| F | T | F | 3 |
| F | F | F | 5 |

**条件正确率**

| 条件 | 题数 | 答对 | 条件正确率 |
|---|---|---|---|
| `answer_hit = True`（证据已进引用） | 160 | 135 | 84.4% |
| `answer_hit = False`（证据没进引用） | 40 | **32** | **80.0%** |

第二行是关键：**证据没进引用，模型仍有 80% 答对**——这是记忆泄漏（或 marker 匹配失效）的信号，
说明 `answer_accuracy` 不能被当作"检索 + 生成"的真实水平。

### 6.2 33 条判错例的归因

| 归因 | 题数 | 性质 |
|---|---|---|
| Markdown 加粗打断子串匹配 | 4 | 判分 bug（v2 已修） |
| 别名 / 昵称 / 全称 / 简称 | 6 | 判分过严（模型答对） |
| 公司后缀 / 缩写（Inc. / Ltd. / F.C.） | 3 | 判分过严 |
| 头衔 / 军衔被 gold 带进来 | 2 | 判分过严 |
| 同义词（`conscription` vs `the draft`） | 1 | 判分过严 |
| 符号 / 标点 / 词序（`&` vs `and`、尾逗号） | 3 | 判分过严 |
| 生成不稳定（重跑即命中） | 4 | 随机性 |
| 判分边界（`North African Arab` vs `Tunisian`） | 1 | 存疑 |
| **真实答错** | **9** | **真问题** |

合计 33 条，其中 **约 19 条是判分口径造成的假阴性**。

### 6.3 九条真实错误明细

| id | gold | 模型输出 | 错因 |
|---|---|---|---|
| `5abf63f15542997ec76fd3ea` | `October 1922` | 1923 | 时间答错 |
| `5ae67dba55429908198fa5f0` | `48,982` | MSA 人口 1,324,108 | 指标口径搞错 |
| `5a85fb085542994775f606de` | `Ronald Shusett` | 未给出执行制片人 | 没答出 |
| `5a77c1505542997042120b1b` | `"We'll Burn That Bridge"` | 称"文档里没写" | 弃权 |
| `5ade69e455429975fa854ec5` | `Tinu Suresh Desai` | Vikram Bhatt | 主体搞反（问"合作者"，答了提问里那位） |
| `5adf58f15542993a75d264d2` | `"The Comic Strip Presents..."` | Filthy Rich & Catflap | 答成另一部剧 |
| `5a713ea95542994082a3e6e4` | `Apalachee` | Ais | 实体不同（可能数据集有歧义） |
| `5a8325b35542990548d0b18f` | `Kathryn Jean Martin` | Kathy Sullivan | 实体不同 |
| `5a8b8b3155429949d91db5d7` | `business` | valuation / investing | 措辞/范围偏差 |

---

## 7. 检索侧分析

### 7.1 理论上限：marker 被分块切断

复现本地切分逻辑（先按原文切 512/128，再 normalize 匹配）后统计：

| 指标 | 丢失题数 | 比例 |
|---|---|---|
| `bridge_marker` 跨块被切断 | 5 | 2.5% |
| `answer_marker` 跨块被切断 | 6 | 3.0% |
| 两个 marker 都完整 | 191 | **95.5%** |

即 `bridge_recall` 的理论上限约 97.5%，`answer_recall` 约 97.0%，**联合上限 95.5%**。
这部分是切分策略的固有损失（想修就得按句子边界切）。

### 7.2 实测与上限的差距

`l2/2轮`：`answer_recall = 0.80`，上限 0.97 → **约 17pt 是纯召回/排序失败**，与切分无关，是可修复空间。

### 7.3 运行间的波动

同一配置（`l2/2轮`）两次运行的检索指标：

| 运行 | bridge_recall | answer_recall |
|---|---|---|
| v1 主 run | 0.830 | 0.800 |
| v2 重跑 | 0.805 | 0.795 |

**判分逻辑没有改动检索侧**，这 2.5pt 的差异来自第二跳 query 由 LLM 改写、每次不同。
结论：**n = 200 时，±2.5pt 是噪声**，不要据此选择配置。

---

## 8. 判分口径 v2 与重跑结果

### 8.1 改动内容

| 版本 | 变化 |
|---|---|
| v1 | 原始口径：`normalize(gold) ⊂ normalize(answer)`，保留标点与格式标记；结果只落布尔值 |
| **v2** | 比对前剥离生成答案里的行内 Markdown 标记（`*` `_` `` ` `` `>` `#`）；记录里新增 `answer` 与 `citation_texts`，支持离线重放 |

两条**刻意保留**的边界：

1. **只清洗预测侧**。`gold_answer`、`bridge_marker`、`answer_marker` 与 citation 正文都不清洗——
   一旦放宽 citation 侧，`bridge_recall` / `answer_recall` 会跟着变松，而它们本来想表达的是
   "有没有找到原文"。
2. **`normalize()` 保持不变**。它同时服务 marker 匹配，动它等于同时改两条链。

v1 / v2 的检索指标应当**逐位相同**；若不同，说明改动越界了。

### 8.2 重跑结果（`l2 / 2 轮`，`top_k=5`，并发 12）

| 指标 | v1（旧） | **v2（新）** |
|---|---|---|
| `answer_accuracy` | 0.835 | **0.865** |
| `bridge_recall` | 0.830 | 0.805 |
| `answer_recall` | 0.800 | 0.795 |
| `avg_hops` | 2 | 2 |
| `latency_p50_ms` | 29213 | 29070 |
| `latency_p95_ms` | 30489 | 29918 |
| `errors` | 0 | 0 |

### 8.3 把改动效果单独摘出来

对**同一批 200 条回答**分别用两种口径重算：

| 口径 | 答对 | 比例 |
|---|---|---|
| v1（不清洗 Markdown） | 166 / 200 | 0.830 |
| v2（清洗 Markdown） | 173 / 200 | 0.865 |
| **仅由本次改动翻正** | **7 条** | +3.5pt |

> 注意：Markdown 翻正的条数在不同运行间会变（旧跑 4 条、本次 7 条），因为模型"加不加粗"本身
> 也有随机性。所以 §8.2 表里 v1 → v2 的 +3.0pt 里，只有约 3.5pt 是口径修正，其余是运行噪声。

### 8.4 记录新增字段

| 字段 | 说明 |
|---|---|
| `scorer_version` | 判分口径版本（当前 `"2"`） |
| `answer` | 生成的原始答案文本 |
| `citation_texts` | 引用正文，用于离线重算召回 |

代价：每条记录约从 0.5KB 涨到 3KB。收益：**换判分口径可以直接对旧产物重放，不必回网关重跑**。

### 8.5 有效性门槛（quality gate）

只报吞吐不看质量，就会出现"少跳一跳、少答几题、答案截短"换来好看 P50 的假优化。
`scripts/eval_multihop.py --reference <旧 run>` 把一次运行和一条**固定基线**对比，
任何一项掉出区间就判失败，进程退出码非 0（结果文件仍然落盘，方便复查）：

| 检查项 | 方向 | 默认容差 |
|---|---|---|
| `answer_accuracy`（**相对基线正确率**，核心项） | 相对基线不得低于 `1 - 容差` | 2% |
| `answer_recall` / `bridge_recall` | 同上 | 3% |
| `avg_hops` | 掉太多 = 抄近路，超区间上沿只告警 | 10% |
| `mean_answer_chars` | 明显变短 = 答案被截断，变长只告警 | 15% |
| `error_rate` | 失败率不得高于基线 | 2 个百分点 |
| `answer_coverage` | 进入判分的题数不得减少（防止丢掉难题刷正确率） | 2% |

基线文件：`data/eval/multihop_reference-l2v2.json`（`l2` / 2 轮，200 题，正确率 0.865）。
它可以由 `results/eval/*.jsonl` 用当前判分口径**离线重算**生成，不必手工抄数字。
`--gate-tolerance answer_accuracy=0.05` 可临时放宽单项；`--no-gate` 只报告不判成败。
基线只对 `(stop_policy, max_rounds, generation_model)` 完全相同的配置生效，其它组显示
"no reference row; not gated" 并列出基线里有哪几组。

**配置键里必须带生成模型。** 每次运行都记录网关实际返回的 `model`；基线行也带该字段
（`data/eval/multihop_reference-l2v2.json` 标的是 `deepseek-chat`）。检索链路一行没改、
只把答案模型换成更便宜的一个，正确率和答案长度就会整体平移——那是换了一个被测系统，
不是管道退化，应当为它单钉一条基线。

**2026-10-11 的实测对照与结论。** `results/eval/multihop_hotpot200-l2v2-mhfix.jsonl`
相对本基线掉 6 个点（正确率 0.865 → 0.805、答案长度 307.6 → 213.3 字符、
P95 29.9s → 69.0s），而它相对基线同时改了三项：答案模型（`deepseek-chat` →
`qwen3.7-flash`）、reranker 候选池（`maxCandidates` 10 → 100）、网关镜像（多了跨跳
证据排序修复）。用**旧镜像 + 其余配置不变**做单变量对照
（`results/eval/multihop_hotpot200-l2v2-prefix.jsonl`，镜像 `cpu-20261011-visual-generation`）：

| 对照 | 正确率 | 答案长度 | 配对翻转 |
|---|---|---|---|
| 旧镜像（无语义排序修复） | 0.810 | 212.4 | — |
| 新镜像（含该修复） | 0.805 | 213.3 | 8 升 / 7 降 |
| 基线（`deepseek-chat`，`maxCandidates=10`） | 0.865 | 307.6 | — |

结论：**网关侧那次修复是中性的**（净值 −1 题，答案长度持平），掉分来自换答案模型；
`maxCandidates` 10 → 100 的单独贡献尚未测（它同时把 P95 从 29.9s 推到 60~69s，
值不值得要单独做一次对照）。因此门槛锚点按模型分成了两行（见 §8.5 上表所在文件），
换模型应当另钉锚点，而不是判 FAIL。

顺带排除掉一个初判：同一时段 MMQA 语料入的是**同一个 Milvus 集合**（MMQA 段约占索引
42%），确实会抢走 HotpotQA 的最终证据位（实测 top-5 里 4.6% 的位置被 MMQA 占用，
15% 的题至少丢一个位置）。但把它与掉分交叉比对后可以排除为主因：首跳证据被 MMQA
占位的 31 道题里，旧代码 100% 答对、新代码 96.8% 答对，19 个"对→错"翻转里只有
1 个来自这组。**跨数据集共用一个索引仍是评测设计上的真问题**（以后每加一个数据集都会
再次移动所有数字），但这次的 6 个点不是它造成的。

配合 `--replay <旧 *.jsonl>` 可以**不发请求**地用当前口径重算一遍质量与门槛：
例如重放 v1 产物会得到 `l2/2轮` 正确率 0.835，门槛立刻判 FAIL（相对 0.865 的基线只有
0.965），同时因为 v1 记录里没有 `answer` 字段，答案长度一项标记 `skipped` 而非误判截断。

---

## 9. 已知问题与改进建议

| 优先级 | 问题 | 影响 | 建议 |
|---|---|---|---|
| P0 | 生成有随机性 | 同一配置重跑，200 题里约 4 条判定会变；Markdown 条数在 4~7 之间浮动 | 固定 `temperature=0` 或固定 seed；或每题多次采样取多数 |
| P0 | 判分是"字符串等价"而非"语义等价" | 别名 / 后缀 / 同义词 / 头衔造成约 19/200 假阴性 | 另报 **EM / token-F1**；别名类用 LLM 裁判兜底；**不要继续加正则** |
| P1 | 记忆泄漏未量化 | `answer_hit=False` 的 40 题里 80% 仍答对 | 补**闭卷基线**（不给检索直接答），真实增益 = 0.865 − 闭卷正确率 |
| P1 | 检索失败定位不到层级 | 不知道 17pt 差距里有多少是"没进候选池"还是"没进 top-5" | 在记录里落盘候选池规模与金标准的排名 |
| P2 | 分块按字符切，切断 marker | bridge 2.5% / answer 3.0% 不可恢复 | 按句子边界切分 |
| P2 | 样本量偏小 | 1 题 = 0.5%，±2.5pt 是噪声 | 扩到 500+ 题 |
| P2 | 只有 hit/not，没有排序质量 | 命中排第 1 还是第 5 一样；多余引用不扣分 | 增加 MRR / NDCG / precision |
| P3 | `RERANK_TIMEOUT` 偶发 | `l1/2轮` 12 条（0.7%），样本被剔除 | reranker 超时重试或调大超时 |
| P3 | 结果落盘不含原始输出（v1 起） | 分析必须重跑流水线 | v2 已修（§8.4） |

---

## 10. 复现命令

```bash
# 0) 端口转发（另开一个持久终端）
kubectl port-forward -n ragbench-gpu svc/ragbench-gpu-ragbench-gateway 18001:8000

# 1) 生成测试集（需要独立环境，datasets 与项目 venv 的 transformers 冲突）
work/hotpot-venv/bin/python scripts/make_hotpot_eval.py --num 200 --output data/hotpot

# 2) 上传语料（幂等：已入库的会跳过/重合）
.venv/bin/python work/hotpot_upload.py            # 见 §2

# 3) 跑评测（示例：单配置）
.venv/bin/python scripts/eval_multihop.py \
  --dataset data/hotpot/questions.jsonl \
  --gateway-url http://127.0.0.1:18001 \
  --max-rounds 2 --stop-policies l2 \
  --top-k 5 --concurrency 12 \
  --reference data/eval/multihop_reference-l2v2.json \
  --run-id hotpot200-l2v2

# 4) 全九配置（长跑，建议 setsid 脱离会话）
.venv/bin/python scripts/eval_multihop.py \
  --dataset data/hotpot/questions.jsonl \
  --gateway-url http://127.0.0.1:18001 \
  --max-rounds 1 2 3 --stop-policies l1 l2 l3 \
  --top-k 5 --concurrency 12 \
  --run-id hotpot200
```

---

## 11. 附录

### 11.1 结果文件清单

| 文件 | 条数 | 口径 | 说明 |
|---|---|---|---|
| `results/eval/multihop_hotpot200.jsonl` | 1800 | v1 | 9 配置主 run；**l3 批次损坏（398 条 error）** |
| `results/eval/multihop_hotpot200_summary.json` | — | v1 | 主 run 汇总（l3 行不可用） |
| `results/eval/multihop_hotpot200-l3.jsonl` | 600 | v1 | l3 干净重跑，**用它替换主 run 的 l3** |
| `results/eval/multihop_hotpot200-l3_summary.json` | — | v1 | 同上 |
| `results/eval/multihop_hotpot200-l2v2.jsonl` | 200 | **v2** | `l2/2轮` 权威结果，含 `answer` / `citation_texts` |
| `results/eval/multihop_hotpot200-l2v2_summary.json` | — | v2 | 同上 |
| `work/eval_hotpot200.log` | — | v1 | 主 run 日志 |
| `work/eval_l3.log` | — | v1 | l3 重跑日志 |
| `work/eval_l2v2.log` | — | v2 | v2 重跑日志（0 warning） |

### 11.2 历史运行（不同测试集，仅供追溯，勿与本报告混比）

| run | 测试集 | 题数 | 说明 |
|---|---|---|---|
| `multihop_lmh-20261005` / `-k2` / `-k3` / `-calib` / `-l2l3` | 合成集（`data/eval/`） | 12 | `bridge_recall` 全 1.0，`answer_accuracy` 最高 1.0；合成集过于简单 |
| `multihop_latency-serial` | 10 题子集 | 10 | 串行延迟探针：`l2/2轮` p50 4.5s（并发 12 时为 29s） |

### 11.3 术语表

| 术语 | 含义 |
|---|---|
| `gold_answer` | 标准答案（上游 `answer`），判"答得对不对" |
| `bridge_marker` | 第一条支撑句 = 桥接句，判"第一跳有没有找到连接用的证据" |
| `answer_marker` | 含标准答案的那句支撑句，判"有没有找到给答案的证据" |
| citation | 网关返回的引用（本评测 `top_k=5`），判分只看它，不看 `candidates` |
| `normalize` | 转小写 + 去掉所有空白，判分前的统一形态 |
| `converged` | 本跳没有检索到新证据而停止 |
| `score_saturation` | 本跳 rerank 最高分达到阈值而提前停止（L2） |
| `evidence_sufficient` | L3 的 LLM 裁判判断证据已足够而提前停止 |
| 闭卷基线 | 不给任何检索结果、直接让模型回答的正确率，用于量化记忆泄漏（尚未测） |

### 11.4 一句话提醒

本报告的 `answer_accuracy` 是**宽松子串口径**下的数字：对"啰嗦"很宽容，对"书写形式"很严格。
不要与 HotpotQA 官方 leaderboard 的 EM / F1 直接比较——那是在 7405 题的完整 val 上、用严格精确匹配算的。
