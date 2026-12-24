# 多跳评测集

用来回答一个问题：**多跳到底有没有用、代价是多少。** 现有
`scripts/benchmark.py` 只测延迟/吞吐，不测检索质量，所以这里是一套独立的评测资产。

## 文件

- `corpus/`：36 个短文档，对应 12 条**故意设计成两跳**的链。每条链三个文档：
  - `case_NN_bridge.md`：`代号 <CODE> 的验收负责人是 <PERSON>`；
  - `case_NN_answer.md`：`<PERSON> 的<属性>`，**不含 CODE**——所以第一跳查不到答案；
  - `case_NN_decoy.md`：同一个 CODE 绑到**另一个角色**（交付负责人），用来惩罚"角色搞混"。
- `multihop_questions.jsonl`：12 道题。每行：

  | 字段 | 含义 |
  |---|---|
  | `id` | 题号 |
  | `question` | 发给 `/api/v1/queries` 的问题 |
  | `gold_answer` | 归一化后的答案串，用于答案正确率 |
  | `bridge_marker` | 归一化后的第一跳事实串，命中即"桥接找到" |
  | `answer_marker` | 归一化后的答案事实串，命中即"答案召回" |
  | `*_document` | 对应语料文件名，便于排查 |

  匹配前会把两边都做 `lower()` + 去掉所有空白，所以不依赖分词或 chunk id。

- `multihop_reference-l2v2.json`：HotpotQA 200 题的**有效性门槛锚点**，一行一个
  `(stop_policy, max_rounds, generation_model)` 组合。门槛按这三个字段找锚点；模型对不上
  就报 `not gated`（换了答案模型是换了一个被测系统，不是管道退化）。

  | 锚点 | 答案模型 | 正确率 | 答案长度 | 出处 |
  |---|---|---|---|---|
  | 1 | `deepseek-chat` | 0.865 | 307.6 | `results/eval/multihop_hotpot200-l2v2.jsonl`（2026-10-10，reranker `maxCandidates=10`） |
  | 2 | `qwen3.7-flash` | 0.805 | 213.3 | `results/eval/multihop_hotpot200-l2v2-mhfix.jsonl`（2026-10-11，`maxCandidates=100`） |

  两条相差 6 个点**是换模型的代价，不是退化**：同一镜像的对照跑
  `results/eval/multihop_hotpot200-l2v2-prefix.jsonl` 与锚点 2 只差 0.810 vs 0.805
  （配对翻转 8 升 / 7 降），说明网关侧代码改动是中性的。

## 重新生成

```bash
python scripts/make_multihop_eval.py
```

改 `CASES` 表即可扩题（加一行 = 加一条链 + 3 个文档 + 1 道题）。

## 跑评测

```bash
python scripts/eval_multihop.py \
  --gateway-url http://localhost:8000 \
  --max-rounds 1 2 3 --top-k 5
```

输出：

- `results/eval/multihop_<run_id>.jsonl`：每题每配置一条记录；
- `results/eval/multihop_<run_id>_summary.json`：聚合结果；
- 终端表格：`bridge/answer recall`、答案正确率、planner 降级率、平均跳数、P50/P95。

## 怎么读结果

1. **`single_hop_solvable`**（= `max_rounds=1` 的 answer_recall）是题集难度体检：
   - 接近 0 → 题确实需要第二跳，评测集有效；
   - 偏高（> 0.5）→ 题太简单，多跳在这里证明不了价值。加干扰文档、降 `--top-k`、
     或者换更"不共享词面"的属性描述。
2. 对比不同 `max_rounds` 的 `answer_recall` 与 `correct`：**这才是"多跳有没有用"的答案**。
3. 看 `degraded` 和 `stop_reasons`：如果降级率高，说明该先修 planner，而不是加 L2/L3。
4. `p50/p95` 的差值是多跳的成本，用来判断增益是否划算。

## 判分口径与版本

判分器在 `src/multihop_eval.py`，每条记录都带 `scorer_version`：

| 版本 | 变化 |
|---|---|
| 2 | 比对前清洗生成答案里的行内 Markdown 标记（`*` `_` `` ` `` `>` `#`），只作用于**预测侧**；结果文件新增 `answer` / `citation_texts` |
| 1 | 原始口径：保留标点与格式标记，只落布尔值 |

两个**刻意的**边界，改判分时不要越界：

- **只清洗预测侧**。`gold_answer`、`bridge_marker`、`answer_marker` 与 citation 正文都不洗；
  citation 侧一旦放宽，`bridge_recall` / `answer_recall` 会跟着变松，而它本来想表达的是
  "有没有找到原文"。
- **不改 `normalize()`**。它同时服务 marker 匹配，动它等于同时改两条链。

记录里存 `answer`（生成原文）和 `citation_texts`（引用正文）之后，**换判分口径可以直接对旧
产物重放，不必回网关重跑**；代价是文件变大（每题约 +3KB 量级）。

### 已知假阴性（别把 `answer_accuracy` 当绝对正确率）

子串匹配是"字符串等价"，不是"语义等价"，下面这些会把**答对的**判成错：

- 别名 / 简称 / 全称：`Bill Clinton` vs `William Jefferson Clinton`、`KKR & Co` vs `Kohlberg Kravis Roberts`
- 后缀 / 缩写：`Mondelez International, Inc.` vs `Mondelez International`
- gold 里带进来的头衔 / 军衔 / 中间名：`Rear Adm. J. Edward Snyder`、`Kelly Lee Osbourne`
- 同义词：`conscription` vs `the draft`
- gold 自带标点：`Golden Valley, Minnesota,`（尾逗号）

自然语言问答集（如 HotpotQA）的 gold 是实体名，200 题里这类假阴性约 15~20 条——曾观察到
0.835 的表面正确率里只有约 9 条是真实生成错误。想对外比较请另报 **EM / token-F1**，或用
LLM 裁判兜底，不要继续给正则打补丁。

另外两个已知上限：

- **分块切断**：语料按 512/128 切分，marker 跨 chunk 被切断就永不命中，实测 bridge 约 2.5%、
  answer 约 3.0%，即两个 recall 的理论上限约 97%。
- **生成有随机性**：同一配置下重跑，200 题里约有 4 条会改变判定；比较判分口径前建议先固定温度。

## 依赖

需要 gateway 已经完成入库（语料在当前 Milvus 里）并且 generation 可用。
本地跑需要模型权重，通常直接指向集群网关更省事：

```bash
python scripts/eval_multihop.py --gateway-url http://<cluster-gateway>:8000
```
