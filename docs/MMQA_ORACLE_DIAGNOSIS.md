# MMQA 原图生成诊断记录

2026-10-11，本机 `qwen3.7-flash` 已完成真实图片输入诊断。入口为
`scripts/diagnose_mmqa.py`，使用 `data/mmqa/dev60-v1`，每个证据模态组按 qid
排序选前 2 题，共 12 题、6 张图片。后端取自本地 `.env`，没有使用部署 YAML 中的
`deepseek-chat` 配置。

这是 `oracle_supporting_context` 模式：提供 gold 标注的支撑资源，绕过检索，
用于检查生成模型对正确证据的处理能力。请求包含完整文字、完整表格及原图字节，
没有标准答案、答案单元格索引、标准题型或中间答案。证据资源 ID 的选择本身使用了
标注，因此此成绩不能当作端到端 RAG 成绩。

## 首轮结果

首轮耗时 95.22 秒，为顺序调用的诊断时间；没有并发加载、排队测量或 SLO 约束，
不用于估算在线容量。12 题中 9 题有有效答案列表，3 题遇到 `BackendUnavailable`，
失败题保留在分母并计零。返回回答的含图请求在 usage 中包含 `image_tokens`，
确认图片进入后端输入。

| 支撑证据模态 | 题数 | 有效回答数 | List EM | List F1 |
|---|---:|---:|---:|---:|
| image | 2 | 2 | 50.00 | 75.00 |
| image+table | 2 | 2 | 50.00 | 83.50 |
| image+text | 2 | 1 | 50.00 | 50.00 |
| table | 2 | 2 | 100.00 | 100.00 |
| table+text | 2 | 1 | 50.00 | 50.00 |
| text | 2 | 1 | 50.00 | 50.00 |
| 总体 | 12 | 9 | 58.33 | 68.08 |

评分使用官方 MMQA List EM/F1，表中为 0～100 分。每组只有 2 题，属于链路冒烟
诊断，不能据此认定不同模态的一般能力强弱，也不能代表完整 dev 分布。

原始结果保存在 `results/mmqa-oracle12-live-v1/`：`summary.json`、
`predictions.jsonl`、`scores.jsonl`、`requests.jsonl`、`selected_gold.jsonl`、
`manifest.json`。只生成请求的验证包在 `results/mmqa-oracle12-dryrun-v1/`。

## 失败题单独复测

保持问题、证据和模型配置相同，只复测首轮的 3 个调用失败题。复测耗时 17.01 秒，
3 题全部返回有效答案，List EM 66.67、List F1 93.33。两题完全匹配，一题只返回
`Alice Walton`，标准答案为 `Alice Louise Walton`，EM 为 0、F1 为 0.8。
此结果单独保存在 `results/mmqa-oracle12-failures-recheck-v1/`，manifest 记录
首轮来源、首轮预测文件哈希和复测 qid；没有替换首轮成绩或生成混合成绩。

首轮没有记录底层 HTTP 状态，不能确定 3 次失败的具体根因；复测恢复说明这些题
并非持续不受支持。后续运行已经增加 `error_code`、失败阶段、可取得时的 HTTP 状态，
并逐题保存预测和输出进度，方便诊断服务波动及中断恢复。

## 已暴露的问题

首轮有效回答中的两个非完全匹配案例：

- `095fc3a41d77542e31001da8c68fd350`：球队答为 `MKS Legnica`，标准答案为
  `Miedź Legnica`，属于实体名称识别错误，List F1 为 0.5。
- `1b3cbbf0fd719ea6c90ae42aa8788b66`：答为 `soccer ball`，标准答案为 `soccer`，
  List F1 为 0.67。语义接近，但不满足官方完全匹配。

保留官方评分规则，不为这些答案改写 gold 或放宽归一化。后续可单独改善回答粒度和
实体名称准确性，并用固定题集比较提示词，但当前诊断样本不足以得出统计结论。

## 下一阶段的实施顺序

1. 把原图生成支持接到正常 Gateway、gRPC 和多跳最终生成路径。本轮只验证了直接
   调用适配器；RPC 协议已有 `parts` 字段，但现有客户端/服务端仍需保留图片载荷或
   引用，编排器也需传递选中图片。图文混合的诊断成功不能证明生产链路已支持原图。
   **已完成**：2026-10-11 重新构建 Gateway overlay 镜像并滚动发布，图片经正常
   Gateway、gRPC 与多跳路径生成成功，证据在 `results/mmqa-visual-rag-smoke-v1/`。
2. 为资源入库建立原始 MMQA resource ID 到服务 document ID 的映射。同一表格的
   多个行组映射回同一原始表格，图片保留可加载原图和证据来源。
   **已完成**：`scripts/ingest_mmqa.py` 与 `src/mmqa_ingest.py` 生成
   `<bundle>/registry.json`，支持断点续跑、增量合并与 checksum 校验；dev60 全量
   入库正在本机 `screen` 会话中执行（文本、表格、图片分模态先做过在线小片验证）。
3. 实现每题候选资源 ID 约束，在给定的 text/table/image 候选内检索及重排，
   统计支撑资源召回、全证据覆盖、答案 List EM/F1 和端到端延迟。
   **已实现（客户端约束版本）**：`scripts/eval_mmqa_retrieval.py` 把候选池按每题
   候选资源过滤后再取 top-k，同时报告未约束池、约束后与服务实际选择的证据指标。
   2026-10-11 把 gpu 环境的 `reranker.maxCandidates` 从 10 提到 100（配置改动 + 滚动
   reranker/gateway），候选池从 10 条/9 个文档扩大到 100 条/77 个文档；实测 100 个
   文本候选单次精排约 31s，接近 gateway 的 60s 超时，再往上加需要同时调整超时。
   生成侧约束仍需把 document ID 过滤做进 Gateway/RPC/Milvus。
4. 同一固定小集比较已知证据诊断与候选检索结果，先定位证据遗漏和生成错误，再扩大
   到 dev60。链路稳定后接入排队、P99、失败率和 SLO Goodput 的容量测试。

本次新增与回归检查共 96 项通过，覆盖原图 payload、完整证据、gold 标签隔离、
答案解析、官方评分、失败分母、逐题保存，以及已有生成/负载/多跳/入库评测功能。
Python 编译检查及 `git diff --check` 通过。
