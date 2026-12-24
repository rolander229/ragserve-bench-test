# 图文多跳规划小测

## 链路

生产路径复用 `MultiHopOrchestrator`、`LlmNextHopPlanner` 与已有生成适配器。
检索/重排后，按跨跳 RRF 选最多 8 条证据供规划；图片候选保留标题/描述并加载原图。
正文证据 ID 与图片附件标记一致。规划 JSON 使用现有字段 `can_answer`、
`next_sub_query`，可额外返回 `missing_information`、`evidence_ids`。
后两者保留在规划原始输出中，尚不作为控制条件或经过引用有效性校验的结论。
历史查询传入规划 prompt；循环停止、去重与预算仍由编排器控制。
规划调用记录输入文字、图片数量、候选 ID、最终输出、usage、耗时；不记录密钥或思考过程。
图片无法加载或后端拒绝图片时显式标记 planner_degraded，小测按失败计。

新增配置 `RAG_GENERATION_MAX_TOKENS` 与 `RAG_GENERATION_EXTRA_BODY`。
本地 `.env` 已配置 `deepseek-flash`，关闭思考，输出上限 1024。
Helm 已提供同等配置入口。代码和 Helm 配置尚未部署到远端集群。

## 2026-10-16 验证

- 官方 API 文字探针：成功，15 tokens。
- 原图探针：成功，正确识别红色，203 tokens。
- 真实在线两跳尝试：3 题均在首次检索前失败；网关空响应 HTTP 503，
  直连网关与 Kubernetes API 均连接超时，未消耗规划 token。
- 为继续验证图文输入，复用上次真实检索的前 8 条候选和本地入库原图，
  图片按 ingest registry 解析并校验 SHA256；gold 不进入规划输入。

| 组别 | 图片数 | 输入 token | 输出 token | 规划耗时 | JSON 解析 |
|---|---:|---:|---:|---:|---|
| image+table | 3 | 1868 | 97 | 1.99 s | 成功 |
| image+text | 1 | 1328 | 116 | 1.56 s | 成功 |
| table+text | 1 | 1375 | 78 | 2.00 s | 成功 |

三题合计输入 4571、输出 291、总计 4862 tokens（不含两次探针）。
分组表示题目需要的 gold 模态，实际候选可能包含其他模态，因此 table+text 题也可能附图。
三题均判断证据不足，输出下一跳查询；这是接口与规划格式验证，
不代表计划语义正确，也不代表多跳召回提升。尤其需检查规划是否误读实体或加入未经证据支持的年份。
第二跳真实检索与单轮/多跳指标比较仍待内网恢复后执行。

完整回归：539 passed、10 skipped、2 warnings；新增测试覆盖原图与证据 ID 对齐、
图像加载失败显式降级、规划查询驱动生产循环第二跳。Helm 渲染与 git diff --check 通过。

## 复跑

使用被 Git 忽略的 `.env` 配置 `RAG_GENERATION_BASE_URL`、`RAG_GENERATION_MODEL`、
`RAG_GENERATION_API_KEY`，无需在命令行传密钥。

```bash
.venv/bin/python scripts/smoke_multihop_planner.py
```

默认选择 image+table、image+text、table+text 各一题，串行、最多两跳，
每跳候选 50，不生成最终答案。调用生产多跳循环，检索由现有 HTTP 网关提供，
无需先部署新网关镜像。结果包含每跳候选、规划输入输出和同题单轮/多跳 Recall@5/10。
这只是链路小测，未实现匹配总检索预算的公平算法对照。

仅复验保存候选上的真实 LLM 规划：

```bash
.venv/bin/python scripts/smoke_multihop_planner.py \
  --cached-first-hop results/mmqa60-dual-view-20261016 \
  --output results/multihop-planner-cached-smoke-20261016
```

后一模式绝不执行第二跳，也不输出多跳召回指标。结果保存在各自目录的 `summary.json`。

## 内网恢复后的在线复测

3/3 题完成真实两跳，无规划降级；图片+文本题补齐缺失图片证据，另两题召回不变。
平均 Recall@5/@10 从 50.0% 到 66.7%，前10全证据覆盖从 0/3 到 1/3。
本次规划共 4900 tokens。样本极小，且总检索预算增加，仅证明链路可运行，不能证明稳定算法收益。
内网 HTTP 客户端已设置 trust_env=False。完整逐题结果与规划输入输出见
results/multihop-planner-live-smoke-20261016/REPORT.md 和 summary.json。

## 60 题正式开发集评估

已完成 60/60，0 接口失败、0 规划降级。运行脚本为 scripts/eval_multihop_planner.py，支持逐题保存与同配置续跑。
单轮与最多两跳使用同题首轮结果配对比较，不生成最终答案。
Recall@5：77.78% → 72.50%；Recall@10：84.44% → 82.22%；
全证据覆盖@5：60.00% → 53.33%；@10：68.33% → 66.67%。
平均耗时：24.00 秒 → 39.00 秒；规划 108576 tokens；95 次检索，25 题提前停止、35 题执行两跳。
候选池召回由 91.94% 到 93.33%，但最终排序退化。当前配置不宜作为优于单轮的默认方案。
结果、分组指标、置信区间与退化案例见 results/mmqa60-multihop-formal-20261016/REPORT.md、summary.json 和 diagnostics.json。
该题集已参与开发，且未匹配总检索预算；结果不代表独立测试泛化成绩。
