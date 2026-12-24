# 图片双视角重排

## 改动

1. retrieval 把辅助索引的 `index_text` 恢复到原图候选的 `metadata.image_index_text`。
   视觉路独有的图片也查询辅助索引补齐文字；不创建独立文字证据，不改变候选 ID。
2. Jina 原有评分仍执行：文字候选使用正文，图片候选使用原图。
3. 开启 `RAG_RERANKER_DUAL_VIEW` 时，同一 Jina 模型额外为图片标题/描述打文字相关性分。
   普通文字候选复用原有文字分，不重复推理；缺失图片文字时可回退 OCR/描述。
4. 使用原始模型排名、文字视角排名、检索融合排名进行等权 RRF（k0=60）。
   检索排名权重由 `RAG_RERANKER_RETRIEVAL_RANK_WEIGHT` 控制，默认 1；为 0 时不使用检索排名。
   未提供文字视角的候选不获得该路分数，不补造文字。
5. 小图、极细长图先限制长边，再补边至短边至少 56，避免 Qwen 图像处理器因边长过小失败。

## 分数语义与兼容

开启双视角并有图片文字可用时：

- `score` / `rerank_score`：最终 RRF 排序分，不能解释为相关概率。
- `metadata.rerank_model_score`：原始模型对正文/原图的评分。
- `metadata.rerank_text_score`：文字视角评分，缺失时为 null。
- `metadata.rerank_primary_rank` / `rerank_text_rank` / `rerank_retrieval_rank`：各路排名。
- `metadata.rerank_strategy`：`dual_view_rrf_v1`。

多跳 L2 继续使用 `rerank_model_score`，避免把原阈值作用到 RRF 排序分。
因此部署新 reranker 前，应先更新 gateway 的多跳代码。检索服务也要更新才能携带标题。

关闭开关保留原模型排序，仍保留小图修复和图片文字传递。
这是两个独立打分视角的排名融合，不是模型一次联合读取“图＋标题”。
当前模型 compute_score 的 image 文档模板只有图片占位符，真正联合输入需要另改适配器验证。

## 验证

复用 dev60-v1 60 题，不扩容；candidate_k=50、返回 top_k=50、并发 1、单轮。
只调用 `/api/v1/query/text`，禁止生成/planner 阶段。
与 results/mmqa60-fusion-full-20261016 比较相同题目及候选池，分模态统计
Recall@5/10、全证据覆盖、异常数、耗时；同时保留每题原始模型分和各路名次。
参数为初始对照值，不能把这 60 题上的调参结果当作独立测试集泛化成绩。
