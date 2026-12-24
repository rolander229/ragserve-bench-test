# 图片文字辅助召回

原图向量保留在主 collection；标题、OCR、图片描述编码为文字向量，存入
`<collection>_image_text`。两路使用同一查询向量，分别取 candidate_k，
通过等权 RRF（k0=60）融合、按图片 document_id 去重，再截到 candidate_k。
文字命中会重新读取原图记录，因此候选的 ID、模态、对象地址及元数据仍属于原图。
主记录已删除的辅助命中会被跳过。现有多模态重排继续使用原图。

## 补索引

不读取 questions、gold 或 supporting_context；标题取 resources.jsonl，描述取
已有主索引元数据。无需重新上传原图或重新生成 OCR。使用已有 text embedding
的 document 编码角色。文字仅包含公开资源信息，不使用答案实体标注。

```sh
python scripts/backfill_image_text.py \
  --bundle data/mmqa/dev60-v1 \
  --milvus-uri http://127.0.0.1:19531 \
  --embedding-target 127.0.0.1:50061 \
  --output results/image-text-backfill/summary.json
```

将 `RAG_IMAGE_TEXT_RETRIEVAL_ENABLED=true` 设置在 retrieval 服务；Helm 对应
`config.imageTextRetrievalEnabled`。默认关闭；未创建辅助索引时仍使用原检索。
远程部署只需更新 retrieval 服务，gateway 与 GPU 模型不需重建。

脚本按原片段 ID 和索引文字的 SHA-256 判断是否需要更新，可重复执行；
新图片入库后需再次运行补索引脚本，目前没有自动触发器。
当前脚本适用于本项目小型 MMQA bundle（单次读取最多 16384 条图片/辅助记录）。

## 验证

使用 `/api/v1/query/text`，显式传 candidate_k=50、top_k=50，保留全池结果，
离线比较原检索与融合检索，以及融合前后/重排后 Recall@5/10/50。
该端点不调用生成或多跳规划 API。融合后的 retrieval_score 是 RRF 分数，
不再是原图向量相似度，不能跨两种方案直接比较分数绝对值。

## 2026-10-16 实测

已部署 retrieval 镜像 `cpu-20261016-image-text`，对应 digest
`sha256:271a77f1308d6a5b904f39447412ef24ccfc55e7e48353a51f5348b4e04bd449`。
520 个资源对应 518 份图片；补索引重复执行新增写入为 0。
同批 10 题：候选池召回 90%→100%，重排前 Recall@5 40%→100%，
重排后 Recall@5 60%→70%，重排后 Recall@10 70%→80%。
现有 reranker 仍只看原图，未把辅助标题一起输入重排；融合后的正确证据被重排降位，
这是下一步需验证的瓶颈。结果见 results/image-recall-20261016-image-text/REPORT.md。
该小样本提升不代表全量或混合证据题成绩，尚需复测其他模态与文本基线。
