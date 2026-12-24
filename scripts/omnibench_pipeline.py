import os
import io
import argparse
import pandas as pd
from PIL import Image
from loguru import logger

# 导入框架中的模块
from config.settings import Settings
from src.embedding.embedding_service import EmbeddingService
from src.vectorstore.milvus_store import MilvusVectorStore

def main():
    parser = argparse.ArgumentParser(description="OmniBench 多模态 RAG 评估管线")
    parser.add_argument(
        "--dataset-path",
        default="data/omnibench",
        help="OmniBench 数据集根目录",
    )
    parser.add_argument("--samples", type=int, default=100, help="离线入库的样本数量")
    parser.add_argument("--eval-samples", type=int, default=20, help="用于评估的样本数量")
    parser.add_argument("--top-k", type=int, default=5, help="评估时的 Recall@K 项数")
    parser.add_argument("--collection-name", help="覆盖 Settings 中的 Milvus collection 名称")
    args = parser.parse_args()

    if args.samples < 1:
        parser.error("--samples must be at least 1")
    if args.eval_samples < 1 or args.eval_samples > args.samples:
        parser.error("--eval-samples must be between 1 and --samples")
    if not 1 <= args.top_k <= 100:
        parser.error("--top-k must be between 1 and 100")

    settings = Settings()
    if args.collection_name:
        settings.collection_name = args.collection_name

    logger.info("正在加载 OmniBench 数据集...")
    parquet_path = os.path.join(args.dataset_path, "data", "train-00000-of-00003.parquet")
    df = pd.read_parquet(parquet_path)
    logger.info(f"成功加载数据集，总记录数: {len(df)}")
    if args.samples > len(df):
        parser.error("--samples cannot exceed the dataset size")

    # 1. 初始化模型与向量数据库
    logger.info("正在初始化模型与向量数据库...")
    embedding_service = EmbeddingService(
        settings.model_path,
        settings.device,
        model_name=settings.embedding_model,
        expected_revision=settings.model_revision or None,
        pipeline_revision=settings.pipeline_revision,
    )
    embedding_model = getattr(embedding_service, "model_name", None)
    if not isinstance(embedding_model, str) or not embedding_model:
        embedding_model = settings.embedding_model
    embedding_revision = getattr(embedding_service, "revision", None)
    if not isinstance(embedding_revision, str) or not embedding_revision:
        embedding_revision = settings.model_revision
    store_kwargs = {
        "embedding_model": embedding_model,
        "embedding_revision": embedding_revision or None,
        "pipeline_revision": settings.pipeline_revision,
    }
    vector_store = MilvusVectorStore(
        settings.vector_store_uri,
        settings.collection_name,
        settings.embedding_dim,
        **store_kwargs,
    )
    
    # 每次运行重置集合，确保测试纯净
    logger.warning("正在重置测试向量集合...")
    vector_store.drop_collection()
    vector_store = MilvusVectorStore(
        settings.vector_store_uri,
        settings.collection_name,
        settings.embedding_dim,
        **store_kwargs,
    )

    # 2. 离线阶段：构建参考文档并写入向量库
    logger.info(f"开始离线入库阶段 (样本数: {args.samples})...")
    docs = []
    metadata_list = []
    
    for idx in range(min(args.samples, len(df))):
        row = df.iloc[idx]
        # 构建统一的多模态文本描述
        doc_text = (
            f"[Image Caption]: {row['image content']}\n"
            f"[Audio Transcript]: {row['audio content']}\n"
            f"[Question]: {row['question']}\n"
            f"[Options]: {row['options']}\n"
            f"[Answer]: {row['answer']}"
        )
        docs.append(doc_text)
        metadata = {
            "index": int(row["index"]),
            "task_type": row["task type"],
            "audio_type": row["audio type"],
            "question": row["question"],
            "answer": row["answer"],
            "source": f"omnibench_{row['index']}",
            "type": "text_chunk",
            "embedding_model": embedding_model,
            "pipeline_revision": settings.pipeline_revision,
        }
        if embedding_revision:
            metadata["embedding_revision"] = embedding_revision
        metadata_list.append(metadata)

    logger.info("生成文档嵌入向量...")
    embeddings = embedding_service.encode_documents(docs, batch_size=settings.batch_size)
    
    logger.info("向 Milvus 写入向量数据...")
    vector_store.insert(embeddings, metadata_list)
    logger.info("离线入库完成 ✓")

    # 3. 在线阶段：多模态查询检索与召回评估
    logger.info(f"开始在线检索评估阶段 (评估样本数: {args.eval_samples}, Recall@{args.top_k})...")
    
    # 记录各模态召回成功次数
    recalls = {
        "text": 0,
        "image": 0,
    }
    
    eval_limit = min(args.eval_samples, args.samples, len(df))
    
    for idx in range(eval_limit):
        row = df.iloc[idx]
        target_index = int(row["index"])
        logger.info(f"正在评估样本 {idx+1}/{eval_limit} (Index: {target_index})...")

        # --- 3.1 文本查询评估 ---
        text_query = row["question"]
        text_emb = embedding_service.encode_queries([text_query])[0]
        text_hits = vector_store.search(text_emb, top_k=args.top_k)
        text_retrieved_indices = [int(hit["metadata"]["index"]) for hit in text_hits]
        if target_index in text_retrieved_indices:
            recalls["text"] += 1

        # --- 3.2 图像查询评估 ---
        img_bytes = row["image"]["bytes"]
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img.load()
        img_emb = embedding_service.encode_queries([img])[0]
        img_hits = vector_store.search(img_emb, top_k=args.top_k)
        img_retrieved_indices = [int(hit["metadata"]["index"]) for hit in img_hits]
        if target_index in img_retrieved_indices:
            recalls["image"] += 1

    # 4. 统计并输出评估结果
    logger.info("=== 评估结果总结 (Recall@{}) ===".format(args.top_k))
    for modality, count in recalls.items():
        accuracy = (count / eval_limit) * 100
        logger.info(f"模态 [{modality.upper()}] 检索召回率: {accuracy:.2f}% ({count}/{eval_limit})")


if __name__ == "__main__":
    main()
