# MultimodalQA 本地测试包

生成目录由 `scripts/prepare_mmqa.py` 创建，默认不进入 Git。
推理读取 `questions.jsonl`、`resources.jsonl` 和相应资源；`gold.jsonl` 仅供评分。
完整使用说明见项目根目录 README 的“MultimodalQA 数据准备与官方评分”。

本机已准备 `dev60-v1/`：六个支撑证据模态组合各 10 题，seed=0。
源数据为本机下载的 MMQA dev，图片引用本机 `final_dataset_images` 目录。
选题、文件哈希、排除原因和资源规模以生成的 `manifest.json` 为准。

入库用 `scripts/ingest_mmqa.py`，它把原始资源 ID 到服务 document_id 的注册表写到
`<bundle>/registry.json`：同一表格的多个行组始终挂在同一个资源 ID 下，图片保留可加载
的原图路径。注册表可断点续跑，重跑前会确认既有 document 仍为 `ready`；`--fresh` 才会
忽略旧注册表。本机 `dev60-v1/registry.json` 就是当前集群的映射，完整用法见项目根目录
README 的“MMQA 资源入库与 ID 映射”。
