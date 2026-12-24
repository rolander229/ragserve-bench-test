# OnlineRAGServe Benchmark

**代码仓库：** https://github.com/rolander229/ragserve-bench-test

RAGBench 是一个面向 RAG 服务化与性能实验的基准系统。当前基线支持文本、图片、PDF、音频和视频文档处理，使用 Jina Embeddings v5 Omni 生成 768 维共享向量，并以 Milvus Lite 或 Standalone 保存检索数据。项目提供两种运行形态：本地单进程模式（开发调试）和 Kubernetes 多服务模式（推荐的实验/部署入口）。

## 目前支持的服务与运行形态

| 组件 | 职责 |
| :--- | :--- |
| Gateway | HTTP API、请求编排、外部生成模型调用、Web 控制台 |
| Embedding | 文本/图片/音频/视频/融合项的向量化 |
| Retrieval | Milvus 写入、检索、集合管理 |
| Reranker | 文本/图片候选重排（可选，支持双视角与多跳） |
| Ingestion | 异步解析、分块、嵌入、入库 |
| MediaPreprocess | 音视频切片/抽帧、ASR/OCR/caption（可选） |
| PostgreSQL | 文档元数据、任务队列、对象存储 |

| 运行形态 / 环境 | 特点 | 适用场景 |
| :--- | :--- | :--- |
| 本地单进程 | Milvus Lite + SQLite + 文件对象存储 | 开发、调试、小规模基准 |
| K8s 多服务（`lab-repro`） | Milvus Lite + CPU Embedding | 单节点紧凑复现 |
| K8s 多服务（`lab-standalone`） | Milvus Standalone + CPU Embedding，可选 CPU Reranker | CPU 多服务完整链路 |
| K8s 多服务（`gpu`） | GPU Embedding（五模态拆分）+ GPU Reranker + GPU MediaPreprocess | 全量多模态/GPU 链路 |

## 快速开始

### 1. 配置 Python 环境

```bash
# Ubuntu；macOS 用 brew install poppler ffmpeg
sudo apt-get update
sudo apt-get install -y python3.11 python3.11-venv ffmpeg poppler-utils

curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.11
source .venv/bin/activate
uv sync --extra dev
```

### 2. 检查外部依赖

| 依赖 | 必需性 | 检查命令 | 说明 |
| :--- | :--- | :--- | :--- |
| Python 环境 | 必需 | `python -c "import torch, fastapi, pymilvus"` | 已由 `uv sync` 安装 |
| FFmpeg | 音视频处理必需 | `ffmpeg -version` | 音频/视频切片解析 |
| Poppler | PDF 处理必需 | `pdftoppm -v` | PDF 页面渲染 |
| Embedding 模型 | 必需 | `ls $RAG_MODEL_PATH/config.json` | 服务强制离线加载，不会自动下载 |
| 向量库 | 必需 | Lite 为本地文件，Standalone 检查服务 | Lite 模式 Retrieval 必须单副本 |
| 生成后端 | 可选 | `curl $RAG_GENERATION_BASE_URL/models` | 不出题检索不需要；多跳 L3 需要 |
| kubectl + Helm | K8s 部署必需 | `kubectl get nodes && helm version` | 部署多服务环境 |
| Docker 或 kaniko | 构建镜像时必需 | `docker version` 或查看 `deploy/build/` | 集群内构建见 `deploy/build/README.md` |
| benchmark 依赖 | 评测可选 | `scipy`、`word2number` | `uv pip install --python .venv/bin/python -e '.[benchmark]'` |

### 3. 准备本地 Embedding 模型

模型目录必须提前存在，服务启动时按离线方式加载：

```bash
mkdir -p models
uv run hf download jinaai/jina-embeddings-v5-omni-nano-retrieval \
  --local-dir "$PWD/models/jina-embeddings-v5-omni-nano-retrieval"

export RAG_MODEL_PATH="$PWD/models/jina-embeddings-v5-omni-nano-retrieval"
export RAG_DEVICE=cpu
```

如需固定模型版本，设置 `RAG_MODEL_REVISION` 并在模型目录写入 `.ragbench-model-revision`：

```bash
export RAG_MODEL_REVISION="<模型的 Hugging Face commit>"
uv run hf download jinaai/jina-embeddings-v5-omni-nano-retrieval \
  --revision "$RAG_MODEL_REVISION" --local-dir "$RAG_MODEL_PATH"
printf '%s\n%s\n' \
  'jinaai/jina-embeddings-v5-omni-nano-retrieval' "$RAG_MODEL_REVISION" \
  > "$RAG_MODEL_PATH/.ragbench-model-revision"
```

Hugging Face 不可达时可设置 `export HF_ENDPOINT=https://hf-mirror.com`。模型权重、原始文档、Milvus 数据库与凭证不要提交到 git。

## 核心配置

### 1. 本地单进程配置（环境变量前缀 `RAG_`）

所有配置项定义在 `config/settings.py`，也可以复制 `.env.example` 为 `.env` 使用：

```bash
# 模型与设备
RAG_MODEL_PATH=/path/to/jina-embeddings-v5-omni-nano-retrieval
RAG_DEVICE=cpu
# RAG_MODEL_REVISION=<commit>

# 本地存储
RAG_VECTOR_STORE_URI=/path/to/data/milvus/ragbench.db
RAG_METADATA_DB_PATH=/path/to/data/metadata/ragbench.db
RAG_OBJECT_STORE_ROOT=/path/to/data/objects
RAG_DOCUMENT_ROOT=/path/to/data/documents

# 文档处理
RAG_TEXT_CHUNK_SIZE=512
RAG_TEXT_CHUNK_OVERLAP=128
RAG_PDF_DPI=200
RAG_MEDIA_ENABLE_ASR=false
RAG_MEDIA_ENABLE_VISION=false

# 生成后端（可选）
RAG_GENERATION_BASE_URL=https://generation.example.com/v1
RAG_GENERATION_MODEL=your-model-name
RAG_GENERATION_API_KEY=<your-api-key>
RAG_GENERATION_ENABLE_VISION=false
```

常用参数：

| 参数 | 默认/示例 | 说明 |
| :--- | :--- | :--- |
| `RAG_VECTOR_STORE_URI` | `/data/milvus/ragbench.db` | Milvus Lite 文件或 Standalone 地址 |
| `RAG_COLLECTION_NAME` | `multimodal_docs_v2` | 集合名；升级环境时与现有集合保持一致 |
| `RAG_TEXT_CHUNK_SIZE` / `_OVERLAP` | 512 / 128 | 文本分块参数 |
| `RAG_MEDIA_ENABLE_ASR` / `RAG_MEDIA_ENABLE_VISION` | `false` / `false` | 开启 ASR / OCR/caption 前需准备模型 |
| `RAG_RERANKER_ENABLED` | `false` | 是否启用独立 Reranker |
| `RAG_RERANKER_MAX_CANDIDATES` | 50（上限 100） | 精排候选池上限，换值需重新校准基线 |
| `RAG_MULTIHOP_SATURATION_THRESHOLD` / `_DRIFT_THRESHOLD` | 空 | L2 多跳停止阈值，基于重排原始分数 |
| `RAG_DEPLOYMENT_MODE` | `local` | `local` 或 `remote`（K8s 多服务） |
| `RAG_EMBEDDING_GRPC_TARGET` | `embedding:50051` | Embedding 总入口；模态副本可另行覆盖 |
| `RAG_RETRIEVAL_GRPC_TARGET` / `RAG_RERANKER_GRPC_TARGET` | `retrieval:50052` / `reranker:50054` | 服务间 gRPC 地址 |
| `RAG_METADATA_BACKEND` / `RAG_OBJECT_STORE_BACKEND` | `sqlite` / `filesystem` | K8s 多服务使用 `postgres` |
| `RAG_INGESTION_JOB_TIMEOUT_SECONDS` | 120 | 摄取作业总时限，长 PDF/媒体需调大 |

### 2. Helm 部署配置（环境 values）

Kubernetes 多服务使用 `deploy/helm/ragbench/`，不同环境通过 `deploy/environments/*/values.yaml` 覆盖：

```yaml
image:
  repository: registry.example.com/ragbench
  tag: <image-tag>
  digest: sha256:<digest>          # 必须使用不可变 digest

nodeSelector:
  kubernetes.io/hostname: worker-01

gateway:
  service:
    type: NodePort
    nodePort: 30082

config:
  embeddingModel: jinaai/jina-embeddings-v5-omni-nano-retrieval
  modelRevision: 1aaf4d00a5959bdd9fc88108cc0cfb8a5863320c
  pipelineRevision: ragbench-single-round-v1
  device: cpu
  vectorStoreUri: /data/milvus/ragbench.db
  generationBaseUrl: https://generation.example.com/v1
  generationModel: your-model-name
  generationApiKeySecret: {name: rag-repro-generation, key: api-key}

# 可选：五模态拆分；留空则使用单个 Embedding Deployment
embedding:
  modalities: {text: 1, image: 1, audio: 1, video: 1, composite: 1}

# 可选：开启独立 Reranker / MediaPreprocess（GPU 时同时设置 gpu.enabled）
reranker:
  enabled: false
mediaPreprocess:
  enabled: false
```

| 字段 | 说明 |
| :--- | :--- |
| `image` / `embedding.image` / `reranker.image` | 镜像与 digest；无 digest 会被 `scripts/validate_standalone.py` 拒绝 |
| `imagePullSecrets` | 拉取私有仓库镜像所需的 Secret，通常为 `harbor-credentials` |
| `nodeSelector` | 固定节点；单节点本地盘 PVC 需落回同一节点 |
| `gateway.service.nodePort` | Gateway NodePort；示例 30082/30083/30085 |
| `config.modelRevision` / `collectionName` | 模型与集合版本；变更需同步重建/迁移索引 |
| `embedding.modalities` / `fallbackModality` | 按模态拆分 Embedding 副本；值 0 的模态回退到 fallback 副本 |
| `reranker.enabled` / `reranker.gpu.enabled` | 独立重排，可仅更换 Gateway/Reranker 镜像与配置 |
| `mediaPreprocess.enabled` / `mediaPreprocess.gpu.enabled` | 开启媒体预处理，需独立媒体模型 PVC 与 GPU 镜像 |
| `probes.timeoutSeconds` / `pythonTuning.enabled` | 共享节点上放宽探针、开启容器内缓存 |
| `persistence.*` | 模型、Milvus、PostgreSQL、Media 模型等 PVC 配置 |

> 密钥只通过 Kubernetes Secret 注入，不要把密码或 API Key 写入 values 或文档。所有 `registry.example.com`、`worker-01`、`192.0.2.11` 等均为脱敏占位符，部署前替换为实际环境值。

## 启动 LLM（可选）

检索链路不依赖 LLM；需要答案生成时，配置可从 Gateway 访问的 OpenAI-compatible HTTP 后端：

```bash
# 本地单进程直接使用环境变量
export RAG_GENERATION_BASE_URL=https://generation.example.com/v1
export RAG_GENERATION_MODEL=your-model-name
export RAG_GENERATION_API_KEY=<your-api-key>
```

K8s 环境中通过 Secret 注入（例如 `rag-repro-generation` 的 `api-key`），values 只写 Secret 引用。本地 RAG 基准可使用确定性离线生成后端 `deterministic-test-v1`；开启原图回答需 `RAG_GENERATION_ENABLE_VISION=true` 且后端支持图片输入。多跳 L3/L1L3 策略需要可用生成后端。

## 执行运行

### 1. 本地单进程运行（开发/调试）

```bash
mkdir -p data/local/documents
export RAG_VECTOR_STORE_URI="$PWD/data/local/milvus/ragbench.db"
export RAG_METADATA_DB_PATH="$PWD/data/local/metadata/ragbench.db"
export RAG_OBJECT_STORE_ROOT="$PWD/data/local/objects"
export RAG_DOCUMENT_ROOT="$PWD/data/local/documents"

# 将文本/PDF 等文件放入 $RAG_DOCUMENT_ROOT 后离线入库
uv run python scripts/ingest.py --input "$RAG_DOCUMENT_ROOT"
# --reset 会清空当前向量集合，仅首次建库或明确重建时使用

uv run python scripts/serve.py --host 0.0.0.0 --port 8000 --workers 1
```

服务启动后：

```text
接口文档  http://localhost:8000/docs
健康检查  http://localhost:8000/api/v1/health
控制台    http://localhost:8000/ui
```

统一多模态查询示例：

```bash
curl -X POST http://localhost:8000/api/v1/queries \
  -H 'Content-Type: application/json' \
  -d '{"parts":[{"kind":"text","text":"什么是机器学习？"}],"top_k":5}'
```

本地单进程不包含独立 Reranker；需要重排、GPU Embedding 或多副本时使用 K8s 多服务部署。

### 2. Kubernetes 多服务部署（推荐）

前置条件：集群可访问、目标节点有可用 StorageClass（仓库实验环境使用 `local-path`）、镜像已推送并固定 digest、目标命名空间有镜像拉取 Secret、模型下载 Job 已完成、外部生成接口可达。镜像构建清单与详细步骤见 `deploy/build/README.md`。

```bash
# 1) 创建命名空间与 Secret（值不要写入仓库）
kubectl create namespace ragbench-repro
kubectl create secret docker-registry harbor-credentials -n ragbench-repro \
  --docker-server=registry.example.com \
  --docker-username='<Harbor 用户名>' --docker-password='<Harbor 密码>'

kubectl create secret generic rag-repro-postgres -n ragbench-repro \
  --from-literal=password='<数据库密码>' \
  --from-literal=dsn='postgresql://ragbench:<数据库密码>@rag-repro-ragbench-postgres:5432/ragbench'
kubectl create secret generic rag-repro-generation -n ragbench-repro \
  --from-literal=api-key='<生成接口 API Key>'

# 2) 下载并校验模型卷
kubectl apply -f deploy/environments/lab-repro/model-bootstrap.yaml
kubectl wait --for=condition=complete job/rag-repro-model-download-mirror \
  -n ragbench-repro --timeout=20m

# 3) 部署与验证
helm upgrade --install rag-repro deploy/helm/ragbench \
  --namespace ragbench-repro \
  -f deploy/environments/lab-repro/values.yaml

kubectl get pods,pvc -n ragbench-repro -w
kubectl port-forward -n ragbench-repro service/rag-repro-ragbench-gateway 8000:8000
curl http://127.0.0.1:8000/api/v1/health/ready

# 端到端 smoke（覆盖就绪、上传、异步摄取、查询/生成、幂等、重建索引、删除）
.venv/bin/python scripts/smoke_multiservice.py \
  --base-url http://<worker-ip>:30082 \
  --document ./data/documents/smoke.md
```

其他环境：

- `lab-standalone`：CPU Embedding + Milvus Standalone，可选 CPU Reranker；部署前执行 `helm template ...` + `scripts/validate_standalone.py` 预检。
- `gpu`：GPU Embedding（默认五模态拆分）、GPU Reranker、GPU MediaPreprocess；需先完成对应模型 bootstrap Job，按环境 values 回填镜像 digest 与 GPU 资源名。

```bash
# 示例：CPU 多服务预检与升级
helm lint deploy/helm/ragbench --strict
helm template ragbench-standalone deploy/helm/ragbench \
  --namespace ragbench-standalone \
  -f deploy/environments/lab-repro/values.yaml \
  -f deploy/environments/lab-standalone/values.yaml > /tmp/ragbench-standalone.yaml
.venv/bin/python scripts/validate_standalone.py /tmp/ragbench-standalone.yaml
helm upgrade --install ragbench-standalone deploy/helm/ragbench \
  --namespace ragbench-standalone \
  -f deploy/environments/lab-repro/values.yaml \
  -f deploy/environments/lab-standalone/values.yaml
```

### 3. 基准测试与评测

| 脚本 | 用途 | 常用入口 |
| :--- | :--- | :--- |
| `scripts/benchmark.py` | OmniBench 检索/端到端基准 | `--dataset-path ... --samples 100 --eval-samples 20 --top-k 5 --seed 0 --output results/cpu-baseline-001` |
| `scripts/eval_multihop.py` | 多跳质量与性能评测 | `--gateway-url ... --stop-policies l1 l2 l3 --max-rounds 1 2 3` |
| `scripts/benchmark_ingestion.py` | 异步入库基准 | `--gateway-url ... --documents ... --readiness status|retrieval` |
| `scripts/prepare_mmqa.py` / `ingest_mmqa.py` | MultimodalQA 抽样与入库 | `--bundle data/mmqa/dev60-v1` |
| `scripts/eval_mmqa_retrieval.py` / `eval_mmqa.py` | MMQA 检索评测 / 官方 List EM、F1 评分 | `--gateway-url ... --constraint candidates` |
| `scripts/diagnose_mmqa.py` | 已知证据生成诊断 | `--bundle ... --dry-run` 或配置视觉后端真实调用 |

常用命令：

```bash
# OmniBench（默认 retrieval-only；加 --include-generation 测完整本地 RAG 链路）
python scripts/benchmark.py \
  --dataset-path ./data/omnibench --samples 100 --eval-samples 20 \
  --top-k 5 --seed 0 --output results/cpu-baseline-001
# 模式：--mode local | gateway-http | kubernetes-gateway

# 多跳评测（闭环）；--reference 做质量门槛，--replay 离线重算质量
python scripts/eval_multihop.py \
  --gateway-url http://127.0.0.1:18001 \
  --dataset data/hotpot/questions.jsonl \
  --stop-policies l1 l2 l3 --max-rounds 1 2 3 \
  --concurrency 8 --warmup 3 --slo-ms 30000 --run-id hotpot-independent
# 开环容量：--load-model open-loop --qps 0.5 --duration-seconds 300

# 异步入库基准
python scripts/benchmark_ingestion.py \
  --gateway-url http://127.0.0.1:18001 \
  --documents ./data/benchmark-corpus --concurrency 4 \
  --poll-interval-seconds 0.5 --timeout-seconds 300 \
  --output results/ingestion-status-001
# 验证检索可见：--readiness retrieval --probe-manifest ./probes.jsonl --probe-top-k 100

# MMQA 准备、入库与检索评测（先安装 benchmark 可选依赖）
uv pip install --python .venv/bin/python -e '.[benchmark]'
.venv/bin/python scripts/prepare_mmqa.py \
  --dataset-dir "${DATASET_DIR:-./data/multimodalqa/dataset}" \
  --images-dir "${IMAGES_DIR:-./data/multimodalqa/images}" \
  --output data/mmqa/dev60-v1 --per-group 10 --seed 0
.venv/bin/python scripts/ingest_mmqa.py --bundle data/mmqa/dev60-v1 \
  --gateway-url http://127.0.0.1:18001 --output results/mmqa-dev60-ingest-001
.venv/bin/python scripts/eval_mmqa_retrieval.py --bundle data/mmqa/dev60-v1 \
  --gateway-url http://127.0.0.1:18001 --constraint candidates --top-k 5 \
  --candidate-k 100 --output results/mmqa-dev60-retrieval-001
```

多跳评测与评测质量门槛要点：

- 多跳按 `(stop_policy, max_rounds)` 分组独立运行，每组先预热再测量；闭环模式排队接近零，在线容量预测请使用开环 `--load-model open-loop --qps ... --duration-seconds ...`。
- `--reference` 指向基线（`*_summary.json` 或逐题 `*.jsonl`），答案正确率不得低于 `1 - 容差`（默认 2%），同时检查证据召回、跳数、答案长度、失败率与判分题数；任一越界即非零退出。
- 生成模型名与 `reranker.maxCandidates` 是基线口径的一部分，换模型或候选池需另钉基线；`--no-gate` 只报告不判失败，`--limit` 冒烟建议配合使用。
- `--replay` 不发请求、按当前判分口径重算质量，吞吐与延迟因为缺少原始测量窗口显示为 `—`。
- MMQA 官方评分需先把散文答案归约为短答案列表（`src/mmqa_answer_extract.py`），summary 同时保留原始 `list_em/list_f1`、归约后 `extracted_*` 与 `gold_contained_rate`。

## 产物与报告解读

| 产物 | 内容 |
| :--- | :--- |
| `scripts/benchmark.py` 输出目录 | `manifest.json`（代码/模型/数据集/依赖/参数）、`requests.jsonl`（逐请求耗时与错误）、`summary.json`（召回率、成功率、吞吐、延迟分位数）、`run.log` |
| `scripts/eval_multihop.py` 输出 | `*_summary.json`、逐题 `*.jsonl`；含答案正确率、证据召回、跳数、停止原因、性能指标；`--replay` 输出 `*_replay_summary.json` |
| `scripts/benchmark_ingestion.py` 输出 | `manifest.json`、`requests.jsonl`、`summary.json`；含 documents/s、bytes/s、chunks/s、延迟；`--readiness retrieval` 输出 `retrieval_ready_latency_ms` |
| MMQA 数据准备产物 | `questions.jsonl`、`gold.jsonl`、`resources.jsonl`、`corpus/`、`structured_tables/`、`manifest.json` |
| MMQA 入库产物 | `<bundle>/registry.json`（原始资源 ID ↔ document ID 双向映射）与入库统计 |
| MMQA 评测/诊断产物 | `summary.json`、`scores.jsonl`、逐题检索结果；诊断另有 `manifest.json`、`selected_gold.jsonl`、`requests.jsonl`、`predictions.jsonl` |

公共性能口径（OmniBench 与多跳评测共用）：

- `successful_tasks_per_second`：成功完成完整请求数 / 测量时间（答错仍属于接口成功，正确率另行评分）。
- `error_rate` / `timeout_rate`：失败或超时请求 / 所有正式请求。
- `request_latency_ms`：实际开始执行到完成；`client_queue_wait_ms`：计划到达至开始执行；`end_to_end_latency_ms`：计划到达至完成。
- `slo_goodput_tasks_per_second` / `slo_compliance_rate`：成功且端到端延迟 ≤ `--slo-ms` 的吞吐/比例；未配置 SLO 或缺少计时时为 `null`。
- 测量时间包含积压排空，不包含预热、评分和文件输出；闭环模式不能据此判断在线排队容量，短测试不能视为稳态容量证明。

仓库 `docs/` 已记录的实验报告摘要：

| 报告 | 结论 |
| :--- | :--- |
| `docs/HOTPOT_EVAL_REPORT.md` | HotpotQA 200 题：最优 `l2`/2 轮答对率 0.865；单跳上限约 0.61，多跳有效；检索是主要短板；200 题样本下 ±2.5pt 属噪声。 |
| `docs/IMAGE_RETRIEVAL_EXPERIMENT_COMPARISON_20261016.md` | 图片文字融合明显改善纯图片召回；双视角重排部分修复图片降位；当前多跳未进一步改善纯图片组，并在全量/部分混合组退化。 |
| `docs/MMQA_ORACLE_DIAGNOSIS.md` | 已知证据下的生成诊断，不能当作 RAG 检索成绩或在线容量指标。 |
| `docs/TECHNICAL_ARCHITECTURE.md` | 控制面/数据面、服务契约、K8s 实际拓扑、漂移与风险清单。 |

## 切换到其他配置或环境

- **部署 profile**：`lab-repro`（Milvus Lite + CPU Embedding）、`lab-standalone`（Milvus Standalone + CPU Embedding，可开 CPU Reranker）、`gpu`（GPU Embedding/Reranker/MediaPreprocess）。切换时使用对应 `values.yaml`；`lab-standalone` 需叠加 `lab-repro/values.yaml` 作为基础层并先跑 `validate_standalone.py`。
- **模型/版本**：修改 `config.embeddingModel`/`modelRevision`（或 `RAG_EMBEDDING_MODEL`/`RAG_MODEL_REVISION`），同步模型 bootstrap Job 与 `.ragbench-model-revision`；集合维度或模型变更需重建索引。
- **Reranker**：设置 `reranker.enabled` 与对应 GPU/CPU 配置；换 `reranker.maxCandidates` 后重新校准多跳阈值与质量基线。
- **模态拆分**：在 values 设置 `embedding.modalities`（`text/image/audio/video/composite` 各副本数）与 `fallbackModality`；每个副本占独立 GPU 槽位与模型显存。
- **MediaPreprocess**：开启 `mediaPreprocess.enabled`，按 GPU/CPU 选择镜像并挂载独立 `mediaModel` PVC；同步调大 `mediaPreprocessTimeoutSeconds` 与 `ingestionJobTimeoutSeconds`。
- **生成后端**：修改 `config.generationBaseUrl` / `generationModel` / `generationApiKeySecret`（或 `RAG_GENERATION_*`）；图片回答需开启 `generationEnableVision`。
- **Collection/存储**：升级环境时保持 `config.collectionName` 与现有集合一致；Lite 与 Standalone 存储形态不同，迁移需迁移向量数据并更新 `vectorStoreUri`；当前 Helm Chart 的对象存储默认仍为 PostgreSQL。

## 常见问题

| 问题 | 原因与处理 |
| :--- | :--- |
| 模型加载失败 | 服务强制离线加载，确认 `RAG_MODEL_PATH` 存在且已下载；设置 revision 时检查 `.ragbench-model-revision`。 |
| Milvus Lite 文件占用/数据异常 | Lite 模式 Retrieval 必须单副本独占 `ragbench.db`；需要多副本请迁移 Milvus Standalone。 |
| Milvus 客户端不兼容 | 仓库固定 `pymilvus>=2.4.0,<2.5.0` 以兼容 2.2.13 服务端，不要随意升级到 3.x。 |
| 入库卡住或 ready 但检索不到 | 检查 PostgreSQL Job 状态、heartbeat/lease、Ingestion 日志和 Embedding/Retrieval 连通；`--readiness retrieval` 才验证文本检索可见。 |
| 长 PDF/媒体作业超时 | 同时调大 `mediaPreprocessTimeoutSeconds` 与 `ingestionJobTimeoutSeconds`；检查 MediaPreprocess/Ingestion 资源与并发。 |
| 音视频摄取失败 | 确认 FFmpeg、`av/librosa/soundfile` 可用，ASR/视觉模型已准备且配置正确；共享节点可开启 `pythonTuning.enabled` 修复 numba 缓存问题。 |
| 多跳 L2/L3 不生效 | L2 需至少一个请求级/服务端阈值；L3/L1L3 还需生成后端；阈值需启用 Reranker 并按其原始评分校准；`max_rounds=1` 不走多跳停止规则。 |
| 问答 504 / 超时 | 检查 Reranker CPU 延迟、Gateway/Reranker 超时、`reranker.maxCandidates`（上限 100）；长候选池需要 GPU 或减少候选。 |
| `RERANK_INVALID_ARGUMENT` | 评测 `--candidate-k` 超过部署的 `reranker.maxCandidates`，同步调整部署值或评测参数。 |
| NodePort 直连超时 | 客户端脚本已用 `trust_env=False` 绕开系统代理；优先用 `kubectl port-forward` 验证应用健康，再排查节点防火墙/网络。 |
| `local-path` PVC 跨节点不可用 | 节点本地盘不支持复制/跨节点迁移；迁移节点或重建集群需备份/重建模型、Milvus、PostgreSQL 数据，不要删除 PVC 当作重启。 |
| Probe 超时/Pod 反复重启 | 共享节点冷启动时增大 `probes.timeoutSeconds` 和 startup 窗口并启用 gRPC liveness TCP socket。 |
| 镜像拉取或 digest 校验失败 | 检查仓库地址、`imagePullSecrets` 与不可变 digest；`scripts/validate_standalone.py` 会拒绝无 digest 的清单。 |

## 关键脚本速查

| 脚本 / 命令 | 作用 |
| :--- | :--- |
| `uv sync --extra dev` | 创建/同步 Python 运行环境 |
| `uv run hf download jinaai/jina-embeddings-v5-omni-nano-retrieval ...` | 下载离线 Embedding 模型 |
| `uv run python scripts/ingest.py --input "$RAG_DOCUMENT_ROOT"` | 本地离线入库 |
| `uv run python scripts/serve.py --host 0.0.0.0 --port 8000 --workers 1` | 启动本地单进程服务 |
| `python scripts/serve_webui.py --target ... --port 8090` | 本地 Web UI 代理 |
| `python scripts/benchmark.py --dataset-path ... --output ...` | OmniBench 基准测试 |
| `python scripts/eval_multihop.py --gateway-url ... --stop-policies ... --max-rounds ...` | 多跳质量/性能评测（支持 `--reference`、`--replay`） |
| `python scripts/benchmark_ingestion.py --gateway-url ... --documents ...` | 独立异步入库基准 |
| `python scripts/prepare_mmqa.py ...` / `ingest_mmqa.py ...` | MultimodalQA 数据准备与入库映射 |
| `python scripts/eval_mmqa_retrieval.py ...` / `eval_mmqa.py ...` | MMQA 检索评测 / 官方 List EM、F1 评分 |
| `python scripts/diagnose_mmqa.py --bundle ...` | MMQA 已知证据生成诊断（`--dry-run` 仅生成请求） |
| `python scripts/smoke_multiservice.py --base-url ... --document ...` | K8s 多服务端到端 smoke |
| `python scripts/validate_standalone.py <rendered.yaml>` | 渲染清单校验（镜像 digest 等） |
| `helm lint deploy/helm/ragbench --strict` / `helm upgrade --install ...` | 多服务部署与升级 |
| `pytest tests/ -q` | 运行仓库测试 |

## RAGBench 执行流程

1. **摄取**：Gateway 接收文档并写入 PostgreSQL 对象表与 Job 状态；Ingestion worker 拉取任务、解析/分块、调用 Embedding、通过 Retrieval 写入 Milvus；失败或取消时清理已写向量并保留重试能力。
2. **查询**：Gateway 规范化输入 → Embedding 生成查询向量 → Retrieval 返回候选 → Reranker（可选）重排 → 组装上下文并去重截断 → 外部 Generation 生成答案（或 SSE 流式返回）。多跳模式下按 L1/L2/L3 停止策略决定是否继续下一轮检索与融合。
3. **评测**：固定数据集、模型、参数与随机种子，预热后执行请求；输出质量指标（召回、答对率、跳数）与性能指标（吞吐、P95/P99、失败率、Goodput），可用 `--reference` 对照基线做有效性门槛。
4. **发布与验证**：镜像构建并回填 digest → 模型 bootstrap Job 完成并校验 revision → Helm 部署 → 检查 Pod/PVC、就绪接口与 smoke 闭环；升级时保留模型/数据库 PVC，先渲染校验再应用。
