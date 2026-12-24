# OnlineRAGServe Benchmark

**代码仓库：** https://github.com/rolander229/ragserve-bench-test

OnlineRAGServe Benchmark（RAGBench）是一个面向 **多模态 RAG 服务化与性能实验** 的基准系统。当前基线支持文本、图片、PDF、音频和视频文档处理：由 `Ingestion` 完成解析、分块、嵌入与入库，由 `Embedding` 使用 Jina Embeddings v5 Omni 生成 768 维共享向量，以 Milvus Lite 或 Milvus Standalone 保存检索数据，并可接入 Reranker 重排与外部 OpenAI-compatible 生成服务。

项目同时提供两种运行形态：

- **本地单进程模式**：用于开发、调试和小规模基准测试，使用 Milvus Lite + SQLite + 文件对象存储；
- **Kubernetes 多服务模式**：将网关、嵌入、检索、重排、摄取、媒体预处理和 PostgreSQL 等组件分离部署，是当前推荐的部署入口。

本文档覆盖：环境准备、本地运行、Kubernetes 部署、基准测试与评测命令、产物解读、参数切换与常见问题。所有命令与参数均来自当前仓库；脱敏占位符（如 `registry.example.com`、`worker-01`）在真实部署前需替换为实际值，说明见 [SANITIZATION.md](../SANITIZATION.md)。

## 核心流程

```text
文档 / 图片 / PDF / 音频 / 视频
        │
        ▼
Gateway ── 上传原始对象、写入 metadata/job、创建异步摄取任务
        │
        ▼
Ingestion ── 解析/分块 → Embedding 向量化 → Retrieval 写向量到 Milvus
        │
        ▼
查询请求（HTTP/JSON 或 SSE）
        │
Gateway ── 输入规范化 → Embedding 生成查询向量 → Retrieval 召回候选
        │                     → Reranker 精排（可选，含图文双视角/多跳）
        │                     → 组装上下文 → Generation 生成回答
        ▼
    返回 candidates / citations / 回答 / 阶段耗时与遥测
```

多跳查询由 Gateway 编排：L1（最大轮数/无新增证据）、L2（加权重排分数阈值）或 L3（加阈值与 LLM 裁判）控制停止时机；多跳规划器可改写下一轮查询，检索结果跨跳融合后再生成最终回答。

## 目前支持的模态、模型与部署形态

| 能力 / 形态 | 当前实现 | 说明 |
| :--- | :--- | :--- |
| 文本 / Markdown | 解析 → 512 字符块、128 重叠 → 嵌入 | 基础摄取路径 |
| 图片 | 视觉 chunk，可选 OCR/caption 派生文本 | `RAG_MEDIA_ENABLE_VISION` 控制视觉能力 |
| PDF | 按页渲染（Poppler），页面级视觉 chunk | `pdfDpi` 默认 200，支持页面图像检索 |
| 音频 | 10 秒片段、2 秒重叠，16 kHz 单声道，可选 ASR | 依赖 FFmpeg，`RAG_MEDIA_ENABLE_ASR` |
| 视频 | 分段 + 抽帧（每段最多 8 帧）+ 可选 ASR/OCR/caption | 依赖 FFmpeg / MediaPreprocess |
| Embedding | `jinaai/jina-embeddings-v5-omni-nano-retrieval` | 768 维共享向量空间；服务启动强制离线加载 |
| Reranker | `jinaai/jina-reranker-m0` | 可选独立组件；支持文本/图片双视角与多跳 |
| 向量库 | Milvus Lite（本地/紧凑复现）、Milvus Standalone（多服务） | Lite 必须单副本独占文件；Standalone 可多组件共用 |
| Generation | 外部 OpenAI-compatible HTTP 后端 | 本地基准可用离线确定性后端；图片回答需后端支持 |
| 多服务部署 | Helm Chart + kaniko 构建 | `deploy/helm/ragbench/` |
| 已验证环境 | `lab-repro`、`lab-standalone`、`ragbench-gpu`（脱敏后目录为 `deploy/environments/gpu/`） | 分别对应紧凑复现、CPU 多服务、GPU 全量链路 |

### 当前服务组成

| 组件 | 职责 | 运行特征 |
| :--- | :--- | :--- |
| Gateway | HTTP API、请求编排、外部生成模型调用、Web 控制台 | 无状态（FastAPI） |
| Embedding | 文本/图片/音频/视频/融合项向量化 | 独立 gRPC 服务；可单副本或按模态拆分多副本 |
| Retrieval | Milvus 写入、检索、集合管理与诊断 | gRPC 服务；Lite/Standalone 模式按环境切换 |
| Reranker | 文本/图片候选重排，支持双视角与多跳排序 | 可选；可 CPU 或 GPU |
| Ingestion | 文档解析、分块、调用 Embedding、写 Retrieval；PostgreSQL 任务队列与租约/心跳 | 异步 worker |
| MediaPreprocess | 音视频切片、抽帧、ASR / OCR / caption 派生文本 | 可选独立 gRPC worker；默认 CPU，可开关 GPU |
| PostgreSQL | 文档元数据、任务、幂等键、对象存储表 | 独立 PVC；多服务模式必需 |

## 所需硬件环境

**CPU 环境：** 任意多核 x86_64 即可运行本地单进程模式；Kubernetes 多服务模式已验证单节点约 6 vCPU、31 GiB 可分配内存的实验节点。建议使用 Python 3.11，并安装 FFmpeg、Poppler（音视频与 PDF 解析必需）。

**GPU 环境（可选）：** NVIDIA GPU（CUDA 版 PyTorch 镜像）用于 GPU Embedding、GPU Reranker 与 MediaPreprocess 的 SmolVLM；CPU 基线使用 CPU 版 PyTorch，不申请 GPU。GPU 镜像需按机器驱动/CUDA 环境选择对应 wheel，不能直接套用 CPU wheel；共享 GPU 节点时，Helm values 中的 `embedding.gpu.resource`、`reranker.gpu.resource`、`mediaPreprocess.gpu.resource` 需匹配集群实际资源名（例如 `nvidia.com/gpu` 或共享模式下的实际资源名）。

**存储：** 需要能存放模型权重（Embedding、Reranker、SmolVLM/Whisper）、向量数据库、PostgreSQL 数据与构建工作区的本地目录或 PVC。Kubernetes 环境使用 `local-path` StorageClass 时，PVC 绑定节点本地盘、不支持跨节点恢复；模型卷、Milvus 卷与 PostgreSQL 卷不要随意删除。

**LLM 配置：** 检索链路不依赖 LLM；需要生成回答时，配置可从 Gateway/本机访问的 OpenAI-compatible HTTP 服务。开启多跳 L3/L1L3 策略需要可用生成后端；本地基准可选离线确定性生成后端。

**镜像构建：** 集群内构建使用 kaniko（节点不一定有 docker daemon）；本地构建需要 Docker/Dockerfile 与可用包源。镜像构建与 digest 回填流程见下文「路径二」。

## 快速开始（本地单进程，CPU）

### 0. 配置 Python 环境与环境变量

```bash
# 获取仓库并进入目录
git clone https://github.com/rolander229/ragserve-bench-test.git
cd ragserve-bench-test

# 系统依赖（Ubuntu；macOS 用 brew install poppler ffmpeg）
sudo apt-get update
sudo apt-get install -y python3.11 python3.11-venv ffmpeg poppler-utils

# 安装 uv（推荐）
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.11
source .venv/bin/activate
uv sync --extra dev
```

关键依赖：

| 依赖 | 版本/说明 |
| :--- | :--- |
| Python | ≥ 3.10（推荐 3.11） |
| uv / uv.lock | 锁定依赖与解析版本（推荐） |
| PyTorch / torchvision | `uv.lock` 中 CPU 源；GPU 裸机需匹配 CUDA wheel |
| FFmpeg | 音频/视频切片解析必需 |
| Poppler | PDF 页面渲染必需（`pdftoppm` 等） |
| Milvus 客户端 | `pymilvus>=2.4.0,<2.5.0`（兼容目标 Milvus 2.2.13） |
| benchmark 可选依赖 | `uv pip install --python .venv/bin/python -e '.[benchmark]'`（SciPy、word2number 等） |

### 1. 准备本地 Embedding 模型

服务启动时会强制离线加载模型，**不会自动下载**；模型目录必须提前存在：

```bash
mkdir -p models
uv run hf download jinaai/jina-embeddings-v5-omni-nano-retrieval \
  --local-dir "$PWD/models/jina-embeddings-v5-omni-nano-retrieval"
export RAG_MODEL_PATH="$PWD/models/jina-embeddings-v5-omni-nano-retrieval"
export RAG_DEVICE=cpu
```

如果 Hugging Face 不可达，可在下载前设置 `export HF_ENDPOINT=https://hf-mirror.com`。可选地固定模型版本：

```bash
export RAG_MODEL_REVISION="<模型的 Hugging Face commit>"
uv run hf download jinaai/jina-embeddings-v5-omni-nano-retrieval \
  --revision "$RAG_MODEL_REVISION" --local-dir "$RAG_MODEL_PATH"
printf '%s\n%s\n' \
  'jinaai/jina-embeddings-v5-omni-nano-retrieval' "$RAG_MODEL_REVISION" \
  > "$RAG_MODEL_PATH/.ragbench-model-revision"
```

设置 `RAG_MODEL_REVISION` 后服务启动会核对 `.ragbench-model-revision`；未设置时也能加载，但不校验快照版本。模型权重、原始文档、Milvus 数据库、凭证与机器专用路径不要提交到 git。

### 2. 准备本地数据目录并离线入库

```bash
mkdir -p data/local/documents
export RAG_VECTOR_STORE_URI="$PWD/data/local/milvus/ragbench.db"
export RAG_METADATA_DB_PATH="$PWD/data/local/metadata/ragbench.db"
export RAG_OBJECT_STORE_ROOT="$PWD/data/local/objects"
export RAG_DOCUMENT_ROOT="$PWD/data/local/documents"

# 将待索引的文本/PDF 等文档放入 $RAG_DOCUMENT_ROOT，然后执行
uv run python scripts/ingest.py --input "$RAG_DOCUMENT_ROOT"
```

仅首次建库或明确要清空重建时才使用 `--reset`（它会删除当前向量集合中的数据）。保持上述 `RAG_*` 环境变量在同一 shell 中，再执行入库与启动命令。

### 3. 启动单进程服务

```bash
uv run python scripts/serve.py --host 0.0.0.0 --port 8000 --workers 1
```

如需答案生成，配置外部 OpenAI-compatible 后端：

```bash
export RAG_GENERATION_BASE_URL="https://generation.example.com/v1"
export RAG_GENERATION_MODEL="your-model-name"
export RAG_GENERATION_API_KEY="<your-api-key>"
```

服务启动后：

```text
接口文档  http://localhost:8000/docs
健康检查  http://localhost:8000/api/v1/health
控制台    http://localhost:8000/ui
```

统一多模态查询示例（旧 `/query/text`、`/query/image` 已标记 deprecated，仅保留兼容）：

```bash
curl -X POST http://localhost:8000/api/v1/queries \
  -H 'Content-Type: application/json' \
  -d '{"parts":[{"kind":"text","text":"什么是机器学习？"}],"top_k":5}'
```

> 本地单进程模式不包含独立 Reranker；启用独立重排、单独 GPU 分配或多副本请使用 Kubernetes 多服务部署。

## 项目结构

```text
ragserve-bench-test/
├── config/                         # RAG_* 运行时配置（Pydantic Settings）
├── src/
│   ├── core/                       # QueryInput、RetrievalPolicy、ExecutionContext、编排器
│   ├── document_processor/         # 文本/PDF/图片/音视频解析与分块
│   ├── embedding/                  # Jina Embeddings v5 Omni 服务与模态判定
│   ├── vectorstore/                # Milvus Lite / Standalone 适配
│   ├── reranker/                   # Jina reranker-m0、双视角重排
│   ├── ingestion/                  # 异步摄取 pipeline、lease/heartbeat、remote worker
│   ├── storage/                    # PostgreSQL/SQLite 元数据与对象存储
│   ├── serving/                    # Gateway HTTP API / SSE / Web UI
│   ├── rpc/                        # gRPC 客户端/服务端与 generated stubs
│   └── benchmarking/               # 基准测试公共模块
├── proto/                          # 服务间 gRPC 协议（Health/Embedding/Retrieval/...）
├── scripts/                        # 本地入口、独立服务入口、验证/基准脚本、迁移工具
├── tests/                          # 自动化测试
├── deploy/
│   ├── helm/ragbench/              # 当前多服务 Helm Chart 与环境默认值
│   ├── environments/               # lab-repro / lab-standalone / gpu 配置覆盖值
│   ├── build/                      # 集群内 kaniko 镜像构建清单
│   ├── cluster/lab/                # 实验室集群级存储/指标组件
│   └── archive/monolith/           # 已停用的旧单体清单（仅历史对照）
├── docs/                           # 架构、实验报告与技术文档
├── data/                           # 本地数据与评测输入（不入 git）
├── results/                        # 本地基准结果（不入 git）
├── Dockerfile / Dockerfile.gpu
├── pyproject.toml / uv.lock
└── SANITIZATION.md                 # 脱敏占位符与历史清理说明
```

## 核心配置与参数

### 1. 运行时配置（`config/settings.py`，环境变量前缀 `RAG_`）

| 配置项（环境变量） | 默认值 / 示例 | 作用 |
| :--- | :--- | :--- |
| `RAG_EMBEDDING_MODEL` | `jinaai/jina-embeddings-v5-omni-nano-retrieval` | 模型标识 |
| `RAG_MODEL_PATH` | `/models/jina-embeddings-v5-omni-nano-retrieval` | 本地模型目录（启动强制离线加载） |
| `RAG_MODEL_REVISION` | 空字符串 | 固定模型快照版本并校验 marker |
| `RAG_PIPELINE_REVISION` | `ragbench-single-round-v1` | 链路版本标识，写入执行上下文 |
| `RAG_EMBEDDING_DIM` | 768 | 向量维度（须与集合一致） |
| `RAG_DEVICE` | `auto`（可设 `cpu` / `cuda`） | 推理设备 |
| `RAG_VECTOR_STORE_URI` | `/data/milvus/ragbench.db` | Milvus Lite 文件或 Standalone 地址 |
| `RAG_COLLECTION_NAME` | `multimodal_docs_v2`（线上环境可能固定 `multimodal_docs`） | 向量集合名；迁移/升级时保持一致 |
| `RAG_TEXT_CHUNK_SIZE` / `_OVERLAP` | 512 / 128 | 文本分块与重叠 |
| `RAG_PDF_DPI` | 200 | PDF 页面渲染分辨率 |
| `RAG_MEDIA_SEGMENT_SECONDS` / `_OVERLAP_SECONDS` | 10 / 2 | 音视频分段参数 |
| `RAG_MEDIA_FRAMES_PER_SEGMENT` | 8 | 视频每段抽帧上限 |
| `RAG_MEDIA_ENABLE_ASR` / `RAG_MEDIA_ENABLE_VISION` | `false` / `false` | 开启 ASR / 视觉（OCR/caption）需准备模型 |
| `RAG_MEDIA_PREPROCESS_TIMEOUT_SECONDS` | 120 | 媒体预处理单次 gRPC 超时 |
| `RAG_MAX_UPLOAD_BYTES` | 10 MiB | Gateway 上传大小上限 |
| `RAG_GENERATION_BASE_URL` | 空 | 外部生成服务地址（OpenAI-compatible） |
| `RAG_GENERATION_MODEL` | `default` | 生成模型名 |
| `RAG_GENERATION_API_KEY` | 空（Secret 注入） | 生成服务密钥 |
| `RAG_GENERATION_ENABLE_VISION` | `false` | 是否把原图发送给生成模型 |
| `RAG_RERANKER_ENABLED` | `false` | 启用独立 Reranker |
| `RAG_RERANKER_MAX_CANDIDATES` | 50（上限 100） | 精排候选池上限；换值需重新校准阈值 |
| `RAG_MULTIHOP_SATURATION_THRESHOLD` / `_DRIFT_THRESHOLD` | 空 | L2 停止阈值；根据重排原始分数校准 |
| `RAG_DEPLOYMENT_MODE` | `local` | `local` 或 `remote`（K8s 多服务） |
| `RAG_EMBEDDING_GRPC_TARGET` | `embedding:50051` | Embedding 总入口；各模态可单独覆盖 `RAG_EMBEDDING_<MODALITY>_GRPC_TARGET` |
| `RAG_RETRIEVAL_GRPC_TARGET` | `retrieval:50052` | Retrieval gRPC 地址 |
| `RAG_RERANKER_GRPC_TARGET` | `reranker:50054` | Reranker gRPC 地址 |
| `RAG_MEDIA_PREPROCESS_GRPC_TARGET` | 空 | 媒体预处理 gRPC 地址 |
| `RAG_METADATA_BACKEND` | `sqlite`（K8s 用 `postgres`） | 元数据后端 |
| `RAG_OBJECT_STORE_BACKEND` | `filesystem`（K8s 用 `postgres`；可选 `minio`） | 对象存储后端 |
| `RAG_POSTGRES_DSN` | 空（Secret 注入） | PostgreSQL 连接串 |
| `RAG_INGESTION_JOB_TIMEOUT_SECONDS` | 120 | 摄取作业总时限；长 PDF/媒体需同步调大 |
| `RAG_INGESTION_STALE_AFTER_SECONDS` / `_HEARTBEAT_SECONDS` | 600 / 30 | 任务租约过期与心跳周期 |

> `.env.example` 列出了所有 `RAG_*` 配置项；`.env` 已被 `.gitignore` 忽略。密钥一律通过环境变量或 Kubernetes Secret 注入，不写进仓库或 values。

### 2. Web 控制台与问答调参

网关自带零依赖单页控制台，访问 `/ui`（访问 `/` 会重定向）。四个页签：

| 页签 | 作用 | 依赖接口 |
| :--- | :--- | :--- |
| 检索 | 文本检索结果按表格展示（分数/类型/来源/片段/metadata） | `POST /api/v1/query/text` |
| 文档 | 上传、列表、状态徽章、重解析、删除 | `GET/POST /api/v1/documents`、`DELETE /api/v1/documents/{id}` |
| 任务 | 入库任务队列：状态/stage/attempt/错误/取消/重试 | `GET /api/v1/jobs`、`POST /api/v1/jobs/{id}/cancel`、`/retry` |
| 服务 | 网关健康与依赖服务状态 | `GET /api/v1/health` |

集群中使用时：

```bash
kubectl port-forward -n <namespace> svc/<release>-ragbench-gateway 18001:8000
# 浏览器打开 http://127.0.0.1:18001/ui
```

不重建镜像时也可本地启动 Web UI 代理：

```bash
python scripts/serve_webui.py --target http://127.0.0.1:18001 --port 8090 --open
```

问答与多模态问答支持按请求覆盖模型名、`max_tokens`、`temperature`、`top_p`、频率/存在惩罚、seed 以及 L2 饱和/漂移阈值；留空沿用服务默认。多跳停止策略：

- **L1**：最大轮数 + 零新增证据；
- **L2**：L1 + 重排分数阈值；
- **L3**：L2 + LLM 裁判；
- **L1L3**：不使用阈值，只叠加裁判。

多跳 L2/L3 必须至少设置一个请求级或服务端阈值，L3/L1L3 还需可用生成后端；阈值基于重排原始分数，需启用重排并校准。`max_rounds=1` 时不执行多跳停止规则，多跳暂不支持 SSE。

## 路径一：本地运行与基础验证

### 1. 服务健康与上传检索闭环

```bash
curl http://127.0.0.1:8000/api/v1/health
curl http://127.0.0.1:8000/api/v1/health/ready

# 单进程模式下也可直接运行多服务 smoke（需先启动网关，默认需要上传文档）
python scripts/smoke_multiservice.py --base-url http://127.0.0.1:8000 \
  --document ./data/documents/smoke.md
```

多服务模式（K8s）的 smoke 会覆盖就绪、上传、异步摄取、查询/生成、幂等、重建索引、删除及删除后检索等完整闭环。

### 2. 本地 OmniBench 基准（`scripts/benchmark.py`）

`scripts/benchmark.py` 是当前维护的 OmniBench 基准入口，默认 retrieval-only，不访问 Generation：

```bash
python scripts/benchmark.py \
  --dataset-path ./data/omnibench \
  --samples 100 \
  --eval-samples 20 \
  --top-k 5 \
  --seed 0 \
  --output results/cpu-baseline-001
```

模式与选项：

| 选项 | 说明 |
| :--- | :--- |
| `--mode local` | 本地进程内链路（默认） |
| `--mode gateway-http` | 调用已部署 HTTP Gateway |
| `--mode kubernetes-gateway` | 调用 K8s 中的 Gateway（可配合 `--namespace`、`--pod-selector` 等） |
| `--include-generation` | 测完整 RAG 链路；local 模式使用离线确定性后端 `deterministic-test-v1` |
| `--generation-backend deterministic|gateway` | local RAG 的生成后端选择 |
| `--load-model closed-loop|open-loop` | 闭环或开环负载 |
| `--concurrency` / `--qps` / `--duration-seconds` | 并发、到达 QPS、压测时长 |
| `--slo-ms` | 端到端延迟 SLO，用于 Goodput 统计 |
| `--modalities text image` | 仅评测指定模态 |

每次运行生成 `manifest.json`、`requests.jsonl`、`summary.json`、`run.log`，固定数据、模型、参数和随机种子后样本选择与查询顺序保持一致。

### 3. 多跳问答性能与质量评测（`scripts/eval_multihop.py`）

按 `(stop_policy, max_rounds)` 分组独立运行，每组先预热再测正式请求：

```bash
python scripts/eval_multihop.py \
  --gateway-url http://127.0.0.1:18001 \
  --dataset data/hotpot/questions.jsonl \
  --stop-policies l1 l2 l3 --max-rounds 1 2 3 \
  --concurrency 8 --warmup 3 --slo-ms 30000 \
  --run-id hotpot-independent
```

默认闭环模式；`--requests N` 可循环题集到 N 次正式请求，`--duration-seconds S` 可按时间发压，两者不能同时使用。在线容量使用开环模式（请求按目标 QPS 到达）：

```bash
python scripts/eval_multihop.py \
  --gateway-url http://127.0.0.1:18001 \
  --dataset data/hotpot/questions.jsonl \
  --stop-policies l2 --max-rounds 2 \
  --load-model open-loop --qps 0.5 --concurrency 8 \
  --duration-seconds 300 --warmup 3 --slo-ms 30000 \
  --run-id hotpot-capacity-qps05
```

**有效性门槛（quality gate）**：只看吞吐不看质量会允许“少跳、少答、截短答案”换取漂亮 P50。用 `--reference` 指定固定基线（旧 `*_summary.json` 或逐题 `*.jsonl`），对比答案正确率（默认相对容差 2%，MLPerf relative reference accuracy 口径）、证据召回、跳数、答案长度、失败率、进入判分题数等；任一项越界进程非零退出。生成模型与 `reranker.maxCandidates` 是基线口径的一部分：换模型或换候选池后应另钉基线。`--gate-tolerance answer_accuracy=0.05` 可放宽单项，`--no-gate` 只报告不判失败，`--limit` 建议配 `--no-gate` 做冒烟。

**离线重放**：不发任何请求，直接以当前判分口径重算质量指标和门槛：

```bash
python scripts/eval_multihop.py \
  --replay results/eval/multihop_hotpot200-l2v2.jsonl \
  --reference data/eval/multihop_reference-l2v2.json \
  --run-id hotpot200-l2v2-replay
```

离线重放只重算质量，延迟/吞吐为 `—`；旧口径记录缺少的字段会告警并标记 `skipped`，不会误判答案截断。

### 4. 独立异步入库基准（`scripts/benchmark_ingestion.py`）

```bash
python scripts/benchmark_ingestion.py \
  --gateway-url http://127.0.0.1:18001 \
  --documents ./data/benchmark-corpus \
  --concurrency 4 --poll-interval-seconds 0.5 \
  --timeout-seconds 300 --output results/ingestion-status-001
```

默认 `--readiness status` 只验证 Job `completed`、正数 chunk 数与文档 `ready`。要验证检索可见，准备每文档一条独特查询的 JSONL probe manifest：

```json
{"path": "corpus/document-a.md", "query": "document-a 中独特的事实或句子"}
{"path": "corpus/document-b.md", "query": "document-b 中独特的事实或句子"}
```

```bash
python scripts/benchmark_ingestion.py \
  --gateway-url http://127.0.0.1:18001 \
  --documents ./data/benchmark-corpus \
  --readiness retrieval --probe-manifest ./probes.jsonl \
  --probe-top-k 100 --concurrency 4 --timeout-seconds 300 \
  --output results/ingestion-retrieval-001
```

检索模式在状态完成后调用文本检索接口，只有结果 metadata 的 `document_id` 与上传文档一致才记录 `retrieval_ready_latency_ms`；验证至少一个片段可检索，不代表所有片段可见，也不证明未命中就等于文档丢失。请使用干净隔离的测试环境；同批相同 checksum 文件会被拒绝或复用并排除成功吞吐；超时只结束客户端观察，不取消后台 Job；任一失败/复用导致脚本非零退出。

### 5. MultimodalQA 数据准备、入库与评测

先安装 benchmark 可选依赖：

```bash
uv pip install --python .venv/bin/python -e '.[benchmark]'
```

**准备数据**（默认 dev 六个模态组各 10 题，保留候选上下文与干扰项，不复制原始资源进仓库）：

```bash
.venv/bin/python scripts/prepare_mmqa.py \
  --dataset-dir "${DATASET_DIR:-./data/multimodalqa/dataset}" \
  --images-dir "${IMAGES_DIR:-./data/multimodalqa/images}" \
  --output data/mmqa/dev60-v1 --per-group 10 --seed 0
```

输出包括 `questions.jsonl`（推理输入）、`gold.jsonl`（评分专用）、`resources.jsonl`（资源映射）、`corpus/text/`、`corpus/table/`、`structured_tables/`、`manifest.json`。`--per-group 1` 可做 6 题冒烟；`--groups text table table+text` 指定分组；test 缺答案与支撑证据，不用于本地质量基线。

**入库与 ID 映射**：

```bash
.venv/bin/python scripts/ingest_mmqa.py \
  --bundle data/mmqa/dev60-v1 --gateway-url http://127.0.0.1:18001 \
  --concurrency 4 --poll-interval-seconds 3 --timeout-seconds 1800 \
  --output results/mmqa-dev60-ingest-001
```

`--dry-run` 只写 `plan.json` 不发请求；`--modalities`、`--limit` 可只入库子集；`--fresh` 忽略旧注册表。映射保存在 `<bundle>/registry.json`；重复运行按 checksum 复用，不会重复创建文档；表格行组共享同一原始资源 ID。

**候选约束检索评测**：

```bash
.venv/bin/python scripts/eval_mmqa_retrieval.py \
  --bundle data/mmqa/dev60-v1 --gateway-url http://127.0.0.1:18001 \
  --constraint candidates --top-k 5 --candidate-k 100 \
  --concurrency 4 --output results/mmqa-dev60-retrieval-001
```

输出 `pool`（未约束候选池）、`constrained`（按候选资源约束取 top-k）、`served`（服务实际选给生成模型的证据）三组指标：支撑资源召回、全证据覆盖、首选命中排名、官方 List EM/F1 与端到端延迟。`--candidate-k` 受 `reranker.maxCandidates` 限制，超过会在 reranker 报 `RERANK_INVALID_ARGUMENT`；`--constraint none` 跑未约束基线；`--missing-candidates skip` 跳过未覆盖候选资源的题；`--max-rounds` 缺省按 gold 的 `hop_type` 取 1 或 2。

**官方评分（List EM/F1）**：

```bash
.venv/bin/python scripts/eval_mmqa.py \
  --predictions /path/to/predictions.jsonl \
  --gold data/mmqa/dev60-v1/gold.jsonl \
  --output results/mmqa-dev60-score-001
```

输出 `summary.json`、逐题 `scores.jsonl`；主指标为官方 List EM/F1（汇总 0～100、逐题 0～1），按证据模态组合、答案模态、题型、单步/多步分别报告。服务输出是散文，评官方分前需短答案归约；`src/mmqa_answer_extract.py` 提供确定性归约，summary 同时给出原始 `list_em/list_f1`、归约后的 `extracted_*` 与 `gold_contained_rate`（文中包含完整 gold 的上界）。

**MMQA 已知证据视觉诊断**（只做生成端诊断，不作为 RAG 检索成绩）：

```bash
.venv/bin/python scripts/diagnose_mmqa.py \
  --bundle data/mmqa/dev60-v1 --per-group 2 \
  --output results/mmqa-oracle12-dryrun-001 --dry-run

.venv/bin/python scripts/diagnose_mmqa.py \
  --bundle data/mmqa/dev60-v1 --per-group 2 \
  --base-url http://<vision-generation>:8000/v1 --model <your-vision-model> \
  --output results/mmqa-oracle12-live-001 --timeout 60 --max-tokens 1024
```

## 路径二：Kubernetes 多服务部署

### 1. 准备集群与构建镜像

部署前提：

- 集群可访问且目标节点具备 `local-path` StorageClass（或你的集群规划存储类）；
- 应用/PostgreSQL 等镜像已通过不可变 `sha256` digest 固定并回填到环境 values；
- 目标命名空间存在镜像拉取 Secret（默认名 `harbor-credentials`）；
- 用于生成的外部 OpenAI-compatible 接口可从 Gateway Pod 访问；
- Embedding/Reranker/Media 模型 PVC 已由下载 Job 创建并完成版本校验。

仓库的镜像构建采用集群内 kaniko（清单在 `deploy/build/`；日志说明节点只有 containerd、没有 docker daemon 时可用此路径）：

```bash
# 1) 推送凭据与构建工作区 PVC（命名空间按环境替换）
kubectl create namespace ragbench-gpu
kubectl create secret docker-registry harbor-credentials -n ragbench-gpu \
  --docker-server=registry.example.com \
  --docker-username='<Harbor 用户名>' \
  --docker-password='<Harbor 密码>'

kubectl apply -f - <<'YAML'
apiVersion: v1
kind: PersistentVolumeClaim
metadata: {name: gpu-build-workspace, namespace: ragbench-gpu}
spec:
  accessModes: [ReadWriteOnce]
  storageClassName: local-path
  resources: {requests: {storage: 10Gi}}
YAML

# 2) 起工作区 Pod 并灌入源码（tar 管道避免 macOS ._* 污染）
kubectl apply -f deploy/build/workspace-pod.yaml
kubectl wait --for=condition=Ready pod/ragbench-build-workspace -n ragbench-gpu --timeout=120s
tar --exclude='._*' --exclude='.git' --exclude='.venv' -czf - . \
  | kubectl exec -i -n ragbench-gpu ragbench-build-workspace -- tar -xzf - -C /workspace
kubectl exec -n ragbench-gpu ragbench-build-workspace -- ls /workspace/Dockerfile /workspace/Dockerfile.gpu
kubectl delete pod -n ragbench-gpu ragbench-build-workspace

# 3) 修改对应 kaniko Job 的 tag 后创建（用 create，不用 apply：generateName）
kubectl create -f deploy/build/kaniko-cpu.yaml
kubectl create -f deploy/build/kaniko-gpu-embedding.yaml
kubectl create -f deploy/build/kaniko-gpu-reranker.yaml
kubectl create -f deploy/build/kaniko-gpu-media-preprocess.yaml
```

查看构建日志并找 digest：

```bash
job=$(kubectl get job -n ragbench-gpu -l app.kubernetes.io/component=image-build \
  --sort-by=.metadata.creationTimestamp -o jsonpath='{.items[-1:].metadata.name}')
kubectl logs -f -n ragbench-gpu job/$job | tee /tmp/kaniko.log
grep -i "digest:" /tmp/kaniko.log
```

构建只是产出镜像，**不会自动生效**：把 tag 与 digest 回填环境 values（顶层 `image`，启用时 `embedding.image`/`reranker.image`/`mediaPreprocess.image`），再执行 helm 升级。`scripts/validate_standalone.py` 会拒绝没有 digest 的渲染结果。GPU 镜像的 embedding 与 reranker runtime 版本不同（embedding 用 Transformers 5.x，reranker 固定 4.47.1），不要共用同一 tag。若节点有 Docker daemon 也可本地 `docker build` / `docker buildx build --platform linux/amd64`（仓库根有 `Dockerfile` 与 `Dockerfile.gpu`）。

### 2. 选择环境 profile 与创建命名空间/Secret

| 环境目录 | 形态 | 用途 |
| :--- | :--- | :--- |
| `deploy/environments/lab-repro/` | Milvus Lite + CPU Embedding，单节点紧凑复现 | 小规模、可重复验证基线 |
| `deploy/environments/lab-standalone/` | Milvus Standalone + CPU Embedding，可选 CPU Reranker / MediaPreprocess 关闭 | 多服务 CPU 完整链路 |
| `deploy/environments/gpu/` | GPU Embedding（5 模态拆分）+ GPU Reranker + GPU MediaPreprocess + Milvus Standalone | 全量多模态/GPU 链路 |

以下以 `ragbench-repro` / release `rag-repro` 为例（其他环境替换命名空间、release、values 文件名）：

```bash
kubectl create namespace ragbench-repro

# 镜像拉取 Secret（Cluster 端口/项目按实际配置）
kubectl create secret docker-registry harbor-credentials \
  -n ragbench-repro \
  --docker-server=registry.example.com \
  --docker-username='<Harbor 用户名>' \
  --docker-password='<Harbor 密码>'

# PostgreSQL 与生成服务 Secret：值只放 Secret，不写 values
kubectl create secret generic rag-repro-postgres -n ragbench-repro \
  --from-literal=password='<数据库密码>' \
  --from-literal=dsn='postgresql://ragbench:<数据库密码>@rag-repro-ragbench-postgres:5432/ragbench'

kubectl create secret generic rag-repro-generation -n ragbench-repro \
  --from-literal=api-key='<生成接口 API Key>'
```

> DSN 中的主机名必须与 Helm release 渲染出的 PostgreSQL Service 名一致（上例为 `rag-repro-ragbench-postgres`）。新环境不要复用已有环境的 PVC、Secret、Service 或 Deployment。

### 3. 下载模型卷

以 `lab-repro` 为例：

```bash
kubectl apply -f deploy/environments/lab-repro/model-bootstrap.yaml
kubectl wait --for=condition=complete job/rag-repro-model-download-mirror \
  -n ragbench-repro --timeout=20m
```

Job 会下载固定 revision 的 `jinaai/jina-embeddings-v5-omni-nano-retrieval` 到模型 PVC；如原站不可达，清单已配置 Hugging Face 镜像。若镜像站也不可达，应停止部署并检查网络，避免创建没有模型的 Embedding 服务。启用 Reranker/Media 时还要单独执行对应环境目录中的 `reranker-model-bootstrap.yaml`、`media-model-bootstrap.yaml` 并等待完成；模型卷分别挂载，不能混在同一个卷中。

### 4. Helm 安装

最小复现环境：

```bash
helm upgrade --install rag-repro deploy/helm/ragbench \
  --namespace ragbench-repro \
  -f deploy/environments/lab-repro/values.yaml
```

验证工作负载与 Gateway：

```bash
kubectl get pods,pvc -n ragbench-repro -w
kubectl get services -n ragbench-repro

# 通过 NodePort 或 port-forward 访问（IP/端口按实际替换）
kubectl port-forward -n ragbench-repro service/rag-repro-ragbench-gateway 8000:8000
curl http://127.0.0.1:8000/api/v1/health
curl http://127.0.0.1:8000/api/v1/health/ready
```

多服务 smoke 测试（覆盖就绪、上传、异步摄取、查询/生成、幂等、重建索引、删除及删除后检索）：

```bash
.venv/bin/python scripts/smoke_multiservice.py \
  --base-url http://<worker-ip>:30082 \
  --document ./data/documents/smoke.md
```

多环境预检与升级（`lab-standalone` 示例）：

```bash
kubectl apply -f deploy/environments/lab-standalone/namespace.yaml
helm dependency build deploy/helm/ragbench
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

### 5. 可选能力开关

**Reranker CPU/GPU：** 在环境 values 中设置 `reranker.enabled: true`，并按需要设 `reranker.gpu.enabled` 与 `reranker.gpu.resource`；CPU 推理延迟较高时先保持并发 1、候选上限 10，确认模型 revision marker 正确、Reranker gRPC health 为 `SERVING`、Gateway readiness 成功。

**模态拆分（Embedding 多副本）：**

```yaml
embedding:
  modalities: {text: 1, image: 1, audio: 1, video: 1, composite: 1}
  fallbackModality: text
```

五个副本使用同一镜像、同一份权重；`composite` 是多部件查询融合项，不能省略。某模态副本数为 0 时请求会回退到 `fallbackModality` 并由服务端拒绝，保证可定位错误而非 DNS 失败。每个副本独立占用一个 GPU 资源槽位与一份模型显存（实测冷启动约 2 GiB），扩容前确认节点余量。

**MediaPreprocess：** 默认 CPU（`mediaPreprocess.gpu.enabled=false`）；要跑 GPU 必须显式指定带 CUDA 版 torch 的镜像，且需带 `poppler-utils`。`config.mediaPreprocessTimeoutSeconds` 与 `config.ingestionJobTimeoutSeconds` 取较小值生效；页数多的 PDF 要同时调大两者。模型卷使用独立 `mediaModel` PVC。

**探针与容器内 Python 运行时（`probes` / `pythonTuning`）：** 共享节点上建议增大 `probes.timeoutSeconds`（如 15s）并开启 `probes.grpcLivenessTcpSocket: true`，避免节点卡顿时 exec 探针成片超时；共享节点冷启动可增大 startup 窗口。`pythonTuning.enabled: true` 会注入字节码/numba 缓存路径（只写 `/tmp`），同时修复只读根文件系统下 `import librosa` 的缓存错误。

**StorageClass / 镜像仓库 / 节点：** `values.yaml` 中的 `nodeSelector`、`gateway.service.nodePort`、`persistence.*.storageClass`、镜像 `repository` 与 digest 需按实际集群修改；`registry.example.com/ragbench`、`worker-01`、`gpu-node-01`、`192.0.2.11` 等均为脱敏占位符。

## 产物与报告解读

| 产物/输出 | 内容与用途 |
| :--- | :--- |
| `scripts/benchmark.py` 输出目录 | `manifest.json`（代码/模型/数据集/依赖/设备/参数）、`requests.jsonl`（逐请求结果、耗时、错误）、`summary.json`（召回率、成功率、吞吐、延迟分位数）、`run.log` |
| `scripts/eval_multihop.py` 输出 | 汇总 `*_summary.json` 与逐题 `*.jsonl`；含答案正确率、证据召回、跳数、停止原因、公共性能指标；可用 `--replay` 重算质量 |
| `scripts/benchmark_ingestion.py` 输出 | `manifest.json`、`requests.jsonl`、`summary.json`；含 `documents_per_second`、bytes/s、chunks/s、延迟；`--readiness retrieval` 另出 `retrieval_ready_latency_ms` |
| `scripts/prepare_mmqa.py` 输出 | `questions.jsonl`、`gold.jsonl`、`resources.jsonl`、`corpus/`、`structured_tables/`、`manifest.json` |
| `scripts/ingest_mmqa.py` 输出 | `<bundle>/registry.json`（原始资源 ↔ document ID 双向映射）、入库存档与统计 |
| `scripts/eval_mmqa_retrieval.py` 输出 | `pool`/`constrained`/`served` 三组检索指标、List EM/F1、生成证据说明、逐题结果 |
| `scripts/eval_mmqa.py` 输出 | `summary.json`、`scores.jsonl`；官方 List EM/F1、按题型/模态/单步多步分组、归约分与 `gold_contained_rate` |
| `scripts/diagnose_mmqa.py` 输出 | `manifest.json`、`selected_gold.jsonl`、`requests.jsonl`（含图片数据不含密钥）、`predictions.jsonl`、`scores.jsonl`、`summary.json` |
| Kubernetes 部署产物 | Helm 渲染 Deployment/StatefulSet/Service/ConfigMap/PVC/Secret 引用；模型 PVC；Gateway NodePort/Service |

### 公共性能口径

| 字段 | 口径 |
| :--- | :--- |
| `measurement_seconds` | 正式负载启动到所有已提交请求结束（含积压排空；排除预热、评分与文件输出） |
| `successful_tasks_per_second` | 成功完成完整请求数 / 测量时间（答错仍算接口成功，正确率另评） |
| `attempted_tasks_per_second` | 所有正式请求 / 测量时间 |
| `error_rate` / `timeout_rate` | 失败或超时请求 / 所有正式请求 |
| `request_latency_ms` | 实际开始执行至完成（含网络与服务内部等待） |
| `client_queue_wait_ms` | 计划到达至实际开始执行（含压测端调度与等待槽位） |
| `end_to_end_latency_ms` | 计划到达至完成（上述两部分之和） |
| `slo_goodput_tasks_per_second` | 成功且端到端延迟 ≤ `--slo-ms` 的请求 / 测量时间 |
| `slo_compliance_rate` | 成功且符合 SLO 的请求 / 所有正式请求 |

未配置 SLO 或历史记录缺少端到端计时时 Goodput 为 `null`；开关环模式时 `client_queue_wait_ms` 与 `end_to_end_latency_ms` 才能反映在线排队容量，闭环模式排队接近零不能据此判断容量。成功吞吐与 Goodput 的分母包含排空，属于整批测量，短测试不能视为稳态容量证明。多跳结果另存 `arrival_span_seconds` 与 `drain_seconds`。

### 已记录实验报告与结论（仓库 `docs/`）

| 报告 | 主要结论 |
| :--- | :--- |
| `docs/HOTPOT_EVAL_REPORT.md` | HotpotQA 200 题评测：最优配置 `l2`/2 轮，答题正确率 **0.865**；单跳上限约 0.61，多跳确实有用；检索是主要短板；200 题下 ±2.5pt 属噪声。 |
| `docs/IMAGE_RETRIEVAL_EXPERIMENT_COMPARISON_20261016.md` | 原图向量检索 → 图片文字融合 → 双视角重排 → LLM 多跳的演进对比；图片文字融合明显改善纯图片召回，双视角重排部分修复原始重排导致的图片降位；当前多跳未进一步改善纯图片组，并在全量/部分混合组造成退化。 |
| `docs/IMAGE_TEXT_RETRIEVAL.md` / `docs/RERANK_DUAL_VIEW.md` | 图片文字辅助召回与图文双视角重排的改动、分数语义与验证记录。 |
| `docs/MMQA_ORACLE_DIAGNOSIS.md` | MMQA 原图生成诊断：已知证据下生成能力与失败题记录，不能当作 RAG 检索成绩。 |
| `docs/MULTIHOP_PLANNER_SMOKE.md` | 图文多跳规划链路小测与正式 60 题评估记录。 |
| `docs/TECHNICAL_ARCHITECTURE.md` | 当前控制面/数据面、服务契约、实际 K8s 拓扑、已知漂移与风险清单。 |

## 切换到其他配置或环境

### 1. 切换部署 profile

- **紧凑复现**：`deploy/environments/lab-repro/values.yaml`，Milvus Lite、CPU Embedding；适合小规模复现。
- **CPU 多服务**：`deploy/environments/lab-standalone/values.yaml`，Milvus Standalone、CPU Embedding、可选 CPU Reranker，MediaPreprocess 默认关闭；切换时务必同时传入 `lab-repro/values.yaml` 作为基础覆盖（如 helm README 示例）。
- **GPU 全量**：`deploy/environments/gpu/values.yaml`，GPU Embedding（默认五模态拆分）、GPU Reranker、GPU MediaPreprocess；按需改 `gpu.enabled` / `gpu.resource` / `mediaPreprocess.enabled`。镜像、模型 volume、Secret 前缀按环境区分，不混用已有 PVC。

### 2. 切换模型、数据和生成后端

- **Embedding**：修改 `config.embeddingModel` / `RAG_EMBEDDING_MODEL`、`RAG_MODEL_PATH`、`RAG_MODEL_REVISION`，同步更新模型 bootstrap Job 的 model-id/revision 和 `.ragbench-model-revision`；维度和集合 schema 变更需要重建索引。
- **Reranker**：修改 `reranker.* values` 与 `RAG_RERANKER_*`；模型 revision 由 marker 校验；换 `reranker.maxCandidates` 后需重新钉多跳质量基线。
- **Generation**：改 `config.generationBaseUrl`、`generationModel`、`generationApiKeySecret`（或 `RAG_GENERATION_*`）；开启原图回答设 `RAG_GENERATION_ENABLE_VISION=true` 且后端支持图片；L3/L1L3 多跳需要生成后端可用。
- **模态开关**：音频/视频/图片的 ASR/OCR/caption 由 `RAG_MEDIA_ENABLE_ASR` / `RAG_MEDIA_ENABLE_VISION` 控制，需先准备相应模型 PVC；不开启时相应派生文本能力关闭。
- **数据集**：OmniBench 用 `scripts/benchmark.py --dataset-path`；多跳用 `scripts/eval_multihop.py --dataset`；MMQA 用 `scripts/prepare_mmqa.py` 从已下载的 MultimodalQA 数据与图片目录重新抽样，不要把数据集与原始模型权重提交进仓库。

### 3. 切换 Collection / 存储后端

升级环境时保持 `config.collectionName` 与现有 Milvus 集合一致（线上 `lab-standalone` 固定 `multimodal_docs`，避免升级后查询空集合）。Lite 与 Standalone 是不同存储形态：Lite 必须单副本独占文件；迁到 Standalone 需同时迁移/重建向量数据并更新 `vectorStoreUri`；对象存储可在本地 filesystem、PostgreSQL 或 MinIO 后端间切换，但对已有数据需要迁移配置与对象；Helm Chart 默认仍以 PostgreSQL 对象存储为主。

## 常见问题

| 问题 | 原因与处理 |
| :--- | :--- |
| 模型启动报错或离线加载失败 | 服务强制离线加载，先确认 `RAG_MODEL_PATH` 目录存在、模型已下载；设置 `RAG_MODEL_REVISION` 时检查 `.ragbench-model-revision` 与 revision 一致。 |
| `pymilvus` / Milvus 协议不兼容 | 仓库固定 `pymilvus>=2.4.0,<2.5.0` 以兼容目标 Milvus 2.2.13；不要随意升到 3.x 客户端。 |
| Milvus Lite 报文件占用或数据损坏 | Lite 模式 Retrieval 必须单副本并独占 `ragbench.db`；不要扩多副本同时挂载同一文件，需多副本请先迁移 Milvus Standalone。 |
| 文档入库卡住或 `ready` 但检索不到 | 检查 PostgreSQL Job 状态、heartbeat/lease、Ingestion 日志；确认 Embedding/Retrieval gRPC 可达并完成写入；`--readiness retrieval` 才验证文本探针可检索。 |
| 音视频入库失败 | 确认 FFmpeg/av/librosa/soundfile 可用、ASR/视觉模型已准备且开关正确；共享节点上 `pythonTuning.enabled=true` 可修复 `import librosa` 缓存错误。 |
| 长 PDF 作业超时 | 同时调大 `config.mediaPreprocessTimeoutSeconds` 与 `config.ingestionJobTimeoutSeconds`（取较小值生效）；检查 MediaPreprocess 与 Ingestion 资源/并发。 |
| 多跳 L2/L3 不生效或报错 | L2 需要一个请求级或服务端阈值，L3/L1L3 还需生成后端；阈值基于 reranker 原始分数，启用 reranker 并按模型校准；`max_rounds=1` 不执行多跳停止规则。 |
| 问答接口 504 / 超时 | 检查 Reranker CPU 延迟、Gateway/Reranker 超时、`reranker.maxCandidates`（上限 100）与候选池设置；长 rerank 需 GPU 或减小候选数。 |
| `RERANK_INVALID_ARGUMENT` | `--candidate-k` 超过部署的 `reranker.maxCandidates`，调整部署值或评测参数。 |
| 外部网络/代理导致直连超时 | 客户端脚本使用 `trust_env=False` 绕开系统代理；Gateway NodePort 不可达时优先用 `kubectl port-forward` 验证应用健康，再排查节点防火墙/网络路径。 |
| `local-path` PVC 无法跨节点恢复 | `local-path` 是节点本地盘，固定节点的实验基线；迁移节点或重建集群需备份/重建模型、Milvus、PostgreSQL 数据，不要删除 PVC 当作重启手段。 |
| Probe 超时/Pod 反复重启 | 共享节点冷启动时按需增大 `probes.timeoutSeconds`、startup 窗口并开启 gRPC liveness TCP socket；检查容器资源与节点负载。 |
| 镜像拉取失败或 digest 校验失败 | 使用与实际环境一致的 `registry.example.com` 仓库、`imagePullSecrets: harbor-credentials` 与不可变 digest；`scripts/validate_standalone.py` 会拒绝无 digest 的清单。 |

## 关键脚本速查

| 脚本 / 命令 | 作用 |
| :--- | :--- |
| `uv sync --extra dev` | 创建/同步 Python 运行环境（CPU PyTorch、依赖） |
| `uv run hf download jinaai/jina-embeddings-v5-omni-nano-retrieval ...` | 下载离线 Embedding 模型 |
| `uv run python scripts/ingest.py --input "$RAG_DOCUMENT_ROOT"` | 本地离线入库 |
| `uv run python scripts/serve.py --host 0.0.0.0 --port 8000 --workers 1` | 启动本地单进程服务 |
| `python scripts/serve_webui.py --target ... --port 8090` | 本地 Web UI 代理 |
| `python scripts/benchmark.py --dataset-path ... --output ...` | OmniBench 基准测试 |
| `python scripts/eval_multihop.py --gateway-url ... --stop-policies ... --max-rounds ...` | 多跳质量/性能评测（支持 `--reference`、`--replay`） |
| `python scripts/benchmark_ingestion.py --gateway-url ... --documents ...` | 独立异步入库基准（status/retrieval） |
| `python scripts/prepare_mmqa.py ...` | 准备 MultimodalQA 抽样数据与资源映射 |
| `python scripts/ingest_mmqa.py --bundle ... --gateway-url ...` | MMQA 资源入库并生成 `registry.json` |
| `python scripts/eval_mmqa_retrieval.py --bundle ... --gateway-url ...` | MMQA 候选约束检索评测 |
| `python scripts/eval_mmqa.py --predictions ... --gold ... --output ...` | 官方 List EM/F1 离线评分 |
| `python scripts/diagnose_mmqa.py --bundle ...` | MMQA 已知证据生成诊断（`--dry-run` 只生成请求） |
| `python scripts/smoke_multiservice.py --base-url ... --document ...` | K8s 多服务端到端 smoke |
| `python scripts/validate_standalone.py <rendered.yaml>` | 多服务渲染清单校验（镜像 digest 等） |
| `helm lint deploy/helm/ragbench --strict` | Helm chart 静态检查 |
| `helm upgrade --install <release> deploy/helm/ragbench -n <namespace> -f ...` | 部署/升级多服务环境 |
| `pytest tests/ -q` | 运行仓库测试 |
