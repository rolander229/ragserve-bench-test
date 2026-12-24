# RAGBench 多模态 RAG 服务基准

RAGBench 是一个面向 RAG 服务化与性能实验的项目。当前基线支持文本、图片、PDF、
音频和视频文档处理，使用 Jina Embeddings v5 Omni 生成共享向量，并以 Milvus Lite
或 Standalone 保存检索数据。

项目同时支持两种运行方式：

- 本地单进程模式，用于开发、调试和小规模基准测试；
- Kubernetes 多服务模式，将网关、嵌入、检索、重排、摄取和 PostgreSQL 分开部署。

当前推荐入口是 Kubernetes 多服务模式。旧单体清单只保留在
[`deploy/archive/monolith`](deploy/archive/monolith/README.md) 中用于历史对照。

## 当前服务组成

| 组件 | 职责 | 状态 |
| --- | --- | --- |
| Gateway | HTTP API、请求编排、外部生成模型调用 | 无状态 |
| Embedding | 文本和多模态向量化 | 挂载只读模型卷 |
| Retrieval | Milvus Lite/Standalone 写入、检索和集合管理 | 按环境连接向量数据库 |
| Reranker | 文本/图片候选重排 | 可选，挂载只读模型卷 |
| Ingestion | 异步文档解析、分块、嵌入和入库 | 使用 PostgreSQL 任务队列 |
| MediaPreprocess | 音视频切片、抽帧及 ASR/OCR/caption 派生文本 | 可选独立 gRPC worker |
| PostgreSQL | 文档对象、元数据和任务状态 | 使用独立 PVC |

本地配置采用 Milvus Lite；`lab-standalone` 集群配置采用 Milvus Standalone。
Milvus Lite 模式下 Retrieval 必须保持单副本并独占数据库文件。
迁移完整 Milvus 的条件见[技术架构与集群说明](docs/TECHNICAL_ARCHITECTURE.md)。

## 目录结构

```text
config/       # RAG_* 运行时配置
src/          # 文档处理、嵌入、RPC、存储和服务实现
proto/        # 服务间 gRPC 协议
scripts/      # 本地入口、独立服务入口、验证和基准测试脚本
tests/        # 自动化测试
deploy/       # Helm Chart、环境配置、集群配置和历史归档
docs/         # 架构、集群与部署技术文档
data/         # 本地文档、模型和 Milvus 数据，不提交到 Git
results/      # 本地基准测试结果，不提交到 Git
```

## 开发环境

下面是一套可从干净 Ubuntu 裸机开始执行的**单进程 CPU 部署**步骤。建议 Python 3.11，
并用项目锁文件安装依赖，避免每次解析到不同版本。macOS 可把系统包安装命令替换成
`brew install poppler ffmpeg`。

```bash
sudo apt-get update
sudo apt-get install -y python3.11 python3.11-venv ffmpeg poppler-utils
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.11
source .venv/bin/activate
uv sync --extra dev
```

`uv sync` 使用仓库的 `uv.lock`，并从配置的 PyTorch CPU wheel 源安装 CPU 版 PyTorch。
这组命令适合 CPU 启动；GPU 裸机需要按机器的 NVIDIA 驱动/CUDA 环境选择匹配的
PyTorch wheel，不能直接沿用 CPU wheel。音视频解析依赖 FFmpeg；PDF 页面渲染依赖
Poppler。图片/PDF OCR/caption 和音频 ASR 模型默认关闭，开启前还需准备对应模型并配置
`RAG_MEDIA_ENABLE_VISION` / `RAG_MEDIA_ENABLE_ASR`。

准备本地 Embedding 模型。服务启动时强制离线加载，不会自动下载；模型目录必须存在：

```bash
mkdir -p models
uv run hf download jinaai/jina-embeddings-v5-omni-nano-retrieval \
  --local-dir "$PWD/models/jina-embeddings-v5-omni-nano-retrieval"
export RAG_MODEL_PATH="$PWD/models/jina-embeddings-v5-omni-nano-retrieval"
export RAG_DEVICE=cpu
```

如果 Hugging Face 不可达，可以在下载前设置镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

可选地设置模型固定 revision，下载和运行时必须一致：

```bash
export RAG_MODEL_REVISION="替换为模型的 Hugging Face commit"
uv run hf download jinaai/jina-embeddings-v5-omni-nano-retrieval \
  --revision "$RAG_MODEL_REVISION" \
  --local-dir "$RAG_MODEL_PATH"
```

下载快照后，在模型目录写入 revision marker，启用 `RAG_MODEL_REVISION` 时启动会核对它：

```bash
printf '%s\n%s\n' \
  'jinaai/jina-embeddings-v5-omni-nano-retrieval' "$RAG_MODEL_REVISION" \
  > "$RAG_MODEL_PATH/.ragbench-model-revision"
```

未设置 `RAG_MODEL_REVISION` 时也能加载模型，但服务不会校验快照版本。模型权重体积较大，
首次下载需要可用的 Hugging Face 网络或镜像。

不要提交模型权重、原始文档、Milvus 数据库、凭证或机器专用路径。

## 本地运行

创建并配置本地数据目录。这里使用 Milvus Lite、SQLite 和文件对象存储，文件都保存在
`data/local/`；模型目录则使用上一步准备的本地快照：

```bash
mkdir -p data/local/documents
export RAG_VECTOR_STORE_URI="$PWD/data/local/milvus/ragbench.db"
export RAG_METADATA_DB_PATH="$PWD/data/local/metadata/ragbench.db"
export RAG_OBJECT_STORE_ROOT="$PWD/data/local/objects"
export RAG_DOCUMENT_ROOT="$PWD/data/local/documents"
```

将文本或 PDF 文档放入该目录，然后执行离线入库：

```bash
uv run python scripts/ingest.py --input "$RAG_DOCUMENT_ROOT"
```

仅首次建库或明确要清空重建时才加 `--reset`，它会删除当前向量集合中的数据。

启动单进程服务：

```bash
uv run python scripts/serve.py --host 0.0.0.0 --port 8000 --workers 1
```

保持上述 `RAG_*` 环境变量在同一个 shell 中，再执行入库和启动命令。服务启动会加载模型，
CPU 首次启动可能需要一段时间；看到健康检查中 Embedding 和 Retrieval 可用后再发查询。
如需答案生成，还要配置可从本机访问的 OpenAI-compatible 后端：

```bash
export RAG_GENERATION_BASE_URL="https://your-model-host/v1"
export RAG_GENERATION_MODEL="your-model-name"
export RAG_GENERATION_API_KEY="replace-with-your-key"
```

单进程模式在本机运行嵌入、Milvus Lite、摄取和网关。Reranker 不在这条本地单进程链路中；
要启用独立重排、单独分配 GPU 或运行多副本，请使用下方链接的 K8s 多服务部署。进程退出
后需由 systemd 等进程管理器重新启动；以上命令适合手动验证，不包含生产级进程守护与 TLS。

服务启动后可访问：

```text
接口文档  http://localhost:8000/docs
健康检查  http://localhost:8000/api/v1/health
控制台    http://localhost:8000/ui
```

统一多模态查询示例（旧 `/query/text`、`/query/image` 仅保留兼容并标记 deprecated）：

```bash
curl -X POST http://localhost:8000/api/v1/queries \
  -H 'Content-Type: application/json' \
  -d '{"parts":[{"kind":"text","text":"什么是机器学习？"}],"top_k":5}'
```

本地单进程入口主要用于开发，不等同于 Kubernetes 中的多服务部署。集群部署请阅读
[Helm 部署说明](deploy/helm/ragbench/README.md)。

### 使用已有 MinIO 对象存储

单进程服务和多服务网关、摄取 worker 均可使用 `MinioObjectStore`，
连接已有 MinIO/S3 bucket。配置示例（凭证通过环境变量或 Secret 注入）：

```bash
export RAG_OBJECT_STORE_BACKEND=minio
export RAG_MINIO_ENDPOINT=minio.example.internal:9000
export RAG_MINIO_BUCKET=ragbench
export RAG_MINIO_SECURE=false  # HTTPS 端点设为 true
# 另行设置 RAG_MINIO_ACCESS_KEY 和 RAG_MINIO_SECRET_KEY
```

endpoint 使用 `host:port`，不带 URL scheme 或路径。请提前创建 bucket，并让网关和
摄取 worker 使用同一个 bucket；账号需具有 bucket 可见性检查及对象读、写、删除权限。
适配器不会自动创建 bucket，健康检查仅确认 bucket 可见，不代表已经验证写权限。
元数据存储独立配置；独立摄取 worker 仍需要 PostgreSQL。
当前 Helm Chart 的 schema 限定对象存储为 PostgreSQL，这段配置不是可直接套用的
Helm values；本次补齐 Python 适配模块，不改变现有集群部署。

可选真实联调：设置 `RAG_TEST_MINIO_ENDPOINT`、`RAG_TEST_MINIO_ACCESS_KEY`、
`RAG_TEST_MINIO_SECRET_KEY`、`RAG_TEST_MINIO_BUCKET`，HTTPS 另设
`RAG_TEST_MINIO_SECURE=true`，再运行：

```bash
pytest tests/test_minio_storage.py -q
```

真实联调只在指定的已有 bucket 中操作随机测试对象，并在结束时清理。

## Web 控制台

网关自带一个零依赖的单页控制台（`src/serving/static/index.html`），默认挂在
`/ui`，裸访问 `/` 会重定向过去。四个页签分别对应：

| 页签 | 作用 | 依赖接口 |
| --- | --- | --- |
| 检索 | 文本检索，结果按表格展示（分数 / 类型 / 来源 / 片段 / metadata） | `POST /api/v1/query/text` |
| 文档 | 上传、列表、状态徽章、重解析、删除 | `GET/POST /api/v1/documents`、`DELETE /api/v1/documents/{id}` |
| 任务 | 入库任务队列：状态、stage、attempt、错误、取消 / 重试 | `GET /api/v1/jobs`、`POST /api/v1/jobs/{id}/cancel`、`/retry` |
| 服务 | 网关健康与各依赖服务状态 | `GET /api/v1/health` |

文档和任务两个列表接口（`GET /api/v1/documents`、`GET /api/v1/jobs`）是随控制台
一起新增的只读接口；如果对着旧镜像打开页面，这两个页签会提示 404 / 405。

集群里使用（以 port-forward 为例）：

```bash
kubectl port-forward -n <namespace> svc/<release>-ragbench-gateway 18001:8000
# 浏览器打开 http://127.0.0.1:18001/ui
```

不重建镜像、直接预览或调试这个页面时，可以用本地启动器：它把静态页托管起来，
并把 `/api`、`/docs`、`/openapi.json` 反代到网关，因此浏览器看到的始终是同源地址。

```bash
python scripts/serve_webui.py --target http://127.0.0.1:18001 --port 8090 --open
# 浏览器打开 http://127.0.0.1:8090/ui
```

如果网关镜像还是旧的（没有上面那两个列表接口），可以再给启动器一份数据库 DSN。
它只在网关返回 404 / 405 时启用，直接读同样的表，页面会标注「数据来自数据库兜底」：

```bash
kubectl port-forward -n <namespace> svc/<release>-ragbench-postgres 15432:5432
python scripts/serve_webui.py --port 8090 \
  --dsn-secret <namespace>/<release>-postgres   # 自动读 secret 的 dsn 键并改写 host:port
# 也可以用 --dsn postgresql://user:pass@127.0.0.1:15432/ragbench
```

### 问答调参与请求检查

问答与多模态问答提供“生成参数与停止阈值”：可按请求覆盖模型名称、
`max_tokens`、`temperature`、`top_p`、频率/存在惩罚和 seed，以及 L2 饱和/漂移阈值。
留空沿用服务默认；生成覆盖仅支持网关已配置的 OpenAI-compatible HTTP 后端，
同时作用于多跳规划、裁判和最终回答。后端 URL 和密钥由服务端配置。

点击“预览请求”可在发送前检查 URL、应用设置的请求头及请求体；多模态预览
会读取所选文件生成 data URL，但不会发送请求。页面的“实际 API 请求与响应”
记录最近 20 次操作，显示应用请求头、浏览器可见的响应头、请求体和响应/SSE 事件。
浏览器自动添加的请求头、网关到模型的请求和服务端密钥不在此日志中。

停止策略：L1 使用最大轮数和零新增证据；L2 叠加重排分数阈值；L3 叠加
阈值和 LLM 裁判；L1L3 不使用阈值，只叠加裁判。多跳 L2/L3 必须至少设置
一个请求级或服务端阈值，L3/L1L3 还需可用生成后端。阈值根据重排原始分数
判断，需启用重排并按模型校准；没有重排分数时阈值规则无法触发。
`max_rounds=1` 不执行多跳停止规则；多跳暂不支持 SSE。

## 基准测试

`scripts/benchmark.py` 是当前维护的 OmniBench 基准测试入口：

```bash
python scripts/benchmark.py \
  --dataset-path ~/dataset/omnibench \
  --samples 100 \
  --eval-samples 20 \
  --top-k 5 \
  --seed 0 \
  --output results/cpu-baseline-001
```

默认运行 retrieval-only 基线，不访问 Generation。需要测量完整 local RAG 链路时使用
`--include-generation`；local benchmark 会使用离线、确定性的
`deterministic-test-v1` 后端，避免外部接口波动。Gateway 模式通过
`--mode gateway-http` 或 `--mode kubernetes-gateway`，其 Generation 仍由 Gateway
自身配置的后端负责。

每次运行会生成：

- `manifest.json`：代码、模型、数据集、依赖、设备和参数信息；
- `requests.jsonl`：逐请求结果、耗时和错误；
- `summary.json`：召回率、成功率、吞吐和延迟分位数；
- `run.log`：完整运行日志。

固定数据、模型、参数和随机种子后，样本选择与查询顺序保持一致。

### 多跳问答性能与质量

`scripts/eval_multihop.py` 按 `(stop_policy, max_rounds)` **依次独立运行**，
每组先预热，再测量正式请求，全部结束后才开始下一组。一次运行同时输出证据召回、
答案正确率、跳数、停止原因和公共性能指标：

```bash
python scripts/eval_multihop.py \
  --gateway-url http://127.0.0.1:18001 \
  --dataset data/hotpot/questions.jsonl \
  --stop-policies l1 l2 l3 --max-rounds 1 2 3 \
  --concurrency 8 --warmup 3 --slo-ms 30000 \
  --run-id hotpot-independent
```

默认闭环模式，每个执行槽位完成一个问题后才提交下一个，每组遍历题集一次。
`--requests N` 可循环题集到 N 次正式请求；`--duration-seconds S` 可按时间发压，
两者不能同时使用。预热按每组计数，不进入质量和性能统计。

在线容量使用开环模式，请求按目标 QPS 到达，执行并发限制不会降低计划到达速率：

```bash
python scripts/eval_multihop.py \
  --gateway-url http://127.0.0.1:18001 \
  --dataset data/hotpot/questions.jsonl \
  --stop-policies l2 --max-rounds 2 \
  --load-model open-loop --qps 0.5 --concurrency 8 \
  --duration-seconds 300 --warmup 3 --slo-ms 30000 \
  --run-id hotpot-capacity-qps05
```

逐轮提高 `--qps` 并使用不同 run id，比较 Goodput、P95/P99、超时率和排队增长。
`30000ms` 只是示例 SLO，需按实际业务要求设定。固定数据、模型、top-k、生成配置，
重复测量并轮换配置顺序，避免把缓存和运行顺序差异当成优化效果。

#### 有效性门槛

只看吞吐不看质量，等于允许"少跳一跳、少答几题、答案截短"换来漂亮的 P50。
`--reference` 指向一条固定基线（旧的 `*_summary.json` 或逐题 `*.jsonl`），
评测结束后对比：答案正确率相对基线不得低于 `1 - 容差`（默认 2%，即 MLPerf 的
relative reference accuracy 口径），同时检查证据召回、跳数、答案长度、失败率、
进入判分的题数；任何一项掉出区间就判失败并让进程以非 0 退出（结果文件照常落盘）。

```bash
python scripts/eval_multihop.py \
  --gateway-url http://127.0.0.1:18001 \
  --dataset data/hotpot/questions.jsonl \
  --stop-policies l2 --max-rounds 2 --top-k 5 --concurrency 12 \
  --reference data/eval/multihop_reference-l2v2.json \
  --run-id hotpot200-gated
```

基线由哪条 `*.jsonl` 生成时，会用**当前判分口径离线重算**，所以换判分版本不必手工改数字。
`--gate-tolerance answer_accuracy=0.05` 临时放宽单项，`--no-gate` 只报告不判成败，
`--limit` 冒烟跑建议配合 `--no-gate`。门槛只对 `(stop_policy, max_rounds,
generation_model)` 完全相同的配置生效，其它组提示 `not gated` 并列出基线里有哪些配置。

**生成模型是基线口径的一部分。** 同一条检索链路上换答案模型，正确率和答案长度都会
整体平移，这不是管道退化。所以每次运行都会记录网关实际返回的 `model`，基线键里也带上
它——换了模型就该为那个模型另钉一条基线，而不是让门槛报 FAIL。同理，reranker 的
`maxCandidates`（候选池大小）也会改变进入重排的集合，换值后要重新标定。
`data/eval/multihop_reference-l2v2.json` 里就按模型分了两行（`deepseek-chat` 0.865 /
`qwen3.7-flash` 0.805），跑哪套配置就自动对哪一行。

#### 离线重放

`--replay <旧的 *.jsonl>` **不发任何请求**，直接用当前判分口径重算全部质量指标和门槛，
写成 `*_replay_summary.json`。换判分口径、改指标或复盘一次历史运行时都不必回网关：

```bash
python scripts/eval_multihop.py \
  --replay results/eval/multihop_hotpot200-l2v2.jsonl \
  --reference data/eval/multihop_reference-l2v2.json \
  --run-id hotpot200-l2v2-replay
```

只重放**质量**：吞吐和延迟依赖当时的测量窗口，记录里没有，因此显示 `--`。旧口径的
记录（缺 `answer` 字段或 `scorer_version` 不同）会打印 warning，答案长度一项标记
`skipped`，不会被误判成"答案被截断"。

公共性能口径（OmniBench 也支持 `--slo-ms`）：

| 字段 | 口径 |
|---|---|
| `measurement_seconds` | 正式负载启动到所有已提交请求结束，包含积压排空，排除预热、质量评分和文件输出 |
| `successful_tasks_per_second` | 成功完成完整请求的数量 / 测量时间；答错仍属于接口成功，正确率另行评分 |
| `attempted_tasks_per_second` | 所有正式请求 / 测量时间 |
| `error_rate` / `timeout_rate` | 失败或超时请求 / 所有正式请求 |
| `request_latency_ms` | 实际开始执行至完成，包含网络和服务内部等待 |
| `client_queue_wait_ms` | 计划到达至实际开始执行，包含压测端调度滞后和等待槽位 |
| `end_to_end_latency_ms` | 计划到达至完成，包含上述两部分 |
| `slo_goodput_tasks_per_second` | 成功且端到端延迟不超过 `--slo-ms` 的请求 / 测量时间 |
| `slo_compliance_rate` | 成功且符合 SLO 的请求 / 所有正式请求 |

三种延迟均汇总 P50/P95/P99 和有效样本数。未配置 SLO 或历史记录缺少端到端计时，
Goodput 为 `null`，不会把未知排队时间当成零。旧 `latency_ms` 与原有延迟字段保留；
多跳分位数现在与通用基准统一使用 NumPy 线性插值，历史多跳结果使用不同分位数算法。
多跳结果另存 `arrival_span_seconds` 和 `drain_seconds`，开环时可观察发压结束后的积压。
闭环没有外部到达流，排队接近零，不能据此判断在线排队容量。
成功吞吐与 Goodput 的分母包含排空，因此属于整批测量；短测试不能视为稳态容量证明。

### 独立异步入库基准

`scripts/benchmark_ingestion.py` 上传原始文档，通过 Job 和文档接口轮询完成。
并发限制覆盖完整文档生命周期，默认测量 `completed` Job、正数 chunk 数和 `ready`
文档状态，输出 `manifest.json`、`requests.jsonl`、`summary.json`：

```bash
python scripts/benchmark_ingestion.py \
  --gateway-url http://127.0.0.1:18001 \
  --documents /path/to/benchmark-corpus \
  --concurrency 4 --poll-interval-seconds 0.5 \
  --timeout-seconds 300 --output results/ingestion-status-001
```

`documents_per_second` 按成功文档数除以整批时间计算；另外输出 bytes/s、chunks/s、
按文件类型的成功数及延迟。`processing_complete_latency_ms` 从上传开始计时，包含上传、
异步入库等待和处理，轮询观察时间最多通常比实际状态转变晚一个轮询周期加查询耗时。
状态模式的 `retrieval_ready_latency_ms` 和 `retrieval_ready_documents_per_second` 为 `null`，
不会把业务 ready 标记称为已经验证检索可见。

要验证检索可见，为每个文档准备一条独特的检索查询，保存 JSONL probe manifest：

```json
{"path": "corpus/document-a.md", "query": "document-a 中独特的事实或句子"}
{"path": "corpus/document-b.md", "query": "document-b 中独特的事实或句子"}
```

`path` 相对 manifest 所在目录解析。运行：

```bash
python scripts/benchmark_ingestion.py \
  --gateway-url http://127.0.0.1:18001 \
  --documents /path/to/benchmark-corpus \
  --readiness retrieval --probe-manifest /path/to/probes.jsonl \
  --probe-top-k 100 --concurrency 4 --timeout-seconds 300 \
  --output results/ingestion-retrieval-001
```

检索模式在状态完成后调用文本检索接口，只有结果 metadata 中的 `document_id` 与上传
文档一致，才记录 `retrieval_ready_latency_ms` 并计入成功 documents/s。
它验证至少一个片段可检索，不能证明所有片段都已可见；查询未命中还可能是排序问题，
超时不等于文档丢失。检索探针产生的开销也进入测量，应固定查询、top-k 和轮询周期。
此模式适用于可由文本探针检索的语料；其他模态可先用状态模式。

使用专用、干净的测试环境。脚本不会删除现有数据；同批相同 checksum 的文件在上传前
拒绝，上传响应直接复用已完成 Job 的文档记录为 `reused_document` 并排除成功吞吐。
已有待处理任务仍可能被服务复用，所以干净环境是测新入库吞吐的前提。
重复测量需要重新准备隔离环境。超时只结束客户端观察，不会取消后台入库 Job。
任一失败或复用使入库脚本以非零状态退出，逐文档错误保存在结果中。

### MultimodalQA 数据准备与官方评分

先安装基准测试依赖（评分用 SciPy 和固定版本的 word2number）：

```bash
uv pip install --python .venv/bin/python -e '.[benchmark]'
```

准备脚本默认从 dev 的六个支撑证据模态组合各抽 10 题，保留每题完整候选上下文，
包括干扰项。图片引用本地资源，校验选中图片的实际解码，并保存 checksum；不会上传语料。

```bash
.venv/bin/python scripts/prepare_mmqa.py \
  --dataset-dir "${DATASET_DIR:-./data/multimodalqa/dataset}" \
  --images-dir "${IMAGES_DIR:-./data/multimodalqa/images}" \
  --output data/mmqa/dev60-v1 --per-group 10 --seed 0
```

可用 `--per-group 1` 准备 6 题冒烟集，或用 `--groups text table table+text` 准备指定分组。
仅支持有标注的 dev/train；test 缺少答案、支撑证据和题型，不用于本地质量基线。
输出目录已存在时拒绝覆盖。题目按 qid 排序后固定种子抽样，不受源文件行顺序影响。

| 文件 | 用途 |
|---|---|
| `questions.jsonl` | 推理输入：qid、问题、完整候选资源 IDs，不包含答案、正确证据、标准题型或中间答案 |
| `gold.jsonl` | 评分专用：答案列表、支撑证据、题型、模态和单步/多步分组 |
| `resources.jsonl` | 原始资源 ID 到文本/表格文件或原图片路径的映射；包含图片尺寸与 checksum |
| `corpus/text/` | 带标题和来源的文本 Markdown |
| `corpus/table/` | 重复表头、保持完整行的表格 Markdown 行组 |
| `structured_tables/` | 原始表格 JSON，保留单元格、链接、列信息；不直接作为上传文件 |
| `manifest.json` | 固定选题清单、来源校验值、资源统计、排除原因、表格大小与图片检查 |

表格行组目标大小可由 `--table-chunk-chars` 调整，默认 2048 字符。完整单行超预算时
不会切断，记录 `oversized` 并在 manifest 报告实际最大长度。未来通过普通文本处理器入库时，
`RAG_TEXT_CHUNK_SIZE` 必须不小于 `largest_table_artifact_chars`，避免再次破坏行组。
MMQA 表格标签与原始行列索引保存在资源映射中，即使 Embedding 暂时走文本模态仍能追踪。
一个表格可能导出多个文件：后续入库与证据统计必须区分原始资源数和上传文件数。

### MMQA 资源入库与 ID 映射

`scripts/ingest_mmqa.py` 按 `resources.jsonl` 上传语料，并把原始 MMQA resource ID 到
服务 document ID 的映射写入 `<bundle>/registry.json`。上传文件名是确定性的
（`mmqa-text-<id>.md`、`mmqa-table-<id>-rows-0000.md`、`mmqa-image-<id>.jpg`）；
内容相同的资源由服务按 checksum 复用同一个 document，因此重复运行不会产生重复文档。

```bash
.venv/bin/python scripts/ingest_mmqa.py \
  --bundle data/mmqa/dev60-v1 --gateway-url http://127.0.0.1:18001 \
  --concurrency 4 --poll-interval-seconds 3 --timeout-seconds 1800 \
  --output results/mmqa-dev60-ingest-001
```

`--dry-run` 只写 `plan.json`，不发起请求；`--modalities` 与 `--limit` 可以只入库子集，
新的映射会合并进既有注册表，不会丢掉其它模态的记录。重跑时先确认注册表里的 document
仍是 `ready`，失效的会重新上传，`--fresh` 才忽略旧注册表。注册表给出两个方向：
`resources[].artifacts[].document_id` 用来按候选资源 ID 取 document，
`documents[document_id].resource_ids` 用来把检索命中的 document 还原回原始资源；
同一表格的多个行组始终挂在同一个资源 ID 下，`counts.shared_documents` 记录内容相同、
被多个原始资源引用的文档数。

> 提示：这些客户端脚本都按 `trust_env=False` 建 httpx 客户端，主动绕开宿主机系统代理。
> macOS 的系统代理（`scutil --proxy`）会把 `192.168.x` 私网网关请求也代理掉，表现为
> 间歇 503 或长时间卡住；`curl` 不读系统代理，所以用 curl 复现不出来。

### MMQA 候选约束检索评测

`scripts/eval_mmqa_retrieval.py` 把每题发到在线 `/api/v1/queries`，再把返回的候选池
按该题的候选资源约束（经注册表映射成 document ID）过滤后取 top-k，对比三组证据：
`pool`（未约束候选池，判断检索是否漏证据）、`constrained`（约束后 top-k）、
`served`（服务实际选给生成模型的证据），并给出支撑资源召回、全证据覆盖、首选命中
排名，以及服务答案的官方 List EM/F1 和端到端延迟。

```bash
.venv/bin/python scripts/eval_mmqa_retrieval.py \
  --bundle data/mmqa/dev60-v1 --gateway-url http://127.0.0.1:18001 \
  --constraint candidates --top-k 5 --candidate-k 100 \
  --concurrency 4 --output results/mmqa-dev60-retrieval-001
```

约束只作用于检索度量：服务的生成仍用自己组装的证据，所以答案分数记在 `served` 结果
旁边而不是替代它，summary 里的 `generation_evidence` 会写明这一点；要让生成也吃约束，
需要把 document ID 过滤做进 Gateway/RPC/Milvus。

`--candidate-k` 受部署值 `reranker.maxCandidates`（`RAG_RERANKER_MAX_CANDIDATES`）限制，
超过会在 reranker 报 `RERANK_INVALID_ARGUMENT`；gpu 环境已从 10 提到 100（只需该值 +
滚动 reranker/gateway，不必重建镜像），100 个文本候选单次精排实测约 31s，已接近
gateway 的 60s 超时。`--candidate-k` 只影响本次评测的候选池，网关默认仍是 10，
不显式传 `candidate_k` 的请求行为不变。`--constraint none` 可跑未约束基线；`--missing-candidates skip`
在注册表还没覆盖某题候选资源时跳过该题（长入库过程中可逐步评测）；`--max-rounds`
缺省按 gold 的 `hop_type` 取 1 或 2。

标注异常（如正确证据不在候选范围）、缺失元数据或缺失/空候选图片，会先排除并记录，
不会通过读取标准证据悄悄扩大候选范围。选中图片不可解码时停止准备。
此小集按模态平衡抽样，不能当作完整 dev 分布的总体成绩。
生成数据默认不进入 Git；原始资源、标注与代码无需复制进仓库。

离线评分接受官方格式的 qid → 字符串/答案列表 JSON，也接受 `{qid, answers}` JSONL：

```json
{"qid": "question-id", "answers": ["first answer", "second answer"]}
```

```bash
.venv/bin/python scripts/eval_mmqa.py \
  --predictions /path/to/predictions.jsonl \
  --gold data/mmqa/dev60-v1/gold.jsonl \
  --output results/mmqa-dev60-score-001
```

评分输出 `summary.json` 和逐题 `scores.jsonl`，主指标为官方 List EM/F1（汇总 0～100，
逐题 0～1），按证据模态组合、答案模态、题型和单步/多步分别报告。
一题的多个 gold 答案组成完整答案列表，不是多个可任选的参考答案。
缺失、失败或非法预测计零并留在质量分母；额外 qid 被忽略但记录。
标量字符串作为一个完整答案，不按逗号拆分；结构化 `answers` 字段必须是字符串列表。
评分也可直接读取原始 `MMQA_dev.jsonl.gz` / `MMQA_train.jsonl.gz`。

**答案格式要先归一再报分。** 官方 MMQA 判分比的是**短答案列表**，而服务链路是 RAG
助手，答案是一整段散文——直接拿散文比，`list_em` 恒为 0，哪怕答案就在文中。
`src/mmqa_answer_extract.py` 做一层确定性归约（显式 `**Answer:**` 提示 > 加粗片段 >
末句兜底，只用模型自己产出的文本，不碰 gold），summary 同时给出三个口径：
`list_em`/`list_f1` 是**原始官方分**（不隐藏），`extracted_*` 是同一批答案归约后的分数，
`gold_contained_rate` 是"文中是否出现完整 gold 串"的格式无关上界。

dev60 抽样 60 题（`--candidate-k 10`，56 题成功）实测：原始 `list_em` 0.0 / `list_f1` 8.7；
归约后 `extracted_list_em` 46.7 / `extracted_list_f1` 51.9；`gold_contained_rate` 63.3%。
即：**之前那个 0 分是输出格式造成的假象**，不是链路答不出来。要拿到真正可比的官方分，
应该让被测系统直接输出短答案（属于改被测系统），而不是长期依赖评测侧归约。

评分核函数来自 AllenAI `baselines/evaluate.py`，保留官方归一化、数字约束、最优列表匹配和
逐题 F1 舍入，保存源文件 SHA256 及 scorer version。它与 HotpotQA 子串评分分开使用。
### MMQA 已知证据视觉诊断

先验证生成模型能否回答给定证据下的问题，再接入检索。诊断入口使用
`oracle_supporting_context` 模式：读取 gold 中的支撑资源 ID，提供对应完整文字、完整
结构化表格和原图。标准答案、答案单元格索引、标准题型和中间答案不会进入请求。
这是已知证据下的生成诊断，不能作为 RAG 检索成绩或在线容量指标。

默认每个证据模态组按 qid 排序取前 2 题，共 12 题。先保存实际 HTTP 请求检查输入：

```bash
.venv/bin/python scripts/diagnose_mmqa.py \
  --bundle data/mmqa/dev60-v1 --per-group 2 \
  --output results/mmqa-oracle12-dryrun-001 --dry-run
```

使用支持图片的 OpenAI-compatible Chat Completions 后端进行真实诊断：

```bash
.venv/bin/python scripts/diagnose_mmqa.py \
  --bundle data/mmqa/dev60-v1 --per-group 2 \
  --base-url http://vision-generation:8000/v1 --model your-vision-model \
  --output results/mmqa-oracle12-live-001 --timeout 60 --max-tokens 1024
```

也可用 `--env-file .env` 显式读取 `RAG_GENERATION_BASE_URL`、
`RAG_GENERATION_MODEL`、`RAG_GENERATION_API_KEY`；现有进程环境优先于 env 文件，
命令行 URL/model 优先于环境。密钥只放环境或 env 文件，不写进请求与结果文件。
后端必须支持图片输入；脚本不会自动切换模型或降级成图片描述。

原图通过 `image_url` 的 base64 data URL 发送，JPEG/PNG/WebP 保留原始字节；其他
格式转换为 PNG 并记录转换及发送哈希。最多 16 张、总计 20 MB 图片，完整文字上下文
最多 100,000 字符；超出限制直接停止准备，不静默丢弃或截断证据。文字与图片会核验
准备包的 checksum。输出目录存在时拒绝覆盖。

结果包括实际请求 `requests.jsonl`（含图片数据，不含密钥）、选题及输入哈希
`manifest.json`、选中题目的 `selected_gold.jsonl`，以及真实调用产生的
`predictions.jsonl`、`scores.jsonl`、`summary.json`。请求和评分标注保存在不同文件中。
逐题保留原始模型回答、解析后的答案列表、使用量、延迟和证据来源。
模型必须返回 `{"answers": ["answer1", "answer2"]}`；也接受单个 JSON 代码块。
自然语言解释、空列表、非字符串答案和调用失败均计零；不会猜测或按逗号拆答案。
任一调用/解析失败时脚本退出码为非零，仍会写出完整评分。
`--dry-run` 只生成请求和 manifest，不生成模型成绩。

### 正常 RAG 的原图回答

设置 `RAG_GENERATION_ENABLE_VISION=true`，并配置支持图片的生成后端后，普通
`/api/v1/queries`、单跳流式 `/api/v1/queries/stream` 与多跳最终回答都会传递图片。
默认关闭，现有文字后端和第三方适配器保持原行为。开启后不支持图片参数的适配器会
明确报错，不会静默丢弃图片。

最终引用中的 `image` 从对象存储读取原图，`pdf_page` 渲染对应页，`video_segment`
读取该片段的代表帧；用户查询中的图片也会发送。图片以 PNG 编码保留像素，直接传入的
JPEG/PNG/WebP 字节可以保留原格式。每张附图在提示词中标明顺序、候选 ID、来源和页码，
与文字证据一同送入生成模型。只发送最终选中的视觉引用，未选中候选不会附图；相同
来源、模态和页／片段去重。视频代表帧不能等同于完整视频理解。

图片准备受查询总 deadline 约束，耗时记录为 `backend_timings_ms["generation.media"]`。
最多 16 张、编码后合计 32,000,000 字符；媒体边界还校验图片像素和单张字节限制。
缺失源对象、图片不可解码或超出预算会明确失败，不静默降级。流式多跳仍不支持。
多跳 planner/judge 使用文字证据，原图接入的是最终回答阶段。

gRPC Generation 使用已有 `ContentPart.media_bytes` 传实际图片，同时支持合法的
内联图片引用；对象存储引用须由调用方先解析成图片，服务端不会任意读取对象路径。
共享客户端绑定到请求后也会保留图片。没有修改 protobuf schema。

Helm 支持 `gateway.image` 单独指定 Gateway 镜像，以及 `gateway.generation` 覆盖
生成配置（字段名与 `config` 下相同，例如 `generationBaseUrl`、`generationModel`、
`generationEnableVision`、`generationApiKeySecret`）。这样切换回答模型只改变 Gateway
配置，不修改 Embedding 等 GPU 服务的公共配置。保留已有 release 参数可使用
`helm upgrade --reuse-values -f <gateway-overrides.yaml>`；发布前必须渲染比较工作负载变化。
密钥只放 Kubernetes Secret，values 中只写 Secret 引用。

MMQA 已知证据诊断仍绕过服务入库和候选检索，不能把它的成绩当作正常 RAG 成绩。

## 测试与构建

```bash
pytest tests/ -v
docker build -t ragbench .
```

最初设计目标见[总体设计架构图](docs/DESIGN.md)；当前架构、存储边界、演进原则以及
控制面、数据面和 Kubernetes 集群快照见[技术架构与集群说明](docs/TECHNICAL_ARCHITECTURE.md)。
部署目录的用途见[部署配置说明](deploy/README.md)。
已实现形态的逐块图示见[实际实现架构图](docs/IMPLEMENTED_ARCHITECTURE.md)。
完整项目指南（环境准备、本地运行、Kubernetes 部署、基准测试与产物解读）见
[OnlineRAGServe Benchmark 文档](docs/OnlineRAGServeBenchmark.md)。
