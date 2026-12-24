# RAGBench 技术架构与集群说明

本文档是对当前工作树、Helm 清单和可访问 Kubernetes 集群的联合勘察结果。代码和清单描述“应当如何运行”，集群快照描述“2026-09-01/02 实际运行了什么”；两者不一致时，以“漂移与风险”章节记录，不用现场状态反推设计。

## 1. 结论摘要

RAGBench 是一个单轮、多模态 RAG 基准系统，支持文本、图片、PDF 页面、音频和视频片段。它有两种运行形态：本地单进程开发模式，以及 Kubernetes 多服务模式。推荐的集群形态由 Gateway、Embedding、Retrieval、MediaPreprocess、可选 Reranker、Ingestion 和 PostgreSQL 组成；Generation 目前通常是 Gateway 直接调用的外部 OpenAI-compatible HTTP 服务，而不是集群内服务。

当前集群是单节点实验基线，不是高可用生产集群：RAG 服务和数据依赖均为单副本，固定在 `worker-01`；`local-path` 是节点本地盘，PVC 不具备跨节点恢复能力；HPA 虽已创建但通过 `paused-capacity-guard` 禁止扩缩容。

## 2. 术语：控制面与数据面

这里的“控制面”采用系统架构语义，而不是 Kubernetes 控制器实现语义。

### 2.1 系统控制面

- **配置与发布**：`config/settings.py`、Helm values/templates、环境变量和 Secret 引用，决定服务地址、模型 revision、集合名、超时、资源和存储后端。
- **Gateway API**：负责请求 ID/trace ID、输入校验、健康检查、查询编排、错误映射、文档上传以及任务创建。
- **任务控制**：PostgreSQL 中的 `documents`、`jobs`、幂等键、lease 和恢复逻辑；Ingestion worker 通过 `claim_pending_job`、heartbeat、stale recovery 驱动状态机。
- **生命周期与契约**：gRPC HealthService、startup/readiness/liveness probes、protobuf 字段兼容规则、模型和 pipeline revision。
- **发布工具链**：Helm release、模型 bootstrap Job、`validate_standalone.py`、`validate_compact_lab.py` 和 benchmark manifest。

RAGBench 本身没有 CRD、Kubernetes controller、operator 或独立配置中心。Kubernetes API server、scheduler、Istio 控制器、Metrics Server、GPU Operator 等属于平台控制面，不是 RAGBench 业务控制面。

### 2.2 系统数据面

- **在线查询**：Gateway -> Embedding -> Retrieval/Milvus -> Reranker（可选） -> Generation -> Gateway；音视频查询先解码为受限代表帧/音频数组。
- **离线摄取**：Gateway 接收文档并写入 PostgreSQL 对象表，创建 pending job；Ingestion worker 下载对象、解析/分块、调用 Embedding，再通过 Retrieval Upsert 写入向量集合。
- **查询数据**：Embedding 生成 768 维共享向量；Retrieval 以 Milvus 集合返回候选；Reranker 对最多 `candidate_k` 条候选重新评分；上下文组装去重并受 `context_max_chars` 限制。
- **持久化数据**：PostgreSQL 保存文档元数据、任务、pipeline/experiment/run/artifact/audit 表以及 `document_objects BYTEA` 源对象；Milvus Standalone 自身使用 etcd 保存元数据、MinIO 保存内部对象，向量由 Milvus PVC 持久化。

## 3. 逻辑架构

```text
客户端
  │ HTTP/JSON 或 SSE
  ▼
Gateway (FastAPI)
  ├─ gRPC ──> Embedding ──> Jina Embeddings v5 Omni Nano (768d)
  ├─ gRPC ──> Retrieval ──> Milvus Lite 或 Milvus Standalone
  ├─ gRPC ──> Reranker (可选) ──> Jina reranker-m0 + 源对象加载
  ├─ gRPC ──> MediaPreprocess（音视频切片、抽帧、ASR/OCR/caption）
  ├─ HTTP ──> 外部 OpenAI-compatible Generation
  └─ PostgreSQL：文档、任务、幂等键、源对象

Ingestion worker
  ├─ PostgreSQL：claim/lease/heartbeat/status
  ├─ PostgreSQL object store：download source object
  ├─ gRPC -> Embedding：document embeddings
  └─ gRPC -> Retrieval：DeleteDocument + Upsert
```

上述拓扑的图示版本见[实际实现架构图](IMPLEMENTED_ARCHITECTURE.md)。

核心执行对象在 `src/core/contracts.py`：`QueryInput`、`RetrievalPolicy`、`ExecutionContext`、`StageResult`、`Candidate`。`src/core/orchestrator.py` 将一次请求固定为 normalize -> embedding -> retrieval -> reranking（启用时）-> context assembly -> generation 六个阶段；同一个 execution context 贯穿各阶段，记录 request/trace/run、deadline、阶段耗时、后端耗时和错误。

### 3.1 查询链路

1. Gateway 为请求生成或透传 `X-Request-ID`、`X-Trace-ID`，解析 `timeout_ms` 和 retrieval policy。
2. 文本输入直接规范化；图片由 FastAPI/Pillow 解码、转 RGB，并受大小/像素限制。
3. Embedding 服务使用 `prompt_name="query"` 编码查询；文档摄取使用 `prompt_name="document"`，保证非对称检索适配器一致。混合 parts 同时生成融合向量和独立 part 向量，并由 Gateway 加权 RRF 去重。
4. Retrieval 按 `top_k` 或启用 Reranker 时的 `candidate_k` 搜索。远端 Milvus 以归一化向量 + IP 兼容 Milvus 2.2.13，Lite 使用 COSINE。
5. Reranker 物化文本、图片或 PDF 页面候选；音频使用持久化 transcript，视频优先加载代表帧并可拼接 caption/transcript。视觉候选通过对象存储临时下载，PDF 按页渲染。
6. 编排器按候选 ID 和归一化正文去重，添加多来源 marker，并截断到 context budget。
7. Generation 走外部 `/v1/chat/completions` 或可选 gRPC GenerationService；流式查询通过 SSE 输出 `status`、`citations`、`token`、`done` 事件。

`/api/v1/query/text` 和 `/api/v1/query/image` 是 retrieval-only 接口；`/api/v1/queries` 是检索加生成接口；`/api/v1/queries/stream` 是 SSE 接口。响应区分 `candidates`（向量召回池）和 `citations`（最终返回/送入上下文的排序结果），并带 `retrieval_score` 与 `rerank_score`。

### 3.2 摄取与文档生命周期

支持扩展名：`.txt`、`.md`、`.pdf`、`.jpg`、`.jpeg`、`.png`、`.wav`、`.mp3`、`.flac`、`.m4a`、`.mp4`、`.mov`、`.mkv`、`.webm`。文本按 `text_chunk_size=512`、`overlap=128` 切块；PDF 每页渲染为视觉 chunk；图片作为单个视觉 chunk；音视频按 10 秒片段、2 秒重叠处理，视频每段最多抽取 8 帧，音频统一到 16 kHz 单声道。派生文本缺失会使任务失败，原对象保留并可重试。

远端上传流程为：`uploaded -> pending job -> running -> processing -> ready`。删除和重建先删除旧向量，再执行对应操作。PostgreSQL 使用唯一 checksum、每文档唯一 active job、幂等键和 `SELECT ... FOR UPDATE/SKIP LOCKED` 避免重复任务；worker 以 lease owner 和 heartbeat 维持租约，超过 stale threshold 的 running job 会回到 pending。失败或取消时会清理已写入向量，尽量恢复到 `uploaded` 或标记为 `failed`。

## 4. 服务与契约

### 4.1 外部 HTTP API

实现位于 `src/serving/routes.py`，主要接口如下：

| 路径 | 作用 | 数据面/控制面 |
| --- | --- | --- |
| `/api/v1/health` | 非门禁健康与依赖明细 | 控制面 |
| `/api/v1/health/live` | 进程存活 | 控制面 |
| `/api/v1/health/ready` | 依赖就绪门禁 | 控制面 |
| `/api/v1/query/text` | 文本检索 | 数据面 |
| `/api/v1/query/image` | 图片检索 | 数据面 |
| `/api/v1/queries` | 检索 + 生成 | 数据面 |
| `/api/v1/queries/stream` | SSE 流式检索 + 生成 | 数据面 |
| `/api/v1/documents` | 上传、查询、重建、删除 | 控制面触发数据面任务 |
| `/api/v1/jobs/{id}` | 查询/取消/重试摄取任务 | 控制面 |

错误统一映射为稳定 code、message、retryable，常见 HTTP 状态为 400、409、413、429、499、502、503、504。请求上下文会在成功和失败响应中保留阶段与后端遥测。

### 4.2 内部 gRPC

协议位于 `proto/ragbench/v1/services.proto`，字段编号发布后不可复用：

- `HealthService.Check`：服务就绪与服务名。
- `EmbeddingService.Embed`：文本/图片/音频 typed input、混合 `ContentPart`、role、模型名、revision、dimension、queue wait。
- `RetrievalService.Retrieve`：query vector、top_k、modality filter、候选和后端耗时。
- `RetrievalService.Upsert/DeleteDocument/CollectionStats`：摄取写入、按 document_id 清理和集合诊断。
- `RerankerService.Rerank`：文本/图片 query、候选列表、原始 retrieval score、rerank score、original rank。
- `GenerationService.Generate/GenerateStream`：完整回答或流式 chunk。
- `MediaPreprocessService.Preprocess`：受限媒体字节、切片/抽帧结果、派生文本和版本信息。

所有请求携带 protobuf `ExecutionContext`，包含 request_id、trace_id、run_id、deadline、pipeline/model revision、project/dataset 标识。客户端使用 gRPC deadline、服务端检查取消和剩余预算；服务端限制消息、metadata、source、图片和候选数量。

## 5. Kubernetes 实际拓扑

### 5.1 集群基线（只读快照）

采集时间：2026-09-01/02；context：`kubernetes-admin@kubernetes`；API Server：`192.0.2.10:6443`，所有访问经本地 SOCKS5 `127.0.0.1:1080`。

- 节点：`control-plane-01`（control-plane，6 CPU 集群控制节点）和 `worker-01`（worker，6 CPU、约 31 GiB 可分配内存、4 个共享 RTX 6000 MPS GPU 资源）。
- RAG 命名空间：`ragbench-standalone`，已启用 `istio-injection=enabled`。
- Helm：release `ragbench-standalone`，chart `ragbench-0.1.0`，revision 34，状态 `deployed`。
- RAG 服务全部单副本、固定 `worker-01`；Embedding、Retrieval、Reranker、Gateway、Ingestion 均为应用容器 + Istio Envoy sidecar。
- Gateway Service：NodePort `30083 -> 8000`；Embedding `50051`、Retrieval `50052`、Reranker `50054`、PostgreSQL `5432` 和 Milvus `19530` 为 ClusterIP。

当前运行的 RAG Pod：Gateway、Embedding、Retrieval、Reranker、Ingestion、PostgreSQL、Milvus Standalone、etcd、MinIO。两个 model-download Job 已完成。该命名空间另外还有 `dag-ui` 和 `predict-deployment`，它们是旁路工作负载，不属于 RAGBench 服务拓扑。

### 5.2 数据依赖与 PVC

| 资源 | 现场容量/模式 | 所有者与用途 |
| --- | --- | --- |
| `ragbench-standalone-model` | 8 GiB, RWO, local-path | Embedding 模型，只读挂载 |
| `ragbench-standalone-reranker-model` | 12 GiB, RWO, local-path | Reranker 模型，只读挂载 |
| `ragbench-standalone-milvus` | 20 GiB, RWO, local-path | Milvus Standalone 数据 |
| `data-ragbench-standalone-etcd-0` | 5 GiB, RWO, local-path | Milvus 元数据 |
| `ragbench-standalone-minio` | 20 GiB, RWO, local-path | Milvus 内部对象 |
| `data-ragbench-standalone-ragbench-postgres-0` | 5 GiB, RWO, local-path | 文档/任务/对象表 |

`local-path` 的 provisioner 只为 `worker-01` 配置 `/data/local-path-provisioner`，`reclaimPolicy=Delete`、`WaitForFirstConsumer`，不提供复制、跨节点迁移或备份。RAGBench 源对象使用 PostgreSQL `BYTEA`；MinIO 是 Milvus chart 的内部依赖，不等于 RAGBench 应用对象存储已经独立化。

### 5.3 Istio 与平台能力

现场存在 Gateway、Embedding、Retrieval、Milvus 的 VirtualService 和 DestinationRule：每个目标有 30s 路由超时、2 次重试、连接池上限和 5xx outlier ejection。Reranker 没有同类现场网格规则。命名空间 sidecar 注入使多数 RAG Pod 显示 `2/2`。

集群安装了 Prometheus、Loki、Jaeger、Grafana、Kiali、Metrics Server 和 NVIDIA GPU Operator。sidecar 暴露 Prometheus scrape 元数据，但应用代码当前主要通过日志、HTTP/gRPC health 和响应内 timing 提供观测；不能据此断言已经有完整业务指标、trace 或 dashboard 接入。

四个 RAG HPA 的 min/max 为 1/3，CPU/内存指标可读，但注解 `ragbench.autoscaling/status=paused-capacity-guard` 且 scale up/down policy 的 `selectPolicy=Disabled`，所以现场有效行为仍是单副本。

## 6. 两种部署 profile

### `lab-repro`（紧凑复现实验）

Helm values 使用 Milvus Lite URI `/data/milvus/ragbench.db`、Retrieval 单副本和 10 GiB Lite PVC；Embedding 模型 PVC 为 `rag-repro-model`。适合小规模、单节点、可重复验证。Lite 数据文件不能被多个 Retrieval 副本同时打开。

### `lab-standalone`（当前现场）

values 将 `vectorStoreUri` 指向 `http://ragbench-standalone-milvus:19530`，启用 Milvus chart 的 Standalone、etcd、MinIO，启用 CPU Reranker。Embedding 使用独立的 CPU 镜像 digest，其他 RAG 服务使用另一 digest；所有镜像均来自内部 Harbor 并以 digest 固定。Generation URL 为外部 `https://generation.example.com`，API key 和 PostgreSQL DSN 通过 Secret 注入。

## 7. 安全、可靠性与容量边界

- Pod 默认非 root、UID/GID 10001、只读根文件系统、丢弃全部 capabilities、RuntimeDefault seccomp；临时数据使用 `emptyDir`。
- Gateway 上传上限默认为 10 MiB，`emptyDir` 有独立容量上限；gRPC 默认消息上限 32 MiB。
- Secret 不应写入 values 或文档；本说明只记录 Secret 名称/键用途，不记录值。
- Recreate strategy 和单副本意味着升级会有明确中断窗口；PostgreSQL、Milvus、etcd、MinIO 也均为单实例实验配置。
- Gateway readiness 检查 PostgreSQL、对象表、Embedding/Retrieval/Reranker gRPC 和 Generation 状态；liveness 只证明进程存活。Generation active probe 默认关闭时，`configured` 不等于模型调用已验证。
- 当前观测到 control-plane API server 曾出现 readiness probe 500 事件；节点本身 Ready、无 MemoryPressure/DiskPressure。该平台告警应与 RAGBench 应用告警分开处理。

## 8. 已知漂移与风险清单

1. 通过 Kubernetes API port-forward 访问现场 Gateway 时，`/api/v1/health` 返回旧式 `model_loaded=false`/`collection_stats={}`，没有工作树源码定义的 remote `mode` 和 dependency 明细；`/health/ready` 仍返回 200。这表明运行镜像与当前工作树存在发布漂移，不能仅凭 readiness 判定所有下游和 Generation 已经可用。
2. 工作树有大量未提交改动，不能把当前源码自动等同于 Helm release 34 中的代码。发布必须记录源码 commit、镜像 digest、模型 revision 和 pipeline revision。
3. `lab-standalone` 的 Embedding 使用独立 digest，说明不同服务可能依赖不同运行时；尤其 Reranker 固定 Transformers 4.47.1 兼容性，升级基础镜像需单独回归。
4. NodePort 从本机直连超时，而经 Kubernetes API port-forward 可访问，说明外部网络路径、节点防火墙或代理路由仍需单独验收；不能把 NodePort 声明当成客户端可达性证明。
5. `local-path`、单副本、Recreate、无 PDB 和禁用 HPA 共同定义了实验基线，不足以支持高可用、弹性、跨节点恢复或灾备结论。
6. Milvus Standalone 的内部 MinIO 与 RAGBench PostgreSQL 对象表是两个不同边界；若未来要把源对象迁移到 MinIO/S3，必须同时更新 Gateway、Ingestion、Reranker loader、Secret 和备份策略。

## 9. 运维与验收建议

每次部署前后建议按以下顺序执行：

```bash
export HTTPS_PROXY=socks5h://127.0.0.1:1080
export HTTP_PROXY=socks5h://127.0.0.1:1080
export ALL_PROXY=socks5h://127.0.0.1:1080
export NO_PROXY=

kubectl cluster-info
kubectl get nodes -o wide
kubectl get pods,svc,pvc -n ragbench-standalone -o wide
helm lint deploy/helm/ragbench --strict
helm template ragbench-standalone deploy/helm/ragbench \
  -n ragbench-standalone \
  -f deploy/environments/lab-standalone/values.yaml
pytest tests/ -q
```

现场健康验证优先使用 Kubernetes API 隧道，避免把本地网络不可达误判为应用故障：

```bash
kubectl port-forward -n ragbench-standalone \
  svc/ragbench-standalone-ragbench-gateway 18000:8000
curl http://127.0.0.1:18000/api/v1/health
curl http://127.0.0.1:18000/api/v1/health/ready
```

发布验收还应检查：运行镜像 digest 与 Git/manifest 一致；所有模型 bootstrap Job 已完成且 revision marker 正确；Milvus collection schema、维度、metric、index 和 load 状态正确；Gateway health 响应版本与源码契约一致；通过上传一个小型文本文件验证 job、向量写入、查询、重建和删除闭环。不要通过删除 PVC 处理故障，先确认本地盘数据和可恢复性。

## 10. 代码导航

- 设置：[`config/settings.py`](../config/settings.py)
- HTTP 应用与生命周期：[`src/serving/app.py`](../src/serving/app.py)、[`src/serving/routes.py`](../src/serving/routes.py)
- 核心契约与编排：[`src/core/contracts.py`](../src/core/contracts.py)、[`src/core/orchestrator.py`](../src/core/orchestrator.py)
- gRPC 协议与实现：[`proto/ragbench/v1/services.proto`](../proto/ragbench/v1/services.proto)、[`src/rpc/clients.py`](../src/rpc/clients.py)、[`src/rpc/servers.py`](../src/rpc/servers.py)
- 模型与检索：[`src/embedding/embedding_service.py`](../src/embedding/embedding_service.py)、[`src/reranker/service.py`](../src/reranker/service.py)、[`src/vectorstore/milvus_store.py`](../src/vectorstore/milvus_store.py)
- 摄取与持久化：[`src/ingestion/ingest_pipeline.py`](../src/ingestion/ingest_pipeline.py)、[`src/ingestion/remote_worker.py`](../src/ingestion/remote_worker.py)、[`src/storage/postgres.py`](../src/storage/postgres.py)、[`src/storage/postgres_objects.py`](../src/storage/postgres_objects.py)
- 部署：[`deploy/helm/ragbench`](../deploy/helm/ragbench)、[`deploy/environments/lab-standalone`](../deploy/environments/lab-standalone)、[`deploy/environments/lab-repro`](../deploy/environments/lab-repro)
