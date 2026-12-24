# RAGBench 实际实现架构图

本文描述当前工作树与 `lab-standalone` 现场**真正实现**的系统形态。它与[总体设计架构图](DESIGN.md)是配对的：`DESIGN.md` 记录最初的设计目标，本文记录已经落地的部分，逐块差异见文末「与设计目标的差异」。

配置、存储边界与集群快照的完整说明见[技术架构与集群说明](TECHNICAL_ARCHITECTURE.md)。

本文所有图都以 Mermaid 源码内嵌，可直接在 GitHub 或编辑器中查看。导出的位图版本放在
[`docs/images/`](images)，便于放进幻灯片或论文；重新导出用：

```bash
npx -y @mermaid-js/mermaid-cli@11 -i <图>.mmd -o <图>.png -b white -s 2 -w 1800
```

## 1. 总览

一句话：**单轮多模态 RAG 基准系统**。文本、图片、PDF 页面、音频和视频统一编码为 768 维向量存入 Milvus，由 Gateway 编排检索、重排、上下文组装与生成；服务间用 gRPC 拆分，同一套代码可在「本地单进程」与「Kubernetes 多服务」两种形态下运行。

三个基本事实决定了整张图的形状：

- **只有一个编码器（一个模型，可以多个副本）**：设计图里的 Video/Image/Audio/Text 四个
  Encoder 在实现里共用 Jina Embeddings v5 Omni Nano 这一套权重、同一个 768 维向量空间。
  `ragbench-gpu` 把这四种模态拆成四个**同权重副本**（各锁一种模态，另有一个 `composite`
  副本服务融合项），拆的是"哪种输入在哪个 Pod 上算"，不是模型本身——所以拆完向量仍然同源。
  详见 [`deploy/environments/gpu/README.md`](../deploy/environments/gpu/README.md) 坑 10。
- **Generation 在集群外**：默认由 Gateway 直接调用外部 OpenAI-compatible HTTP 服务，集群内的 `GenerationService` 是可选替代路径。
- **检索默认单轮**：`pipeline_revision = ragbench-single-round-v1`。多跳回路已落地但默认关闭——
  只有请求显式带 `max_rounds >= 2` 才进入。下一跳 planner 默认走 LLM（复用 generation
  backend，失败自动降级到桩并记 `planner_degraded`）；停规则分三层，由请求的 `stop_policy`
  选择（`l1` 预算/零新增、`l2` 加分数阈值、`l3` 加 LLM 裁判早停）。

## 2. 主架构图

```mermaid
flowchart TD
    %% 样式与 DESIGN.md 使用同一套配色，便于逐块对照
    classDef grayBox   fill:#E0E0E0,stroke:#999,stroke-width:1px,color:#000
    classDef pinkBox   fill:#FAD2D2,stroke:#E09B9B,stroke-width:1px,color:#000
    classDef blueBox   fill:#CBE5FE,stroke:#93BFEA,stroke-width:1px,color:#000
    classDef orangeBox fill:#F9C89B,stroke:#E09553,stroke-width:1px,color:#000
    classDef greenBox  fill:#76D7C4,stroke:#48C9B0,stroke-width:1px,color:#000
    classDef missBox   fill:#F7F7F7,stroke:#BBBBBB,stroke-width:1px,stroke-dasharray:6 4,color:#8A8A8A

    Client["客户端 / 基准脚本<br/>HTTP · SSE"]:::grayBox
    Upload["文档上传<br/>txt · md · pdf · jpg · png<br/>wav · mp3 · flac · m4a<br/>mp4 · mov · mkv · webm"]:::grayBox
    Answer["答案 / citations<br/>retrieval_score · rerank_score"]:::grayBox

    subgraph GW["Gateway 进程 · FastAPI · :8000（集群内 NodePort 30083）"]
        direction TB
        HTTP["HTTP API<br/>/api/v1/queries · /queries/stream<br/>/documents · /jobs · /health"]:::pinkBox
        Orch["Orchestrator · 六阶段固定流水线<br/>normalize → embedding → retrieval<br/>→ reranking → context → generation<br/>pipeline_revision = single-round-v1"]:::pinkBox
        InlinePre["内联预处理<br/>文本规范化 · 图片 RGB 解码<br/>音视频 → 受限代表帧/音频数组"]:::blueBox
        CtxAsm["Context Assembly<br/>按候选 ID + 正文去重 · 多来源 marker<br/>context_max_chars = 12000"]:::blueBox
    end

    subgraph QUERY["查询链路服务 · 集群内各自独立 Deployment（本地模式同进程）"]
        direction TB
        MediaPre["MediaPreprocess · gRPC :50055<br/>10s 切片 / 2s 重叠 / 每段 8 帧<br/>Whisper ASR · VLM caption"]:::blueBox
        Emb["Embedding · gRPC :50051<br/>Jina v5 Omni Nano · 768d<br/>单模型统一多模态"]:::blueBox
        Retr["Retrieval · gRPC :50052<br/>Retrieve / Upsert<br/>DeleteDocument / CollectionStats"]:::blueBox
        RR["Reranker · gRPC :50054（可选）<br/>Jina reranker-m0<br/>文本 / 图片 / PDF 页候选重排"]:::blueBox
        Gen["Generation · 集群外<br/>外部 OpenAI-compatible HTTP<br/>或可选 gRPC GenerationService :50053"]:::pinkBox
    end

    subgraph INGEST["离线摄取链路"]
        direction TB
        Worker["Ingestion Worker<br/>claim / lease / heartbeat<br/>stale recovery"]:::blueBox
        DocProc["Document Processor<br/>512 字符分块 · overlap 128<br/>PDF 逐页渲染为视觉 chunk"]:::blueBox
    end

    subgraph DATA["持久化与向量存储"]
        direction LR
        PG[("PostgreSQL :5432<br/>documents · jobs · 幂等键<br/>document_objects BYTEA")]:::orangeBox
        MilvusLite[("Milvus Lite<br/>/data/milvus/ragbench.db<br/>嵌入式 · 单进程独占")]:::orangeBox
        MilvusStd[("Milvus Standalone :19530<br/>+ etcd 元数据 + MinIO 对象")]:::orangeBox
    end

    subgraph AUX["应用内观测能力（横切，非独立服务）"]
        direction LR
        Health["Health API<br/>/health · /live · /ready<br/>gRPC HealthService.Check"]:::greenBox
        Telemetry["Telemetry<br/>StageResult 阶段耗时<br/>loguru 日志 · request/trace/run ID"]:::greenBox
    end

    Missing["设计图有 · 当前未实现<br/>Query Expansion · Semantic Cache · Indexing Cache · Content Compression<br/>独立 Prompt Builder · 多 LLM 路由（Qwen / DeepSeek / GLM）<br/>Config Service · Observability Service"]:::missBox

    %% ---------- 入口 ----------
    Client -->|"POST /queries · SSE"| HTTP
    Upload -.->|"POST /documents"| HTTP

    %% ---------- 查询链路 ----------
    HTTP --> Orch
    Orch --> InlinePre
    Orch --> CtxAsm
    Orch -.->|"音视频 parts"| MediaPre
    MediaPre -.-> InlinePre
    InlinePre --> Emb
    Emb --> Retr
    Retr --> RR
    RR --> CtxAsm
    CtxAsm --> Gen
    Gen --> Answer

    %% ---------- 摄取链路 ----------
    HTTP -->|"写对象 + 建 job"| PG
    PG -->|"pending job"| Worker
    Worker --> DocProc
    DocProc -->|"document embeddings"| Emb
    Worker -->|"Upsert / DeleteDocument"| Retr
    Worker -.->|"heartbeat / status"| PG

    %% ---------- 向量库（二选一） ----------
    Retr --> MilvusLite
    Retr -.->|"lab-standalone"| MilvusStd
```

**读图要点**

- 实线是同步调用，点线是异步或可选路径。
- 蓝色是检索与摄取链路，粉色是 Gateway 与 Generation，橙色是持久化，绿色是应用内观测能力，灰色虚线是**尚未实现**的设计目标节点。
- `AUX` 与 `MISSING` 两组是横切能力，不参与主数据流，因此刻意不画连边；每个未实现节点原本应该接在哪个位置，见文末「与设计目标的差异」。
- `Retrieval` 到向量库是二选一：本地与 `lab-repro` 用 Milvus Lite，`lab-standalone` 用 Milvus Standalone。

## 3. 查询链路时序

```mermaid
sequenceDiagram
    autonumber
    participant C as 客户端 / 基准脚本
    participant G as Gateway
    participant P as MediaPreprocess :50055
    participant E as Embedding :50051
    participant R as Retrieval :50052
    participant M as Milvus
    participant K as Reranker :50054
    participant L as Generation

    C->>G: POST /api/v1/queries（X-Request-ID · timeout_ms）
    G->>G: 生成或透传 request_id / trace_id，解析 retrieval policy
    opt 音视频输入
        G->>P: Preprocess（受大小/时长/帧率限制的媒体字节）
        P-->>G: 代表帧 + ASR transcript + caption
    end
    G->>E: Embed（prompt_name="query"）
    E-->>G: 768 维查询向量（混合 parts 另有独立 part 向量）
    G->>R: Retrieve（top_k，或启用 Reranker 时 candidate_k）
    R->>M: 向量检索（Lite 用 COSINE，远端用归一化向量 + IP）
    M-->>R: 候选
    R-->>G: candidates + 后端耗时
    opt 启用 Reranker
        G->>K: Rerank（文本 / 图片 / PDF 页候选）
        K-->>G: rerank_score + original_rank
    end
    G->>G: Context Assembly：按 ID 与归一化正文去重，截断到 context budget
    G->>L: /v1/chat/completions（或 gRPC Generate）
    L-->>G: 生成结果
    G-->>C: candidates + citations + retrieval_score / rerank_score
```

流式接口 `/api/v1/queries/stream` 以 SSE 依次推送 `status`、`citations`、`token`、`done` 四类事件，其余阶段与上表一致。

## 4. 摄取链路与任务状态机

```mermaid
sequenceDiagram
    autonumber
    participant C as 客户端
    participant G as Gateway
    participant P as PostgreSQL
    participant W as Ingestion Worker
    participant E as Embedding :50051
    participant R as Retrieval :50052
    participant M as Milvus

    C->>G: POST /api/v1/documents（≤10 MiB）
    G->>P: 写 documents + document_objects(BYTEA)，创建 pending job
    G-->>C: 202 + job_id
    W->>P: claim_pending_job（FOR UPDATE SKIP LOCKED）
    P-->>W: job + lease
    loop 处理期间
        W->>P: heartbeat 刷新租约
    end
    W->>P: 下载源对象
    W->>W: 解析 / 分块（文本 512+128；PDF 逐页；音视频 10s/2s）
    W->>E: Embed（prompt_name="document"）
    E-->>W: 文档向量
    W->>R: DeleteDocument + Upsert
    R->>M: 写入集合
    W->>P: 标记 ready
```

### 4.1 任务状态机

```mermaid
stateDiagram-v2
    [*] --> uploaded
    uploaded --> pending: POST /documents 创建 job<br/>（每文档唯一 active job）
    pending --> running: claim_pending_job<br/>SELECT ... FOR UPDATE SKIP LOCKED
    running --> processing: 下载对象 → 解析分块 → Embedding
    processing --> ready: Upsert 完成
    running --> pending: 租约超过 stale 阈值<br/>（stale recovery）
    processing --> failed: 派生文本缺失 / 不可恢复错误
    processing --> uploaded: 取消或失败后清理已写向量
    failed --> pending: POST /jobs/{id}/retry
    ready --> [*]
    uploaded --> [*]
```

失败与恢复的关键约束：超过 stale 阈值的 `running` job 会回到 `pending` 被重新领取；派生文本缺失时任务显式失败并保留原对象以便重试；失败或取消会先清理已写入的向量，再尽量恢复到 `uploaded` 或标记为 `failed`。幂等键、唯一 checksum 和每文档唯一 active job 共同避免重复摄取。

## 5. 部署形态

```mermaid
flowchart LR
    classDef pod fill:#CBE5FE,stroke:#93BFEA,stroke-width:1px,color:#000
    classDef infra fill:#F9C89B,stroke:#E09553,stroke-width:1px,color:#000
    classDef edge fill:#FAD2D2,stroke:#E09B9B,stroke-width:1px,color:#000
    classDef vol fill:#E0E0E0,stroke:#999,stroke-width:1px,color:#000

    subgraph LOCAL["本地单进程形态 · 开发与小规模基准"]
        direction TB
        LProc["python scripts/serve.py<br/>Gateway + Embedding + Retrieval<br/>+ Reranker 同进程"]:::edge
        LDB[("Milvus Lite<br/>data/milvus/ragbench.db")]:::vol
        LSqlite[("SQLite<br/>/data/metadata/ragbench.db")]:::vol
        LProc --> LDB
        LProc --> LSqlite
    end

    subgraph K8S["Kubernetes 多服务形态 · lab-standalone 当前现场"]
        direction TB
        NS["namespace: ragbench-standalone<br/>istio-injection=enabled"]
        subgraph PODS["RAG 应用 Pod（全部单副本，固定 worker-01）"]
            direction LR
            P1["Gateway<br/>+ Envoy sidecar"]:::pod
            P2["Embedding<br/>:50051"]:::pod
            P3["Retrieval<br/>:50052"]:::pod
            P4["Reranker<br/>:50054"]:::pod
            P5["Ingestion<br/>worker"]:::pod
        end
        subgraph EXT["集群外 / 集群内依赖"]
            direction LR
            X1["外部 Generation<br/>generation.example.com"]:::edge
            X2["PostgreSQL :5432<br/>+ 对象表"]:::infra
            X3["Milvus Standalone :19530<br/>+ etcd + MinIO"]:::infra
        end
        NS --- PODS
        P1 --> X1
        P1 --> P2
        P1 --> P3
        P1 --> P4
        P1 --> X2
        P5 --> X2
        P5 --> X3
        P3 --> X3
    end
```

集群形态的边界条件（来自现场快照，2026-09-01/02）：

- 全部 RAG 服务单副本、`Recreate` 策略、无 PDB，HPA 虽已创建但被 `paused-capacity-guard` 注解禁止扩缩容。
- `local-path` 存储为节点本地盘，不具备复制、跨节点迁移或备份能力。
- Istio 为 Gateway、Embedding、Retrieval、Milvus 配置了 30s 超时、2 次重试与 5xx outlier ejection；Reranker 没有同类规则。
- 集群虽装有 Prometheus/Loki/Jaeger/Grafana，但应用只通过日志、health 接口和响应内 timing 提供观测，不能据此认为业务指标与 trace 已完整接入。

`ragbench-gpu` 在以上基线之上做了两处改动，都不改变这里的契约：embedding 用 GPU 镜像并
按模态拆成 5 个副本（客户端按输入模态路由，见 `src/embedding/modality.py` 与
`src/rpc/clients.py` 的 `GrpcEmbedder`），reranker / media-preprocess 也上 GPU。

## 6. 与设计目标的差异

| 设计图节点 | 实际实现 | 说明 |
| --- | --- | --- |
| Gateway | ✅ 一致 | `src/serving/`，FastAPI，:8000 |
| Video/Image/Audio/Text Preprocess | ✅ 合并实现 | Gateway 内联预处理 + 独立 `MediaPreprocess` worker（:50055） |
| Video/Image/Audio/Text Encoder | 🔄 形态不同 | 由 Jina v5 Omni Nano **单一多模态模型**统一编码为 768d；`ragbench-gpu` 进一步按模态拆成 5 个同权重副本，每个副本只接一种模态 |
| Doc/Data Upload → Indexing | ✅ 一致 | `POST /api/v1/documents` → PostgreSQL 对象表 → Ingestion worker |
| Vector Database | ✅ 一致 | Milvus Lite 或 Milvus Standalone |
| Retrieve | ✅ 一致 | `RetrievalService.Retrieve`（:50052） |
| Reranker | ✅ 一致（可选） | `RerankerService.Rerank`（:50054），默认关闭 |
| LLM Gateway | ⚠️ 简化 | 仅有单一 `generation_base_url`，无路由层 |
| Generated Content / Final Result | ✅ 一致 | `/queries` 返回，`/queries/stream` 为 SSE 流式 |
| Prompt Builder | ⚠️ 内联 | 逻辑在 `src/core/orchestrator.py`，无独立模块 |
| Query Expansion | ❌ 未实现 | 无查询改写、无 HyDE |
| Semantic Cache | ❌ 未实现 | 无缓存层 |
| Indexing Cache | ❌ 未实现 | 有 reindex 与 checksum 去重，但无索引缓存 |
| Retrieved Content Compression | ❌ 未实现 | 仅按 `context_max_chars=12000` 定长截断 |
| Qwen / DeepSeek / GLM 多模型 | ❌ 未实现 | 无模型路由、负载均衡或降级 |
| Config Service | ❌ 未实现 | 配置由 `config/settings.py` 启动时从 env/`.env` 静态加载 |
| Observability Service | ❌ 未实现 | 只有 health 接口与日志，无独立指标/trace 服务 |
| 评测有效性门槛 | ✅ 已实现 | `src/multihop_eval.py` 的 quality gate：相对基线正确率 + 跳数/答案长度/覆盖率/失败率区间，`scripts/eval_multihop.py --reference` 触发，掉出区间退出码非 0（见 §6.2） |
| 设计图左上回环（迭代重检索） | 🔄 部分实现 | `max_rounds>=2` 跑多跳循环：LLM 改写下一跳查询（可降级）+ 证据池去重 + 跨跳 RRF 排序 + L1/L2/L3 分层停规则 + `hop_trace`；仅非流式接口支持 |

图例：✅ 与设计一致 ｜ 🔄 形态不同但能力覆盖 ｜ ⚠️ 简化或内联 ｜ ❌ 尚未实现

## 6.1 多跳检索（Step 1 + Step 2 + Step 3）

- 入口：`POST /api/v1/queries` 的 `max_rounds`（默认 `1`）与 `stop_policy`（默认 `l1`）。
  `max_rounds == 1` 直接复用原单轮流水线，输出与改动前逐字段一致；`>=2` 走
  `MultiHopOrchestrator`（`src/core/multihop.py`）。
- 循环体：每跳复用现有 `retrieve()`（normalize → embed → search → rerank → context），
  把本跳的 `citations + candidates` 合并进证据池。去重键是 `(candidate.id, 正文 sha256)`
  元组，因此「同 id 但正文被重新切分」算新证据，「不同 id 但正文完全相同」被折叠。
- 下一跳查询：`LlmNextHopPlanner` 用一个 prompt（原问题 + 已累积证据；证据与 citations 用
  **同一条跨跳 RRF 排序**，每条标注 `[Hop n]`，预算不够时截掉的是最不相关的）要求模型
  只输出 JSON。`l1`/`l2` 只问 `{"next_sub_query": "..."}`；`l3`/`l1l3` 额外问
  `{"can_answer": bool, "next_sub_query": "..."}`。解析容忍 markdown 代码块。任何失败
  （调用异常、非法 JSON、空查询）都降级到 `StubNextHopPlanner`（重复原查询），该跳
  `hop_trace.planner_degraded = true`，并在 `backend_errors` 记 `planner.llm`。默认复用
  generation backend，无需新凭证；换更便宜的规划模型只需替换 `complete` 回调。
- 跨跳排序：不同跳的 rerank 分数来自不同查询、不可直接比较，因此最终 citations 用
  **跨跳 RRF**（对每跳内的名次做倒数排名融合，`k0 = rrf_k0`）排序，而不是比绝对分数。
- 停规则按 `stop_policy` 叠加，优先级 `L1 → L2 → L3`（先命中者决定 `stop_reason`）：
  - **L1**（`l1`/`l2`/`l3` 都生效，确定性、无模型调用）：`new_unique_ids == 0` → `converged`
    （优先，代表自然收敛）；否则 `round_index >= max_rounds - 1` → `max_rounds`。
  - **L2**（`l2`/`l3` 生效，纯函数 `evaluate_confidence`）：本跳 rerank 最高分
    `>= multihop_saturation_threshold` → `score_saturation`；本跳所有分数
    `< multihop_drift_threshold` → `drift_detected`。阈值未配置则该条规则关闭；饱和判定默认
    从第 2 跳起生效（第 1 跳几乎不可能收敛）。`stop_policy=l2` 时两个阈值必须至少配置一个，
    否则返回 `invalid_argument`（拒绝静默降级到 L1）。
  - **L3**（`l3`/`l1l3` 生效）：裁判 `can_answer == true` → `evidence_sufficient`，跳过剩余跳直接生成；
    `stop_policy=l3`/`l1l3` 需要可用的 generation backend，否则返回 `invalid_argument`。
  - **组合臂**：`stop_policy=l3` = L1+L2+L3；`l1l3` = L1+L3（**跳过 L2 阈值层**，阈值传 `None`），
    用于消融「L2 阈值层是否真的有用」。
- 生成：循环内每跳开头调 `execution.ensure_active()`，超时可在跳间中断；生成只在循环
  结束后执行一次。context 与 citations 用**同一条跨跳 RRF 排序**（每条标注 `[Hop n]`，
  保留来源），这样字符预算截断的是**最不相关**的证据，而不是"第 1 跳先花光预算"——
  否则第 2 跳（通常承载答案的那一跳）的证据会先被截掉。
- 观测：`QueryResult.hop_trace`（每跳 `query / new_unique_ids / stop_reason / evidence_size /
  elapsed_ms / planner_degraded / top_rerank_score`），HTTP 响应新增 `hop_trace` 数组。
  `top_rerank_score` 无论 L2 是否开启都会记录，用于离线标定阈值。
- 范围：`/queries/stream` 暂不支持 `max_rounds > 1`（返回 400 `invalid_argument`）。
- 阈值标定：reranker（`src/reranker/service.py` 的 `_compute_scores`）返回的是原始
  `compute_score`（未过 sigmoid），绝对值随模型/数据漂移，因此
  `RAG_MULTIHOP_SATURATION_THRESHOLD` / `RAG_MULTIHOP_DRIFT_THRESHOLD` 默认为空（关闭）。
  标定方法：先用 `stop_policy=l1` 跑评测，观察 `results/eval/*.jsonl` 每题的
  `top_rerank_scores`（每跳一个）分布，再据此设阈值。注意 `top_rerank_scores` 是为标定
  专门落盘的；`hop_queries` 同时记录 planner 每跳实际改写成的子查询，便于判断规划质量。

## 6.2 评测有效性门槛（quality gate）与离线重放

只比吞吐不比质量，等于允许"少跳、少答、答短"换好看的 P50。因此评测器把每次运行
和一条**固定基线**对比，任何一项越界即判定失败（进程退出码 1，结果文件照常落盘）：

- **核心项**：`answer_accuracy` 相对基线不得低于 `1 - 容差`（默认容差 2%），
  即 MLPerf 的 relative reference accuracy 口径。
- **一致性项**：`answer_recall` / `bridge_recall`、`error_rate`、`answer_coverage`
  （进入判分的题数不得减少，防止丢难题刷正确率）。
- **防抄近路项**：`avg_hops` 与 `mean_answer_chars` 掉太多 = 抄近路或答案被截断，
  判失败；高于区间只告警（换了模型/措辞，不是作弊但也说明不可直接对比）。

实现：`src/multihop_eval.py` 的 `evaluate_quality_gate` / `format_gate_report` /
`load_reference_rows`（纯函数，可离线单测）；`summarize()` 因此额外落盘
`scored_cases / answer_coverage / mean_answer_chars / median_answer_chars / error_rate`。
基线可由一条旧 `*.jsonl` 用**当前判分口径离线重算**，避免手工抄数字：
`load_reference_rows` 接受 `*_summary.json`、summary 文档（`{"summaries": [...]}`）
或逐题 `*.jsonl`。门槛只对 `(stop_policy, max_rounds)` 完全相同的配置生效，其余组
标记为 `not gated` 并列出基线里存在哪些配置。仓库内固定基线：
`data/eval/multihop_reference-l2v2.json`。

**基线键包含生成模型。** 门槛的配置键是 `(stop_policy, max_rounds, generation_model)`：
每次运行记录网关实际返回的 `model`（`summarize()` 汇总为 `generation_model`，同组多模型
记为 `a+b`），基线行也带该字段。检索链路没动、只把答案模型换成更便宜的一个，会让
正确率与答案长度整体平移——那不是管道退化，而是另一种被测系统，应当为它单独钉一条
基线。若基线行从未记录模型，则只与同样未记录模型的运行配对。同理 `reranker`
的 `maxCandidates` 改变进入重排的候选集合，换值后必须重新标定基线。
`data/eval/multihop_reference-l2v2.json` 因此按模型存了两行锚点（`deepseek-chat` /
`qwen3.7-flash`），一次运行只会命中与它自己模型相符的那一行。

**离线重放**：`scripts/eval_multihop.py --replay <旧 *.jsonl>` 不发任何请求，直接用当前
判分口径重算全部质量指标与门槛（`summarize` + `evaluate_quality_gate`），产出
`*_replay_summary.json`。吞吐/延迟依赖当时的测量窗口，记录里没有，因此置空并标
`"quality_only": true`；文件里同时记录 `replayed_from` 与 `source_scorer_versions`，
旧口径（缺 `answer` 字段或 `scorer_version` 不同）会打印 warning，答案长度一项标
`skipped`，不会被误判成"答案被截断"。这样换判分口径不必回网关重跑。

## 7. 代码导航

- 入口与路由：[`src/serving/routes.py`](../src/serving/routes.py)
- 编排与契约：[`src/core/orchestrator.py`](../src/core/orchestrator.py)、[`src/core/contracts.py`](../src/core/contracts.py)
- gRPC 协议与实现：[`proto/ragbench/v1/services.proto`](../proto/ragbench/v1/services.proto)、[`src/rpc/servers.py`](../src/rpc/servers.py)、[`src/rpc/clients.py`](../src/rpc/clients.py)
- 模型与检索：[`src/embedding/embedding_service.py`](../src/embedding/embedding_service.py)、[`src/reranker/service.py`](../src/reranker/service.py)、[`src/vectorstore/milvus_store.py`](../src/vectorstore/milvus_store.py)
- 摄取与持久化：[`src/ingestion/ingest_pipeline.py`](../src/ingestion/ingest_pipeline.py)、[`src/ingestion/remote_worker.py`](../src/ingestion/remote_worker.py)、[`src/storage/postgres.py`](../src/storage/postgres.py)
- 配置与部署：[`config/settings.py`](../config/settings.py)、[`deploy/helm/ragbench`](../deploy/helm/ragbench)
