# RAGBench 多服务 Helm 部署说明

此 Chart 是当前唯一维护的 Kubernetes 部署入口。它部署 Gateway、Embedding、
Retrieval、Ingestion 和 PostgreSQL；启用 `reranker.enabled` 后再部署独立的
Reranker Pod，并通过 gRPC 接入 Gateway。服务默认共享应用镜像，但各组件可以通过
`embedding.image` 或 `reranker.image` 覆盖为经过单独验证的 digest；当前
`lab-standalone` 就为 Embedding 使用了独立 CPU 镜像。
旧单体清单仅保留在 `deploy/archive/monolith/`，不能与当前 Chart 混合使用。

## 部署前提

- 集群已可访问，且目标节点具备 `local-path` StorageClass；
- 应用镜像和 PostgreSQL 镜像已中转到内部 Harbor；
- 目标命名空间中存在 `harbor-credentials` 拉取 Secret；
- 用于生成的外部 OpenAI 兼容接口可从 Gateway Pod 访问；
- 模型 PVC 已由模型下载 Job 创建并完成校验；
- CPU 应用镜像已推送到内部 Harbor，并使用不可变 `sha256` digest。

MediaPreprocess 默认以 `maxConcurrency=1` 运行；如需提高吞吐，可在 values 中调整
`mediaPreprocess.maxConcurrency`，并同步评估 CPU/GPU 资源和模型显存。
它默认按 CPU 跑（`mediaPreprocess.gpu.enabled=false`），此时可以留空
`mediaPreprocess.image` 沿用主镜像；要跑 GPU 就把 `gpu.enabled` 打开，并显式指定一个
带 CUDA 版 torch 的镜像——主 CPU 镜像里只能是 CPU 推理，SmolVLM 一页 PDF 要几分钟。
GPU 镜像同时必须带 `poppler-utils`（PDF 页是在这个服务里用 `pdf2image` 渲染的）。

`config.mediaPreprocessTimeoutSeconds` 只封顶单次 gRPC 调用，实际生效的是它和
`config.ingestionJobTimeoutSeconds`（ingestion 每个作业的 ExecutionContext 时限，
默认 120 秒）里的较小值。页数多的 PDF 要同时调大这两个，否则作业会以
`deadline_exceeded` 收场。

Milvus Lite 是嵌入式单进程数据库，Retrieval 必须为一个副本，且只能由它挂载 Milvus
PVC。不要通过扩容 Retrieval 提升吞吐；需要多副本时应先迁移完整 Milvus。

## 实验室已验证配置

`deploy/environments/lab-repro/` 保存一套从空命名空间验证过的配置：

| 文件 | 用途 |
| --- | --- |
| `values.yaml` | 镜像摘要、节点、NodePort、PVC 名称和非敏感运行参数 |
| `model-bootstrap.yaml` | 模型 PVC 和固定版本的模型下载 Job |

该配置使用：

- 命名空间 `ragbench-repro` 和 release `rag-repro`；
- NodePort `30082`；
- 动态 `local-path` PVC：模型 8 GiB、Milvus 10 GiB、PostgreSQL 5 GiB；
- 模型 `jinaai/jina-embeddings-v5-omni-nano-retrieval`，固定 revision
  `1aaf4d00a5959bdd9fc88108cc0cfb8a5863320c`；
- 应用和 PostgreSQL 镜像摘要固定在环境 values 文件中。

新环境应复制并修改该目录下的 values，而不是复用已有命名空间的 PVC、数据库、模型
卷、Secret、Service 或 Deployment。

## Reranker CPU 部署

Reranker 使用固定 revision `94bfe0aeb2d4dd7978362699cddd5893d4e0adc8` 的
`jinaai/jina-reranker-m0`。Gateway、Retrieval、Ingestion 默认使用顶层 `image`，
Embedding 和 Reranker 可通过组件级 `image` 覆盖；各服务仍通过 `scripts/serve_*.py`
启动不同角色。CPU profile 的 `RAG_DEVICE=cpu` 不申请任何 `nvidia.com/gpu` 资源。

构建走**集群内 kaniko**（节点只有 containerd 没有 docker daemon，本机校园网也连不上
Harbor），清单和完整流程见 [集群内镜像构建](../../build/README.md)：

```bash
kubectl create -f deploy/build/kaniko-cpu.yaml             # 本 chart 默认 image（gateway/ingestion/retrieval）
kubectl create -f deploy/build/kaniko-gpu-embedding.yaml   # 只有启用 GPU embedding 的环境需要
kubectl create -f deploy/build/kaniko-gpu-reranker.yaml    # 只有启用 GPU reranker 的环境需要
```

基础 CPU 构建使用 `torch=2.7.1+cpu`、`torchvision=0.22.1+cpu`；reranker 运行时固定
`transformers=4.47.1`，embedding GPU 镜像独立使用 Transformers 5.x。媒体服务还需要
FFmpeg、`av`、`librosa` 和 `soundfile`。旧 digest
`sha256:6a59b55c2006f8f4f206031d9c68514df26fac42d5202dd1bc7a26eadf916ed0` 使用
Transformers 5，不能用于启用 Reranker。

构建完把 digest 回填到环境 values（顶层 `image`，以及启用时的 `embedding.image` /
`reranker.image`），没填 digest 时 `scripts/validate_standalone.py` 会拒绝执行升级。

模型 PVC/Job 与应用升级分开执行：

```bash
kubectl apply -f deploy/environments/lab-standalone/reranker-model-bootstrap.yaml
kubectl wait --for=condition=complete \
  job/ragbench-standalone-reranker-model-download \
  -n ragbench-standalone --timeout=30m
```

模型 Job 完成后，启用 Reranker 的 CPU Pod：

```bash
helm upgrade --install ragbench-standalone deploy/helm/ragbench \
  --namespace ragbench-standalone \
  -f deploy/environments/lab-repro/values.yaml \
  -f deploy/environments/lab-standalone/values.yaml

helm upgrade ragbench-standalone deploy/helm/ragbench \
  --namespace ragbench-standalone \
  -f deploy/environments/lab-repro/values.yaml \
  -f deploy/environments/lab-standalone/values.yaml \
  --set reranker.enabled=true
```

启用前必须确认 Reranker 模型 revision marker 正确、Reranker gRPC health 为 `SERVING`，
以及 Gateway `/api/v1/health/ready` 成功。CPU 推理延迟通常高于 GPU，先保持并发 `1`、
候选上限 `10`，不要删除任一模型或数据库 PVC。

MediaPreprocess 使用独立的 `mediaModel` PVC，避免把 Whisper/SmolVLM 与 Omni
embedding 权重混在同一个卷中。`lab-standalone` 已固定：

- `openai/whisper-small` revision `973afd24965f72e36ca33b3055d56a652f456b4d`；
- `HuggingFaceTB/SmolVLM-500M-Instruct` revision
  `a7da5b986cb59b408707209984f360a5f4ad7e47`。

先创建媒体模型 PVC 并执行下载 Job，再安装或升级 Chart：

```bash
kubectl apply -f deploy/environments/lab-standalone/media-model-bootstrap.yaml
kubectl wait --for=condition=complete \
  job/ragbench-standalone-media-model-download \
  -n ragbench-standalone --timeout=60m
```

下载完成后，worker 通过 `persistence.mediaModel` 挂载该 PVC，ConfigMap 将两个
模型路径设置为 `/models/whisper-small` 和 `/models/SmolVLM-500M-Instruct`，并在
启动时校验 `.ragbench-model-revision` marker。

## 模态拆分（embedding 多副本）

`embedding.modalities` 留空时只渲染一个不限模态的 embedding Deployment + Service
（`<release>-embedding`），也就是拆分前的形态 —— 客户端拿到的五个模态目标全等于总入口。
给它是"模态 -> 副本数"的映射时，每个模态各渲染一套 Deployment + Service
（`<release>-embedding-<modality>`），Pod 内的 `RAG_EMBEDDING_MODALITY` 被锁到该模态，
其它模态的请求直接以 `InvalidArgument` 拒绝：

```yaml
embedding:
  modalities: {text: 1, image: 1, audio: 1, video: 1, composite: 1}
  fallbackModality: text      # 某模态副本数为 0 时，它的请求发到哪个副本
```

- 五个副本跑**同一个镜像、同一份权重**，拆的只是"哪种输入在哪个 Pod 上算"，向量空间
  不变；`composite` 是第 5 类负载（多部件查询的融合项），不是可选项。
- 值为 `0`（或直接不写该键）的模态不渲染。它的请求会回退到 `fallbackModality` 的副本
  并被拒绝 —— 目标故意留一个存在的，报错才可定位（而不是 DNS 解析失败）。
- gateway 和 ingestion 的 ConfigMap 会拿到 `RAG_EMBEDDING_GRPC_TARGET` 加五个
  `RAG_EMBEDDING_<MODALITY>_GRPC_TARGET`；拆分形态下总入口指向 `fallbackModality`。
- 每个副本独立占一个 `embedding.gpu.resource` 槽位和一份模型显存（实测冷启动约
  2 GiB），扩缩前先确认节点余量。
- 判定输入属于哪个模态的规则只有一份：`src/embedding/modality.py`（客户端与服务端共用）。
  裸 tuple 的语义是**融合项**，视频必须显式声明（摄取侧由 `chunk.modality` 翻译）。

## 探针与容器内 python 运行时（`probes` / `pythonTuning`）

```yaml
probes:
  timeoutSeconds: 5            # exec / httpGet 探针超时
  grpcLivenessTcpSocket: false # true = gRPC 服务的 liveness 用 tcpSocket
pythonTuning:
  enabled: false               # 容器内 python 字节码缓存 / numba 缓存
```

默认值是"照旧"：exec 探针 5s、httpGet 探针和 postgres 的 `pg_isready` 用 K8s 默认 1s、
gRPC 服务的 liveness 还是 `python scripts/grpc_health.py --connect-only`。

**共享节点上要把 `timeoutSeconds` 调大、`grpcLivenessTcpSocket` 打开。** 节点一卡顿
（多副本同时冷启动、磁盘被读满），exec 探针会整片超时 —— 连 postgres 的 `pg_isready`
这种毫秒级命令都会被 1s 默认值判死，容器被 kubelet 杀一遍。探针本身在健康态只要
1.0–2.3s，所以 15s 足够抗抖动；把 liveness 换成 `tcpSocket`（kubelet 直接 dial 端口，
不 fork python、不走 containerd exec）能彻底绕开这条卡顿路径。readiness 仍然走真
gRPC health，不会把没就绪的 Pod 放进 endpoints。`ragbench-gpu` 就是这么配的，
踩坑过程见 `deploy/environments/gpu/README.md` 坑 11。

**`pythonTuning.enabled` 会顺带修一个镜像缺陷。** Dockerfile 里的
`PYTHONDONTWRITEBYTECODE=1` 有两个副作用：每个 python 进程启动都要重新编译 import
（探针脚本 ~1.0s），以及 numba（librosa 依赖）的 cache locator 直接失效 ——
容器内 `import librosa` 抛 `RuntimeError: cannot cache function '__o_fold'`，
音频摄取必挂。打开后往容器里注入 `PYTHONDONTWRITEBYTECODE=""` /
`PYTHONPYCACHEPREFIX=/tmp/pycache` / `NUMBA_CACHE_DIR=/tmp/numba-cache`
（容器是 `readOnlyRootFilesystem`，缓存只能写 /tmp），靠 `envFrom` 覆盖镜像 ENV，
不需要重建镜像。

## 首次部署

以下示例在全新命名空间中部署。先创建命名空间和 Harbor 凭证：

```bash
kubectl create namespace ragbench-repro
kubectl create secret docker-registry harbor-credentials \
  -n ragbench-repro \
  --docker-server=registry.example.com \
  --docker-username='<Harbor 用户名>' \
  --docker-password='<Harbor 密码>'
```

然后创建两个命名空间内 Secret。PostgreSQL DSN 中的主机名必须与 release 渲染出的
PostgreSQL Service 名一致；对于 `rag-repro`，主机名为
`rag-repro-ragbench-postgres`。

```bash
kubectl create secret generic rag-repro-postgres -n ragbench-repro \
  --from-literal=password='<数据库密码>' \
  --from-literal=dsn='postgresql://ragbench:<数据库密码>@rag-repro-ragbench-postgres:5432/ragbench'

kubectl create secret generic rag-repro-generation -n ragbench-repro \
  --from-literal=api-key='<生成接口 API Key>'
```

下载模型并等待完成：

```bash
kubectl apply -f deploy/environments/lab-repro/model-bootstrap.yaml
kubectl wait --for=condition=complete job/rag-repro-model-download-mirror \
  -n ragbench-repro --timeout=20m
```

若模型原站不可达，下载 Job 已配置 `hf-mirror.com`。若镜像站也无法下载，应停止部署并
检查网络或镜像源，避免创建一个没有模型的 Embedding 服务。

安装 Chart：

```bash
helm upgrade --install rag-repro deploy/helm/ragbench \
  --namespace ragbench-repro \
  -f deploy/environments/lab-repro/values.yaml
```

## 验证与访问

先等待工作负载就绪：

```bash
kubectl get pods,pvc -n ragbench-repro -w
kubectl get services -n ragbench-repro
```

对已验证环境，Gateway 地址为：

```text
http://192.0.2.11:30082/docs
http://192.0.2.11:30082/api/v1/health
```

也可以避免暴露节点网络，使用端口转发：

```bash
kubectl port-forward -n ragbench-repro service/rag-repro-ragbench-gateway 8000:8000
curl http://127.0.0.1:8000/api/v1/health
```

端到端 smoke 测试会覆盖就绪、上传、异步摄取、查询/生成、幂等、重建索引、删除和删除后
检索：

```bash
.venv/bin/python scripts/smoke_multiservice.py \
  --base-url http://192.0.2.11:30082 \
  --document ./data/documents/smoke.md
```

## 修改和升级

### 新命名空间 Standalone 预检

新环境使用 `ragbench-standalone`，不会复用 `ragbench-repro` 的 PVC 或 Secret：

```bash
kubectl apply -f deploy/environments/lab-standalone/namespace.yaml
helm dependency build deploy/helm/ragbench
helm lint deploy/helm/ragbench --strict
helm template ragbench-standalone deploy/helm/ragbench \
  --namespace ragbench-standalone \
  -f deploy/environments/lab-repro/values.yaml \
  -f deploy/environments/lab-standalone/values.yaml > /tmp/ragbench-standalone.yaml
.venv/bin/python scripts/validate_standalone.py /tmp/ragbench-standalone.yaml
```

预检要求所有镜像均为 Harbor `sha256` digest；digest 未填充或仍有外部镜像时必须停止，
不得执行 `helm upgrade`。Harbor pull Secret 需由管理员在新命名空间单独创建。

修改前先渲染并校验：

```bash
helm lint deploy/helm/ragbench --strict
helm template rag-repro deploy/helm/ragbench \
  --namespace ragbench-repro \
  -f deploy/environments/lab-repro/values.yaml > /tmp/rag-repro.yaml
.venv/bin/python scripts/validate_compact_lab.py /tmp/rag-repro.yaml
```

升级后至少检查 Pod、PVC、就绪接口和一次上传检索流程。不要删除模型、Milvus 或
PostgreSQL PVC 来重启服务；删除 `local-path` PVC 会删除节点本地数据。镜像升级应使用
新的不可变摘要，并同步更新环境 values 和模型初始化 Job（如果镜像中下载脚本有变化）。
