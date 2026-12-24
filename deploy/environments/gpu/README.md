# ragbench-gpu

自用的全量多服务环境：完整 RAG 链路（检索 + 精排 + 生成），独立 Milvus 一套，
吃模型的服务（embedding、reranker、media-preprocess 的 SmolVLM）都跑在 GPU 上。

> 这个环境原本是最小闭环（Milvus lite、reranker / 媒体解析 / 生成全关），后来就地升级
> 成了全量。要回到最小闭环那份配置，看下面的「回滚」。

## 和其它环境的差别

| | lab-standalone（线上） | ragbench-gpu（本环境） |
|---|---|---|
| embedding | CPU `cpu-20260827`（单副本，不限模态） | **GPU** `gpu-20260929-embedding` × 5（模态拆分） |
| reranker | CPU `cpu-20260828-reranker-qwencompat` | **GPU** `gpu-20260926-reranker` |
| gateway / retrieval / ingestion | CPU | CPU `cpu-20260929-modality-split` |
| Milvus | 独立一套（milvus + etcd + minio） | 独立一套（milvus + etcd + minio） |
| media-preprocess | 未部署 | **GPU** `gpu-20260929-media-preprocess` |
| ingestion 内存上限 | 512Mi | 1Gi |
| gateway NodePort | 30083 | 30085 |

渲染出来 33 个对象：11 个 Deployment、2 个 StatefulSet（etcd、postgres）、13 个 Service、
11 个 ConfigMap、2 个 PVC、1 个 Secret、1 个 ServiceAccount，全部镜像来自 Harbor 且带
digest（`scripts/validate_standalone.py` 可以卡住这一点）。embedding 拆成 5 个副本，
所以比拆分前多 4 个 Deployment + 4 个 Service + 4 个 ConfigMap（见坑 10）。

## 为什么 GPU 镜像能和 CPU 镜像混用

`cpu-20260907` 和 `gpu-20260926-*` 同出一批源码，镜像内
`src/embedding/embedding_service.py`、`src/ingestion/media_preprocess.py` 的 sha256 与
本地 HEAD 一致，两者 gRPC descriptor 也完全一致（31 个 message、6 个 service）。

## 从最小闭环升级到全量：改了什么

| 项 | 升级前 | 升级后 |
|---|---|---|
| `milvus` | `enabled: false` / `mode: lite` | `enabled: true` / `mode: standalone` |
| `config.vectorStoreUri` | `/data/milvus/ragbench.db` | `http://ragbench-gpu-milvus:19530` |
| `reranker` | `enabled: false` | `enabled: true` + `gpu.enabled: true` |
| `ingestion.limits.memory` | 512Mi | 1Gi |
| `retrieval` requests/limits | 256Mi / 1536Mi（含 lite 库） | 256Mi / 1Gi（纯 RPC 客户端） |

新增 6 个对象：`ragbench-gpu-milvus-standalone`、`ragbench-gpu-etcd`、
`ragbench-gpu-minio`、`ragbench-gpu-ragbench-reranker`，以及 `ragbench-gpu-milvus`、
`ragbench-gpu-etcd-headless` 两个 Service。`harbor-credentials` 和
`ragbench-gpu-postgres` 两个 Secret 沿用升级前的，不用重建；
`ragbench-gpu-model`（embedding 模型卷）也继续复用，不要删。

## 升级步骤

### 1. 补 reranker 模型卷

reranker 容器设了 `HF_HUB_OFFLINE=1`，模型不落盘服务起不来。这一步要做在 helm 之前。

**本次实际做法：从 `ragbench-standalone` 已经下好的模型卷直接拷。** 两个环境的 PVC
都是 worker-01 上 local-path 的 hostPath，所以在 `ragbench-gpu` 里起一个临时 Pod 把两个
目录同时挂上 `cp -a` 就行（4.6GB 本地拷贝约 3 分钟，拷完对比 `model.safetensors`
的 sha256，两边的 `.ragbench-model-revision` 都是 `94bfe0ae…`）：

```bash
kubectl apply -f reranker-model-copy.yaml
kubectl logs -f -n ragbench-gpu reranker-model-copy     # 等 COPY_OK
kubectl delete -f reranker-model-copy.yaml
```

**`reranker-model-bootstrap.yaml` 里的下载 Job 在校园网下必然失败**，本次试过：
`HF_ENDPOINT=https://hf-mirror.com` 会把 `model.safetensors` 302 到 HuggingFace 的
Xet CAS（`cas-bridge.xethub.hf.co`），这个域名被 TLS 中间人拦截，报
`self-signed certificate in certificate chain`；`huggingface_hub 0.36.2` 里
`HF_HUB_DISABLE_XET=1` 已经拦不住 Xet 传输。小文件（config.json、tokenizer.json 等）
能下下来，只有 4.9GB 的权重卡死，所以 Job 会在卷里留下一个"半个模型"的目录——
用拷贝方案前记得先清空目标卷（`reranker-model-copy.yaml` 里的命令会先 `rm -rf`）。

### 2. helm 升级

```bash
cd <仓库根目录>
helm upgrade ragbench-gpu deploy/helm/ragbench \
  -n ragbench-gpu -f deploy/environments/gpu/values.yaml
```

节点只剩 ~455m CPU。chart 里这些 Deployment 的 `strategy` 是 `Recreate`（先删旧 Pod
再起新 Pod，不会叠加），本次还是先把四个应用 Deployment 缩到 0，纯粹是为了让渲染阶段
的 requests 一眼能对上余量：

```bash
kubectl scale deploy -n ragbench-gpu ragbench-gpu-ragbench-gateway \
  ragbench-gpu-ragbench-embedding ragbench-gpu-ragbench-ingestion \
  ragbench-gpu-ragbench-retrieval --replicas=0
# helm 会把 replicas 恢复成模板里的 1，升级完 kubectl get pod 确认即可
```

先本地渲染看一眼也可以，不需要集群：

```bash
helm template ragbench-gpu deploy/helm/ragbench \
  -n ragbench-gpu -f deploy/environments/gpu/values.yaml \
  | python scripts/validate_standalone.py /dev/stdin
```

### 3. lite 时代的旧卷会被 helm 顺手删掉

`ragbench-gpu-ragbench-milvus` 是 lite 模式渲染出来的 PVC（`storage.yaml` 里
`{{ $fullname }}-milvus`）；切到 standalone 后，chart 渲染的变成 milvus 子 chart 的
`ragbench-gpu-milvus`。旧 PVC 是 release 管理的对象、又不在新 manifest 里，
**所以 helm upgrade 会直接把它删掉**——本次升级就发生了，local-path 的回收策略是
`Delete`，盘上的 lite 库文件也跟着没了。

这是预期内的：换了向量库老向量本来作废，文档要重传一次（见下一步）；文档的元数据在
postgres 上，不受影响。想留证据的话升级前先导出：

```bash
kubectl exec -n ragbench-gpu deploy/ragbench-gpu-ragbench-retrieval -- \
  ls -l /data/milvus/ragbench.db      # 升级前
```

### 4. 重新灌一次文档

换向量库不会自动迁移数据，老的向量还在 lite 的库文件里，Milvus 是空的。
把同一批文件**重传一次**即可：上传接口按 checksum 复用 `document_id`，ingestion 处理时
会先 `DeleteDocument` 再重新切片入库，所以重复传是安全的。

```bash
curl --noproxy '*' -X POST http://127.0.0.1:18001/api/v1/documents -F "document=@你的文档.md"
```

## 开隧道访问 Web 控制台 / API

gateway 的 Service 虽然是 NodePort `30085`，但那是集群内网地址，本机连不上，所以统一用
`kubectl port-forward`。它是**前台阻塞**进程，要单独开一个终端窗口：

```bash
kubectl port-forward -n ragbench-gpu svc/ragbench-gpu-ragbench-gateway 18001:8000
```

然后浏览器打开：

| 地址 | 内容 |
|---|---|
| http://127.0.0.1:18001/ | Web 控制台（`/` 会 307 跳到 `/ui`） |
| http://127.0.0.1:18001/docs | Swagger |
| http://127.0.0.1:18001/redoc | ReDoc |
| http://127.0.0.1:18001/api/v1/health | 依赖健康（embedding/retrieval/reranker/generation） |

控制台共 5 个标签页：**问答**（`POST /api/v1/queries`，可切流式 SSE）、检索
（`/query/text` + `/query/image`）、文档（上传/列表/重解析/删除）、任务（取消/重试）、服务
（`/api/v1/health`）。问答页默认开启流式，生成的回答下面直接列引用来源，
`timings_ms` 会拆成 embedding / retrieval / reranking / generation 四段显示。

几个必须知道的点：

- **`curl` 一定要加 `--noproxy '*'`。** 本机设了 HTTP 代理，不加的话 curl 会把
  `127.0.0.1:18001` 也丢给代理，拿到的是代理返回的 `Internal Server Error` 而不是网关
  的响应（这一条已经坑过不止一次）。浏览器访问 `127.0.0.1` 默认绕过代理，不受影响。
- **隧道"半死"的现象是 `http=000`。** 进程被 SIGHUP/关终端杀掉后，端口还短暂占着，
  新连接会立刻失败；`kubectl port-forward` 残留进程会让现象更像"服务 500"。重连之前
  先 `pkill -f "port-forward -n ragbench-gpu"`。
- **`helm upgrade` 之后要重开隧道。** 六个组件都是 `strategy: Recreate`，Pod 是删了重建
  而不是滚动，`port-forward` 绑定的那条连接会断，kubectl 会直接退出。
- **只给本机用就不要加 `--address 0.0.0.0`。** 网关没有鉴权，那等于把它暴露到局域网。
- 还要看别的组件时：reranker `50054:50054`、milvus `19530:19530`、
  postgres `5432:5432`、minio `9000:9000`。

## 验收

### 音视频端到端（2026-10-11，helm rev 39 → 40）

第一次把音频和视频两条链路各自跑通到**出答案**（此前只有摄取侧的间接证据）。
素材、脚本在 `work/media-e2e/`（`run.sh` 可重跑）：

| 路径 | 素材 | 结果 |
| --- | --- | --- |
| 音频入库 | `say` 合成的 14.3s 语音（okapi 的三个事实） | job `completed`，2 chunks；whisper-small ASR 转写成功（把 okapi 听成 "Ocopie"） |
| 视频入库 | ffmpeg 造的 2s mp4（深蓝底 + 黄色 "BANANA" 字样 + 移动的黄色形状） | job `completed`，1 chunk |
| 文本 → 音频 | "Which animal has zebra-like stripes on its hind legs and lives in the Congo rainforest?" | 命中 `okapi.wav`，答案给出 **okapi**，并引用了转写内容（连"京都研究者发现它用舌头清洁耳朵"这条冷门事实都说对了） |
| 文本 → 视频 | "Which short clip shows a yellow banana?" | `video_segment` 排第 1，答案描述了画面（深蓝背景 + 黄色 BANANA 字样 + 黄色弧形） |
| 视频当查询 | 直接发 banana.mp4 的 parts | 本身排第 1，答案正确描述画面 |
| 音频当查询 | 直接发 okapi.wav 的 parts | 本身两条 chunk 排第 1、2，答案引用了转写内容 |
| 图片入库 | PIL 画的 640x420 图片（深底 + 太阳 + 雪山 + "MT. FUJI - 3776 m"） | job `completed`，1 chunk |
| 文本 → 图片 | "How tall is the mountain shown in the image, in metres?" | 答案正确（3776 米），但**这张图自己只排第 5**，前 4 都是 MMQA 里的雪山照片 |
| 图片当查询 | 直接发 fuji.png 的 parts | 本身排第 1（首次尝试 504，是生成超时，重试即成功） |

图片这条线的重点是上面第 6、7 行的对比：**同一张图，当查询时排第 1，被文本查时排第 5**。
和 MMQA 测出来的"图片支撑召回只有 0.40~0.44、平均首命中位次 2.7"是一回事——
图片的**向量本身没问题**，弱的是"文本→图片"这一侧的排序（且候选池被 GPU 限制在 10，
池子大小和排序谁的责任还分不开）。

**音频查询走的是 composite 融合副本，不是 audio 副本。** 单条非视频 media part 在
`orchestrator` 里会被包成一个 `tuple`（`primary_inputs = [tuple(fused_values)] + 视频帧`），
`infer_modality(tuple)` 判成 composite；只有视频因为包成 `VideoFrames` 才落到 video 副本。
这**不是缺陷**，但意味着"停掉 composite 副本"会让音频查询 503——本次就踩到了。

**两个拦路的环境问题（都不是本次改动引入的）：**

1. **生成后端换人。** `qwen3.7-flash` 在 22:47 前后开始对所有请求返回
   `403 AccessDenied.Unpurchased`（该模型仍在 endpoint 的 `/models` 列表里，但账号不再有
   权限），于是 `/queries` 全线 502 `model_error`。同 endpoint 上实测
   `qwen3.8-omni-flash` 仍有权限且能读图（`qwen3.5-omni-flash` 也可以；
   `qwen3-vl-plus` / `qwen3.8-flash` / `glm-5.3` 全部 403）。已改成
   `generationModel: qwen3.8-omni-flash` 并 `helm upgrade`（rev 40）。
   **注意：所有历史 MMQA / Hotpot 结果都是 `qwen3.7-flash` 或 `deepseek-chat` 出的，
   和之后的运行不可直接比**——门槛已经按 `generation_model` 分行，不会被误判成退化。
   另外 omni 模型偶发超过 60s 的 `generationTimeoutSeconds`，会返回 504
   `generation_timeout`（retryable），本次 6 次查询里出现 1 次。

2. **GPU 显存被吃干。** 整卡 24022/24576 MiB，只剩 **10 MiB** 空闲，于是音频和视频的
   向量化阶段双双 `CUDA out of memory`（attempt 1 全挂，不是代码问题）。腾出空间的办法是
   把 **image 副本**停掉——它的常驻是 6436 MiB，远高于其他副本的 ~1.9 GiB，多出来的是
   PyTorch 缓存分配器留下的块（`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 也
   挡不住）。停掉后空闲 6466 MiB，两个作业 reindex 立刻成功，之后再把副本扩回 1。
   **结论：小集群上任何新的多模态入库之前，先看 `nvidia-smi` 的 free，必要时重启
   占显存最多的副本回收缓存。**

还有一个加重负担的既有问题：网关是单 uvicorn worker，并发 2 条 ~30s 的查询就能把
`/health/ready` 顶到 15s 超时，Pod 变 `NotReady` 后 NodePort 直接**拒绝连接**。
之前 MMQA 首轮那 3 次 504 + 1 次 502 就是这么来的，不是后端挂了。

这次还实测了探针的脆弱性：节点磁盘 I/O 很忙时，embedding 副本冷启动的 import 阶段会
卡在 `D` 状态（`wait_on_page_bit_common`），composite 副本从 `Started` 到 `1/1 Ready`
花了 **12 分钟**（正常是秒级）。冷启动窗口给够，别急着判死。

### 多跳检索 + WebUI 多跳入口的实际结果（2026-10-05，helm rev 29 → 30）
 + WebUI 多跳入口的实际结果（2026-10-05，helm rev 29 → 30）

只换了 CPU 镜像（`cpu-20261005-multihop-webui`，
digest `sha256:91dbfbee2784064c178e32aeffa30c54e386bd2d9056805dbebc8fda2da78ebd`）；
gateway / ingestion / retrieval 三个 Deployment 滚到新 digest，embedding / reranker /
media-preprocess 未变。集群内 kaniko 构建（`deploy/build/kaniko-cpu.yaml` 的 tag 已改），
缓存没命中、全程重装依赖，耗时约 11 分钟。构建后 Harbor 用量 36.33 → 37.17 GiB
（上限 40 GiB，本次只涨 ~0.84 GiB）。

| 验证 | 做法 | 结果 |
| --- | --- | --- |
| 组件 | `kubectl rollout status` ×3 | gateway / ingestion / retrieval 全部 rolled out，Pod 镜像为 `ragbench@sha256:91dbfbee…` ✅ |
| 依赖 | `GET /api/v1/health` | `status: healthy`，embedding 五副本 + retrieval + reranker + media_preprocess 全 `ready` ✅ |
| 契约 | `GET /openapi.json` | `QueryRequest` 含 `max_rounds` / `stop_policy`，`QueryResponse` 含 `hop_trace` ✅ |
| WebUI | `GET /ui` | 页面含 `ragMaxRounds` / `ragStopPolicy` / `ragHopPanel` ✅ |
| 多跳端到端 | `POST /api/v1/queries`，`{"query":"final.txt 里写了什么？","top_k":3,"max_rounds":2,"stop_policy":"l1"}` | hop1 `new=10 stop=null`、hop2 `new=0 stop=converged`，`planner_degraded=false`，`backend_errors=[]`；总 18.9s（hop1 13.1s / hop2 3.8s / generation 1.0s）✅ |
| 流式拒绝 | `POST /api/v1/queries/stream` + `max_rounds=2` | 400 `invalid_argument: max_rounds > 1 is not supported on the streaming endpoint` ✅ |
| L2 未标定 | `POST /api/v1/queries` + `stop_policy=l2`（阈值留空） | 400 `invalid_argument: stop_policy='l2' requires RAG_MULTIHOP_SATURATION_THRESHOLD or RAG_MULTIHOP_DRIFT_THRESHOLD …` ✅ |

**多跳评测结果**（同日把 `data/eval/corpus` 36 篇灌进集群后跑的，12 题，`stop_policy=l1`，
`results/eval/multihop_lmh-*.jsonl`；`results/` 是 gitignore 的，只存本机）：

| top_k | 1 跳 correct | 2 跳 correct | 3 跳 correct | p50（1/2/3 跳） |
| --- | --- | --- | --- | --- |
| 5 | 0.67 | **1.00** | 1.00 | 2.07 / 3.62 / 5.32 s |
| 3 | 0.67 | **1.00** | 1.00 | 2.05 / 3.68 / 5.24 s |
| 2 | 0.42 | **1.00** | 1.00 | 2.01 / 3.48 / 5.29 s |

- 多跳确实补上了单跳答不出的题：correct 0.42~0.67 → **1.00**，代价是 p50 +1.5s 左右。
- **第 3 跳没有收益**：三种 top_k 都是 2 跳就 1.00，3 跳持平却多花 ~1.7s。生产建议
  `max_rounds=2`。
- `planner_degraded` 全程 0：LLM planner 每次正常返回，降级路径没有被真实触发过。
- 2 跳预算下 12/12 都以 `max_rounds` 结束、无一题自然收敛；3 跳才出现少量 `converged`
  —— 说明 2 跳内 L1 的"零新增"规则基本没机会生效。

**L2 标定结论：`score_saturation` 在这类问题上是无效信号。** 把"1 跳就答对"和"必须 2 跳"
两组按第 1 跳的 `top_rerank_score` 分开看，前者 [0.7373, 0.8799]、后者 [0.6895, 0.8267]，
**区间完全重叠**。原因是第 1 跳排第一的始终是 bridge 文档（含代号、词面最匹配），它分高
不代表 answer 文档也进了 top_k。所以阈值设高不触发、设低会把需要第二跳的题提前掐掉；
L2 保持关闭是对的。

> 注意：live release 里仍带着 `config.multihopSaturationThreshold=0.83`（当初用 `--set`
> 加的），与上面"L2 保持关闭"的结论不一致。为避免 `helm upgrade` 时静默丢失，现已写进
> `values.yaml`；如果确认要回到 L2 关闭，应同步从集群里去掉这个键，而不是只改 values。

评测集本身偏简单：`single_hop_solvable` 在 top_k=5/3/2 下是 0.67/0.67/0.50，都高于
0.5 的告警线（库里 57 篇文档、36 篇是评测语料，干扰不足）。要让它真正有区分度，得加同主题
干扰文档，或进一步降低 answer 与 bridge 文档的词面重叠。

复现：先按 `data/eval/README.md` 上传语料，再开隧道跑
`python scripts/eval_multihop.py --gateway-url http://127.0.0.1:18001 --max-rounds 1 2 3 --top-k 5`。

注意配额：旧 tag `cpu-20261001-webui` 的 blob 仍在 Harbor 里，剩余只有 ~2.8 GiB。
确认没有环境回滚需求后清掉旧 tag 可以回收空间，别在没确认前删。

### 模态拆分 + 探针加固的实际结果（2026-09-29，helm rev 22 → 24）

5 个 embedding 副本（text / image / audio / video / composite）全部 1/1 Running，
gateway / ingestion / retrieval / reranker / media-preprocess / postgres / milvus 全 Ready。
每个模态都做了**正面**（谁真的干了活）+ **负面**（错模态要被拒）两条验证：

| 验证 | 做法 | 结果 |
| --- | --- | --- |
| 混批路由 | gateway 里一次发 `["hello world", Image(64x64), np.zeros(16000)]` | 三个向量都是 768 维 ✅ |
| 错模态 | 只连 text 副本送音频 | `InvalidArgument: Embedding replica serves modality 'text' but the request contains audio` ✅ |
| 文本副本干活 | 上传 `.txt` 后比 `<pod>:/proc/<pid>/stat` 的 utime+stime | text 副本 **+0.49s**，其余 ≈0 ✅ |
| 图像副本干活 | 上传 PDF（整页渲染成图） | image 副本 **+40.85s** ✅ |
| 视频副本干活 | `ffmpeg -f lavfi -i testsrc=duration=3:size=160x120:rate=5` 造 mp4 走 `POST /api/v1/documents` | job `completed`；video 副本 **+6.12s**，另四个 +0.1s 噪声；video 副本日志出现 `Qwen3VL video processing`，单次 26s ✅ |
| 四模态混批 | `GrpcEmbedder.encode_documents(..., modalities=['text','image','audio','composite'])`，一次发文本 + 64×64 图 + 16k 音频数组 + 融合项 | 4 个向量全是 768 维；CPU 增量 image **+14.3s**、composite **+13.8s**、audio **+0.25s**、text **+0.11s**、video ≈0 ✅（客户端解析出的五个目标分别是 `ragbench-gpu-ragbench-embedding-{text,image,audio,video,composite}:50051`）|
| 检索链路 | `POST /api/v1/query/text` | 3 条结果（0.9048 / 0.8867 / 0.4631），`backend_errors: []` ✅ |
| 三种模态端到端 | rev 24 上连续上传 `.txt` / `.pdf` / `.mp4` | 三个 job 都 `completed`（各 1 chunk），随后 `/query/text` 命中 `text_chunk` 与 `pdf_page`，`POST /queries` 返回了生成答案（DeepSeek）✅ |

复现"哪个副本干活"（在 Pod 里取 comm=python 的进程里 utime+stime 最大的那个，单位是
100Hz 时钟滴答，差分就是这轮吃掉的 CPU 秒数）：

```bash
for m in text image audio video composite; do
  p=$(kubectl get pod -n ragbench-gpu -l app.kubernetes.io/component=embedding-$m \
        -o jsonpath='{.items[0].metadata.name}')
  echo -n "$m "; kubectl exec -n ragbench-gpu $p -c embedding -- python3 -c "
import glob
print(max(int(open(d+'/stat').read().split()[13])+int(open(d+'/stat').read().split()[14])
          for d in glob.glob('/proc/[0-9]*') if open(d+'/comm').read().strip()=='python'))"
done
```

GPU 侧稳态：8 个进程（5 个副本 + reranker + media-preprocess + 一个 28 MiB 残留），
18822 MiB / 24576 MiB（rev 23 时是 15628 MiB，其余进程冷启动后升上来），无 OOM。

**两次 rollout 的探针行为对比**（这是加固是否生效最直接的证据）：

| | rev 22（加固前） | rev 23 / 24（加固后） |
| --- | --- | --- |
| liveness 判死导致的重启 | 8 次（5 个 embedder + postgres + reranker + media-preprocess + retrieval） | **0 次** |
| embedder 重启计数 | 各 1 次 | 各 0 次 |
| 其他 Killing | postgres 2 次、etcd 超时、ingestion CrashLoopBackOff 7 次 | 只有 `Recreate` 的预期 Stop（gateway 在 rev 23 因 startup 预算 150s 被杀 1 次 → rev 24 把窗口提到 600s） |

> 2026-10-11 更新：这一条已经过期。`mediaEnableAsr: true` 在 2026-10-01 打开，
> 音频端到端已跑通，见上面的"音视频端到端（2026-10-11）"。

**音频端到端仍然不通，但原因换了、而且是个配置开关。**（2026-09-29 当时的状态）rev 23 之前是镜像缺陷
（`PYTHONDONTWRITEBYTECODE=1` → numba → `import librosa` 抛错，`tone.wav` 报
`Unable to decode audio`）；现已修好（容器内 `import librosa` → 0.11.0），现在
`POST /api/v1/documents` 一个 wav 会返回
`INVALID_ARGUMENT: ASR is required to preprocess audio` —— 因为
`config.mediaEnableAsr: false` 是**故意关的**（whisper-small 虽然已经在卷里，但同时
加载 SmolVLM + whisper 会顶到 media-preprocess 那 4Gi 的 limits）。要开就是改
`mediaEnableAsr: true` + 把该组件的 memory limits 提上去，然后重启 media-preprocess。

另外发现一处**客户端库的既有缺口**（不在本次改动范围，未修）：`GrpcEmbedder` 的
parts 编码把 PIL 帧一律标成 `kind="image"`，所以调用方声明
`modalities=['video']` 把帧元组发给 video 副本时，服务端会把整组判成 composite 并拒绝
（`Embedding replica serves modality 'video' but the request contains composite`）。
摄取侧不受影响（它自己构 `part_groups` 且 kind 写 `video`），所以 mp4 上传是通的。

另外修掉了一个**阻塞升级的导入性能回归**（见坑 11 开头）：`src/embedding/__init__.py`
原来的 eager `from .embedding_service import EmbeddingService` 会让任何一句
`from src.embedding import modality` 都把 `sentence_transformers → transformers /
sklearn / torch` 拖进进程，容器里实测 15.8s，而探针 `timeoutSeconds` 当时是 5 ——
embedding 五个副本 startupProbe 必超时，gateway / retrieval 的 liveness 被连带打死，
ingestion 的 `check_dependencies()` 抛 `BackendUnavailable` 直接退出。改成惰性导出后
`import src.rpc.clients` 3940ms → 94ms（本机），容器里探针整条 ~1.0s。

### 本次升级的实际结果（2026-09-28）

9 个 Pod 全 1/1 Running；`GET /api/v1/health/ready` 返回
`200 {"status":"ready","mode":"remote"}`；上传文档后 job `completed`、检索能命中；
embedding + reranker 都占着 GPU；GPU 精排**热态往返 380ms**（standalone 的 CPU
reranker 是 >60s 直接 `504 RERANK_TIMEOUT`，这就是把 reranker 搬上 GPU 的理由）。

复现命令：

```bash
kubectl get pod -n ragbench-gpu

# 两个服务都该报 cuda
kubectl logs -n ragbench-gpu deploy/ragbench-gpu-ragbench-embedding | grep -i "Device"
kubectl logs -n ragbench-gpu deploy/ragbench-gpu-ragbench-reranker  | grep -iE "Device|reranker"

# GPU 上应该有两块显存占用（embedding + reranker）
kubectl exec -n ragbench-gpu deploy/ragbench-gpu-ragbench-embedding -- \
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
```

开隧道访问 gateway：

```bash
kubectl port-forward -n ragbench-gpu svc/ragbench-gpu-ragbench-gateway 18001:8000
# 浏览器打开 http://127.0.0.1:18001/docs
```

跑完整链路：

```bash
# 纯检索（不需要大模型）
curl --noproxy '*' -X POST http://127.0.0.1:18001/api/v1/query/text \
  -H 'Content-Type: application/json' -d '{"query":"你的问题","top_k":3}'

# 检索 -> 精排 -> 生成
curl --noproxy '*' -X POST http://127.0.0.1:18001/api/v1/queries \
  -H 'Content-Type: application/json' -d '{"query":"你的问题","top_k":3}'
```

`timings_ms` 里能分别看到 retrieve / rerank / generate 各段耗时。线上
`ragbench-standalone` 的 `/queries` 是走不通的：reranker 跑 CPU，单次超过
`RAG_RERANKER_TIMEOUT_SECONDS=60`，直接返回 `504 RERANK_TIMEOUT`；本环境把
reranker 放到 GPU 上就是为了绕开这一点。

`cpu-20260907` / `cpu-20260928` 这两版镜像跑 `/queries`、`/query/text` 会 500，原因是
镜像里远程重排客户端有 bug（见下面「坑 6」）。`cpu-20260929` 起已修好；
`cpu-20260929-webui` 在此基础上又修了 `/query/image` 的同类崩溃，并把 Web 控制台补成
5 个标签页（新增 RAG 问答与以图检索）。绕过 gateway 直接验证精排的办法是打 reranker
的 gRPC：

```bash
kubectl port-forward -n ragbench-gpu svc/ragbench-gpu-ragbench-reranker 50054:50054
# 然后用仓库里的 GrpcReranker 客户端（已修版）跑一次 rerank_multimodal
```

## 坑

**1. media-preprocess 上 GPU 时才发现的三个问题（都已修）。** 这个组件一开始是关的
（那时候没有 media-model 卷），后来为了能收 PDF 才打开。打开后连撞三个坑：

a) **没给 `RAG_DEVICE`。** media-preprocess 的 ConfigMap 里漏了这个键，
`Settings.device` 落到默认的 `"auto"`，而 `serve_media_preprocess.py` 原来把 `auto`
直接当 `"cpu"` 用——镜像上卡了也还是 CPU 推理。现在 ConfigMap 里显式给
`RAG_DEVICE`（模板已补），脚本里 `_resolve_device()` 也会把 `auto` 解析成
`cuda`/`cpu`，两边都不会再静默退化。

b) **SmolVLM 的输入缺 image token。** `SmolVLMVision.__call__` 原来传的是
`text="Describe this image."`，而 Idefics3 处理器要求文本里的 image token 数等于图片
数，直接抛 `INVALID_ARGUMENT: The number of images in the text [0] and images [1]
should be the same`。这条视觉链路从引入起就没跑通过。现在用
`processor.image_token.content` 拼前缀，`max_new_tokens` 也从 128 提到 256（整页 PDF
的版面描述常被 128 截断）。

c) **CPU 上太慢，必须上 GPU。** 实测 SmolVLM fp32 在 CPU 上一页 ~350s，这份 14 页的
`2609.09233v1.pdf` 要 80 分钟，必然超过 `RAG_MEDIA_PREPROCESS_TIMEOUT_SECONDS`；
6Gi 的探针 Pod 还会被 OOMKilled。所以单独做了 `Dockerfile.gpu` 的
`media-preprocess` target（torch cu128 + transformers 4.47.1 + `poppler-utils`），
构建清单见 `deploy/build/kaniko-gpu-media-preprocess.yaml`。

d) **换个镜像还是超时——真正的上限在 ingestion 里，而且是硬编码的。** GPU 上实测
~19s/页（比 CPU 快 18 倍），但 14 页仍要 ~270s。`RAG_MEDIA_PREPROCESS_TIMEOUT_SECONDS`
写 300 也没用，因为 `remote_worker` 取的是
`min(media_preprocess_timeout_seconds, 作业剩余时间)`，而作业的 `ExecutionContext`
在 `RemoteIngestionWorker._execution_context()` 里硬编码了 120 秒。已把它改成
`config.ingestionJobTimeoutSeconds`（默认仍是 120，本环境设 900）。注意这个值同时是
**一个作业的总时限**，不只是媒体预处理那一跳。

e) **derived_text 里混进了 prompt。** `batch_decode(output)` 把输入一起解出来了，
每页的 `metadata["ocr"]` 都会以 `"Describe this image."` 开头。改成只解码
`output[:, input_ids.shape[1]:]`。

f) **embedding 那一跳也有自己的硬编码 120s，而且 PDF 页图像不缩放。**
`remote_worker.py` 里 `self.embedding.Embed(..., timeout=120)` 也是写死的。默认
`ingestion.rpcBatchSize=8` 会把 8 页塞进一个请求，200 DPI（1700x2200）的页面在 omni
embedding 上远超 120s——而且它是**不缩放**的，不像 reranker 有 `maxImageEdge: 1280`。
两处一起改：`pdfDpi: 96`（SmolVLM 本来就把图缩到 512，caption 质量基本不变；像素量
降到 1/4.3）和 `ingestion.rpcBatchSize: 1`（单页一个请求，耗时落回 120s 以内）。
改完这份 14 页 PDF 才走通：终态 `completed`，14 个 chunk，`/query/text` 能召回。

g) **一份 14 页 PDF 要 ~870s。** 预处理 ~280s（~19s/页 SmolVLM）+ 逐页 embedding
~40s/页。所以 `ingestionJobTimeoutSeconds` 设成 1800，别按 900 估。

顺带两处：PDF 的 dpi 以前不受 `RAG_PDF_DPI` 控制（`serve_media_preprocess.py` 用
`PDFProcessor()` 默认值 200），现在跟着配置走；媒体服务的 Deployment 补了和
embedding 一样的 `startupProbe`——SmolVLM 冷启动加载权重比 liveness 的 3 次探针窗口长，
没有 startup 探针会被 liveness 在加载途中杀掉重启。

**2. generation 关不掉。** gateway 的 `/health/ready` 在 remote 模式下把 generation
当硬依赖（`src/serving/routes.py:833`），`DisabledGenerationAdapter` 会被判
`unavailable`，导致 gateway 永远 0/1、Service 没有 endpoint。所以 `generationBaseUrl`
必须留非空地址（`active_probe` 默认关闭，不会真去探测）。代价是 `/queries` 的
generation 段会失败——`generation.example.com` 对国内返回
`HTTP 403 Service unavailable in your region`。要拿到生成答案得换一个可达端点：

```bash
kubectl create secret generic ragbench-gpu-generation -n ragbench-gpu \
  --from-literal=api-key='<你的 key>'
# 然后把 values.yaml 里 config.generationBaseUrl 改成可达地址，
# 并把 config.generationApiKeySecret.name 改成 ragbench-gpu-generation
```

**3. embedding 启动日志会被缓冲。** 模型加载那 2～3 分钟里 `kubectl logs` 是空的，
其实在读 1.9GB 的 `model.safetensors`。判断方法：

```bash
kubectl exec -n ragbench-gpu deploy/ragbench-gpu-ragbench-embedding -- \
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
# 显存涨到 2000 MiB 以上说明模型已经上卡
```

**4. chart 会把大整数渲染成科学计数法（已修）。** `configmaps.yaml` 里
`{{ .Values.config.mediaMaxPartBytes | quote }}` 会把 Helm 解析成 float64 的
`10485760` 渲染成 `"1.048576e+07"`，reranker 的 pydantic `Settings` 直接
`ValidationError: unable to parse string as an integer`，Pod 起来就 CrashLoop。
已在 `deploy/helm/ragbench/templates/configmaps.yaml` 里加 `| int64` 修掉。
只有 reranker 的 ConfigMap 用这两个键（`RAG_MEDIA_MAX_PART_BYTES` /
`RAG_MEDIA_MAX_IMAGE_PIXELS`），所以 standalone 一直没暴露这个雷。

**5. 改 ConfigMap 不会自动重启 Pod。** reranker 用 `envFrom` 读配置，CM 更新后必须
`kubectl rollout restart deploy/ragbench-gpu-ragbench-reranker -n ragbench-gpu`，
否则容器重启也会一直用旧的 env。同理，gateway 如果在 reranker 就绪之前启动，gRPC
通道会卡在失败态，`/health/ready` 一直 503——把 gateway 重启一次即可。

**6. 镜像里远程重排客户端有 bug（源码已修，**需要重新构建镜像才生效**）。**
`src/rpc/clients.py` 里 `GrpcReranker` 缺 `_to_rerank_request_candidate`
（被错放进 `GrpcMediaPreprocessor`）和 `close()`；`rerank_multimodal` 又无条件把
query 当 `QueryInput` 投影，而纯文本查询传进来的是 `str`。所以只要 gateway 打开
reranker，`/queries` 和 `/query/text` 都会 500（`AttributeError`）。
- 已在 `src/rpc/clients.py` 修好（方法归位 + str 归一成 `QueryInput`），并在
  `tests/test_reranker_rpc.py` 补了两个回归测试（把修复 stash 掉测试会红）；
- **同一个入口还有第二个坑：`/query/image` 传进来的是解码后的 PIL 图片。**
  `rerank_multimodal` 原来只把 `str` 归一成 `QueryInput`，图片会原样进
  `RerankInputProjector.project()`，在 `query.parts` 上抛
  `AttributeError: 'Image' object has no attribute 'parts'` —— 也就是"上了 reranker
  之后以图搜图必 500"。现在改成 `if not isinstance(query, QueryInput):
  query = QueryInput.normalize(query)`，`normalize` 本身就能吃 str / PIL 图片 /
  多部件列表，回归测试见 `test_grpc_reranker_multimodal_entry_accepts_image_query`；
- 生效需要重新构建 gateway 用的 CPU 镜像，本环境的 gateway/ingestion/retrieval 都是
  `cpu-20260907`，重建后把 `image.tag`/`digest` 换掉再 `helm upgrade`；
- standalone 的旧镜像没有这个问题，所以它那边报的是 `504 RERANK_TIMEOUT` 而不是 500。

**7. 每个 MPS client 的显存被钉死在 6 GiB，reranker 的图片候选会撞上限（已调参缓解）。**
把 `/query/image` 打通之后（见坑 6）暴露出来的问题：一页 PDF 整图在 reranker 的视觉塔里
要上千个 vision token，`candidate_k` 到 2 就开始 OOM。

**根因不是"邻居抢显存"，也不是我们代码的 bug，而是 gpu-operator 的 MPS 共享配置给每个
client 钉了一个硬上限。** 设备插件用的是 `rtx6000-mps` profile（`replicas: 4`），进容器
以后可以直接把限制读出来：

```bash
export CUDA_MPS_PIPE_DIRECTORY=/mps/nvidia.com/gpu/pipe
printf 'get_default_device_pinned_mem_limit 0\n' | nvidia-cuda-mps-control   # -> 6G
printf 'get_default_active_thread_percentage 0\n' | nvidia-cuda-mps-control  # -> 25.0
printf 'ps\n' | nvidia-cuda-mps-control    # 每个 Pod 一个 client
```

24 GiB ÷ 4 槽位 = 6 GiB。于是 **`nvidia-smi` 和 `cudaMemGetInfo()` 量的根本不是同一个池子**：

| 读数 | 含义 |
|---|---|
| `nvidia-smi` used/free | 物理设备（四个槽位合起来），所以常看到"还空着 13～16 GiB" |
| torch 报的 `total 23.47 GiB / free 5.94 GiB` | `total` 是物理容量，**`free` 是 6 GiB 配额里的余量** |

实测印证：设备空闲 13.8 GiB 时，在容器里起一个全新的 CUDA 进程，从 0 开始分配，
到 5.5 GiB 就 `OutOfMemoryError`，报错自己写着"453 MiB free"——也就是 6 GiB 配额见底。
回看每一次 OOM 都吻合：报错里 `torch allocated 4.78 GiB` 加上 1.9 GiB 的模型权重，
正好压到 6 GiB。**所以"设备空 16G、进程只看到 300MB"不是矛盾，是两个不同的分母。**
（碎片化是第二位的放大因素，`expandable_segments:True` 就是治它的。）

邻居的真实影响在**算力**不在显存：每个 client 只有 `25%` 的 SM 时间片，邻居一忙，
embedding 推理会从 60ms 劣化到 15s 量级。看到耗时突然涨两个数量级，先怀疑时间片，
不要改自己的配置。

**想把配额调大是调不出来的，别浪费时间。** `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` 这个名字
看着像"设置我的配额"，实际在这里只有"不设（吃服务端默认 6G）"和"设成任意非空值（等于解除
上限）"两种状态——`6144`（本该正好等于 6G）、`8192`、`12G`、`50%`、`none` 给出的
`cudaMemGetInfo` 读数**完全相同**（都等于设备真实余量），说明数值根本没被解析成上限。
要按 client 精确设 12 GiB，只能改 MPS 服务端默认值
（`set_default_device_pinned_mem_limit`，**影响所有命名空间**且服务端重启即失效），或者把
`rtx6000-mps` profile 的 `replicas: 4` 改成 `2`（节点级配置，且改完只有 2 个槽位，本环境
三个 GPU Pod 会抢不到位）。两条都别动。

想要更大空间，务实做法是在**自己的**容器上加那个 env 来解除上限（只影响本 Pod），
helm 侧已经开了这个开关：

```yaml
# deploy/helm/ragbench/values.yaml
reranker:
  mpsPinnedDeviceMemLimit: ""      # 留空 = 继承服务端默认（设备总显存 / replicas）

# deploy/environments/gpu/values.yaml
reranker:
  mpsPinnedDeviceMemLimit: "none"  # 非空即解除上限（值本身不生效，写 "12G" 也一样）
```

代价是拿掉护栏而非"精确到 12"：MPS 的 pinned limit 只是上限、不是预留，解除后极端请求
可能吃到邻居的显存。**但实测稳态footprint并没有变大**——`top_k=5` 的图片查询在
`maxImageEdge=640` 下峰值 5414 MiB，本来就在 6 GiB 以内；解除上限买到的是"请求变大时
不再撞墙"，不是"平时占更多"。要恢复 `maxImageEdge: 1280`（更好的精排精度），则必须先
解除上限。

三条缓解（前两条已落地，第三条是代码层还能做的）：

- `reranker.maxImageEdge: 640`（默认 1280），单页 token 数压掉约 4 倍；
- `reranker.mpsPinnedDeviceMemLimit: "none"` 解除 6 GiB 上限，
  并给 reranker 容器加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 治碎片化；
- 真要吃满图片精排，得让 reranker 在 OOM 时降级返回未精排候选（`metadata` 里标
  `rerank_skipped_reason`）而不是整个请求 503；单纯加内存没用，除非把 MPS 的
  `replicas` 调小或给 reranker 独占一张卡——那属于改 `gpu-operator` 的节点级配置，
  会影响别的命名空间，不要动。

**8. query / document 的并发额度已拆开，但要重建镜像才生效。**
原来 embedding 只有一个全局 `Semaphore(maxConcurrency)`，在线查询和批量摄取抢同一批
槽位：一个 8 帧的视频 segment 只按 1 个输入计批，却要 8 张图的算力，会把后面的查询
请求一起堵住。现在 `EmbeddingServicer` 给两个 role 各一个独立额度：

```yaml
embedding:
  queryConcurrency: 1      # 在线查询专用，不被摄取占走
  documentConcurrency: 1   # 批量摄取
  maxConcurrency: 2        # 仅作回退默认：document 未显式配置时 = maxConcurrency - query
```

两者之和默认仍是 2，和拆分前一致 —— 这是刻意的：并发推理数量一旦增加，同一个 MPS
client 的显存峰值也会跟着涨，而 6 GiB 配额（见坑 7）没有余量。要提吞吐就同时调这两个
值并实测显存。和坑 6 一样，**这是代码改动，必须重建 embedding 镜像才生效**；只改
ConfigMap 不起作用（新增的 env 变量老镜像会直接忽略，所以先升 ConfigMap 不会把老 Pod
弄挂）。

**9. `rtx6000-mps` 的槽位已从 4 改成 8，但三个地方要手动兜住。**（2026-09-29 改）

起因是拆分模态时要同时起 4 个 embedding 副本 + reranker + media-preprocess，4 个槽位不够。
节点级配置改了 `gpu-operator` 的 ConfigMap，**属于跨命名空间改动**，回滚办法见本节末尾。

- **改的是** `cm/device-plugin-config` 里 `rtx6000-mps` 的 `replicas: 4` → `8`，节点
  `nvidia.com/gpu` 容量随之从 4 变 8。
- **光改 ConfigMap 不生效。** device plugin 的 `/config/config.yaml` 是指向
  `/available-configs/<profile>` 的**符号链接**，CM 一改它内容就跟着变了（看起来像"已生效"，
  其实没有任何进程重载过）；而 `config-manager` 只监听节点标签
  `nvidia.com/device-plugin.config` 的**变化**，不监听 CM 内容，所以也不会发 SIGHUP。
  让新槽位真正注册到 kubelet 只能重启 device plugin：

  ```bash
  kubectl rollout restart ds -n gpu-operator nvidia-device-plugin-daemonset
  ```

  重启后约 30 秒容量变 8。中间会经过 `cap=4 alloc=0` 的瞬时态，属正常。**运行中的 Pod
  不受影响，也不需要**重启 `nvidia-device-plugin-mps-control-daemon`（重启它 = 重启 MPS
  server = 打断所有在跑的 CUDA 进程）。
- **两个服务端默认值要自己对到 12.5%**，否则只有槽位数变了、配额没变：

  ```bash
  export CUDA_MPS_PIPE_DIRECTORY=/mps/nvidia.com/gpu/pipe   # 在 mps-control-daemon-ctr 里执行
  printf 'set_default_device_pinned_mem_limit 0 6G\n'   | nvidia-cuda-mps-control
  printf 'set_default_active_thread_percentage 12.5\n'  | nvidia-cuda-mps-control
  ```

  两个坑：① `set_default_active_thread_percentage` 是**百分比在前**，写成 `0 12.5` 会报
  `Invalid percentage, expected between (0.0, 100.0]`；② 脚本式调用后客户端**不会自己退出**，
  它会占住 MPS 控制台，下一个连接被排队、看起来像"卡住"——用完要自己 kill 掉。
  另外这些改动**只对新 client 生效**，已在跑的 Pod 保持旧值直到重启。
- **内存上限故意留在 6 GiB，而不是 8 槽位隐含的 24 GiB÷8 = 3 GiB。** 实测 embedding
  占 4766 MiB、media-preprocess 占 3748 MiB、reranker 占 5532 MiB，3 GiB/槽会让前两个
  下次重启就 CUDA OOM。**正确解法是让 Pod 自己豁免**（`CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`
  非空即解除上限，语义见坑 7），helm 里已经把 reranker 那套开关复制给了
  `embedding` / `mediaPreprocess`，本环境 `deploy/environments/gpu/values.yaml` 已设
  `"none"`——**但要等下一次 `helm upgrade` 才会进到 Pod 里**。
- 代价要说清楚：槽位翻倍的同时算力时间片从 25% 砍到 12.5%，单 Pod 的 embedding 延迟
  大约会翻倍；换来的是能同时起 6 个 GPU Pod。这是刻意的取舍。
- **回滚**（`replicas` 改回 4）：

  ```bash
  kubectl patch cm -n gpu-operator device-plugin-config --type merge -p '{"data":{"rtx6000-mps":"version: v1\nsharing:\n  mps:\n    resources:\n    - name: nvidia.com/gpu\n      replicas: 4\n"}}'
  kubectl rollout restart ds -n gpu-operator nvidia-device-plugin-daemonset
  # 再把 set_default_device_pinned_mem_limit 设回 6G、set_default_active_thread_percentage 设回 25
  ```

  回滚后只剩 4 个槽位，本环境 7 个 GPU Pod（5 个模态副本 + reranker + media-preprocess）
  里会有 3 个 Pending。

**10. 模态拆分的 embedding：1 个副本 → 5 个（2026-09-29）。**

起因是四种模态的负载差得很远：一页 PDF 是整页图、一段 10s 视频是 8 帧图，而一段文字
只占几十个 token；它们共用一个副本时，一个批量摄取就能把在线查询挤在后面排队。
现在 `values.yaml` 里这样拆：

```yaml
embedding:
  modalities: {text: 1, image: 1, audio: 1, video: 1, composite: 1}
```

- **拆的是"在哪个 Pod 上算"，不是模型。** 五个副本跑同一个镜像、同一份权重、同一个
  768 维空间，只是 Pod 内的 `RAG_EMBEDDING_MODALITY` 被锁到一种模态，别的模态打进来
  直接 `InvalidArgument`。所以同一段内容的向量在哪个副本上算都一样，不存在"不同源"。
- **为什么是 5 个而不是 4 个。** 前四个是四种模态；`composite` 是第 5 类负载 ——
  `POST /queries` 带 `parts`（文本+图+音一起发）时客户端会把它们组成一个融合项，
  那是模型里的另一条编码路径（`_encode_composite_parts`），不能塞给任何一个单模态副本。
- **模态判定只有一套规则**：`src/embedding/modality.py`，客户端和服务端共用。老实现
  在服务端 `_normalize_input` 里用"首元素是不是 PIL"猜，于是 `(img1, img2)` 被静默拼成
  两帧视频、`(img, "text")` 直接抛 `AttributeError`。现在裸 tuple 的语义明确是**融合项**，
  视频必须显式声明（摄取侧由 `chunk.modality` 翻译，见
  `src/ingestion/remote_worker.py` 的 `CHUNK_MODALITIES`）——视频段的 content 是 PIL 帧
  元组，按类型猜会落到 composite，索引出来的向量就变了。
- **代价**：+4 个 Pod，每个 1 个 `nvidia.com/gpu` 槽位、120m/1Gi requests、冷启动
  ~2 GiB 显存。worker-01 上 GPU Pod 从 3 个变 7 个（8 个槽位用掉 7 个），显存稳态约
  16 GiB/24 GiB。要收资源就把某个模态改成 0：

  ```yaml
  embedding:
    modalities: {text: 1, image: 1, audio: 1, video: 0, composite: 1}
  ```

  某个模态没有副本时，它的请求会回退到 `embedding.fallbackModality`（默认 `text`）
  那个副本，并收到 `InvalidArgument`——目标故意留一个存在的，这样报错是"副本不接受该
  模态"（能直接定位），而不是 DNS 解析失败。**video 设 0 会让 mp4 上传直接失败**，
  composite 设 0 会让多部件查询（`parts`）失败，两者都不是"降级"。
- **必须重建镜像才生效**，而且是两个：embedding 的 GPU 镜像（副本的
  `RAG_EMBEDDING_MODALITY` 校验）和 CPU 镜像（gateway/ingestion 的按模态路由）。
  只改 ConfigMap 会让老镜像忽略这些变量。
- 观察拆分的收益/风险：

  ```bash
  kubectl get deploy -n ragbench-gpu -l app.kubernetes.io/component=embedding-text
  # 每个副本的显存（走 MPS 的进程在 nvidia-smi 里是各自的 PID）
  kubectl exec -n gpu-operator deploy/nvidia-device-plugin-mps-control-daemon \
    -c mps-control-daemon-ctr -- nvidia-smi --query-compute-apps=pid,used_memory --format=csv
  ```

**11. 共享节点上探针太紧：一次全体冷启动能把整个命名空间判死一遍（2026-09-29 已加固）。**

拆分升级（helm rev 22）之后，整个命名空间的容器在 20:05–20:35 之间被 kubelet
成片重启：postgres 的 liveness 失败 2 次、etcd 的 healthcheck 超时、五个 embedder
各有 1 次 `Container embedding failed liveness probe, will be restarted`、
ingestion 顶着 CrashLoopBackOff 重启 7 次。事件的形态是关键证据 ——
**postgres 的 `pg_isready` 被 1s 超时判死（26 小时里 26 次）、etcd 的 shell 健康检查
也超时**，这两个跟 embedding 完全无关、平时只要几毫秒的命令一起超时，说明不是某个
容器的 CPU 不够，而是**节点级卡顿**：5 个 GPU 副本同时装模型（同一块 local-path 盘上
读 5 份 ~1.5 GiB 权重 + CUDA 初始化），把 containerd 的 exec 通道和磁盘一起拖住，
所有 exec 探针（kubelet 默认 1s、老模板写 5s）集体超时 → 容器被判死 → 重启后又
冷启动 → 正反馈。同一时间 `kubectl top nodes` 对 worker-01 返回 `<unknown>`，
metrics-server 也抓不到 kubelet 统计，是同一现象的另一面。

**探针本身不慢**，别误判成探针脚本的问题。健康态实测（在 Pod 里直接跑）：
`python scripts/grpc_health.py --connect-only` 8 次 = 1490/1083/1139/1565/1049/1109/
1474/1071 ms，full check 8 次 = 1097/1384/1069/1076/2298/1108/1135/1467 ms。
拆开看：`import src.rpc.clients` ~1.0s（镜像设了 `PYTHONDONTWRITEBYTECODE=1`，
每次都得重新编译一遍），`python -c pass` 只要 100ms。所以 5s 只有在节点卡顿
（exec 通道挂住）时才会破。加固后的配置：

```yaml
probes:
  timeoutSeconds: 15        # exec/httpGet 统一 15s（K8s 默认对未写该字段的探针是 1s）
  grpcLivenessTcpSocket: true  # gRPC 服务的 liveness 改 tcpSocket：kubelet 直接 dial
                               # 端口，不 fork python、不走 containerd exec，卡顿不误判
pythonTuning:
  enabled: true             # 允许写字节码 + 缓存指到 /tmp，探针进程快一倍
```

`readiness` 仍然走真正的 gRPC health（只是超时放宽到 15s），所以"活着但没 SERVING"
照样不会进 endpoints；`liveness` 退化成 tcpSocket 是标准做法 —— 只负责"进程有没有
卡死"，把"服务是否就绪"交给 readiness。postgres 的 `pg_isready` 也从默认 1s 提到 15s。

顺带把镜像里 `PYTHONDONTWRITEBYTECODE=1` 的另一个副作用一起修了：它会让 numba 的
cache locator 失效，容器里 `import librosa` 直接抛
`RuntimeError: cannot cache function '__o_fold': no locator available`，
**音频摄取的解码步骤必挂**（`tone.wav` 上传报 `Unable to decode audio`、
`stage: preprocess`，根本走不到 embedder）。容器内实测：`PYTHONDONTWRITEBYTECODE=`
或 `NUMBA_CACHE_DIR=/tmp/numba-cache` 任一个都能让 `import librosa` 回到正常
（librosa 0.11.0）。现在两个都设，靠 ConfigMap 的 `envFrom` 覆盖镜像 ENV，
**不需要重建镜像**。

### 集群内构建：kaniko 的 full 快照会卡几十分钟（2026-10-01 实测）

`deploy/build/kaniko-cpu.yaml` 原来没写 `--snapshot-mode`，用的是 kaniko 默认的
`full`：每执行完一条会改文件系统的 `RUN`/`COPY`，都要把**整个镜像文件系统**重读
一遍算哈希。worker-01 的盘是和节点上另外 70 多个 Pod 共用的（当时实测 PSI
`io full avg10=37%`），全量扫描只能跑到 ~1.5MB/s，单层卡 30 分钟以上都出不来。
改成 `--snapshot-mode=redo` 后只重算 mtime/size 变过的文件，实测同一层从
~2.2MB/分钟变成 ~1.25GB/分钟。**这个改动必须留着。**

同一个构建日志还暴露了第二件事（还没改，改之前先看这里）：`uv export` 那一步
既生成 `requirements.lock`，也 `python -m build --wheel` 打出本仓库的 wheel，
而 `dist/` 随后又被 `COPY --from=builder /build/dist/` 用在 runtime 阶段。
于是**任何源码改动都会改掉这一层的内容 → 后续那条装了 torch + 全部依赖的
`RUN pip install` 缓存必失效**，一次全量重装 ~8 分钟。日志里长这样：

```
INFO[0097] Pushing layer .../cache:c2ce25dd...        # uv export 层：变了
INFO[0106] No cached layer found for cmd RUN pip install ... torch==2.7.1+cpu ...
```

要治的话，把那条 `RUN` 拆成"torch → requirements.lock → wheel → av/librosa"四层，
让前两层只依赖 `requirements.lock`：这样只改源码时 torch/依赖那两层直接命中缓存，
重建从 ~16 分钟降到 2~3 分钟（`uv.lock`/`pyproject.toml` 变了才会重装）。

### 滚动重启时 ingestion 会先崩几次（既有缺陷，会自愈）

`scripts/serve_ingestion.py` 起来就调 `worker.check_dependencies()`，
`src/ingestion/remote_worker.py:220` 对**每个** embedding 副本硬探一次，任何一个
连不上就直接抛 `BackendUnavailable` 退出。而拆分后 embedding 副本的
「容器启动 → Ready」要 10~13 分钟（同一张卡上 7 个客户端抢 MPS），
所以只要 gateway/ingestion 比 embedding 先起，ingestion 就会 CrashLoopBackOff，
等 embedding 全 Ready 后下一次重试才成功（本次 rev25 滚动时重启了 5 次）。
不影响最终结果，看到 `restarts=N` 别慌；真要治就把 `check_dependencies`
改成带 deadline 的轮询重试，而不是一次探不通就退出。

**12. 重建镜像时被 `/workspace/cpu.digest` 的旧值骗过一次（2026-10-11，脚本已加固）。**
kaniko 用 `--digest-file=/workspace/embedding.digest` 一类的路径把结果写在 PVC 上，
但**只有构建成功时才会写**——构建进行中读到的还是上一次构建留下的值。当天
`kubectl logs -f` 被 macOS 的 `too many open files`（fsnotify watcher）掐断，
日志里没抓到 digest，脚本于是退回读 PVC 文件，拿到上一次的
`sha256:91dbfbee…`（`cpu-20261005`），却当成"本次构建的 digest"回填进
`values.yaml` 并 `helm upgrade`。结果 gateway 被**回退**到 10-05 的镜像，
而且起不来（8000 不监听，日志只有一行 HuggingFace cache 警告），
只能 `helm rollback ragbench-gpu 34 -n ragbench-gpu --wait` 才恢复服务。

`work/gpu-rebuild-cpu.sh` 已加固：先 `kubectl wait --for=condition=complete job/…`
再一次性读日志；只认 `ragbench@sha256:`（**不认** `ragbench/cache@sha256:` 缓存层）；
回填前与 `values.yaml` 里当前的 gateway digest 比对，相同就中止（`--allow-same-digest`
可强制）。教训通用：**任何从 PVC 或文件读产物的步骤，都要先确认产出它的那一步成功了。**

**13. gateway 的 uvicorn worker 数不能提到 2（2026-10-12 实测）。**
起因是坑 11 那个"并发查询把就绪探针顶超时"的老问题，想用多 worker 缓解。
chart 里原本把 `--workers 1` 写死在模板里，这次把它变成 `gateway.workers`
（默认 1），gpu 环境设 2 并同步把 limits 提到 `cpu 800m / memory 1.5Gi`。
结果：Pod 起来了、`Uvicorn running on http://0.0.0.0:8000` 和
`Started parent process [1]` 都打了，但随后**两代子进程全部
`Waiting for child process [N]` → `Child process [N] died`**，
8000 端口始终不监听，滚动升级卡在 `0 of 1 updated replicas are available`。
没有 traceback、容器没被 OOMKilled（`kubectl top` 只到 742Mi，
Restart Count 0），怀疑是两个子进程同时 import 的瞬时内存峰值被 cgroup 杀掉。
**处置：回到 `workers: 1`**（本文件的已知可用配置），模板里的可配置开关保留，
`cpu 800m / memory 1.5Gi` 一并保留（单 worker 下更宽裕）。
并发稳定性改由两条兜底：跑批脚本每个阶段前 curl `/health/ready`（3 分钟窗口，
连续 5 次不通过就停），以及 `work/overnight-20261012/watchdog.sh`。
复现命令：把 `gateway.workers` 改回 2 → `helm upgrade` → 看 `kubectl logs deploy/…-gateway`。

**14. 2026-10-12 01:20：阿里云 MaaS 账号级 403（当晚换回 DeepSeek）。**
前一天（10-11 22:47）先是 `qwen3.7-flash` 单独 403，换了 `qwen3.8-omni-flash` 顶上；
结果 10-12 01:20 起 `qwen3.8-omni-flash` 也开始 403，`/models` 列表里逐个试了
16 个模型（qwen / glm / kimi / stepfun / deepseek-v4 各系）**全部**
`403 {"error":{"message":"Access to model denied. Please make sure you are eligible f...`——
这是**账号级**的权限/额度问题，换模型解决不了。当晚 HotpotQA 闭卷阶段 500 题里
160 题（32%）就废在这个 403 上。

处置：把 gateway 的 generation 切回本仓库最早的基线后端：

```yaml
gateway:
  generation:
    generationBaseUrl: https://api.deepseek.com/v1
    generationModel: deepseek-chat
    generationEnableVision: false          # DeepSeek 纯文本，别再内联图片
    generationApiKeySecret: {name: ragbench-gpu-generation, key: api-key}
```

实测 `deepseek-chat` 可用（返回的 `model` 字段是 `deepseek-flash`）。副作用：
多模态查询不再把原图塞进 prompt，MMQA 图片题退化成"只靠文本描述回答"，正确率必然低；
检索层（embedding / Milvus / rerank）不受影响。**教训：跑批前先对生成端点做一次
可用性探测，别把 30% 的失败率带到夜里。**

## 资源上的注意点

worker-01 一共 6 核 / 31 GiB，但别的命名空间（bookinfo、otel-demo、istio、
gpu-operator……）已经把 requests 吃到 5545m / 27007Mi，升级前本环境只剩
**455m CPU / 4.7Gi 内存**。所以 values 里的 requests 是照着这点余量抠出来的，
整环境加起来 **395m / 3.75Gi**（增量部分只有 150m / 1.88Gi：milvus 90m + reranker
40m + etcd 10m + minio 10m）。requests 只影响调度记账，limits 才是真实上限，压低了
不影响性能；**改大之前先看 `kubectl describe node worker-01` 的 Allocated resources。**

升级时踩到的另一个坑：`ragbench-gpu` 里原先挂着一个 `cpu-builder`（kaniko 构建 Pod，
300m/1Gi，在等 `/workspace/.go`，其实构建没开始过，构建完还会 `sleep 31536000` 一年）。
它平时 Pending 不占资源，但一旦腾出 CPU 就抢过去长期占住，会把升级的 Pod 全挤成
Pending。本次是删掉它之后才升上去的（`gpu-build-workspace` PVC 没删）。

GPU 侧：gpu-operator 的 device plugin 用的是 **MPS 共享**（`gpu-operator` 命名空间里
`device-plugin-config` 的 `rtx6000-mps` profile，`replicas: 8`），所以 worker-01 上有 8 个
`nvidia.com/gpu` 槽位；本环境占 7 个（5 个模态副本 + reranker + media-preprocess），
还剩 1 个。槽位是 8 而不是 7 是因为 MPS 的时间片按 `100/replicas` 算，7 个槽位不会让
每个 client 拿到更多算力，只是少一个缓冲。改法的坑见坑 9。

模态拆分本身多出来的 requests 是 480m CPU / 4Gi 内存（4 个副本 × 120m / 1Gi），
把本命名空间从约 395m 抬到约 875m；升级前实测节点只剩约 900m CPU requests 余量，
所以这次是贴着上限起 7 个 GPU Pod 的。**再往上加副本之前先看节点余量**，否则
`Recreate` 策略下会出现"旧的已经删掉、新的调度不上去"的空窗。

## 回滚

最小闭环那份 values 在 git 历史里。升级改动还没提交时，直接取 HEAD：

```bash
git show HEAD:deploy/environments/gpu/values.yaml > /tmp/gpu-minimal.yaml
```

提交之后改成取引入全量配置的那个提交之前：

```bash
git log --oneline -- deploy/environments/gpu/values.yaml
git show <该提交>^:deploy/environments/gpu/values.yaml > /tmp/gpu-minimal.yaml
```

然后回滚：

```bash
helm upgrade ragbench-gpu deploy/helm/ragbench -n ragbench-gpu -f /tmp/gpu-minimal.yaml
```

回滚到 lite 之后，lite 的库文件还在 `ragbench-gpu-ragbench-milvus` 上（如果没删），
但期间新灌进 Milvus 的文档不会回来，需要重新传一次。
