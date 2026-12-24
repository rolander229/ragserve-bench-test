# 集群内镜像构建

RAGBench 的镜像不在本地构建，而是在集群里用 **kaniko Job** 构建、直接推到 Harbor。

原因都是环境事实：

1. 集群节点只有 containerd，**没有 docker daemon**，跑不了 `docker build`；
2. 校园网里本机（macOS）直连 Harbor 不通，而集群节点推得动也拉得动。

上游也基本是断的：集群内直连 Docker Hub、pypi、files.pythonhosted.org 都不通，所以构建
时必须用 `--build-arg` 把 pip / PyTorch 的索引换掉（commit `41696e1` 的来由）。

```text
本机源码 --tar 管道--> PVC gpu-build-workspace --kaniko Job--> Harbor(tag+digest)
                                                                   |
                                             回填 digest 到 values.yaml <--+
```

## 四个 Job

| 文件 | 产物 | Dockerfile / target | 谁在用 |
|---|---|---|---|
| `kaniko-cpu.yaml` | CPU 镜像（gateway / ingestion / retrieval） | `Dockerfile` | 所有环境 |
| `kaniko-gpu-embedding.yaml` | GPU embedding（Transformers 5.x） | `Dockerfile.gpu` `--target embedding` | `environments/gpu` |
| `kaniko-gpu-reranker.yaml` | GPU reranker（Transformers 4.47.1） | `Dockerfile.gpu` `--target reranker` | `environments/gpu` |
| `kaniko-gpu-media-preprocess.yaml` | GPU 媒体预处理（SmolVLM 看图 + 可选 whisper） | `Dockerfile.gpu` `--target media-preprocess` | `environments/gpu` |

四个 Job 共用同一个工作区 PVC（`gpu-build-workspace`，local-path，落在 worker-01），
所以都带 `nodeSelector: worker-01`，否则 PVC 挂不上。

## 前置（只需一次）

```bash
# 1) 推送凭据：密码走 Secret，不要写进仓库
kubectl create secret docker-registry harbor-credentials -n ragbench-gpu \
  --docker-server=registry.example.com \
  --docker-username='<Harbor 用户名>' \
  --docker-password='<Harbor 密码>'

# 2) 构建工作区 PVC
kubectl apply -f - <<'YAML'
apiVersion: v1
kind: PersistentVolumeClaim
metadata: {name: gpu-build-workspace, namespace: ragbench-gpu}
spec:
  accessModes: [ReadWriteOnce]
  storageClassName: local-path
  resources: {requests: {storage: 10Gi}}
YAML
```

## 构建一次

```bash
cd <仓库根目录>
ns=ragbench-gpu

# 1) 起工作区 Pod 并灌源码。推荐 tar 管道而不是 kubectl cp —— macOS 的 ._* 文件会污染
#    构建上下文（早期构建脚本专门 `find /workspace -name '._*' -delete` 清过一遍）。
kubectl apply -f deploy/build/workspace-pod.yaml
kubectl wait --for=condition=Ready pod/ragbench-build-workspace -n $ns --timeout=120s
tar --exclude='._*' --exclude='.git' --exclude='.venv' -czf - . \
  | kubectl exec -i -n $ns ragbench-build-workspace -- tar -xzf - -C /workspace
kubectl exec -n $ns ragbench-build-workspace -- ls /workspace/Dockerfile /workspace/Dockerfile.gpu
kubectl delete pod -n $ns ragbench-build-workspace     # 用完就删

# 2) 改 tag：编辑要跑的那个 Job 里的 --destination=...:<tag>

# 3) 构建。用 create 不用 apply：generateName 每次产生一个新 Job，apply 会报字段不可变
kubectl create -f deploy/build/kaniko-cpu.yaml

# 4) 跟日志，构建完最后一行会打 digest
job=$(kubectl get job -n $ns -l app.kubernetes.io/component=image-build \
  --sort-by=.metadata.creationTimestamp -o jsonpath='{.items[-1:].metadata.name}')
kubectl logs -f -n $ns job/$job | tee /tmp/kaniko.log
grep -i "digest:" /tmp/kaniko.log
```

digest 同时会写到 PVC 里的 `/workspace/cpu.digest`（GPU 构建是 `embedding.digest` /
`reranker.digest` / `media-preprocess.digest`）。Job 有 `ttlSecondsAfterFinished: 3600`，
跑完 1 小时连 Pod 一起清理，
所以日志及时存下来，或者之后重起工作区 Pod 去 `cat` 那个 digest 文件。

## 回填 digest 并升级

构建只是产出镜像，**不会自动生效**。把 tag + digest 写回环境 values：

```yaml
# deploy/environments/gpu/values.yaml（下面是 2026-09-29 的实际取值）
image:
  tag: cpu-20260929
  digest: sha256:<新 digest>            # gateway / ingestion / retrieval 用这个
embedding:
  image: {tag: gpu-20260926-embedding, digest: sha256:<...>}
reranker:
  image: {tag: gpu-20260926-reranker, digest: sha256:<...>}
mediaPreprocess:
  image: {tag: gpu-20260929-media-preprocess, digest: sha256:<...>}
```

```bash
helm template ragbench-gpu deploy/helm/ragbench -n ragbench-gpu \
  -f deploy/environments/gpu/values.yaml | python scripts/validate_standalone.py /dev/stdin
helm upgrade ragbench-gpu deploy/helm/ragbench -n ragbench-gpu -f deploy/environments/gpu/values.yaml
```

`scripts/validate_standalone.py` 会拒绝没有 digest 的渲染结果，这是故意的：digest 固定住
才能说清"这个环境跑的到底是哪版代码"。

## 注意点

- **Harbor 项目配额是 40 GiB，2026-09-29 实测已用到 37.9 GiB。** 整条
  `--target=embedding` 重建会给项目再塞一个 ~3.9 GiB 的 torch 层，配额不够时 kaniko
  在推送阶段报 `DENIED: adding 3.9 GiB of storage resource, which when updated to
  current usage of ... will exceed the configured upper limit of 40.0 GiB`（缓存层和
  镜像层是同一个 blob，所以缓存推送会先报一次，镜像推送再报一次，重跑也救不回来）。
  两条出路：清掉不再被引用的旧 tag（先在所有 `deploy/environments/*/values.yaml` 里
  确认没有环境在用），或者只重建"变了的那一层"——把上一版 embedding 镜像当 base：

  ```bash
  # --target=gpu-base：只装应用 wheel + av/librosa/soundfile，torch / transformers
  # 原样继承；推送时大层命中 Harbor 里已有的 blob，实测整个镜像推送只花 2 秒。
  --target=gpu-base \
  --build-arg=BASE_IMAGE=registry.example.com/ragbench@sha256:<上一版 embedding 镜像 digest>
  ```

  查用量用 `GET /api/v2.0/projects/<project>/summary` 的 `quota.used` / `quota.hard`
  （普通账号就能读；`/api/v2.0/quotas` 是 admin 接口，会 403）。本机通常连不上
  Harbor，可以 `kubectl exec` 进任意 Pod 里用 python 的 `urllib` 打这个接口。
- **不要再用常驻 builder Pod。** 早期做法是让 Pod `sleep 31536000` 常驻方便取日志，结果它
  一直占着 300m/1Gi，2026-09-28 升级 `ragbench-gpu` 时就被它卡成了 Pending。现在是
  Job + `ttlSecondsAfterFinished` + `activeDeadlineSeconds`，构建完自己消失。
- **requests 是按节点余量抠的，别照着 limits 猜。** limits 是 4 CPU / 8Gi，requests 只有
  100m / 1Gi。worker-01 一共 6 核，各个命名空间（ragbench-standalone 自己就占 2100m、
  otel-demo 1450m……）的 requests 加总已经 6035m，**早就超卖了**；2026-09-28 实测：这份
  清单原来的 300m 请求会直接 `Pending (Insufficient cpu)`，降到 100m 才调度得上去。
  requests 只是调度记账、limits 才是真实上限，所以压低不影响构建速度。改大之前先看
  `kubectl describe node worker-01` 的 Allocated resources。
- **缓存别删。** `--cache-repo=.../ragbench/cache` 存层缓存，删了每次都要从零装 torch（几 GB）。
- **torch 索引要可达，而且要看速率。** GPU 的 cu128 轮子里 `torch` 一个就 1039 MB，
  2026-09-29 实测从 `download-r2.pytorch.org` 拉只有 ~70-170 KB/s（30 分钟才 300 MB），
  会先撞上 `activeDeadlineSeconds` 被杀；换 `https://mirror.sjtu.edu.cn/pytorch-wheels/cu128`
  后 ~1.4 MB/s。上交那个镜像站是标准 PEP 503 索引、`torch`/`torchvision`/`triton`/`nvidia-*`
  都在，wheel 的 sha256 与官方一致。换 `TORCH_INDEX_URL` 会让该 target 的 torch 那层
  缓存失效（缓存键含 build-arg），所以只在该层已经变慢/失败时才换。
- **两个 GPU target 不能共用一个 tag。** embedding 要 Transformers 5.x，reranker 固定
  4.47.1（`deploy/helm/ragbench/README.md` 有说明）。
- **重下 torch 是常态，不是缓存坏了。** kaniko 的缓存键包含前置层，而 GPU target 里
  torch 那层的上面就是 `pip install /tmp/wheels/*.whl`——源码一变，这层和它下面所有层
  全部失效，torch 只能重下（1GB + triton 155MB，集群里实测 ~3MB/s）。所以 CPU 镜像
  几分钟能构建完，GPU 镜像要按 +40 分钟估（下 wheel ~8 分钟，剩下的是快照和推送）。
- **构建身份 ≠ 运行身份。** 构建 Pod 用 kaniko 镜像（root），运行 Pod 是 uid 10001 +
  readOnlyRootFilesystem；运行时的用户由 Dockerfile 的 `USER ragbench` 决定。
