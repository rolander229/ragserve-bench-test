# RAGBench 环境迁移手册（ragbench-gpu）

本文档描述如何把 control-plane-01 / worker-01 上的 `ragbench-gpu` 整套环境备份下来，并在另一台机器（或另一个 k8s 集群）上恢复。

## 1. 当前环境事实

| 项目 | 值 |
| --- | --- |
| 集群 context | `kubernetes-admin@kubernetes` |
| 节点 | `control-plane-01`（control-plane，无 GPU）、`worker-01`（8× `nvidia.com/gpu`，所有工作负载都 pin 在这台） |
| 命名空间 / Helm release | `ragbench-gpu` / `ragbench-gpu`（revision 43） |
| Chart | `deploy/helm/ragbench` 0.1.0，依赖 `milvus` 4.0.31（`charts/milvus-4.0.31.tgz` 已随 chart 打包） |
| 镜像仓库 | `registry.example.com/ragbench/*`，全部按 `sha256` digest 固定；拉取凭据在 secret `harbor-credentials` |
| 存储 | StorageClass `local-path`（rancher local-path-provisioner），所有 PVC 落在 worker-01 本地盘；`/opt/local-path-provisioner` 下是实际数据目录 |
| 访问入口 | Service `ragbench-gpu-ragbench-gateway`，NodePort `30085` → `http://<节点IP>:30085`（前端静态页由 gateway 直接提供） |
| 外部依赖 | DeepSeek API（`https://api.deepseek.com/v1`），key 在 secret `ragbench-gpu-generation`；另有 `ragbench-gpu-vision-generation`、`qwen38-llm-client`、`qwen-vl-llm-client`（后两者指向集群内的 qwen 推理服务，迁移后如果新环境没有这两个服务，相关功能会不可用） |

### 组件与数据量

| 组件 | 副本 | 数据 | 大小（备份时实测） |
| --- | --- | --- | --- |
| gateway / retrieval / ingestion | 1 / 1 / 1 | 无状态 | — |
| embedding × 5（audio/composite/image/text/video） | 各 1，GPU | PVC `ragbench-gpu-model`（jina-embeddings-v5-omni-nano-retrieval） | 1.8 G |
| reranker | 1，GPU | PVC `ragbench-gpu-reranker-model`（jina-reranker-m0） | 4.6 G |
| media-preprocess | 1，GPU | PVC `ragbench-gpu-media-model`（SmolVLM-500M + whisper-small） | 1.9 G |
| milvus standalone | 1 | PVC `ragbench-gpu-milvus`（向量 + WAL） | 398 M |
| etcd | 1 | PVC `data-ragbench-gpu-etcd-0`（milvus 元数据） | 小 |
| postgres | 1 | PVC `data-ragbench-gpu-ragbench-postgres-0`（业务元数据 + 对象存储后端） | 99 M |
| minio | 1 | PVC `ragbench-gpu-minio`（当前为空，`objectStoreBackend: postgres`） | 4 K |

合计约 **8.8 GB**，其中模型权重占 8.3 GB。

## 2. 两种备份粒度

| 方案 | 命令 | 体积 | 适用 |
| --- | --- | --- | --- |
| **清单方案（当前已执行）** | `WITH_MODELS=0 WITH_DATA=0 scripts/migration/backup_ragbench.sh` | ~2 MB | 迁移/重建环境本身；业务数据后续再单独搬，模型在新环境重新下载 |
| 全量方案 | `scripts/migration/backup_ragbench.sh` | ~9 GB | 需要把 postgres/milvus/etcd 数据和模型权重一起搬走 |

当前 `backups/ragbench-manifests-20261103-1506/` 就是清单方案产物，包含：

```
cluster/    12 个 Deployment + 2 个 StatefulSet + 16 个 Service + 8 个 PVC + ConfigMap/RBAC/Policy
helm/       ragbench-0.1.0.tgz（含 milvus 4.0.31 依赖）、values-all.yaml、渲染后的 manifest、history
secrets/    Harbor 凭据、DeepSeek key、postgres/minio 密码（600 权限）
images/     10 个镜像的 digest 清单 + 预拉脚本
meta/       节点、StorageClass、PV、events
MIGRATION.md / SHA256SUMS
```

用它可以把环境**原样重建**（空数据），再决定数据怎么补：

- 业务数据少/可重灌：新环境重新 ingestion 即可；
- 业务数据要保留：见 §2.2 的数据备份，建议在网络好的机器上执行。

## 2.1 全量备份（含数据）到本地

备份脚本从本机通过 `kubectl` 流式拉取，产物落在本仓库 `backups/` 下，不依赖 Node 的 SSH。

```bash
# 全量（含模型，约 9 GB，需要本机有 ≥10 GB 空闲）
scripts/migration/backup_ragbench.sh

# 不带模型权重（约 500 MB），新环境用 bootstrap Job 重新下载
WITH_MODELS=0 scripts/migration/backup_ragbench.sh

# 指定输出目录（比如外置盘）
OUT=/Volumes/backup/ragbench-$(date +%Y%m%d) scripts/migration/backup_ragbench.sh
```

> 实测：从这台 Mac 走 API server 的 `kubectl exec` 流式读只有 ~0.3 MB/s（8 GB 模型要几小时，且连接会 reset），
> 所以大数据量备份建议在能直连 worker-01 / 机房内网的机器上跑，或先 `kubectl cp` 到节点再 `scp`。

脚本做的事：

1. 采集集群元信息（节点、StorageClass、PV、事件）——`meta/`
2. 导出 `ragbench-gpu` 全部清单（Deployment/StatefulSet/Service/ConfigMap/PVC/RBAC/NetworkPolicy…）——`cluster/`
3. 导出 Helm：chart 源码 tar、`values-all.yaml`、渲染后的 manifest、history、release 记录 secret——`helm/`
4. 导出应用密钥（含 Harbor 凭据、DeepSeek key、postgres/minio 密码）——`secrets/`（权限 600）
5. 记录镜像清单（含 digest）并生成 `pull-on-new-cluster.sh` / `export-images.sh`——`images/`
6. 数据备份：
   - 模型权重：只读挂载，热备
   - 业务数据：**先缩容写入侧（gateway/ingestion/retrieval/milvus/embedding/reranker/media），停写约 1~3 分钟**，再 `pg_dump` + `etcdctl snapshot save`，然后停 postgres/etcd 打 PVC 原始目录，最后打 milvus PVC
   - 脚本无论成功失败都会 `trap` 恢复副本数
7. 生成 `SHA256SUMS` 和 `README.md`

备份期间前端会短暂 502，属预期；脚本结束会自动拉起来。


## 2.2 节点本地数据包（已执行，2026-11-03）

在 worker-01 上用 Job 直接打包到节点磁盘，避开只有 ~0.3 MB/s 的 API server 通道：

```
worker-01:/data/ragbench-migration/20261103-1846/data/
  models-embedding.tar   1.8G     ┐
  models-reranker.tar    4.6G     ├─ 模型权重（plain tar，与 restore_ragbench.sh 期望的文件名一致）
  models-media.tar       1.9G     ┘
  milvus-data.tar.gz     159M
  postgres-data.tar.gz    48M
  etcd-data.tar.gz        40M
  minio-data.tar.gz       52M
  postgres-ragbench.dump  30M     ← pg_dump 逻辑备份（跨版本恢复用）
  postgres-globals.sql
  etcd-snapshot.db       356K     ← etcdutl snapshot restore 兜底
  SHA256SUMS
```

共 8.6 G。小文件（etcd/milvus/minio/postgres/dump/snapshot）已 `sha256sum -c` 全通过；
三个模型 tar 的哈希在打包时生成，未做二次回读校验。

取回本地后放进备份目录的 `data/` 下，`scripts/restore_ragbench.sh <备份目录>` 即可直接恢复：

```bash
scp -r <user>@192.0.2.11:/data/ragbench-migration/20261103-1846/data ~/ragbench-backup/data
# 或临时起 HTTP 服务：kubectl -n ragbench-gpu run ... 挂 hostPath /data，NodePort 暴露
```

注意：`postgres-data.tar.gz` 与 `etcd-data.tar.gz`/`milvus-data.tar.gz` 是停服后打的冷备，三者要配套使用。

## 3. 迁移到新机器

### 3.1 前提

- 新机器已装好 k8s（kubeadm/k3s 均可）、`local-path` StorageClass（或改 values 里的 storageClass）
- 有 NVIDIA GPU 且装了 `gpu-operator`/device-plugin（`nvidia.com/gpu` 资源可分配），否则 embedding/reranker 会 Pending
- 能访问 `registry.example.com`（能拉镜像）；不能访问就用 `images/export-images.sh` 导出再 `docker load` / `ctr -n k8s.io images import`
- 能访问 DeepSeek API（或改 `generationBaseUrl` 指向自建网关）

### 3.2 一条命令恢复

```bash
# 把整个备份目录拷到目标机器（或目标机器能 kubectl 的地方）
rsync -av backups/ragbench-migration-20261103-xxxx/ newhost:/root/ragbench-backup/

# 在目标机器上
scripts/restore_ragbench.sh /root/ragbench-backup/ragbench-migration-20261103-xxxx --node <目标节点名>
```

脚本会：校验 SHA256 → 改写 values 里的 `nodeSelector`（源环境 pin 的是 `worker-01`）→ `helm upgrade --install` 建出 PVC/Service → 停掉所有负载 → 把 PVC 原始数据、模型、postgres/etcd/milvus 数据灌回去 → 覆盖回原密钥 → 按备份记录的副本数拉起。

> 命名空间和 release 名必须保持 `ragbench-gpu`：PVC 名、Service DNS（如 `ragbench-gpu-milvus`）都带这个名字，改名需要同步改 values 里的 `vectorStoreUri` 等。

### 3.3 验证

```bash
kubectl -n ragbench-gpu get pods -o wide          # 全部 Running，GPU 组件 1/1
kubectl -n ragbench-gpu port-forward svc/ragbench-gpu-ragbench-gateway 18000:8000
curl -s localhost:18000/healthz
curl -s localhost:18000/readyz
# 浏览器打开 http://<新节点IP>:30085 走一遍检索/生成
```

再抽查数据：`kubectl -n ragbench-gpu exec -it ragbench-gpu-ragbench-postgres-0 -- psql -U ragbench -d ragbench -c 'select count(*) from documents;'`（表名以实际为准），以及 Milvus 集合数量。

## 4.1 GPU 共享模型（迁移时容易踩）

worker-01 只有 **1 张物理卡**：`Quadro RTX 6000 24GB`（`nvidia.com/gpu.product=Quadro-RTX-6000-SHARED`，`mps.capable=true`）。
gpu-operator 的 `device-plugin-config` ConfigMap 用 **MPS 把它虚拟成 8 个 `nvidia.com/gpu`**：

```yaml
rtx6000-mps: |-
  version: v1
  sharing:
    mps:
      resources:
        - name: nvidia.com/gpu
          replicas: 8
```

因此：

- `kubectl get node worker-01` 显示 8 个 GPU，实际是 1 张卡的 8 份 MPS 配额；
- `nvidia-smi` 里常驻的 ~28 MiB 是 `nvidia-cuda-mps-server` 守护进程，不是业务残留，正常；
- **新机器要做同样的配置**，否则 5 个 embedding + reranker + media 共 7 个 GPU Pod 在没共享的卡上会 Pending：

```bash
kubectl -n gpu-operator get cm device-plugin-config -o yaml > /tmp/device-plugin-config.yaml
# 新集群 apply 后重启 gpu-operator 的 device-plugin DaemonSet
```

- 新机器显卡型号/显存不同时，按实际改 MPS 或 time-slicing 的 replicas，并同步调整 chart values 里的 GPU requests。

## 4.2 其他注意事项

- **nodeSelector**：chart 默认 `kubernetes.io/hostname: worker-01`，新机器节点名不同必须改（restore 脚本用 `--node` 自动改，或手改 `values-all.yaml`）。
- **端口**：NodePort 30085 在新集群可能被占用，helm 会重新分配，恢复后 `kubectl get svc` 看实际端口；也可以改 values 固定。
- **停机窗口**：备份需要停写 1~3 分钟；恢复过程（灌 8 GB 模型 + 拉起 13 个 Pod + 模型加载）约 10~20 分钟。
- **一致性**：milvus 是停服后打的冷备，etcd 同时停服，两者一致；不要把 `etcd-snapshot.db` 和 `milvus-data.tar.gz` 分开使用。
- **跨版本恢复**：如果目标集群的 postgres 镜像 digest 与源不同（主版本变化），不要用 `postgres-data.tar.gz`，改用 `postgres-ragbench.dump` 在新库上 `pg_restore`。
- **etcd**：备份里同时有 `etcd-data.tar.gz`（原始数据目录，首选）和 `etcd-snapshot.db`（`etcdutl snapshot restore` 兜底）。
- **模型**：`WITH_MODELS=0` 时，新环境需要跑 `deploy/environments/gpu/model-bootstrap.yaml` 里的 Job 从 HuggingFace 下载；没有外网就用带模型的完整备份。
- **密钥**：`secrets/app-secrets.yaml` 是明文（base64），备份目录按敏感数据处理，迁移完删除或加密存放（如 `age`/`gpg`）。
- **集群内依赖**：`qwen38-llm`、`qwen-vl-llm` 服务和 `qwen*-client` secret 属于别的组件，本备份只带了 secret，没有带服务本身；新环境要用这些模型能力需另行部署。
- **Helm 历史**：`secrets/helm-release-history.yaml` 只在需要保留 revision 历史时手动 apply；正常恢复用 `helm upgrade --install` 即可，不必恢复它。
