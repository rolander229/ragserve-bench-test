# 实验室 Kubernetes 集群说明

本文档说明当前实验室集群提供的基础能力，以及部署 RAGBench 前需要确认的事项。节点、
磁盘和指标会变化；排查问题时以 `kubectl` 的实时结果为准。通过本机访问集群时，
使用 Kubernetes 集群访问说明中配置的 SOCKS5 代理。

## 集群概况

| 项目 | 当前值 |
| --- | --- |
| 控制面 | `control-plane-01`，`192.0.2.10` |
| 工作节点 | `worker-01`，`192.0.2.11` |
| Kubernetes | `v1.35.4` |
| 容器运行时 | `containerd 2.2.1` |
| 工作节点资源 | 约 6 CPU、31 GiB 内存 |
| GPU | 1 块 Quadro RTX 6000 24 GiB，通过 time-slicing 暴露 4 个资源 |
| API Server | `https://192.0.2.10:6443` |

4 个 GPU 资源共享同一块物理卡，不能视为 4 块独立 GPU。当前 RAGBench 镜像使用 CPU
版 PyTorch，部署配置中的 `RAG_DEVICE` 为 `cpu`。

## Harbor 与命名空间

镜像中转仓库为：

```text
registry.example.com/ragbench
```

Harbor 拉取 Secret 按命名空间保存，不能跨命名空间引用。新建命名空间后，应单独创建
`kubernetes.io/dockerconfigjson` 类型的 Secret，并通过 `imagePullSecrets` 注入工作负载。
凭证只能保存在本地密钥管理系统或 Kubernetes Secret 中。

当前重要命名空间（以实时 `kubectl` 结果为准）：

| 命名空间 | 用途 |
| --- | --- |
| `ragbench-standalone` | 当前现场的 Milvus Standalone 多服务实例 |
| `ragbench-repro` | 紧凑 Milvus Lite 复现实验 profile，未必常驻 |
| `ragbench` | 已停用的旧单体命名空间，不应作为新部署目标 |
| `local-path-storage` | 动态本地存储组件 |
| `gpu-operator` | NVIDIA GPU 组件 |
| `kube-system`、`kube-flannel` | Kubernetes 和集群网络组件 |

## 存储

当前推荐使用 `local-path` 动态 StorageClass：

| 属性 | 值 |
| --- | --- |
| Provisioner | `rancher.io/local-path` |
| 绑定模式 | `WaitForFirstConsumer` |
| 节点 | `worker-01` |
| 宿主机根目录 | `/data/local-path-provisioner` |
| 回收策略 | `Delete` |
| 在线扩容 | 不支持 |

PVC 在消费者 Pod 调度前保持 `Pending` 是正常现象。删除 PVC 会按 `Delete` 策略删除
对应节点目录，因此重要实验数据必须先备份。

`lab-repro` 多服务复现使用模型 8 GiB、Milvus Lite 10 GiB、PostgreSQL 5 GiB 等动态
PVC；当前 `lab-standalone` 还额外使用 Reranker 12 GiB、Milvus Standalone 20 GiB、
etcd 5 GiB 和 MinIO 20 GiB。旧单体使用的静态 PV 已移至
`deploy/archive/monolith/cluster/`，不属于当前部署流程。

## 集群级配置

| 文件 | 作用 |
| --- | --- |
| `config/local-path-provisioner.yaml` | 默认动态本地存储 |
| `config/metrics-server.yaml` | `kubectl top` 所需的指标服务 |

应用本身应使用 `deploy/helm/ragbench/`，不要再从本目录创建 RAGBench Deployment、
静态 PV 或模型上传任务。

## 新集群准备

先确认连接和节点状态：

```bash
kubectl cluster-info
kubectl get nodes -o wide
kubectl get pods -A
```

在 `worker-01` 准备动态存储目录，然后应用配置：

```bash
sudo mkdir -p /data/local-path-provisioner
sudo chmod 0777 /data/local-path-provisioner
kubectl apply -f deploy/cluster/lab/config/local-path-provisioner.yaml
kubectl rollout status deployment/local-path-provisioner \
  -n local-path-storage --timeout=5m
```

需要指标时再应用 Metrics Server：

```bash
kubectl apply -f deploy/cluster/lab/config/metrics-server.yaml
kubectl rollout status deployment/metrics-server \
  -n kube-system --timeout=3m
kubectl top nodes
```

当前节点 kubelet 证书不包含节点 IP SAN，Metrics Server 配置使用
`--kubelet-insecure-tls`。这只适用于可信的实验室网络；迁移到其他网络前应先修复
kubelet 证书并移除该参数。

## 日常检查

```bash
kubectl get nodes -o wide
kubectl get pods -A -o wide
kubectl get events -A --sort-by='.lastTimestamp'
kubectl get storageclass,pv,pvc -A
kubectl top nodes
kubectl top pods -A
```

RAGBench 的资源配额、服务端口和 PVC 状态应在对应命名空间中检查。不要通过删除 PVC
来“修复” Pod；先确认数据是否可恢复，并检查 `local-path` 节点磁盘和
`DiskPressure`。
