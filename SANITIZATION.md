# 脱敏分支说明（sanitize-info）

本分支基于 `multi-modal-rag@379b929`，专门用于信息脱敏和去除个人/内部环境信息。
**这不是可直接部署到原实验集群的配置**：下面的占位符需要在实际部署时替换为真实值。

## 替换映射

| 原始信息 | 占位符 / 处理 |
|---|---|
| 内部 Harbor 地址 + 项目命名空间 | `registry.example.com/ragbench` |
| 内部节点名（控制面/工作节点/GPU 节点等） | `control-plane-01` / `worker-01` / `gpu-node-01` / `worker-old-01` |
| 内网 IP | `192.0.2.10` / `192.0.2.11`（RFC 5737 TEST-NET 示例地址） |
| 个人外部 API 中转域名 | `generation.example.com` |
| 个人绝对路径（`/Users/<name>/...`） | 相对路径或环境变量（见下） |
| 个人姓名/账号（文档与协作协议中） | `member-a` / `member-b` / `member-c` / `maintainer` 等角色名 |
| 以个人缩写命名的部署环境 `lmh` | 重命名为 `gpu`，命名空间/资源名同步改为 `ragbench-gpu` |

## 代码中的路径/地址参数化

- `scripts/eval_multihop_planner.py`、`scripts/smoke_multihop_planner.py`
  的 `--gateway-url` 默认值改为读取环境变量 `RAGBENCH_GATEWAY_URL`，
  未设置时回退到 `http://localhost:30085`。
- `README.md` 中 MultimodalQA 数据准备示例改为使用
  `${DATASET_DIR:-./data/multimodalqa/dataset}` 与
  `${IMAGES_DIR:-./data/multimodalqa/images}` 相对路径/环境变量。
- `docs/IMAGE_RETRIEVAL_EXPERIMENT_COMPARISON_20261016.md` 中的本机绝对路径链接
  改为相对路径 `../results/...`。
- `deploy/helm/ragbench/values.schema.json` 的镜像仓库校验从固定内部 Harbor
  放宽为通用 `<registry>/` 格式。

## 部署前请替换

1. `registry.example.com/ragbench` → 你的镜像仓库地址（见 `deploy/**/values.yaml`、`Dockerfile.gpu`）；
2. 节点名 `control-plane-01` / `worker-01` / `gpu-node-01` → 你的集群节点名（nodeSelector/nodeName/文档命令）；
3. `192.0.2.10` / `192.0.2.11` → 你的节点 IP（API Server、NodePort 示例等）；
4. `generation.example.com` → 你的 OpenAI-compatible 生成服务地址；
5. Helm 环境目录 `deploy/environments/gpu` 以及命名空间 `ragbench-gpu` 可按需改回或保持通用名。

## 注意：git 历史

本次脱敏只修改了当前分支的文件树。基线分支 `multi-modal-rag` 的历史提交里仍然含有旧的内网地址、
个人路径和提交者邮箱。若仓库需要公开，请另行做历史清理（例如 `git filter-repo` 重写历史后强推，
或从当前树重新初始化一个干净仓库），否则 `git log` 仍可看到旧信息。
