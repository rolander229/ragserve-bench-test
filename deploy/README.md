# 部署配置说明

`deploy/` 保存当前 Kubernetes 部署、实验室环境配置和历史清单。应用部署与集群基础
设施分开维护，避免环境专用信息混入通用 Helm Chart。

```text
deploy/
├── build/                       # 集群内 kaniko 镜像构建清单
├── helm/ragbench/               # 当前多服务 Helm Chart
├── environments/                # 各环境的覆盖值与模型初始化任务
│   ├── lab-repro/
│   ├── lab-standalone/
│   └── gpu/
├── cluster/lab/                 # 实验室集群级存储与指标组件
└── archive/monolith/            # 已停用的旧单体清单，仅供历史对照
```

## 使用入口

- 构建镜像：阅读[集群内镜像构建](build/README.md)（集群内 kaniko；节点没有
  docker daemon，本机也连不上 Harbor）。
- 部署或更新 RAGBench：阅读[多服务部署说明](helm/ragbench/README.md)。
- 准备或维护实验室集群：阅读[实验室集群说明](cluster/lab/README.md)。
- 查阅旧单体资源：阅读[单体归档说明](archive/monolith/README.md)。

`cluster/` 中的资源可能影响整个集群或直接操作节点目录，应用前必须确认影响范围。
`environments/` 记录可复用的非敏感环境覆盖值；密码、API Key 和 Harbor 凭证必须通过
Kubernetes Secret 单独创建，不能写入仓库。
