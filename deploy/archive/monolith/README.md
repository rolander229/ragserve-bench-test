# 旧单体 Kubernetes 清单归档

这里保存迁移到多服务 Helm Chart 之前的单体 Kubernetes 清单，仅用于历史对照和数据
迁移排查，不再维护，也不能作为新部署入口。

归档包含旧 Deployment、静态 PV、模型上传任务和 Minikube overlay。它们使用旧资源名、
旧访问端口和静态节点目录，可能与当前多服务配置冲突。需要部署当前版本时，请使用
[`deploy/helm/ragbench`](../../helm/ragbench/README.md)。
