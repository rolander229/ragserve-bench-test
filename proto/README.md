# 内部 gRPC 协议说明

`ragbench/v1/services.proto` 定义 Embedding、Retrieval、MediaPreprocess、Reranker 和 Generation 服务之间的传输
协议。生成代码提交在 `src/rpc/generated/`，运行镜像不需要安装 Protobuf 编译器。MediaPreprocess
负责受限媒体解码、切片及派生文本输出，原始媒体不传递给生成服务。
本地实现和远程适配器共享 `src/core/` 中的领域契约。

`ExecutionContext` 携带请求、链路和实验标识，以及截止时间、管线版本、模型版本、
项目和数据集范围。Retrieval 服务拥有远程集合契约，包括检索、写入、按文档删除和
集合统计。

Embedding 请求支持单值 typed input、混合 `ContentPart`，以及每个查询/文档一组的
`EmbedPartGroup`（用于视频片段多帧编码）。MediaPreprocess 返回切片时间范围、代表帧、
帧列表、派生文本和模型/管线版本。

协议演进遵循以下规则：

- 已使用的字段编号不得重新分配；
- 新字段必须符合 proto3 的可选兼容语义；
- 截止时间、取消和错误只在传输适配层转换；
- 传输层不得重复实现管线业务逻辑。
