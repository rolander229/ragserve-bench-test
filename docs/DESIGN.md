# 总体设计架构图

> 本文记录**最初的设计目标**。图中 Query Expansion、Semantic Cache、Indexing Cache、
> 多 LLM 路由、Config/Observability Service 等尚未实现；
> 当前已落地的形态见[实际实现架构图](IMPLEMENTED_ARCHITECTURE.md)。

```mermaid
flowchart TD
    %% =============================================
    %% 1. 全局样式定义（可复用颜色类）
    %% =============================================
    classDef grayBox   fill:#E0E0E0,stroke:#999,stroke-width:1px,color:#000
    classDef pinkBox   fill:#FAD2D2,stroke:#E09B9B,stroke-width:1px,color:#000
    classDef blueBox   fill:#CBE5FE,stroke:#93BFEA,stroke-width:1px,color:#000
    classDef orangeBox fill:#F9C89B,stroke:#E09553,stroke-width:1px,color:#000
    classDef greenBox  fill:#76D7C4,stroke:#48C9B0,stroke-width:1px,color:#000

    %% =============================================
    %% 2. 节点定义（按功能分组）
    %% =============================================

    %% 2.1 输入源
    UserQuery["Multi-Modal User Query"]:::grayBox
    DocUploadInput["PDF, Text, Figure, etc. Upload"]:::grayBox

    %% 2.2 网关层
    Gateway(["Gateway"]):::pinkBox
    LLMGateway(["LLM Gateway"]):::pinkBox

    %% 2.3 文档处理链路（上传 → 索引 → 向量库）
    DocDataUpload["Doc/Data Upload"]:::blueBox
    Indexing["Indexing"]:::blueBox
    VectorDB[("Vector DataBase")]:::orangeBox
    IndexingCache["Indexing Cache"]:::orangeBox

    %% 2.4 多模态预处理
    VideoPre["Video Preprocess"]:::blueBox
    ImagePre["Image Preprocess"]:::blueBox
    AudioPre["Audio Preprocess"]:::blueBox
    TextPre["Text Preprocess"]:::blueBox
    QueryExp["Query Expansion"]:::blueBox

    %% 2.5 多模态编码器
    VideoEnc["Video Encoder"]:::blueBox
    ImageEnc["Image Encoder"]:::blueBox
    AudioEnc["Audio Encoder"]:::blueBox
    TextEnc["Text Encoder"]:::blueBox

    %% 2.6 缓存与检索
    SemanticCache["Semantic Cache"]:::orangeBox
    Retrieve["Retrieve"]:::blueBox
    Reranker["Reranker"]:::blueBox
    Compression["Retrieved Content Compression"]:::blueBox

    %% 2.7 提示构建与生成
    PromptBuilder["Prompt Builder"]:::blueBox
    GeneratedContent["Generated Content"]:::grayBox
    FinalResult(["Final Result"]):::grayBox

    %% 2.8 LLM 模型实例
    Qwen["Qwen"]:::blueBox
    Deepseek["Deepseek"]:::blueBox
    GLM["GLM"]:::blueBox
    OtherLLM["..."]:::blueBox

    %% 2.9 全局服务（子图内节点）
    ConfigService["Config Service"]:::greenBox
    ObsService["Observability Service"]:::greenBox

    %% 2.10 辅助总线节点（用于多对一连接，不显示名称）
    Bus1((" "))
    Bus2((" "))

    %% =============================================
    %% 3. 子图定义（视觉分组）
    %% =============================================
    subgraph GlobalService ["Global Service"]
        ConfigService
        ObsService
    end

    %% =============================================
    %% 4. 连接关系（按数据流顺序）
    %% =============================================

    %% 4.1 输入 → 网关
    UserQuery --> Gateway
    DocUploadInput -.-> Gateway

    %% 4.2 网关 → 文档处理（离线索引）
    Gateway -.-> DocDataUpload
    DocDataUpload -.-> Indexing
    Indexing -.-> VectorDB
    IndexingCache --- Bus1
    VectorDB --- Bus1

    %% 4.3 网关 → 多模态预处理 & 查询扩展
    Gateway --> VideoPre
    Gateway --> ImagePre
    Gateway --> AudioPre
    Gateway --> QueryExp
    Gateway --> TextPre
    QueryExp --> TextPre

    %% 4.4 预处理 → 编码器
    VideoPre --> VideoEnc
    ImagePre --> ImageEnc
    AudioPre --> AudioEnc
    TextPre --> TextEnc

    %% 4.5 编码器 → 语义缓存（多对一汇合）
    VideoEnc & ImageEnc & AudioEnc & TextEnc --- Bus2

    %% 4.6 总线 → 缓存 / 提示构建（并行）
    Bus2 --> SemanticCache
    Bus2 --> PromptBuilder

    %% 4.7 缓存命中 → 直接检索或构建提示
    SemanticCache --> Retrieve
    Bus1 --> Retrieve
    %% 4.8 向量库 → 压缩 → 检索
    VectorDB --> Compression
    Compression --> Retrieve

    %% 4.9 检索 → 重排 → 提示构建
    Retrieve --> Reranker
    Reranker --> PromptBuilder

    %% 4.10 提示构建 → LLM 网关
    PromptBuilder --> LLMGateway

    %% 4.11 LLM 网关 → 多模型路由
    LLMGateway --> Qwen
    LLMGateway --> Deepseek
    LLMGateway --> GLM
    LLMGateway --> OtherLLM

    %% 4.12 模型输出 → 生成内容 → 最终结果（并反馈到检索）
    Qwen & Deepseek & GLM & OtherLLM --> GeneratedContent
    GeneratedContent --> FinalResult
    GeneratedContent --> Retrieve
```
