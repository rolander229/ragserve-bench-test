# 场景二：协作仓库的跨人 Agent 交接

> 适用：A 的 agent 完成一段工作，交给 B 的 agent、或交给"审核 agent"验证/理解。
> 关键词：**公共空间、所有权分区、重放验证闭环**。

## 组织模型

```
共享仓库（如本仓库 main/deploy + 各人分支）
├── 个人空间：agent-worklog/<name>/        # 只自己追加（append-only）
├── 个人分支：<name> 或主题分支            # 各自工作台，可 force-push（留痕）
└── 公共空间：src/ deploy/ docs/ 本目录…   # 唯一交汇点，必走 PR
```

**Agent 之间从不直接对话**。A→B 的全部信息流经仓库：HANDOFF + WORKLOG + claims.json + PR diff。异步、有序、可审计。

## 标准交接流程（A → B）

```
[A 侧 agent]
1. WORKLOG 补齐本阶段事件（每条 claim 带 verify）
2. 写 agent-worklog/A/handoff/A→B-<topic>.md（用 templates/HANDOFF.template.md）
3. 导出 claims/<日期>-<topic>.json
4. 开 PR（目标公共分支），PR 描述引用上述文件路径
5. push + 通知 B（IM 里发 PR 链接即可——git 是协议，IM 只是邮筒）

[B 侧 agent —— 第一动作永远是验证，不是开工]
6. 拉 PR → 逐条重放 claims.json 的 verify.cmd，按 expect 判定
7. 全绿：
   a. 在 PR comment 贴「验证记录」（命令+输出摘要+结论）
   b. review 通过 → merge → 从 §5「下一步」接力
8. 有红：
   a. PR comment 写明哪条对不上（附复跑输出）
   b. status changes requested，等 A 侧修复或改口
```

### A→B 交接文档必含（模板见 templates/，学术汇报结构）

- **问题背景**：B 不需要读全部历史也能上手的最小叙事（验证什么）
- **进度**：变更摘要（diff 导读：改了哪些文件，为什么）+ claims 清单指针
- **效果/结果**：核心数字与发现（每个带重放凭据——§3 的表格可以直接引用）
- **存在什么问题**：方法/工程/开放三类（从 WORKLOG 的 blocker/question 提炼）
- **接手者验收命令**（HANDOFF §6 重放集）

## Ownership 规则（防撞车）

| 区域 | 谁能写 | 规则 |
|------|--------|------|
| `agent-worklog/<X>/` | 仅 X 及其 agent | append-only；他人只读 |
| 个人分支 | 仅 X | force-push 需在 WORKLOG 留 action |
| 公共目录 | 任何人 PR | 审核 agent 门禁（见 audit.md）+ 人 final |
| `agent-collaboration/` 本目录（协议本身） | 任何 PR | **改协议=改法律**，必须全团队可见的 PR |

## 审核 agent（协作模式的守门员）

团队指定一个（或多个）"审核位" agent——可以是任何人跑的一个只读会话：

- **权限镜像原则**：审核 agent 只有读+重放执行权，**对被审分支零写权限**（验收器与评分器同源，但不能既当裁判又当球员）；
- 输入：PR + claims.json；输出：标准化「验证记录」（见 audit.md §4 格式）；
- 触发：手动（"帮我审 #42"）或自动化（GitHub Actions/定时巡检跑 worklog-lint + 重放）。

## PR 硬门槛（可 CI 化，10 行脚本）

1. 变更 PR 必须伴随 `agent-worklog/<作者>/` 同日期的 WORKLOG 增量（哪怕只有 action 条目）；
2. PR 描述含 claims 指针（纯文档类 PR 可豁免）；
3. claims.json 全部条目 `verify.cmd` 非空、evidence 路径存在或标注"可再生成"。

> 门槛的目的不是官僚，是保证**每一次跨人变更都留下了下一任可以重放的路标**。

## 打回与争议处理（真实场景剧本）

```
B: "重放 C2（6D评估 pass）失败：实际 unittest 尾部 FAILED(1)。"
A: "复跑复现——该 FAILED 是早期迭代日志残留（日志追加模式），
    复跑单测本身 9/9 OK。修正 claims.json：C2 的 verify 指向
    新建的 clean-log 脚本；证据文件换哈希。"
B: 重放新 verify → 全绿 → merge。
```

规则：**争议只认复跑结果，不认对话记录**。双方 agent 的任何"我记得/我说的是"都不构成证据——可重放命令才构成。这条正是从一次真实的"9/9 vs FAILED"对质里长出来的（examples/case-m3-slice-server.md）。

## 与基础设施的关系（本团队的落地形态）

- 计算/部署类工作（gpu-node-01 MPS、k8s 部署实验）：agent 产出 YAML/脚本进仓库，**集群实操命令由人执行**（写权限不下放，见 audit.md 红线）；
- 交接发生的物理位置：GPU 节点（16 份 MPS 共享池）跑实验，GitHub 跑记录——两者互为镜像：产物在仓库，事实在集群，重放把两边对起来。
