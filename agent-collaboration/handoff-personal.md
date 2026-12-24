# 场景一：个人分支内的 Agent 交接

> 适用：你 × 你的若干任 agent（不同会话、不同工具、不同机器）在同一支个人分支上的接力。
> 本仓库现状即此模式：`member-a-gpu`、`member-b`、`multi-modal-rag` 各是一支个人/主题工作台。

## 心智模型

```
分支 = 工作台          WORKLOG = 流水账
HANDOFF = 当前快照      git remote = 保险柜
```

**任何新 agent 的第一义务**：恢复上下文靠重放，不靠前情摘要——前情可能失真（见 audit.md）。

## 开工仪式（新会话 / 新 agent / 换机器）

```
1. git pull origin <branch>
2. cat agent-worklog/<me>/HANDOFF.md
3. tail -30 agent-worklog/<me>/*.jsonl        # 最近事件
4. 逐条重放 HANDOFF §6「验收命令」
   ├─ 全部一致   → 信任快照，从 §5「下一步」开工
   └─ 有不一致   → 以重放结果为准，先修认知再动手，并在 WORKLOG 记一条
                    action（"接手时发现 claim X 不可重放，实况为 Y"）
```

第 4 步是本协议与"普通写文档交接"的分水岭：**HANDOFF 是缓存，重放才是事实源。**

## 收工仪式（每个会话结束前，无论是否做完）

```
1. WORKLOG append：本会话的全部 claim/action/blocker（里程碑粒度，宁滥勿缺）
2. 覆盖更新 HANDOFF.md 七节（尤其 §3 结果 与 §4 问题——这两节决定下一任的起跑线）
3. git add agent-worklog/<me>/ && commit（前缀 agent(<tool>):）
4. 【强制】git push —— 本地提交不算交付（v100 事故的直接教训）
```

**给 agent 的执行提示**（可直接贴进你的 agent 系统提示词）：

> 你是一个接力工作的 agent。开工前先读 agent-worklog/<user>/HANDOFF.md 并
> 重放其 §6 命令；每完成一个里程碑立即 append 事件到当日 jsonl 并 commit+push；
> 会话结束前更新 HANDOFF。禁止只在回复里口头汇报而不落盘。

## 中断恢复 SOP（agent 死在半路）

现实发生过多轮：会话中断 8h/33min，恢复方（人或新 agent）按以下顺序判读现场：

1. `git log origin/<branch> -5` + `git status`——最后推送点与未提交残差；
2. `tail HANDOFF.md`——它比对话记录可信（落盘的才算）；
3. 重跑 HANDOFF §6 验收命令，确定"真实完成度"（不是声明完成度）；
4. 有未 commit 的工作 → 立即补 commit（带说明"由 <恢复者> 代提交，来源 <现场>"）；
5. 在 WORKLOG 补一条 action："会话恢复，现场校验结果 ..."。

**降低中断损失的两条硬习惯**：
- 长任务（>2 分钟）用 `nohup ... &` 放远端 + 日志文件——断连不丢任务（我们的标准姿势）；
- 台账落盘按里程碑触发，不攒到最后（"汇报时统一补"= 死亡时零留存）。

## 换机器 / 机器回收 SOP

个人环境（如 GPU 节点上的工作目录）被回收或迁移时：

```
迁出前：git push 全部 refs（含个人分支）+ git bundle create backup.bundle --all
迁入后：clone/bundle 恢复 → 重放 HANDOFF §6 确认环境等价 → WORKLOG 记 action
```

**bundle 双保险**：v100 事故里，仓库目录连同 `.git` 整体消失——bundle 文件放对象存储/另一台机，成本一分钟。

## 反模式清单（都出过事故）

| 反模式 | 事故原型 |
|--------|---------|
| 只在对话里汇报，不落盘 | 子代理中断后无台账可查，父 agent 只能重读代码 |
| 声明不带可重放命令 | "应该没问题"式交付，下一任重跑才知翻车 |
| 本地 commit 不 push | 单点故障=全部故障 |
| 修改/重写自己的历史事件流 | 审计链断裂；写错了就追加更正事件，不改旧的 |
| 把别人目录的日志当自己的写 | 跨 actor 污染（场景二的 ownership 规则同源禁止） |
