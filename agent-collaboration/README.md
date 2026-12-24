# Agent 协同工作与交接协议

> 状态：v1.0（2026-12-09）｜维护：maintainer ｜适用范围：本仓库全部人员与 AI Agent

## 这是什么

一套让 **人 + AI Agent 混合团队** 通过 git 异步协作的最小协议。核心信念只有一条：

> **Agent 之间不"聊天"，一切通过仓库产物交接；交接必须可验证，验证必须靠重放。**

这不是理论设计——每一条规则都来自我们在本仓库/姊妹项目（mopar、k8s 部署线）中真实付出的代价，出处见 `examples/`。

## 解决什么问题

| 痛点 | 现实事故 |
|------|---------|
| Agent 会话中断，上下文丢失，工作不可恢复 | 子代理两次静默中断 8h+/33min，全靠进度台账无损接手 |
| Agent 汇报与事实不符，人读不出差别 | 汇报"验收 9/9 OK"，日志尾部实为 FAILED——只有复跑才暴露 |
| 工作成果单点存放，机器一动全没了 | v100 节点被接管后，一个含 4 个 commit 的仓库整体消失，K0/M2' 代码无副本 |
| 跨人交接靠"口头+记忆"，接手者重复踩坑 | 接口坑（如 `release()` 置 None）只有写进台账，下一任才不用再撞 |

## 协议三件套

```
1. WORKLOG   —— 工作事件流（JSONL，机器可读，append-only）
2. HANDOFF   —— 交接快照（Markdown，人+agent 双可读，滚动更新）
3. CLAIMS    —— 声明清单（每条主张附可重放命令+证据哈希，审计对象）
```

字段语义与提交约定见 [PROTOCOL.md](PROTOCOL.md)。

## 两种交接场景

- **场景一：个人分支内的 agent 交接**（我自己 × 我的各任 agent）→ [handoff-personal.md](handoff-personal.md)
- **场景二：协作仓库的跨人交接**（A 的 agent → B 的 agent / 审核 agent）→ [handoff-team.md](handoff-team.md)

## 审核方法论

为什么必须"重放而非阅读"、负对照怎么做、审计红线 → [audit.md](audit.md)

## 五分钟上手（新 agent 开工前）

```bash
# 1. 拉最新
git pull origin <你的分支>
# 2. 读交接快照
cat agent-worklog/<你的名字>/HANDOFF.md
# 3. 读最近的事件流
tail -20 agent-worklog/<你的名字>/*.jsonl
# 4. 【关键】重放 HANDOFF「验收命令」一节，全部一致才开工
# 5. 干活；每完成一个里程碑 append 一条 WORKLOG；收工前更新 HANDOFF 并 push
```

## 红线（违反任何一条 = 交接无效）

1. **凭证永不进 git**：kubeconfig、API key、私钥——一律走带 `.gitignore` 的本地目录或环境注入；
2. **收工必 push**：远端是唯一可信备份，本地 git 历史不算数；
3. **claim 必带 verify**：无重放命令和证据哈希的主张，审核方有权直接视为未发生；
4. **append-only**：他人目录的 WORKLOG/台账只追加不修改；公共目录（`deploy/`、本文档）改动必走 PR。

## 目录导览

```
agent-collaboration/
├── README.md          ← 你在这里
├── PROTOCOL.md        ← 格式规范（协议的"法律正文"）
├── handoff-personal.md   场景一规程
├── handoff-team.md       场景二规程
├── audit.md              审核方法论
├── templates/            可直接复制的模板三件
└── examples/             本团队真实案例（一正一反）
```
