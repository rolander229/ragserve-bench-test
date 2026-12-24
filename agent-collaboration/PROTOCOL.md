# PROTOCOL：WORKLOG / HANDOFF / CLAIMS 格式规范

> 本协议定义了 agent 协作的全部数据格式。凡写入本仓库的交接产物，必须符合此处规范。
> 设计原则：**机器可解析、命令可重放、历史不可篡改（append-only）**。

## 0. 存放位置

```
agent-worklog/
├── member-a/
│   ├── HANDOFF.md                      # 唯一交接快照（滚动覆盖更新）
│   ├── 2026-12-09-m3a-llm-e2e.jsonl    # 事件流（每会话一个文件，只追加）
│   └── claims/
│       └── 2026-12-09-m3a.json         # 随 PR 提交的声明清单
├── member-b/  ...
└── member-c/    ...
```

- 每个 actor（人或其 agent）拥有自己的 `agent-worklog/<name>/` 目录；
- **他人目录只追加、不修改、不删除**；
- 事件流文件名：`<日期>-<会话标识>.jsonl`，一行一个 JSON 对象。

## 1. WORKLOG 事件格式

### 1.1 通用字段

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `v` | int | ✅ | 格式版本，当前为 1 |
| `ts` | string | ✅ | ISO8601 带时区，如 `2026-12-09T20:00+08:00` |
| `actor` | string | ✅ | `<人>/<agent工具>`，如 `member-a/claude-code`；人手记用 `member-a/human` |
| `session` | string | ✅ | 会话标识（同一工作上下文内一致，便于聚合） |
| `task` | string | ✅ | 任务短名（同一任务多条目共用，如 `A1-权重分片`） |
| `type` | enum | ✅ | `claim` \| `action` \| `blocker` \| `question`（见 1.2） |
| `body` | string | ✅ | 内容（一句话说清，≤200 字） |
| `verify` | object | claim 必填 | 重放凭证（见 1.3） |
| `refs` | array | 可选 | 关联文件路径 / commit / issue 号 |

### 1.2 四种事件

| type | 含义 | 规则 |
|------|------|------|
| `claim` | **主张**："X 成立"（测试通过/指标数值/部署成功） | 必带 `verify`；审核方的重放对象 |
| `action` | 干过的事：commit、部署、改配置 | 建议带 `refs`（commit hash/文件） |
| `blocker` | 卡点：被什么挡住、需要什么 | 会被 HANDOFF「未决问题」引用 |
| `question` | 需要人拍板的决策点 | body 写清选项，后续用 action 记录决定 |

### 1.3 verify 对象（协议的牙齿）

```json
"verify": {
  "cmd": "python -m capsule.meters.diff_meter --model resnet50 --slices 3",
  "cwd": "<repo-root>",
  "env": "source .venv/bin/activate",
  "evidence": "runs/diff_meter_resnet50_k3.json",
  "sha256": "e3b0c44298fc1c149afbf4c8996fb924...",
  "expect": "jq .score → 1.0（容差 ±0.001）"
}
```

- `cmd`：**幂等、非交互、可直接重放**的命令；有前置状态的注明 `cwd`/`env`/依赖数据位置；
- `evidence` + `sha256`：证据文件入库（或注明可再生成），哈希用于重放后比对；
- `expect`：重放的判定式——**审核 agent 按它判绿/红，不做主观理解**。

### 1.4 完整示例

```jsonl
{"v":1,"ts":"2026-12-09T19:31:02+08:00","actor":"member-a/claude-code","session":"m3a-run-1","task":"A1-权重分片","type":"action","body":"commit 120a320：weight_shard.py + slice_server.py 合入 k8s-prep","refs":["120a320"]}
{"v":1,"ts":"2026-12-09T19:31:40+08:00","actor":"member-a/claude-code","session":"m3a-run-1","task":"A1-权重分片","type":"claim","body":"resnet50 3片：scrub 后仅靠分片文件串联 max-diff=0.0","verify":{"cmd":"python -m slicer.models.weight_shard --model resnet50 --slices 3 --json runs/a1.json","cwd":"<repo-root>","env":"source .venv/bin/activate","evidence":"runs/a1.json","sha256":"（见文件内）","expect":"jq .max_diff runs/a1.json → 0.0"}}
{"v":1,"ts":"2026-12-09T19:40:00+08:00","actor":"member-a/claude-code","session":"m3a-run-1","task":"K1c","type":"blocker","body":"镜像构建位置未定（Mac buildx vs control-plane-01）","refs":[]}
{"v":1,"ts":"2026-12-09T20:10:00+08:00","actor":"maintainer/human","session":"m3a-run-1","task":"K1c","type":"question","body":"构建位置选甲(Mac)还是乙(control-plane-01)？","refs":[]}
```

## 2. HANDOFF.md 格式（交接快照）

每个 actor 一份，路径固定 `agent-worklog/<name>/HANDOFF.md`。**滚动覆盖**（历史靠 git log 追溯）。
定位是**组会纪要**而非工单——叙事主线：验证什么 → 做了什么 → 看到什么 → 哪里不通 → 接下来验什么。
完整模板见 `templates/HANDOFF.template.md`，必含七节：

| 节 | 内容 | 硬性规则 |
|----|------|---------|
| §1 问题背景 | 研究问题/假设及其在计划中的位置 | — |
| §2 进度 | 做了什么（表格：步骤/内容/凭据） | 每行必须挂 commit 或 WORKLOG task |
| §3 效果/结果 | 核心指标表（本方法/基线/Δ/结论）+ 发现与判断 | **每个数字必须有可重放凭据**；禁定性描述 |
| §4 存在什么问题 | 按 方法/工程/开放 三类列表 | 方法问题必须出现（哪怕"暂无"）——坏消息早报 |
| §5 下一步 | 任务 + **预期产出/判据** | 无预期产出的任务不写 |
| §6 交接验收命令 | 幂等非交互的重放命令组，逐条注释期望输出 | **缺此节视为未完成交接** |
| §7 环境与数据 | 机器/环境/数据/上游依赖状态 | 复现缺要素即 🟡（audit.md §3） |

**规则**：
- 状态为 `受阻` 时必须引用至少一个 WORKLOG blocker 事件；
- §3 的数字若被审核方重放推翻，按 audit.md 流程 🔴 打回。

## 3. CLAIMS 清单（随 PR 提交）

跨人交接/审核场景下，把本次 PR 涉及的全部 `claim` 事件导出为 `agent-worklog/<name>/claims/<日期>-<topic>.json`：

```json
{
  "pr": "#42",
  "branch": "multi-modal-rag",
  "author_agent": "member-a/claude-code",
  "generated": "2026-12-09",
  "claims": [
    { "id": "C1", "body": "A1 分片串联 max-diff=0.0", "verify": { "...": "同 1.3" } },
    { "id": "C2", "body": "6D 评估 FakeLLM 全链 pass", "verify": { "...": "..." } }
  ]
}
```

审核 agent 的输出（验证记录）追加到同一文件的 `audit` 字段，或 PR comment（见 handoff-team.md）。

## 4. 提交约定

| 项 | 规范 |
|----|------|
| commit 前缀 | `agent(<tool>):` 如 `agent(claude-code): A1 分片导出`；人直接操作用常规前缀 |
| 提交频率 | 每个里程碑一次；**会话结束/中断风险点前必须 push** |
| WORKLOG 与代码 | 同一 commit 提交（事件与产生它的改动原子化，便于 blame） |
| force-push | 个人分支允许，但必须在 WORKLOG 追加一条 action 记录原因（可审计） |

## 5. 校验工具

- 格式 lint：`agent-collaboration/scripts/worklog-lint.py`（校验必填字段/verify 完整性/JSONL 合法性，PR 门禁用，stdlib 无依赖）；
- 重放器：审核 agent 逐条执行 `verify.cmd` 并按 `expect` 判定——模板命令见 audit.md §3。

## 6. 兼容性

- 本协议字段只增不改；`v` 字段用于未来升级识别；
- 历史存量文档（如各项目的 progress.md）不强制迁移，作为 WORKLOG 的前身保留，新交接一律走本协议。
