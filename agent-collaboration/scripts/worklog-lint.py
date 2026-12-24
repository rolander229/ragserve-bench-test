#!/usr/bin/env python3
"""worklog-lint.py — WORKLOG/claims 格式校验（PR 门禁用，stdlib only）

用法:
    python3 agent-collaboration/scripts/worklog-lint.py <文件.jsonl|文件.json|-自动>
    - .jsonl → 按 WORKLOG 事件校验
    - .json  → 按 claims 清单校验
    - 无参数 → 扫描 agent-worklog/ 下全部文件（CI 模式）

退出码: 0=全部合法; 1=存在违规(逐条打印)
"""
import json
import os
import sys
import re

REQ_EVENT = {"v", "ts", "ts_tz", "actor", "session", "task", "type", "body"} - {"ts_tz"}
TYPES = {"claim", "action", "blocker", "question"}
REQ_VERIFY = {"cmd", "evidence", "expect"}


def check_event(line, path, i):
    errs = []
    try:
        ev = json.loads(line)
    except json.JSONDecodeError as e:
        return [f"{path}:{i} 非法 JSON: {e}"]
    missing = REQ_EVENT - set(ev)
    if missing:
        errs.append(f"{path}:{i} 缺字段 {sorted(missing)}")
    if ev.get("type") not in TYPES:
        errs.append(f"{path}:{i} type 非法: {ev.get('type')}")
    ts = ev.get("ts", "")
    if not re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", ts):
        errs.append(f"{path}:{i} ts 非 ISO8601: {ts!r}")
    if ev.get("type") == "claim":
        v = ev.get("verify") or {}
        vm = REQ_VERIFY - set(v)
        if vm:
            errs.append(f"{path}:{i} claim 缺 verify.{sorted(vm)}")
        if not v.get("sha256"):
            errs.append(f"{path}:{i} claim 的 verify.sha256 为空(可再生成需显式标注)")
    if len(ev.get("body", "")) > 300:
        errs.append(f"{path}:{i} body 超 300 字")
    return errs


def check_claims(path):
    errs = []
    try:
        doc = json.load(open(path, encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        return [f"{path} 无法解析: {e}"]
    if "claims" not in doc:
        return [f"{path} 缺 claims 字段"]
    for c in doc["claims"]:
        cid = c.get("id", "?")
        for f in ("id", "body", "task", "verify"):
            if f not in c:
                errs.append(f"{path} claim {cid}: 缺 {f}")
        v = c.get("verify", {})
        for f in REQ_VERIFY:
            if not v.get(f):
                errs.append(f"{path} claim {cid}: verify.{f} 缺失")
        dup = [x["id"] for x in doc["claims"]].count(cid)
        if dup > 1:
            errs.append(f"{path} claim id 重复: {cid}")
    return errs


def main():
    args = sys.argv[1:]
    files = args if args else []
    if not args:  # CI 模式：扫 agent-worklog/
        for root, _, names in os.walk("agent-worklog"):
            for n in names:
                if n.endswith((".jsonl", ".json")):
                    files.append(os.path.join(root, n))
    if not files:
        print("(no files to lint)")
        return 0
    errors = []
    for p in files:
        if p.endswith(".jsonl"):
            with open(p, encoding="utf-8") as fh:
                for i, line in enumerate(fh, 1):
                    if line.strip():
                        errors += check_event(line, p, i)
        else:
            errors += check_claims(p)
    for e in errors:
        print("✗", e)
    print(f"lint: {len(files)} file(s), {len(errors)} violation(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
