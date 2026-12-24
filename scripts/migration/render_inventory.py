#!/usr/bin/env python3
"""生成 ragbench-gpu 的可读清单：镜像 / 工作负载 / Service / 持久化 / 配置 / 密钥 / 入口。

用法：scripts/migration/render_inventory.py [输出路径]
默认读取 live 集群（kubectl current-context），输出 Markdown。
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime

NS = "ragbench-gpu"
RELEASE = "ragbench-gpu"


def kget(*args: str) -> dict:
    out = subprocess.run(["kubectl", "-n", NS, "get", *args, "-o", "json"],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def kget_cluster(*args: str) -> dict:
    out = subprocess.run(["kubectl", "get", *args, "-o", "json"],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |")
    return "\n".join(lines)


def main() -> None:
    out_path = sys.argv[1] if len(sys.argv) > 1 else "inventory.md"

    deps = {(d["metadata"]["name"]): d for d in kget("deploy").get("items", [])}
    stss = {(d["metadata"]["name"]): d for d in kget("sts").get("items", [])}
    svcs = kget("svc").get("items", [])
    pvcs = kget("pvc").get("items", [])
    cms = kget("cm").get("items", [])
    secs = kget("secret").get("items", [])
    jobs = kget("job").get("items", [])
    nodes = kget_cluster("nodes").get("items", [])
    pvs = {(p["metadata"]["name"]): p for p in kget_cluster("pv").get("items", [])}

    def selector_of(obj: dict) -> str:
        return json.dumps(obj.get("spec", {}).get("template", {}).get("spec", {}).get("nodeSelector", {}) or {}, ensure_ascii=False)

    # ---------------- 镜像 ----------------
    image_rows = []
    seen = {}
    for wl in list(deps.values()) + list(stss.values()):
        pod = wl["spec"]["template"]["spec"]
        for c in pod.get("containers", []) + pod.get("initContainers", []):
            img = c["image"]
            repo, _, digest = img.partition("@")
            seen.setdefault(img, {"repo": repo, "digest": digest, "policy": c.get("imagePullPolicy"), "users": []})
            seen[img]["users"].append(wl["metadata"]["name"])
    for img, meta in sorted(seen.items(), key=lambda kv: kv[1]["repo"]):
        image_rows.append([f"`{meta['repo']}`", f"`{(meta['digest'] or '')[:19]}…`" if meta["digest"] else "—",
                           meta["policy"] or "", "、".join(sorted(set(meta["users"])))])

    # ---------------- 工作负载 ----------------
    wl_rows = []
    for kind, items in (("Deployment", deps), ("StatefulSet", stss)):
        for name, wl in sorted(items.items()):
            pod = wl["spec"]["template"]["spec"]
            c = pod["containers"][0]
            ports = ", ".join(f"{p.get('name','')}:{p['containerPort']}" for p in c.get("ports", [])) or "—"
            gpu = ""
            for res in ("requests", "limits"):
                r = c.get("resources", {}).get(res, {}) or {}
                if "nvidia.com/gpu" in r:
                    gpu = f"{r['nvidia.com/gpu']} GPU"
            mounts = []
            for vm in c.get("volumeMounts", []) or []:
                if vm["name"] == "data" or vm["name"].startswith("model"):
                    mounts.append(vm["mountPath"])
            wl_rows.append([kind, name, str(wl["spec"].get("replicas", "")), c["image"].split("@")[0].split("/")[-1],
                            ports, gpu or "—", selector_of(wl),
                            "、".join(mounts) or "—"])

    # ---------------- Service ----------------
    svc_rows = []
    for s in sorted(svcs, key=lambda x: x["metadata"]["name"]):
        spec = s["spec"]
        ports = ", ".join(
            f"{p.get('name','')}:{p.get('port')}" + (f"→{p['nodePort']}" if p.get("nodePort") else "") + f"/{p.get('protocol','TCP')}"
            for p in spec.get("ports", []))
        sel = spec.get("selector") or {}
        svc_rows.append([f"`{s['metadata']['name']}`", spec["type"], spec.get("clusterIP", "—"), ports,
                         "、".join(f"{k}={v}" for k, v in sel.items()) or "—"])

    # ---------------- 持久化 ----------------
    pvc_rows = []
    pvc_users = {}
    for wl in list(deps.values()) + list(stss.values()):
        pod = wl["spec"]["template"]["spec"]
        for vol in pod.get("volumes", []) or []:
            claim = (vol.get("persistentVolumeClaim") or {}).get("claimName")
            if claim:
                pvc_users.setdefault(claim, []).append(wl["metadata"]["name"])
        for vct in wl["spec"].get("volumeClaimTemplates", []) or []:
            claim = f"{vct['metadata']['name']}-{wl['metadata']['name']}-{wl['spec'].get('replicas', 1) - 1}"
            pvc_users.setdefault(claim, []).append(wl["metadata"]["name"] + "（模板）")

    for p in sorted(pvcs, key=lambda x: x["metadata"]["name"]):
        name = p["metadata"]["name"]
        pv_name = p["spec"].get("volumeName", "")
        pv = pvs.get(pv_name, {})
        host_path = (pv.get("spec", {}).get("hostPath") or {}).get("path", "—")
        node = ""
        for term in (pv.get("spec", {}).get("nodeAffinity", {}).get("required", {}) or {}).get("nodeSelectorTerms", []) or []:
            for e in term.get("matchExpressions", []) or []:
                if e.get("key") == "kubernetes.io/hostname":
                    node = ",".join(e.get("values", []))
        import re as _re
        host_path = _re.sub(r"/data/local-path-provisioner/pvc-[0-9a-f-]+_", "/data/local-path-provisioner/…/", host_path)
        pvc_rows.append([f"`{name}`", p["spec"].get("storageClassName", "—"),
                         p["status"].get("capacity", {}).get("storage", p["spec"].get("resources", {}).get("requests", {}).get("storage", "—")),
                         p["status"].get("phase", "—"), node or "—",
                         host_path, "、".join(pvc_users.get(name, [])) or "—"])

    # ---------------- 配置/密钥 ----------------
    cm_rows = []
    for c in sorted(cms, key=lambda x: x["metadata"]["name"]):
        keys = sorted((c.get("data") or {}).keys())
        shown = "，".join(keys[:6]) + (f" …（共 {len(keys)} 个）" if len(keys) > 6 else "")
        cm_rows.append([f"`{c['metadata']['name']}`", shown or "—"])
    sec_rows = [[f"`{s['metadata']['name']}`", s.get("type", ""), ", ".join(sorted((s.get("data") or {}).keys()))[:100] or "—"]
                for s in sorted(secs, key=lambda x: x["metadata"]["name"]) if not s["metadata"]["name"].startswith("sh.helm.release")]

    # ---------------- 入口 / 节点 ----------------
    node_rows = [[n["metadata"]["name"], ",".join(k for k in n["metadata"]["labels"] if k in
                  ("node-role.kubernetes.io/control-plane", "kubernetes.io/hostname")) or "worker",
                  n["status"]["capacity"].get("cpu", ""), n["status"]["capacity"].get("memory", ""),
                  n["status"]["capacity"].get("nvidia.com/gpu", "0"),
                  (n["status"].get("addresses") or [{}])[0].get("address", "")] for n in nodes]

    nodeport = ""
    for s in svcs:
        if s["metadata"]["name"] == f"{RELEASE}-ragbench-gateway":
            for p in s["spec"].get("ports", []):
                if p.get("nodePort"):
                    nodeport = str(p["nodePort"])

    body = f"""# ragbench-gpu 迁移清单

生成时间：{datetime.now().strftime('%F %T %Z')}
源集群 context：`{subprocess.run(['kubectl','config','current-context'],capture_output=True,text=True).stdout.strip()}`
命名空间 / Helm release：`{NS}` / `{RELEASE}`

## 1. 节点

{table(['节点', '角色', 'CPU', '内存', 'GPU', '内网 IP'], node_rows)}

## 2. 容器镜像（共 {len(image_rows)} 个，全部按 digest 固定）

{table(['镜像仓库地址', 'digest', '拉取策略', '使用方'], image_rows)}

镜像仓库 `registry.example.com`，拉取凭据：secret `harbor-credentials`（已备份到 `secrets/app-secrets.yaml`）。

## 3. 工作负载

{table(['类型', '名称', '副本', '镜像', '容器端口', 'GPU', 'nodeSelector', '数据挂载'], wl_rows)}

## 4. Service 与组网（共 {len(svc_rows)} 个）

{table(['Service', '类型', 'ClusterIP', '端口', 'Selector'], svc_rows)}

- 外部入口：NodePort **{nodeport or '—'}** → `http://<节点IP>:{nodeport or '—'}`（gateway 同时提供前端页面）
- 集群内调用：`http://{RELEASE}-ragbench-gateway.{NS}.svc.cluster.local:8000`
- Milvus：`{RELEASE}-milvus:19530`（values 里写的是 `http://{RELEASE}-milvus:19530`）
- `qwen-vl-llm` / `qwen38-llm` 不是 ragbench chart 创建的（无 selector，指向集群内推理服务），迁移时如需保留要单独导出
- 命名规则：所有资源前缀 `{RELEASE}-`，改名需要同步改 PVC 名、Service DNS、`config.vectorStoreUri`

## 5. 数据持久化（StorageClass `local-path`，全部落在节点本地盘）

{table(['PVC', 'StorageClass', '容量', '状态', '所在节点', '宿主机路径', '挂载方'], pvc_rows)}

> local-path 的含义：数据物理上就是节点上的目录（`/data/local-path-provisioner/<pv名>/`，worker-01 上），**没有跨节点冗余**。
> 迁移时必须把目录内容搬走，或在新环境重新灌数据；不能指望 PV 跟着 Pod 漂移。

## 6. ConfigMap

{table(['ConfigMap', 'key'], cm_rows)}

## 7. Secret（共 {len(sec_rows)} 个，不含 Helm release 记录）

{table(['Secret', '类型', 'key'], sec_rows)}

`secrets/app-secrets.yaml` 是明文 base64，按敏感数据保管。

## 8. 其他

- Job：{', '.join(f"`{j['metadata']['name']}`" for j in jobs) or '无'}
- Helm：chart `ragbench-0.1.0`（依赖 milvus 4.0.31），values 见 `helm/values-all.yaml`
- 备份文件索引：`cluster/*.yaml`（原始清单）、`helm/ragbench-0.1.0.tgz`（可直接 helm install）、
  `helm/values-all.yaml`（完整 values）、`images/images.txt`（镜像 digest 列表）、
  `secrets/app-secrets.yaml`（密钥）、`MIGRATION.md`（迁移步骤）
- 外部依赖：DeepSeek API（`https://api.deepseek.com/v1`，key 在 `ragbench-gpu-generation`）、
  集群内 qwen 推理服务（`qwen38-llm`、`qwen-vl-llm`，本备份只含 client secret，不含服务本身）
"""
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(body)
    print(f"written: {out_path}")


if __name__ == "__main__":
    main()
