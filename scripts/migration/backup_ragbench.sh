#!/usr/bin/env bash
# 备份 ragbench-gpu 整套环境（k8s 资源 + Helm + 密钥 + 业务数据 + 模型权重），用于迁移到另一台机器/另一个集群。
#
# 用法：
#   scripts/migration/backup_ragbench.sh                 # 默认包含模型权重（约 8~9 GB）
#   WITH_MODELS=0 scripts/migration/backup_ragbench.sh   # 只备清单/数据，模型在新环境重新下载
#   OUT=backups/my-copy scripts/migration/backup_ragbench.sh
#
# 依赖：kubectl（当前 context 指向 control-plane-01/worker-01 集群）、helm、python3、shasum
# 备份期间会有约 1~3 分钟写入停写窗口（milvus / gateway / ingestion / retrieval 缩到 0），
# 脚本结束（含异常退出）会自动把副本数恢复。
set -euo pipefail

NS="${NS:-ragbench-gpu}"
RELEASE="${RELEASE:-ragbench-gpu}"
WITH_MODELS="${WITH_MODELS:-1}"
WITH_DATA="${WITH_DATA:-1}"
WITH_HELM_HISTORY="${WITH_HELM_HISTORY:-1}"
OUT="${OUT:-backups/ragbench-migration-$(date +%Y%m%d-%H%M%S)}"
HELPER_IMAGE="${HELPER_IMAGE:-registry.example.com/ragbench/postgres@sha256:eb5185b1e6b8e3597076c8d0fd4493b12166b3ce559c36cf05d5ff683eb36802}"
HELPER_POD="ragbench-backup-helper"
SNAPSHOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

log()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
info() { printf '    %s\n' "$*"; }
die()  { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

command -v kubectl >/dev/null || die "缺少 kubectl"
command -v helm    >/dev/null || die "缺少 helm"
command -v python3 >/dev/null || die "缺少 python3"
command -v shasum  >/dev/null || die "缺少 shasum"

kubectl get ns "$NS" >/dev/null 2>&1 || die "命名空间 $NS 不存在（当前 context: $(kubectl config current-context)）"
CTX="$(kubectl config current-context)"
mkdir -p "$OUT"/{meta,cluster,helm,secrets,data,images,scripts}
OUT_ABS="$(cd "$OUT" && pwd)"

# ---------------------------------------------------------------- 副本数记录 / 恢复
SCALED_DOWN=0
declare -a SAVED_SCALES=()

save_and_scale_down() {
  # 只缩容"写入侧"工作负载，postgres/etcd/minio 保持运行以便 dump
  local targets=(deploy/ragbench-gpu-ragbench-gateway deploy/ragbench-gpu-ragbench-ingestion
                 deploy/ragbench-gpu-ragbench-retrieval deploy/ragbench-gpu-ragbench-milvus-standalone
                 deploy/ragbench-gpu-ragbench-embedding-audio deploy/ragbench-gpu-ragbench-embedding-composite
                 deploy/ragbench-gpu-ragbench-embedding-image deploy/ragbench-gpu-ragbench-embedding-text
                 deploy/ragbench-gpu-ragbench-embedding-video deploy/ragbench-gpu-ragbench-reranker
                 deploy/ragbench-gpu-ragbench-media-preprocess)
  local t n
  for t in "${targets[@]}"; do
    n="$(kubectl -n "$NS" get "$t" -o jsonpath='{.spec.replicas}' 2>/dev/null || true)"
    [[ -z "$n" ]] && continue
    SAVED_SCALES+=("$t=$n")
    kubectl -n "$NS" scale "$t" --replicas=0 >/dev/null
  done
  SCALED_DOWN=1
  info "已缩容：${SAVED_SCALES[*]}"
  kubectl -n "$NS" wait --for=delete pod -l 'app.kubernetes.io/component in (gateway,ingestion,retrieval,milvus,embedding,reranker,media-preprocess)' --timeout=180s >/dev/null 2>&1 || true
  # 逐个确认（label 选择器未必覆盖全部）
  local deadline=$((SECONDS + 180))
  while (( SECONDS < deadline )); do
    local left
    left="$(kubectl -n "$NS" get pods --no-headers 2>/dev/null | grep -Ec 'gateway|ingestion|retrieval|milvus|embedding|reranker|media-preprocess' || true)"
    [[ "$left" == "0" ]] && break
    sleep 3
  done
  info "写入侧 Pod 已停止"
}

resume_scales() {
  (( SCALED_DOWN )) || return 0
  local pair t n
  for pair in "${SAVED_SCALES[@]}"; do
    t="${pair%%=*}"; n="${pair##*=}"
    kubectl -n "$NS" scale "$t" --replicas="$n" >/dev/null 2>&1 || true
  done
  SCALED_DOWN=0
  info "已恢复副本数：${SAVED_SCALES[*]}"
}

cleanup() {
  kubectl -n "$NS" delete pod "$HELPER_POD" --ignore-not-found --wait=false >/dev/null 2>&1 || true
  resume_scales
}
trap cleanup EXIT
trap 'echo "备份中断" >&2; exit 130' INT TERM

# ---------------------------------------------------------------- 辅助函数
pv_node_for_claim() {
  # 从 PV 的 nodeAffinity 里取 local-path 所在节点
  kubectl get pv -o json | python3 -c '
import json,sys
claim=sys.argv[1]
data=json.load(sys.stdin)
for pv in data["items"]:
    ref=pv["spec"].get("claimRef") or {}
    if ref.get("name")==claim:
        try:
            terms=pv["spec"]["nodeAffinity"]["required"]["nodeSelectorTerms"]
            for t in terms:
                for e in t.get("matchExpressions",[]):
                    if e["key"]=="kubernetes.io/hostname":
                        print(e["values"][0]); raise SystemExit
        except Exception:
            pass
        print(pv.get("metadata",{}).get("annotations",{}).get("volume.kubernetes.io/selected-node",""))
        raise SystemExit
' "$1"
}

create_helper_pod() {
  local claim="$1" node="$2"
  kubectl -n "$NS" delete pod "$HELPER_POD" --ignore-not-found >/dev/null 2>&1 || true
  kubectl -n "$NS" apply -f - >/dev/null <<EOF
apiVersion: v1
kind: Pod
metadata:
  name: $HELPER_POD
  namespace: $NS
  labels: {app: ragbench-backup-helper}
spec:
  restartPolicy: Never
  securityContext: {runAsUser: 0}
  nodeSelector: {kubernetes.io/hostname: "$node"}
  tolerations: [{operator: Exists}]
  containers:
    - name: tar
      image: $HELPER_IMAGE
      command: ["sleep", "infinity"]
      volumeMounts:
        - {name: pvc, mountPath: /pvc}
      resources: {requests: {cpu: 100m, memory: 128Mi}, limits: {cpu: "1", memory: 512Mi}}
  volumes:
    - name: pvc
      persistentVolumeClaim: {claimName: "$claim"}
EOF
  kubectl -n "$NS" wait --for=condition=Ready "pod/$HELPER_POD" --timeout=180s >/dev/null
}

tar_pvc_to() {
  # tar_pvc_to <claim> <output-file> [gzip]
  local claim="$1" out="$2" gz="${3:-gzip}"
  local node; node="$(pv_node_for_claim "$claim")"
  [[ -n "$node" ]] || die "找不到 $claim 所在节点"
  log "打包 PVC ${claim}（节点 ${node}） -> $(basename "$out")"
  create_helper_pod "$claim" "$node"
  if [[ "$gz" == "gzip" ]]; then
    kubectl -n "$NS" exec "$HELPER_POD" -- tar czf - -C /pvc . > "$out"
  else
    kubectl -n "$NS" exec "$HELPER_POD" -- tar cf - -C /pvc . > "$out"
  fi
  kubectl -n "$NS" delete pod "$HELPER_POD" --wait=false >/dev/null 2>&1 || true
  [[ -s "$out" ]] || die "PVC $claim 打包结果为空"
  info "大小: $(du -h "$out" | cut -f1)"
}

wait_pod_gone() { # wait_pod_gone <pod-name>
  local deadline=$((SECONDS + 180))
  while (( SECONDS < deadline )); do
    kubectl -n "$NS" get pod "$1" >/dev/null 2>&1 || return 0
    sleep 2
  done
  die "Pod $1 未在 180s 内退出"
}

scale_to_zero() { # scale_to_zero <deploy/xxx|sts/xxx>
  local t="$1" n
  n="$(kubectl -n "$NS" get "$t" -o jsonpath='{.spec.replicas}')"
  SAVED_SCALES+=("$t=$n")
  kubectl -n "$NS" scale "$t" --replicas=0 >/dev/null
  info "scale $t: $n -> 0"
}

# ---------------------------------------------------------------- 0. 预检
log "备份目标目录: $OUT_ABS"
info "context=$CTX  namespace=$NS  release=$RELEASE  models=$WITH_MODELS  data=$WITH_DATA"
NEED_KB=$(( (WITH_MODELS ? 9500000 : 1200000) ))
AVAIL_KB="$(df -Pk "$SNAPSHOT_DIR" | awk 'NR==2{print $4}')"
if (( AVAIL_KB < NEED_KB )); then
  die "本地磁盘空间不足：需要约 $((NEED_KB/1024/1024)) GiB，可用 $((AVAIL_KB/1024/1024)) GiB。可用 WITH_MODELS=0 或 OUT=/外置盘/... 重跑"
fi

# ---------------------------------------------------------------- 1. 元信息
log "采集集群元信息"
kubectl version -o yaml > "$OUT/meta/kubectl-version.yaml" 2>/dev/null || true
kubectl config current-context > "$OUT/meta/context.txt"
kubectl get nodes -o wide > "$OUT/meta/nodes.txt" 2>&1
kubectl get nodes -o yaml > "$OUT/meta/nodes.yaml" 2>&1
kubectl get ns > "$OUT/meta/namespaces.txt" 2>&1
kubectl get sc -o yaml > "$OUT/meta/storageclasses.yaml" 2>&1
kubectl get pv -o yaml > "$OUT/meta/persistentvolumes.yaml" 2>&1
kubectl -n "$NS" get events --sort-by=.lastTimestamp > "$OUT/meta/events-tail.txt" 2>&1 || true
kubectl api-resources --namespaced=true -o name > "$OUT/meta/namespaced-api-resources.txt" 2>&1 || true

# ---------------------------------------------------------------- 2. 清单
log "导出 k8s 清单"
for pair in \
  "deploy,statefulset,daemonset:workloads" \
  "service,endpoints:services" \
  "configmap:configmaps" \
  "pvc:persistentvolumeclaims" \
  "serviceaccount,role,rolebinding:rbac" \
  "networkpolicy,ingress,pdb,hpa,limitrange,resourcequota:policy" \
  "job,cronjob:jobs"; do
  res="${pair%%:*}"; name="${pair##*:}"
  kubectl -n "$NS" get "$res" -o yaml > "$OUT/cluster/$name.yaml" 2>/dev/null || true
done
kubectl -n "$NS" get all -o wide > "$OUT/cluster/get-all.txt" 2>&1
kubectl -n "$NS" get pods -o wide > "$OUT/cluster/pods.txt" 2>&1
kubectl -n "$NS" describe pods > "$OUT/cluster/describe-pods.txt" 2>&1 || true
kubectl -n "$NS" get deploy,sts -o json > "$OUT/cluster/replicas.json" 2>&1

# 应用密钥（排除 Helm 自己存的 release 记录）
kubectl -n "$NS" get secret --field-selector 'type!=helm.sh/release.v1' -o yaml > "$OUT/secrets/app-secrets.yaml" 2>/dev/null || true
if [[ "$WITH_HELM_HISTORY" == "1" ]]; then
  kubectl -n "$NS" get secret -l "owner=helm,name=$RELEASE" -o yaml > "$OUT/secrets/helm-release-history.yaml" 2>/dev/null || true
fi
chmod 600 "$OUT/secrets/"*.yaml 2>/dev/null || true

# ---------------------------------------------------------------- 3. Helm
log "导出 Helm release（chart + values + manifest + history）"
helm -n "$NS" list -o yaml > "$OUT/helm/releases.yaml" 2>&1
helm -n "$NS" get values "$RELEASE" -a > "$OUT/helm/values-all.yaml" 2>&1
helm -n "$NS" get values "$RELEASE" > "$OUT/helm/values-user-supplied.yaml" 2>&1
helm -n "$NS" get manifest "$RELEASE" > "$OUT/helm/rendered-manifest.yaml" 2>&1
helm -n "$NS" get metadata "$RELEASE" -o yaml > "$OUT/helm/metadata.yaml" 2>&1
helm -n "$NS" history "$RELEASE" -o yaml > "$OUT/helm/history.yaml" 2>&1
helm -n "$NS" status "$RELEASE" > "$OUT/helm/status.txt" 2>&1
if [[ -d "$SNAPSHOT_DIR/deploy/helm/ragbench" ]]; then
  # 用 helm package 生成标准 chart 包（直接 tar 目录 helm 加载不了），依赖 milvus 已在 charts/ 里
  PKG_TMP="$(mktemp -d)"
  helm package "$SNAPSHOT_DIR/deploy/helm/ragbench" -d "$PKG_TMP" >/dev/null
  cp "$PKG_TMP"/ragbench-*.tgz "$OUT/helm/"
  rm -rf "$PKG_TMP"
  # 同时留一份源码目录，便于对比/改 values
  tar czf "$OUT/helm/chart-ragbench-0.1.0-src.tgz" -C "$SNAPSHOT_DIR/deploy/helm" ragbench
  [[ -f "$SNAPSHOT_DIR/deploy/environments/gpu/values.yaml" ]] && cp "$SNAPSHOT_DIR/deploy/environments/gpu/values.yaml" "$OUT/helm/environment-gpu-values.yaml"
  info "chart 已打包: $(ls "$OUT/helm" | grep '^ragbench-.*\.tgz$')"
fi

# ---------------------------------------------------------------- 4. 镜像
log "记录镜像清单"
kubectl -n "$NS" get pods -o json | python3 -c '
import json,sys
d=json.load(sys.stdin)
seen=set()
for p in d["items"]:
    for c in p["spec"].get("containers",[])+p["spec"].get("initContainers",[]):
        img=c["image"]; seen.add((img, c.get("imagePullPolicy")))
for img,pol in sorted(seen):
    print(f"{img}\t{pol}")
' > "$OUT/images/images.txt"
cat > "$OUT/images/pull-on-new-cluster.sh" <<'EOS'
#!/usr/bin/env bash
# 在目标机器/集群节点上执行：按 digest 预拉镜像（需要能访问 Harbor 并有 harbor-credentials 里的账号）
set -euo pipefail
cd "$(dirname "$0")"
while IFS=$'\t' read -r img pol; do
  [[ -z "$img" ]] && continue
  echo "==> docker pull $img"
  docker pull "$img" || echo "!! 拉取失败，检查网络/Harbor 凭据: $img" >&2
done < images.txt
EOS
chmod +x "$OUT/images/pull-on-new-cluster.sh"
cat > "$OUT/images/export-images.sh" <<'EOS'
#!/usr/bin/env bash
# 可选：目标集群完全无法访问 Harbor 时，在能访问 Harbor 的机器上导出镜像 tar，再 scp 到目标机器导入。
# 镜像体积较大（GPU 镜像单个数 GB），确认磁盘后再执行。
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p tars
while IFS=$'\t' read -r img _; do
  [[ -z "$img" ]] && continue
  f="tars/$(echo "$img" | tr '/:@' '___').tar"
  [[ -f "$f" ]] && continue
  echo "==> docker save $img -o $f"
  docker pull "$img"
  docker save "$img" -o "$f"
done < images.txt
EOS
chmod +x "$OUT/images/export-images.sh"

if [[ "$WITH_DATA" == "1" ]]; then
  # ---------------------------------------------------------------- 5. 模型权重（只读挂载，热备安全）
  if [[ "$WITH_MODELS" == "1" ]]; then
    log "备份模型权重（约 8.3 GB，走 kubectl exec 流式打包，耗时几分钟）"
    tar_from_pod() { # tar_from_pod <pod-ref> <container> <src-dir> <out>
      local ref="$1" c="$2" src="$3" out="$4"
      kubectl -n "$NS" exec "$ref" -c "$c" -- tar cf - -C "$(dirname "$src")" "$(basename "$src")" > "$out"
      [[ -s "$out" ]] || die "打包 $src 失败"
      info "$(basename "$out"): $(du -h "$out" | cut -f1)"
    }
    # 模型权重是 safetensors，gzip 压缩收益几乎为零，直接 tar 更快
    tar_pvc_to ragbench-gpu-model           "$OUT/data/models-embedding.tar" plain
    tar_pvc_to ragbench-gpu-reranker-model  "$OUT/data/models-reranker.tar" plain
    tar_pvc_to ragbench-gpu-media-model     "$OUT/data/models-media.tar" plain
  else
    info "跳过模型权重（WITH_MODELS=0），新环境可用 deploy/environments/gpu/model-bootstrap.yaml 重新下载"
  fi

  # ---------------------------------------------------------------- 6. 业务数据（短暂停写）
  log "备份业务数据（停写窗口开始）"
  # minio 先热备（为空也无所谓）
  kubectl -n "$NS" exec deploy/ragbench-gpu-minio -- tar czf - -C /data . > "$OUT/data/minio-data.tar.gz" 2>/dev/null || true

  save_and_scale_down

  log "pg_dump（ragbench 库）"
  kubectl -n "$NS" exec ragbench-gpu-ragbench-postgres-0 -- \
    pg_dump -U ragbench -d ragbench -Fc --no-owner --no-privileges > "$OUT/data/postgres-ragbench.dump"
  kubectl -n "$NS" exec ragbench-gpu-ragbench-postgres-0 -- \
    pg_dumpall -U ragbench --globals-only > "$OUT/data/postgres-globals.sql"
  kubectl -n "$NS" exec ragbench-gpu-ragbench-postgres-0 -- \
    psql -U ragbench -d ragbench -c '\dt+' > "$OUT/data/postgres-tables.txt" 2>&1 || true
  info "postgres-ragbench.dump: $(du -h "$OUT/data/postgres-ragbench.dump" | cut -f1)"

  log "etcd 快照（milvus 已停止，元数据静止）"
  kubectl -n "$NS" exec ragbench-gpu-etcd-0 -- \
    sh -c 'etcdctl --endpoints=http://127.0.0.1:2379 snapshot save /tmp/etcd-snapshot.db >/dev/null && echo saved'
  kubectl -n "$NS" exec ragbench-gpu-etcd-0 -- cat /tmp/etcd-snapshot.db > "$OUT/data/etcd-snapshot.db"
  kubectl -n "$NS" exec ragbench-gpu-etcd-0 -- sh -c 'rm -f /tmp/etcd-snapshot.db' || true
  info "etcd-snapshot.db: $(du -h "$OUT/data/etcd-snapshot.db" | cut -f1)"

  log "milvus 数据目录（已停写）"
  tar_pvc_to ragbench-gpu-milvus "$OUT/data/milvus-data.tar.gz" gzip

  log "postgres 原始数据目录（停库后打包，整机恢复路径；pg_dump 作为跨版本/单库恢复路径）"
  scale_to_zero sts/ragbench-gpu-ragbench-postgres
  wait_pod_gone ragbench-gpu-ragbench-postgres-0
  tar_pvc_to data-ragbench-gpu-ragbench-postgres-0 "$OUT/data/postgres-data.tar.gz" gzip

  log "etcd 原始数据目录（停服后打包，整机恢复路径；snapshot 作为兜底）"
  scale_to_zero sts/ragbench-gpu-etcd
  wait_pod_gone ragbench-gpu-etcd-0
  tar_pvc_to data-ragbench-gpu-etcd-0 "$OUT/data/etcd-data.tar.gz" gzip

  resume_scales
  log "停写窗口结束，等待工作负载恢复"
  kubectl -n "$NS" rollout status deploy/ragbench-gpu-ragbench-gateway --timeout=300s >/dev/null 2>&1 || true
  kubectl -n "$NS" get pods > "$OUT/meta/pods-after-backup.txt" 2>&1

else
  info "WITH_DATA=0：跳过 PVC/数据库数据，仅备份清单（清单 + Helm + 密钥 + 镜像）"
fi

# ---------------------------------------------------------------- 7. 校验与说明
log "生成校验和与 README"
[[ "$WITH_HELM_HISTORY" == "1" && -f "$OUT/secrets/helm-release-history.yaml" ]] && chmod 600 "$OUT/secrets/helm-release-history.yaml"

cp "$SNAPSHOT_DIR/scripts/migration/restore_ragbench.sh" "$OUT/scripts/" 2>/dev/null || true
chmod +x "$OUT/scripts/"*.sh 2>/dev/null || true
cp "$SNAPSHOT_DIR/scripts/migration/MIGRATION.md" "$OUT/MIGRATION.md" 2>/dev/null || true

( cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 shasum -a 256 > SHA256SUMS )

TOTAL="$(du -sh "$OUT" | cut -f1)"
log "备份完成: ${OUT_ABS}（${TOTAL}）"
{
  echo "# ragbench-gpu 迁移备份"
  echo
  echo "- 时间: $(date '+%F %T %Z')"
  echo "- 源集群 context: $CTX"
  echo "- 命名空间 / Helm release: $NS / ${RELEASE}（revision $(helm -n "$NS" history "$RELEASE" 2>/dev/null | tail -1 | awk '{print $1}')）"
  echo "- 节点: $(kubectl get nodes --no-headers | awk '{print $1}' | tr '\n' ' ')"
  echo "- 含模型权重: $WITH_MODELS"
  echo "- 总大小: $TOTAL"
  echo
  echo "## 目录"
  echo '```'
  ( cd "$OUT" && find . -maxdepth 2 -type f | sort | head -60 )
  echo '```'
  echo
  echo "恢复步骤见 MIGRATION.md 与 scripts/restore_ragbench.sh。"
} > "$OUT/README.md"

echo
echo "下一步：目标机器上执行"
echo "  scripts/restore_ragbench.sh $OUT_ABS"
