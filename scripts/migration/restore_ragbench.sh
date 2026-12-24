#!/usr/bin/env bash
# 把 backup_ragbench.sh 产出的备份恢复到另一个集群/机器。
#
# 用法：
#   scripts/restore_ragbench.sh backups/ragbench-migration-20261103-120000
#   scripts/restore_ragbench.sh <备份目录> --node worker-old-01          # 目标节点名和 worker-01 不同
#   scripts/restore_ragbench.sh <备份目录> --skip-models           # 备份没带模型权重
#   scripts/restore_ragbench.sh <备份目录> --values-only           # 只装 chart，不灌数据（空环境）
#
# 约定：目标命名空间/Release 名必须与源环境一致（ragbench-gpu），
#       因为 PVC、Service DNS、Helm 资源名都带这个名字。
set -euo pipefail

BACKUP="${1:-}"; shift || true
[[ -n "$BACKUP" ]] || { echo "用法: $0 <备份目录> [--node NAME] [--skip-models] [--values-only]" >&2; exit 2; }
BACKUP="$(cd "$BACKUP" && pwd)"
NS="${NS:-ragbench-gpu}"
RELEASE="${RELEASE:-ragbench-gpu}"
NODE_OVERRIDE=""
SKIP_MODELS=0
VALUES_ONLY=0
HELPER_IMAGE="${HELPER_IMAGE:-registry.example.com/ragbench/postgres@sha256:eb5185b1e6b8e3597076c8d0fd4493b12166b3ce559c36cf05d5ff683eb36802}"
HELPER_POD="ragbench-restore-helper"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --node) NODE_OVERRIDE="$2"; shift 2 ;;
    --skip-models) SKIP_MODELS=1; shift ;;
    --values-only) VALUES_ONLY=1; shift ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
done

log()  { printf '\n\033[1;32m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[WARN] %s\033[0m\n' "$*"; }
die()  { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

command -v kubectl >/dev/null || die "缺少 kubectl"
command -v helm    >/dev/null || die "缺少 helm"

log "检查备份完整性"
( cd "$BACKUP" && shasum -a 256 -c SHA256SUMS --quiet ) || die "SHA256 校验失败，备份可能损坏"
[[ -f "$BACKUP/helm/values-all.yaml" ]] || die "备份缺少 helm/values-all.yaml"
CHART="$(ls "$BACKUP"/helm/chart-ragbench-*.tgz 2>/dev/null | head -1)" || true
[[ -n "${CHART:-}" ]] || die "备份缺少 chart tgz"

log "目标集群: $(kubectl config current-context)"
kubectl get nodes >/dev/null || die "kubectl 不可用"
TARGET_NODES="$(kubectl get nodes -o name | sed 's|node/||' | tr '\n' ' ')"
echo "    节点: $TARGET_NODES"

# 源环境把工作负载 pin 在 worker-01；目标节点名不同则需要改写 values
VALUES="$BACKUP/helm/values-all.yaml"
if grep -q 'worker-01' "$VALUES"; then
  TARGET_NODE="${NODE_OVERRIDE:-$(kubectl get nodes -o name | sed 's|node/||' | head -1)}"
  if ! kubectl get node "$TARGET_NODE" >/dev/null 2>&1; then
    die "values 里 pin 了 worker-01，但目标集群没有该节点。请用 --node <目标节点名> 指定"
  fi
  if ! kubectl get node worker-01 >/dev/null 2>&1; then
    warn "备份 values 里的 nodeSelector 是 worker-01，目标集群没有此节点，自动改写为 $TARGET_NODE"
    cp "$VALUES" "$BACKUP/helm/values-all.target.yaml"
    sed -i.bak "s/kubernetes.io\/hostname: worker-01/kubernetes.io\/hostname: $TARGET_NODE/g; s/hostname: worker-01/hostname: $TARGET_NODE/g" "$BACKUP/helm/values-all.target.yaml"
    rm -f "$BACKUP/helm/values-all.target.yaml.bak"
    VALUES="$BACKUP/helm/values-all.target.yaml"
  else
    warn "目标集群也存在 worker-01，将沿用备份中的 nodeSelector"
  fi
fi

log "创建命名空间 $NS 并安装 Helm release"
kubectl get ns "$NS" >/dev/null 2>&1 || kubectl create ns "$NS"
# 应用镜像拉取凭据（Harbor），chart 才能拉镜像
kubectl -n "$NS" apply -f "$BACKUP/secrets/app-secrets.yaml" >/dev/null 2>&1 || \
  warn "app-secrets.yaml 应用失败，稍后重试"

helm upgrade --install "$RELEASE" "$CHART" -n "$NS" \
  -f "$VALUES" \
  --timeout 15m --wait=false

DATA_ARCHIVES=(postgres-data.tar.gz etcd-data.tar.gz milvus-data.tar.gz minio-data.tar.gz)
HAVE_DATA=0
for f in "${DATA_ARCHIVES[@]}"; do [[ -f "$BACKUP/data/$f" ]] && HAVE_DATA=1; done
if [[ "$VALUES_ONLY" == "0" && "$HAVE_DATA" == "0" ]]; then
  warn "备份里没有 data/ 目录下的数据归档（清单型备份），自动按 --values-only 恢复空环境"
  VALUES_ONLY=1
fi

if [[ "$VALUES_ONLY" == "1" ]]; then
  log "--values-only：跳过数据恢复。等 Pod Ready 即可使用"
  kubectl -n "$NS" get pods -o wide
  exit 0
fi

log "等待 PVC 创建"
for i in $(seq 1 60); do
  cnt="$(kubectl -n "$NS" get pvc --no-headers 2>/dev/null | wc -l | tr -d ' ')"
  (( cnt >= 8 )) && break
  sleep 5
done
kubectl -n "$NS" get pvc

log "停止所有工作负载，准备灌数据"
kubectl -n "$NS" scale deploy,sts --all --replicas=0 >/dev/null 2>&1 || true
for i in $(seq 1 60); do
  left="$(kubectl -n "$NS" get pods --no-headers 2>/dev/null | grep -vc 'Completed' || true)"
  [[ "$left" == "0" ]] && break
  sleep 3
done
kubectl -n "$NS" delete pod --all --grace-period=30 --wait=true >/dev/null 2>&1 || true

helper() { # helper <claim>
  kubectl -n "$NS" delete pod "$HELPER_POD" --ignore-not-found >/dev/null 2>&1 || true
  kubectl -n "$NS" apply -f - >/dev/null <<EOF
apiVersion: v1
kind: Pod
metadata:
  name: $HELPER_POD
  namespace: $NS
  labels: {app: ragbench-restore-helper}
spec:
  restartPolicy: Never
  securityContext: {runAsUser: 0}
  containers:
    - name: tar
      image: $HELPER_IMAGE
      command: ["sleep", "infinity"]
      volumeMounts:
        - {name: pvc, mountPath: /pvc}
      resources: {requests: {cpu: 100m, memory: 128Mi}, limits: {cpu: "1", memory: 512Mi}}
  volumes:
    - name: pvc
      persistentVolumeClaim: {claimName: "$1"}
EOF
  kubectl -n "$NS" wait --for=condition=Ready "pod/$HELPER_POD" --timeout=300s >/dev/null
}

load_pvc() { # load_pvc <claim> <archive> <gzip|plain>
  local claim="$1" arc="$2" mode="$3"
  log "恢复 PVC $claim <- $(basename "$arc")"
  [[ -f "$arc" ]] || { warn "缺少 $(basename "$arc")，跳过 $claim"; return 0; }
  helper "$claim"
  kubectl -n "$NS" exec "$HELPER_POD" -- sh -c 'rm -rf /pvc/* /pvc/.[!.]* /pvc/..?* 2>/dev/null; true'
  if [[ "$mode" == "gzip" ]]; then
    kubectl -n "$NS" exec -i "$HELPER_POD" -- tar xzf - -C /pvc < "$arc"
  else
    kubectl -n "$NS" exec -i "$HELPER_POD" -- tar xf - -C /pvc < "$arc"
  fi
  kubectl -n "$NS" delete pod "$HELPER_POD" --wait=false >/dev/null 2>&1 || true
  echo "    done"
}

if [[ "$SKIP_MODELS" == "0" ]]; then
  load_pvc ragbench-gpu-model          "$BACKUP/data/models-embedding.tar" plain
  load_pvc ragbench-gpu-reranker-model "$BACKUP/data/models-reranker.tar"  plain
  load_pvc ragbench-gpu-media-model    "$BACKUP/data/models-media.tar"     plain
else
  warn "--skip-models：模型 PVC 留空。请在目标环境执行 deploy/environments/gpu/model-bootstrap.yaml 里的下载 Job，否则 embedding/reranker 会启动失败"
fi

load_pvc data-ragbench-gpu-ragbench-postgres-0 "$BACKUP/data/postgres-data.tar.gz" gzip
load_pvc data-ragbench-gpu-etcd-0               "$BACKUP/data/etcd-data.tar.gz"     gzip
load_pvc ragbench-gpu-milvus                    "$BACKUP/data/milvus-data.tar.gz"   gzip
load_pvc ragbench-gpu-minio                     "$BACKUP/data/minio-data.tar.gz"    gzip

log "覆盖回原密钥（保证 postgres/minio 密码与恢复的数据目录一致）"
kubectl -n "$NS" apply -f "$BACKUP/secrets/app-secrets.yaml"

log "按备份记录恢复副本数"
python3 - "$BACKUP/cluster/replicas.json" "$NS" <<'PY' > /tmp/ragbench-restore-scale.sh
import json, sys
path, ns = sys.argv[1], sys.argv[2]
d = json.load(open(path))
lines = []
for it in d["items"]:
    kind = it["kind"].lower()
    name = it["metadata"]["name"]
    replicas = it.get("spec", {}).get("replicas", 1)
    lines.append(f"kubectl -n {ns} scale {kind}/{name} --replicas={replicas}")
print("\n".join(lines))
PY
bash /tmp/ragbench-restore-scale.sh

log "等待工作负载就绪"
kubectl -n "$NS" wait --for=condition=Ready pod -l app.kubernetes.io/instance="$RELEASE" --timeout=600s 2>/dev/null || true
kubectl -n "$NS" get pods -o wide

log "恢复完成。自检："
echo "  kubectl -n $NS port-forward svc/${RELEASE}-ragbench-gateway 18000:8000"
echo "  curl -s localhost:18000/healthz"
echo "  kubectl -n $NS logs deploy/${RELEASE}-ragbench-gateway --tail=50"
