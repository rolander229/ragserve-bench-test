#!/usr/bin/env bash
# 在 worker-01 节点本地盘上打包 ragbench-gpu 的业务数据 + 模型权重（不经过 API server 传输）。
#
# 产物：节点上的 /data/ragbench-migration/<时间戳>/data/*.tar(.gz)
#       — models-embedding.tar / models-reranker.tar / models-media.tar（模型，plain tar）
#       — milvus-data.tar.gz / minio-data.tar.gz / postgres-data.tar.gz / etcd-data.tar.gz
#       — postgres-ragbench.dump + postgres-globals.sql（逻辑备份兜底）
#       — etcd-snapshot.db（兜底）、SHA256SUMS、README.txt
#
# 用法：scripts/migration/pack_on_node.sh
#       NODE=worker-01 DEST=/data/ragbench-migration scripts/migration/pack_on_node.sh
#
# 停写窗口约 3~6 分钟（milvus/postgres/etcd 会短暂停止），脚本异常退出会自动恢复副本数。
set -euo pipefail

NS="${NS:-ragbench-gpu}"
NODE="${NODE:-worker-01}"
BASE_DEST="${DEST:-/data/ragbench-migration}"
STAMP="$(date +%Y%m%d-%H%M)"
DEST="${BASE_DEST}/${STAMP}"
HELPER_IMAGE="${HELPER_IMAGE:-registry.example.com/ragbench/postgres@sha256:eb5185b1e6b8e3597076c8d0fd4493b12166b3ce559c36cf05d5ff683eb36802}"
ETCD_IMAGE="${ETCD_IMAGE:-registry.example.com/ragbench/etcd@sha256:102aac62827b402b9f66a53fd10299c8bcf352740ece6721418f1ff230a7f225}"

log()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
info() { printf '    %s\n' "$*"; }
die()  { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

declare -a SAVED=()
SCALED=0

record_scale() {
  local n
  n="$(kubectl -n "$NS" get "$1" -o jsonpath='{.spec.replicas}' 2>/dev/null)" || return 0
  [[ -z "$n" ]] && return 0
  SAVED+=("$1=$n")
}
scale0() { record_scale "$1"; kubectl -n "$NS" scale "$1" --replicas=0 >/dev/null; }
resume() {
  (( SCALED )) || return 0
  local pair
  for pair in "${SAVED[@]}"; do
    kubectl -n "$NS" scale "${pair%%=*}" --replicas="${pair##*=}" >/dev/null 2>&1 || true
  done
  SCALED=0
  info "已恢复副本数"
}
TMP="$(mktemp -d)"
cleanup() { resume; kubectl -n "$NS" delete pod node-disk-check --ignore-not-found >/dev/null 2>&1 || true; rm -rf "$TMP"; }
trap cleanup EXIT
trap 'echo interrupted >&2; exit 130' INT TERM

wait_gone() { # wait_gone <pod>
  local i
  for i in $(seq 1 90); do kubectl -n "$NS" get pod "$1" >/dev/null 2>&1 || return 0; sleep 2; done
  die "Pod $1 未退出"
}

run_job() { # run_job <name> <manifest-file>
  local name="$1" f="$2"
  kubectl -n "$NS" delete job "$name" --ignore-not-found >/dev/null 2>&1 || true
  kubectl apply -f "$f" >/dev/null
  if ! kubectl -n "$NS" wait --for=condition=complete "job/$name" --timeout=3600s >/dev/null; then
    kubectl -n "$NS" logs "job/$name" --all-containers --tail=50 || true
    die "Job $name 失败"
  fi
  info "Job $name 完成"
  kubectl -n "$NS" delete job "$name" --ignore-not-found >/dev/null 2>&1 || true
}

log "预检"
kubectl get ns "$NS" >/dev/null
kubectl get node "$NODE" >/dev/null || die "节点 $NODE 不存在"
kubectl -n "$NS" delete pod ragbench-disk-check --ignore-not-found >/dev/null 2>&1 || true
kubectl -n "$NS" run ragbench-disk-check --image="$HELPER_IMAGE" --restart=Never \
  --overrides="{\"spec\":{\"nodeSelector\":{\"kubernetes.io/hostname\":\"$NODE\"},\"securityContext\":{\"runAsUser\":0},\"containers\":[{\"name\":\"c\",\"image\":\"$HELPER_IMAGE\",\"command\":[\"sh\",\"-c\",\"df -BG --output=avail /data | tail -1\"],\"volumeMounts\":[{\"name\":\"h\",\"mountPath\":\"/data\"}]}],\"volumes\":[{\"name\":\"h\",\"hostPath\":{\"path\":\"/data\"}}]}}" >/dev/null 2>&1 || true
kubectl -n "$NS" wait --for=jsonpath='{.status.phase}'=Succeeded pod/ragbench-disk-check --timeout=180s >/dev/null 2>&1 || true
AVAIL="$(kubectl -n "$NS" logs ragbench-disk-check 2>/dev/null | tr -dc '0-9' || true)"
kubectl -n "$NS" delete pod ragbench-disk-check --ignore-not-found >/dev/null 2>&1 || true
info "节点 $NODE /data 可用: ${AVAIL:-?} GiB"
if [[ -n "${AVAIL:-}" ]] && (( AVAIL < 12 )); then die "节点 /data 可用空间不足 12 GiB"; fi

log "缩容写入侧工作负载（开始停写）"
SCALED=1
for t in deploy/ragbench-gpu-ragbench-gateway deploy/ragbench-gpu-ragbench-ingestion \
         deploy/ragbench-gpu-ragbench-retrieval deploy/ragbench-gpu-milvus-standalone \
         deploy/ragbench-gpu-ragbench-embedding-audio deploy/ragbench-gpu-ragbench-embedding-composite \
         deploy/ragbench-gpu-ragbench-embedding-image deploy/ragbench-gpu-ragbench-embedding-text \
         deploy/ragbench-gpu-ragbench-embedding-video deploy/ragbench-gpu-ragbench-reranker \
         deploy/ragbench-gpu-ragbench-media-preprocess; do
  scale0 "$t"
done
SCALED=1
sleep 8
kubectl -n "$NS" get pods --no-headers 2>/dev/null | grep -E 'gateway|ingestion|retrieval|milvus|embedding|reranker|media' || true

log "Job A：pg_dump（postgres 仍在线，逻辑备份）"
cat > "$TMP/job-dump.yaml" <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: ragbench-pack-pgdump
  namespace: $NS
spec:
  backoffLimit: 0
  ttlSecondsAfterFinished: 86400
  template:
    spec:
      restartPolicy: Never
      nodeSelector: {kubernetes.io/hostname: "$NODE"}
      securityContext: {runAsUser: 0}
      containers:
        - name: dump
          image: $HELPER_IMAGE
          command: ["bash","-c"]
          args:
            - |
              set -e
              mkdir -p "$DEST/data"
              pg_dump -h ragbench-gpu-ragbench-postgres -U ragbench -d ragbench -Fc --no-owner --no-privileges -f "$DEST/data/postgres-ragbench.dump"
              pg_dumpall -h ragbench-gpu-ragbench-postgres -U ragbench --globals-only > "$DEST/data/postgres-globals.sql"
              ls -lh "$DEST/data"
          env:
            - {name: PGPASSWORD, valueFrom: {secretKeyRef: {name: ragbench-gpu-postgres, key: password}}}
          volumeMounts: [{name: host, mountPath: /data}]
      volumes:
        - name: host
          hostPath: {path: /data}
EOF
run_job ragbench-pack-pgdump "$TMP/job-dump.yaml"

log "Job B：etcd 快照（milvus 已停，元数据静止）"
cat > "$TMP/job-etcd.yaml" <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: ragbench-pack-etcd
  namespace: $NS
spec:
  backoffLimit: 0
  ttlSecondsAfterFinished: 86400
  template:
    spec:
      restartPolicy: Never
      nodeSelector: {kubernetes.io/hostname: "$NODE"}
      securityContext: {runAsUser: 0}
      containers:
        - name: snap
          image: $ETCD_IMAGE
          command: ["sh","-c"]
          args:
            - |
              set -e
              mkdir -p "$DEST/data"
              ETCDCTL="\$(command -v etcdctl || echo /opt/bitnami/etcd/bin/etcdctl)"
              ETCDCTL_API=3 "\$ETCDCTL" --endpoints=http://ragbench-gpu-etcd:2379 snapshot save "$DEST/data/etcd-snapshot.db"
              ETCDCTL_API=3 "\$ETCDCTL" --endpoints=http://ragbench-gpu-etcd:2379 snapshot status "$DEST/data/etcd-snapshot.db" -w table
          volumeMounts: [{name: host, mountPath: /data}]
      volumes:
        - name: host
          hostPath: {path: /data}
EOF
run_job ragbench-pack-etcd "$TMP/job-etcd.yaml"

log "停 postgres / etcd，准备打原始数据目录"
scale0 sts/ragbench-gpu-ragbench-postgres
scale0 sts/ragbench-gpu-etcd
wait_gone ragbench-gpu-ragbench-postgres-0
wait_gone ragbench-gpu-etcd-0
info "postgres / etcd 已停止"

log "Job C：打包所有 PVC 数据目录（节点本地盘，约 9 GB）"
cat > "$TMP/job-tar.yaml" <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: ragbench-pack-tar
  namespace: $NS
spec:
  backoffLimit: 0
  ttlSecondsAfterFinished: 86400
  template:
    spec:
      restartPolicy: Never
      nodeSelector: {kubernetes.io/hostname: "$NODE"}
      securityContext: {runAsUser: 0}
      containers:
        - name: tar
          image: $HELPER_IMAGE
          command: ["bash","-c"]
          args:
            - |
              set -euo pipefail
              D="$DEST/data"
              mkdir -p "\$D"
              dir_of() { ls -d /data/local-path-provisioner/*_ragbench-lmh_\$1 | head -1; }
              tar cf "\$D/models-embedding.tar"  -C "\$(dir_of ragbench-gpu-model)" .
              tar cf "\$D/models-reranker.tar"   -C "\$(dir_of ragbench-gpu-reranker-model)" .
              tar cf "\$D/models-media.tar"      -C "\$(dir_of ragbench-gpu-media-model)" .
              tar czf "\$D/milvus-data.tar.gz"   -C "\$(dir_of ragbench-gpu-milvus)" .
              tar czf "\$D/minio-data.tar.gz"    -C "\$(dir_of ragbench-gpu-minio)" .
              tar czf "\$D/postgres-data.tar.gz" -C "\$(dir_of data-ragbench-gpu-ragbench-postgres-0)" .
              tar czf "\$D/etcd-data.tar.gz"     -C "\$(dir_of data-ragbench-gpu-etcd-0)" .
              cd "\$D"
              sha256sum *.tar *.tar.gz *.dump *.sql *.db > SHA256SUMS
              {
                echo "# ragbench-gpu node-local pack"
                echo "time: \$(date '+%F %T %Z')"
                echo "node: $NODE"
                echo "dest: $DEST"
                echo
                du -sh "\$D"/* | sort -k2
              } > README.txt
              cat README.txt
          resources: {requests: {cpu: "500m", memory: 256Mi}, limits: {cpu: "2", memory: 1Gi}}
          volumeMounts: [{name: host, mountPath: /data}]
      volumes:
        - name: host
          hostPath: {path: /data}
EOF
run_job ragbench-pack-tar "$TMP/job-tar.yaml"

log "恢复工作负载"
resume
kubectl -n "$NS" rollout status deploy/ragbench-gpu-ragbench-gateway --timeout=600s >/dev/null 2>&1 || true
kubectl -n "$NS" get pods --no-headers | awk '{print $1, $2, $3}'

log "校验节点上的产物"
VERIFY_POD="pack-verify-$STAMP"
kubectl -n "$NS" delete pod "$VERIFY_POD" --ignore-not-found >/dev/null 2>&1 || true
kubectl -n "$NS" run "$VERIFY_POD" --image="$HELPER_IMAGE" --restart=Never \
  --overrides="{\"spec\":{\"nodeSelector\":{\"kubernetes.io/hostname\":\"$NODE\"},\"securityContext\":{\"runAsUser\":0},\"containers\":[{\"name\":\"c\",\"image\":\"$HELPER_IMAGE\",\"command\":[\"bash\",\"-c\",\"cd $DEST/data && ls -lh && sha256sum -c SHA256SUMS\"],\"volumeMounts\":[{\"name\":\"h\",\"mountPath\":\"/data\"}]}],\"volumes\":[{\"name\":\"h\",\"hostPath\":{\"path\":\"/data\"}}]}}" >/dev/null 2>&1
kubectl -n "$NS" wait --for=jsonpath='{.status.phase}'=Succeeded "pod/$VERIFY_POD" --timeout=600s >/dev/null 2>&1 || true
kubectl -n "$NS" logs "$VERIFY_POD" 2>&1 | tail -25
kubectl -n "$NS" delete pod "$VERIFY_POD" --ignore-not-found >/dev/null 2>&1 || true

log "完成：节点 $NODE 上的 $DEST"
cat <<EOS

产物在节点本地盘：
  $DEST/data/

取走方式（任选）：
  1) scp -r <user>@192.0.2.11:$DEST ~/ragbench-data/     # 需要节点 SSH 密码
  2) 我在集群里起一个临时 HTTP 服务（NodePort），浏览器/curl 直接下载
  3) U 盘挂到 worker-01 上拷贝
EOS
