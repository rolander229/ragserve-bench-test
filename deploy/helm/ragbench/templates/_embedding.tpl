{{/* 拆分后某个模态的客户端 gRPC 目标。参数：[root, modality]。
     未拆分（embedding.modalities 为空）= 所有模态都指向总入口服务，与拆分前一致。
     已拆分但该模态没有副本时回退到 embedding.fallbackModality 的副本：目标必须存在，
     这样"请求打到一个不服务该模态的副本"会以 InvalidArgument 立刻暴露，而不是
     DNS 解析失败那种看不出原因的报错。 */}}
{{- define "ragbench.embeddingTarget" -}}
{{- $root := index . 0 -}}
{{- $modality := index . 1 -}}
{{- $modalities := $root.Values.embedding.modalities -}}
{{- if empty $modalities -}}
{{- printf "%s-embedding:%v" (include "ragbench.fullname" $root) $root.Values.embedding.port -}}
{{- else -}}
{{- $target := $modality -}}
{{- if le (int (default 0 (get $modalities $modality))) 0 -}}
{{- $target = $root.Values.embedding.fallbackModality | default "text" -}}
{{- end -}}
{{- printf "%s-embedding-%s:%v" (include "ragbench.fullname" $root) $target $root.Values.embedding.port -}}
{{- end -}}
{{- end }}

{{/* 一个 embedding 副本组的 ConfigMap。参数是 dict：
     root      顶层上下文
     name      资源名后缀（"" = 未拆分的总入口）
     modality  该副本只服务的模态（"" = all） */}}
{{- define "ragbench.embeddingConfigMap" -}}
{{- $root := .root -}}
apiVersion: v1
kind: ConfigMap
metadata: {name: {{ include "ragbench.fullname" $root }}-embedding{{ .name }}}
data:
  RAG_MODEL_PATH: {{ $root.Values.config.modelPath | quote }}
  RAG_EMBEDDING_MODEL: {{ $root.Values.config.embeddingModel | default "jinaai/jina-embeddings-v5-omni-nano-retrieval" | quote }}
  RAG_DEVICE: {{ $root.Values.config.device | quote }}
  RAG_GRPC_PORT: {{ $root.Values.embedding.port | quote }}
  RAG_GRPC_MAX_MESSAGE_BYTES: {{ printf "%d" (int64 $root.Values.config.grpcMaxMessageBytes) | quote }}
  RAG_MODEL_REVISION: {{ $root.Values.config.modelRevision | default "" | quote }}
  RAG_PIPELINE_REVISION: {{ $root.Values.config.pipelineRevision | default "ragbench-single-round-v1" | quote }}
  RAG_EMBEDDING_MAX_CONCURRENCY: {{ $root.Values.embedding.maxConcurrency | quote }}
  RAG_EMBEDDING_QUERY_CONCURRENCY: {{ $root.Values.embedding.queryConcurrency | default 1 | quote }}
  RAG_EMBEDDING_DOCUMENT_CONCURRENCY: {{ $root.Values.embedding.documentConcurrency | default (sub $root.Values.embedding.maxConcurrency (int ($root.Values.embedding.queryConcurrency | default 1))) | quote }}
  RAG_EMBEDDING_MAX_BATCH_SIZE: {{ $root.Values.embedding.maxBatchSize | quote }}
  RAG_EMBEDDING_BATCH_WAIT_MS: {{ $root.Values.embedding.batchWaitMs | quote }}
  RAG_EMBEDDING_QUEUE_SIZE: {{ $root.Values.embedding.queueSize | quote }}
  # 一个副本只服务一种模态；别的模态打进来会被立刻拒绝（src/rpc/servers.py）。
  RAG_EMBEDDING_MODALITY: {{ if .modality }}{{ .modality | quote }}{{ else }}"all"{{ end }}
  HF_HOME: /tmp/huggingface
  HF_HUB_OFFLINE: "1"
  TRANSFORMERS_OFFLINE: "1"
{{- end }}

{{/* 一个 embedding 副本组的 Deployment。参数是 dict：
     root       顶层上下文
     name       资源名后缀（"" = 未拆分的总入口）
     component  该 Deployment 的 component 标签（Service 靠它选中自己那一份）
     replicas   副本数 */}}
{{- define "ragbench.embeddingDeployment" -}}
{{- $root := .root -}}
{{- $embedding := $root.Values.embedding -}}
{{- $name := printf "%s-embedding%s" (include "ragbench.fullname" $root) .name -}}
{{- $component := .component -}}
apiVersion: apps/v1
kind: Deployment
metadata:
  name: {{ $name }}
  labels: {{- include "ragbench.labels" $root | nindent 4 }}
spec:
  replicas: {{ .replicas }}
  strategy: {type: Recreate, rollingUpdate: null}
  # 默认 600s 会比 startupProbe 先到：探针给模型加载留了 90×10s = 15 分钟，而
  # Deployment controller 在 10 分钟没有进展时就置 ProgressDeadlineExceeded，helm
  # 的 --wait 会据此判失败并回滚（2026-09-29 第一次拆分升级就踩到了：镜像冷拉
  # 5.1 GiB 用掉 7 分 41 秒，模型还没加载完就已经"超时"）。两边对齐到 900s。
  progressDeadlineSeconds: 900
  selector:
    matchLabels: {app.kubernetes.io/component: {{ $component }}, app.kubernetes.io/instance: {{ $root.Release.Name }}}
  template:
    metadata:
      labels: {app.kubernetes.io/component: {{ $component }}, app.kubernetes.io/instance: {{ $root.Release.Name }}}
      annotations:
        checksum/config: {{ toJson (dict "config" $root.Values.config "embedding" $embedding) | sha256sum }}
    spec:
      nodeSelector: {{- toYaml $root.Values.nodeSelector | nindent 8 }}
      securityContext: {{- toYaml $root.Values.podSecurityContext | nindent 8 }}
      imagePullSecrets: {{- toYaml $root.Values.imagePullSecrets | nindent 8 }}
      containers:
        - name: embedding
          securityContext: {{- toYaml $root.Values.containerSecurityContext | nindent 12 }}
          image: {{ if $embedding.image.repository }}{{ include "ragbench.componentImage" (list $embedding.image $root) | quote }}{{ else }}{{ include "ragbench.image" $root | quote }}{{ end }}
          imagePullPolicy: {{ default $root.Values.image.pullPolicy $embedding.image.pullPolicy }}
          command: ["python", "scripts/serve_embedding.py"]
          envFrom: [{configMapRef: {name: {{ $name }}}}]
          env:
            # 拆成多个副本后同一张卡上的进程更多，torch 缓存分配器更容易碎片化
            # （设备整体还有空闲、进程内 cudaMemGetInfo 却只剩几百 MiB）。
            # expandable_segments 让分配器按需扩段，是 torch OOM 报错里点名推荐的开关。
            - name: PYTORCH_CUDA_ALLOC_CONF
              value: expandable_segments:True
            {{- if $embedding.mpsPinnedDeviceMemLimit }}
            # 解除 MPS 给本 client 的显存上限。服务端默认 = 设备总显存 / replicas，
            # replicas 改成 8 后只有 3 GiB，而这个 Pod 实测已经吃到 4.7 GiB —— 不解除
            # 的话下一次重启就是必 OOM。只影响本 Pod 的 client，不碰 gpu-operator
            # 的节点级配置。注意这个变量在本集群不是"设配额"：任何非空值都等价于
            # 解除上限，详见 deploy/environments/gpu/README.md 坑 7。
            - name: CUDA_MPS_PINNED_DEVICE_MEM_LIMIT
              value: {{ $embedding.mpsPinnedDeviceMemLimit | quote }}
            {{- end }}
            {{- include "ragbench.pythonTuningEnv" $root | nindent 12 }}
          ports: [{name: grpc, containerPort: {{ $embedding.port }}}]
          {{- include "ragbench.grpcProbes" (dict "port" $embedding.port "timeout" $root.Values.probes.timeoutSeconds "tcp" $root.Values.probes.grpcLivenessTcpSocket) | nindent 10 }}
          resources:
            requests:
{{ toYaml $embedding.resources.requests | indent 14 }}
              {{- if $embedding.gpu.enabled }}
              {{ $embedding.gpu.resource | quote }}: 1
              {{- end }}
            limits:
{{ toYaml $embedding.resources.limits | indent 14 }}
              {{- if $embedding.gpu.enabled }}
              {{ $embedding.gpu.resource | quote }}: 1
              {{- end }}
          volumeMounts:
            - {name: model, mountPath: /models, readOnly: true}
            - {name: tmp, mountPath: /tmp}
      volumes:
        - {name: model, persistentVolumeClaim: {claimName: {{ $root.Values.persistence.model.existingClaim }}}}
        - {name: tmp, emptyDir: {}}
{{- end }}

{{/* gateway / ingestion 用的 embedding 目标环境变量组（不含缩进，由调用方 trim|indent）。
     未拆分时五个模态变量和总入口同值，等于"回退"，客户端行为与拆分前完全一致。 */}}
{{- define "ragbench.embeddingTargets" -}}
{{- $root := . -}}
{{- if empty $root.Values.embedding.modalities }}
RAG_EMBEDDING_GRPC_TARGET: {{ printf "%s-embedding:%v" (include "ragbench.fullname" $root) $root.Values.embedding.port | quote }}
{{- else }}
RAG_EMBEDDING_GRPC_TARGET: {{ include "ragbench.embeddingTarget" (list $root ($root.Values.embedding.fallbackModality | default "text")) | quote }}
{{- end }}
RAG_EMBEDDING_TEXT_GRPC_TARGET: {{ include "ragbench.embeddingTarget" (list $root "text") | quote }}
RAG_EMBEDDING_IMAGE_GRPC_TARGET: {{ include "ragbench.embeddingTarget" (list $root "image") | quote }}
RAG_EMBEDDING_AUDIO_GRPC_TARGET: {{ include "ragbench.embeddingTarget" (list $root "audio") | quote }}
RAG_EMBEDDING_VIDEO_GRPC_TARGET: {{ include "ragbench.embeddingTarget" (list $root "video") | quote }}
RAG_EMBEDDING_COMPOSITE_GRPC_TARGET: {{ include "ragbench.embeddingTarget" (list $root "composite") | quote }}
{{- end }}
