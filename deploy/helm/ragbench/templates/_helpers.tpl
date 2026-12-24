{{- define "ragbench.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- define "ragbench.postgresImage" -}}
{{- if .Values.postgres.image.digest -}}{{ printf "%s@%s" .Values.postgres.image.repository .Values.postgres.image.digest }}{{- else -}}{{ printf "%s:%s" .Values.postgres.image.repository .Values.postgres.image.tag }}{{- end -}}
{{- end }}
{{- define "ragbench.fullname" -}}
{{- printf "%s-%s" .Release.Name (include "ragbench.name" .) | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- define "ragbench.labels" -}}
app.kubernetes.io/name: {{ include "ragbench.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}
{{- define "ragbench.image" -}}
{{- if .Values.image.digest -}}{{ printf "%s@%s" .Values.image.repository .Values.image.digest }}{{- else -}}{{ printf "%s:%s" .Values.image.repository .Values.image.tag }}{{- end -}}
{{- end }}
{{- define "ragbench.componentImage" -}}
{{- $component := index . 0 -}}
{{- $root := index . 1 -}}
{{- if $component.digest -}}{{ printf "%s@%s" $component.repository $component.digest }}{{- else -}}{{ printf "%s:%s" $component.repository $component.tag }}{{- end -}}
{{- end }}

{{/* 一个 gRPC 服务的三个探针。参数 dict：
     port            gRPC 端口
     timeout         exec 探针超时（.Values.probes.timeoutSeconds）
     tcp             true = liveness 用 tcpSocket（.Values.probes.grpcLivenessTcpSocket）
     startupPeriod / startupFailure / readinessPeriod / livenessPeriod  可选，给不同冷启动开销用
   调用方负责缩进：{{- include "ragbench.grpcProbes" (...) | nindent 10 }} */}}
{{- define "ragbench.grpcProbes" -}}
{{- $port := .port -}}
startupProbe: {exec: {command: ["python", "scripts/grpc_health.py", "--target", "127.0.0.1:{{ $port }}"]}, timeoutSeconds: {{ .timeout }}, periodSeconds: {{ .startupPeriod | default 10 }}, failureThreshold: {{ .startupFailure | default 90 }}}
readinessProbe: {exec: {command: ["python", "scripts/grpc_health.py", "--target", "127.0.0.1:{{ $port }}"]}, timeoutSeconds: {{ .timeout }}, periodSeconds: {{ .readinessPeriod | default 10 }}}
{{- if .tcp }}
livenessProbe: {tcpSocket: {port: grpc}, periodSeconds: {{ .livenessPeriod | default 15 }}}
{{- else }}
livenessProbe: {exec: {command: ["python", "scripts/grpc_health.py", "--target", "127.0.0.1:{{ $port }}", "--connect-only"]}, timeoutSeconds: {{ .timeout }}, periodSeconds: {{ .livenessPeriod | default 15 }}}
{{- end }}
{{- end }}

{{/* python 运行时调优环境变量（见 values.yaml 的 pythonTuning）。
     调用方：{{- include "ragbench.pythonTuningEnv" . | nindent 12 }} */}}
{{- define "ragbench.pythonTuningEnv" -}}
{{- if .Values.pythonTuning.enabled }}
- name: PYTHONDONTWRITEBYTECODE
  value: ""
- name: PYTHONPYCACHEPREFIX
  value: /tmp/pycache
- name: NUMBA_CACHE_DIR
  value: /tmp/numba-cache
{{- end }}
{{- end }}
