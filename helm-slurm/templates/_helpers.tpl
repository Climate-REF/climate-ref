{{- define "ref.fullname" -}}
{{- if .Values.fullnameOverride }}{{ .Values.fullnameOverride | trunc 52 | trimSuffix "-" }}
{{- else }}{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}{{ .Release.Name | trunc 52 | trimSuffix "-" }}
{{- else }}{{ printf "%s-%s" .Release.Name $name | trunc 52 | trimSuffix "-" }}{{ end }}{{ end }}
{{- end }}

{{/* A label cannot hold the "+" that development builds have in their version */}}
{{- define "ref.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "ref.labels" -}}
helm.sh/chart: {{ include "ref.chart" . }}
app.kubernetes.io/name: {{ default .Chart.Name .Values.nameOverride }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/* Quote a value for the shell */}}
{{- define "ref.quote" -}}
'{{ toString . | replace "'" "'\\''" }}'
{{- end }}

{{/* ref.toml, with @RUN_DIR@ filled in by the job */}}
{{- define "ref.toml" -}}
{{- $s := .Values.slurm -}}
{{- $w := $s.workers -}}
{{- $executor := dict
  "scheduler" "slurm"
  "account" (required "slurm.account is required" $s.account)
  "username" $s.user
  "partition" (required "slurm.workers.partition is required" $w.partition)
  "req_nodes" 1
  "cores_per_worker" 1
  "max_blocks" (int $w.maxBlocks)
  "max_workers_per_node" (int $w.workersPerNode)
  "walltime" $w.walltime
  "log_dir" "@RUN_DIR@"
  "worker_init" "source @RUN_DIR@/setup.sh"
  "extra_slurm_provider" (dict "mem_per_node" (int $w.memoryGB))
-}}
{{- $defaults := dict
  "executor" (dict "executor" "climate_ref.executor.HPCExecutor" "config" (mergeOverwrite $executor $w.extra))
  "paths" (dict
    "scratch" (printf "%s/scratch" .Values.shared.path)
    "results" (printf "%s/results" .Values.shared.path)
    "software" (printf "%s/software" .Values.shared.path)
    "log" (printf "%s/log" .Values.shared.path))
  "db" (dict "database_url" (printf "sqlite:///%s/db/climate_ref.db?timeout=300" .Values.shared.path))
-}}
{{- /* Helm reads every number as a float, and REF rejects 3.0 for an integer setting */ -}}
{{- $toml := mergeOverwrite $defaults (deepCopy .Values.config) | toToml -}}
{{- regexReplaceAll "(?m)= (-?[0-9]+)\\.0$" $toml "= ${1}" -}}
{{- end }}
