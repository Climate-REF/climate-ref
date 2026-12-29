# Climate REF on Slurm: Helm chart

Runs the REF on an existing Slurm cluster, on a schedule.
Use this chart when Kubernetes schedules the work and Slurm does the computing.
The chart in [`helm/`](../helm) runs everything on Kubernetes with Celery instead.

## How it works

```mermaid
flowchart LR
    cron[CronJob] -->|submits one job, follows its log| rest[slurmrestd]
    rest --> main[Main job<br/><i>ingest, then solve</i>]
    main -->|starts| workers[Worker jobs<br/><i>run diagnostics</i>]
    main --> shared[(Shared storage)]
    workers --> shared
```

- The pod only submits the job, copies its log to stdout and exits with its exit code.
- All the Slurm jobs carry the pod's name. Stopping the pod cancels them, whether they are running or queued.
- The main job ingests new data, then runs `ref solve` with the
  [HPCExecutor](https://climate-ref.readthedocs.io/en/latest/how-to-guides/hpc_executor/).
- Ingest and solve hold the same lock, `db/writer.lock`, and exit with code 75 if another command has it.

The chart creates a CronJob and a ConfigMap.

## Before you install

- **Slurm 24.05 or newer** with `slurmrestd` and [JWT authentication](https://slurm.schedmd.com/jwt.html).
  Every request carries a token, so use an `https` address if the traffic leaves a network you trust.
- **Storage** that the Slurm nodes and the cluster's pods mount at the same path, `/ref` by default.
- **A Slurm user** that can write to that storage, `climate-ref` by default.
  The pod runs as user 1000 and only reads the job's log.

Install the REF where the Slurm nodes can reach it, and create the folders it needs.
It has to be newer than REF 0.21.0,
which rejects the lock option that the chart passes to `ref datasets ingest`.
Run this once on a Slurm node, as the Slurm user:

```bash
mkdir -p /ref/log/slurm /ref/db
uv venv /ref/venv
uv pip install --python /ref/venv 'climate-ref[aft-providers]>0.21.0'

export PATH=/ref/venv/bin:$PATH
export REF_CONFIGURATION=/ref REF_DATASET_CACHE_DIR=/ref/cache
ref providers setup
```

Put `REF_DATASET_CACHE_DIR` and any other `REF_*` settings in `slurm.setup` too, so the jobs see them.

The chart needs the cluster's JWT signing key, which can sign a token for any Slurm user, root included.
Give the chart a namespace of its own, and limit access to it to people you trust with that key.
Anyone who can read Secrets, create or change workloads, edit ConfigMaps
or run `kubectl exec` there can use it.

```bash
kubectl create namespace ref-slurm
kubectl -n ref-slurm create secret generic slurm-jwt --from-file=jwt.key=/path/to/jwt_hs256.key
```

## Install

```yaml
# my-values.yaml
slurm:
  restUrl: http://slurm-restapi.slurm:6820
  account: climate-ref
  jwt:
    existingSecret: slurm-jwt
  setup: |
    export PATH=/ref/venv/bin:$PATH
    export REF_DATASET_CACHE_DIR=/ref/cache
  main:
    partition: small
  workers:
    partition: large
shared:
  volume:
    persistentVolumeClaim:
      claimName: ref
ingest:
- sourceType: cmip7
  path: /data/CMIP7
  args: [--skip-existing]
```

```bash
helm -n ref-slurm install ref-slurm ./helm-slurm -f my-values.yaml
```

Start a solve without waiting for the schedule:

```bash
kubectl -n ref-slurm create job --from=cronjob/ref-slurm ref-slurm-manual
```

## Settings

[values.yaml](values.yaml) describes every setting. These are the ones to check first.

| Setting | Meaning | Default |
| --- | --- | --- |
| `slurm.restUrl` | Address of `slurmrestd`. Required. | |
| `slurm.apiVersion` | An API version your `slurmrestd` serves | `v0.0.44` |
| `slurm.account` | Slurm account to charge. Required. | |
| `slurm.jwt.existingSecret` | Secret holding the signing key. Required. | |
| `slurm.setup` | Shell that puts `ref` on the `PATH` | |
| `slurm.main.partition` | Partition for the ingest and solve job. Required. | |
| `slurm.workers.partition` | Partition for the diagnostics. Required. | |
| `slurm.workers.maxBlocks` | Most worker jobs at once | `3` |
| `slurm.workers.workersPerNode` | Diagnostics to run at once in each worker job | `12` |
| `shared.path` | Where the shared storage is mounted | `/ref` |
| `shared.volume` | The Kubernetes volume for that storage. Required. | |
| `ingest` | Datasets to ingest before each solve | `[]` |
| `config` | Extra `ref.toml` settings | `{}` |
| `solve.schedule` | When to solve | `30 6 * * *` |

## If something goes wrong

- **The pod fails but some diagnostics ran.** `ref solve` exits with code 1 if any diagnostic failed.
  Use `ref executions list-groups` to find which.
- **The job exits with code 75.** Another `ref` command held the lock. The next run tries again.
- **You stopped a solve and started another.** Diagnostics that were running when it stopped are skipped
  until six hours after they started. The next solve after that runs them again.
- **Worker jobs stay pending.** Each asks for a whole node by default,
  so on a one-node cluster the main job blocks them.
  Set `slurm.workers.extra.extra_slurm_provider.exclusive` to `false`.
- **Slurm rejects the request.** Check `slurm.apiVersion` against the versions your `slurmrestd` serves.

The chart version, `appVersion` and default image tag follow the REF release.
