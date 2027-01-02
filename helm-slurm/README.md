# Climate REF on Slurm: Helm chart

Runs the REF on an existing Slurm cluster, on a schedule.
The chart in [`helm/`](../helm) runs everything on Kubernetes with Celery instead.

```mermaid
flowchart LR
    cron[CronJob] -->|submits one job, follows its log| rest[slurmrestd]
    rest --> main[Main job<br/><i>ingest, then solve</i>]
    main -->|starts| workers[Worker jobs<br/><i>run diagnostics</i>]
    main --> shared[(Shared storage)]
    workers --> shared
```

The pod submits one job, copies its log to stdout and exits with its exit code.
Stopping the pod cancels the main job and its workers, whether they are running or queued.

## Before you install

You need:

- **Slurm 24.05 or newer** with `slurmrestd` and [JWT authentication](https://slurm.schedmd.com/jwt.html).
  With an `http` address, anyone who can read the traffic can copy an access token,
  which lets them act as the Slurm user for up to five minutes.
  If the traffic leaves a network you trust, use an `https` address with a certificate from a public authority.
- **Storage** that the Slurm nodes and the cluster's pods mount at the same path, `/ref` by default.
- **A Slurm user** that can write to that storage, `climate-ref` by default.
  The pod runs as user 1000 and only reads the job's log.

Install a REF newer than 0.21.0 on that storage.
Run this once on a Slurm node, as the Slurm user:

```bash
mkdir -p /ref/log/slurm /ref/db
uv venv /ref/venv
uv pip install --python /ref/venv 'climate-ref[aft-providers]>0.21.0'

export PATH=/ref/venv/bin:$PATH
export REF_CONFIGURATION=/ref REF_DATASET_CACHE_DIR=/ref/cache
ref providers setup
```

The chart also needs the cluster's JWT signing key, which can sign a token for any Slurm user, root included.
Give the chart its own namespace and only let in people you trust with that key.
Anyone who can read Secrets, create or change workloads, edit ConfigMaps
or run `kubectl exec` there can use it.

```bash
kubectl create namespace ref-slurm
kubectl -n ref-slurm create secret generic slurm-jwt --from-file=jwt.key=/path/to/jwt_hs256.key
```

## Install

This example includes every required setting. [values.yaml](values.yaml) describes the rest.
Put any `REF_*` variables that the jobs need in `slurm.setup`.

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

## If something goes wrong

- **The pod fails but some diagnostics ran.** The solve fails if any diagnostic does.
  Use `ref executions list-groups` to find which.
- **The job exits with code 75.** Another `ref` command held the lock, `db/writer.lock`. The next run tries again.
- **A solve skips diagnostics after you stopped an earlier one.**
  Those that were running are skipped until six hours after they started.
- **Worker jobs stay pending.** Each asks for a whole node, so on a one-node cluster the main job blocks them.
  Set `slurm.workers.extra.extra_slurm_provider.exclusive` to `false`.
- **Slurm rejects the request.** Set `slurm.apiVersion` to a version that your `slurmrestd` serves.
