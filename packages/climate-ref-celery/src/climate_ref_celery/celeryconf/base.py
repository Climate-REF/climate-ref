"""
Base configuration for Celery.

Other environments can use these settings as a base and override them as needed.

All settings can be overridden via environment variables prefixed with ``CELERY_``.
For example, ``CELERY_TASK_TIME_LIMIT=3600`` overrides ``task_time_limit``.
See the Helm chart README for per-provider override examples.
"""

from climate_ref_celery.serialisation import SERIALIZER, register_serialisation
from climate_ref_core.env import get_available_cpu_count, get_env

# Spawned pool children load this module but never call create_celery_app.
register_serialisation()

env = get_env()

broker_url = env.str("CELERY_BROKER_URL", "redis://localhost:6379/1")
result_backend = env.str("CELERY_RESULT_BACKEND", broker_url)
broker_connection_retry_on_startup = True

# Tasks and results are encoded as JSON by climate_ref_celery.serialisation.
# What this process sends is fixed, so no deployment can put pickle back on the wire.
task_serializer = SERIALIZER
result_serializer = SERIALIZER

# What it accepts is configurable, because a worker may still meet messages
# a different release encoded. CELERY_ACCEPT_CONTENT is a comma separated list.
accept_content = env.list("CELERY_ACCEPT_CONTENT", ["json", SERIALIZER])

# Compress message bodies before they hit the broker.
#
# Messages compress by roughly 80% with gzip.
#
# Set to an empty string to disable.
task_compression = env.str("CELERY_TASK_COMPRESSION", "gzip") or None
result_compression = env.str("CELERY_RESULT_COMPRESSION", "gzip") or None

# Number of concurrent worker processes to use
worker_concurrency = env.int("CELERY_WORKER_CONCURRENCY", get_available_cpu_count())

# Only prefetch one task at a time per worker process.
# Higher values cause multiple tasks to be lost/redelivered on a worker crash.
worker_prefetch_multiplier = env.int("CELERY_WORKER_PREFETCH_MULTIPLIER", default=1)

# A fresh process per execution keeps the rusage peak-memory reading scoped to a single execution.
# The execution is much longer than the time it takes to create a new process.
worker_max_tasks_per_child = env.int("CELERY_WORKER_MAX_TASKS_PER_CHILD", 1)

# Hard memory cap per worker process (in KB). Workers exceeding this are
# replaced cleanly instead of being OOM-killed by the OS.
worker_max_memory_per_child = env.int("CELERY_WORKER_MAX_MEMORY_PER_CHILD", None)

# With task_acks_late=True,
# if the Redis connection drops the running task can never ack.
# The broker redelivers after visibility_timeout, causing duplicate execution.
# This kills the task on connection loss so we get a clean redeliver instead of a duplicate.
worker_cancel_long_running_tasks_on_connection_loss = True

# Emit task events so monitoring tools like Flower can track execution.
worker_send_task_events = True

# Acknowledge tasks AFTER execution completes, not when they are received.
# If a worker crashes mid-task the message returns to the broker for redelivery.
task_acks_late = True

# When a worker process is lost (OOM kill, segfault, SIGKILL) reject the task
# so the broker redelivers it instead of leaving it stuck in PENDING state.
task_reject_on_worker_lost = True

# Track STARTED state so we can distinguish "not started" from "worker died".
task_track_started = True

# Maximum number of retries for a task that fails or is killed.
# After this many retries the task is marked as permanently failed.
task_max_retries = env.int("CELERY_TASK_MAX_RETRIES", 2)

# Default hard kill after 6 hours
# Override per-provider via CELERY_TASK_TIME_LIMIT env var.
task_time_limit = env.int("CELERY_TASK_TIME_LIMIT", 6 * 60 * 60)

# Soft limit raises SoftTimeLimitExceeded, giving the task a chance to clean up.
task_soft_time_limit = env.int("CELERY_TASK_SOFT_TIME_LIMIT", int(5.5 * 60 * 60))

# Expire results after 48 hours to prevent unbounded Redis memory growth.
result_expires = env.int("CELERY_RESULT_EXPIRES", 48 * 60 * 60)

# Store extended result metadata (task name, args, worker, retries, queue)
# for post-mortem debugging of failed runs.
result_extended = True

# Retry result backend operations on transient Redis errors
# with exponential backoff instead of silently losing results.
result_backend_always_retry = True

# visibility_timeout MUST be >= task_time_limit.
#
# Redis does not support real message acknowledgment.
# Instead, when a worker picks up a task, Celery moves it to an "unacked" sorted set.
# If the worker does not ACK within visibility_timeout seconds,
# Redis assumes the worker died and redelivers the task.
# If a task legitimately runs longer than this value,
# a second worker will start executing the same task concurrently.
#
# https://docs.celeryq.dev/en/v5.5.3/getting-started/backends-and-brokers/redis.html#id3
#
# With task_acks_late=True the ACK is sent after execution,
# so the task sits in the unacked set for its entire runtime.
# Setting visibility_timeout shorter than task_time_limit will cause duplicate executions.
_visibility_timeout = env.int("CELERY_VISIBILITY_TIMEOUT", task_time_limit)
broker_transport_options = {
    "visibility_timeout": _visibility_timeout,
}

# Bound how long a blocking Redis socket operation may wait, in seconds.
# Unset leaves the transport default in place.
_socket_timeout = env.int("CELERY_SOCKET_TIMEOUT", None)
if _socket_timeout is not None:
    broker_transport_options["socket_timeout"] = _socket_timeout


if _visibility_timeout < task_time_limit:
    raise ValueError(
        f"CELERY_VISIBILITY_TIMEOUT ({_visibility_timeout}s) must be >= CELERY_TASK_TIME_LIMIT "
        f"({task_time_limit}s) to prevent duplicate execution of long-running tasks."
    )
