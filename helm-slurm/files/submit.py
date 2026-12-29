"""
Submit the solve as a Slurm job and follow it to the end.

Uses only the standard library.
Exits with the job's exit code, and cancels the job when this pod is stopped.
"""

import base64
import datetime
import hashlib
import hmac
import json
import os
import shutil
import signal
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = os.environ["SLURM_RESTAPI"].rstrip("/")
VERSION = os.environ["SLURM_API_VERSION"]
USER = os.environ["SLURM_USER"]
KEY = Path(os.environ["SLURM_JWT_KEY"])
JOB = Path(os.environ["REF_JOB"])
SCRIPT = Path(os.environ["REF_SCRIPT"])
POLL_SECONDS = float(os.environ.get("POLL_SECONDS", "30"))
# Has to fit inside the pod's termination grace period.
CANCEL_SECONDS = 90
TERMINAL = {
    "BOOT_FAIL",
    "CANCELLED",
    "COMPLETED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "TIMEOUT",
}


def log(message: str) -> None:
    """Print a timestamped line, set apart from the job's own log."""
    print(f"=== {datetime.datetime.now(datetime.UTC):%FT%TZ} {message} ===", flush=True)


def b64url(raw: bytes) -> str:
    """Encode as a JWT segment."""
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def token() -> str:
    """Sign a five minute token for the Slurm user."""
    now = int(time.time())
    parts = ({"alg": "HS256", "typ": "JWT"}, {"sun": USER, "iat": now, "exp": now + 300})
    signed = ".".join(b64url(json.dumps(part, separators=(",", ":")).encode()) for part in parts)
    return f"{signed}.{b64url(hmac.new(KEY.read_bytes(), signed.encode(), hashlib.sha256).digest())}"


def request(method: str, path: str, body: dict | None = None, timeout: int = 30) -> dict:
    """Call slurmrestd, raising RuntimeError with its own message when it refuses."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"{API}/slurm/{VERSION}{path}", data=data, method=method)  # noqa: S310
    req.add_header("X-SLURM-USER-NAME", USER)
    req.add_header("X-SLURM-USER-TOKEN", token())
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:  # noqa: S310
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        try:
            payload = json.load(error)
        except ValueError:
            raise RuntimeError(f"{method} {path}: HTTP {error.code}") from error
    if payload.get("errors"):
        raise RuntimeError(f"{method} {path}: {payload['errors']}")
    return payload


def job_state(job_id: int) -> tuple[set[str], int | None]:
    """Get the job's states and its exit code, if it has one."""
    jobs = request("GET", f"/job/{job_id}").get("jobs") or []
    if not jobs:
        raise RuntimeError("the controller no longer knows this job")
    return set(jobs[0]["job_state"]), jobs[0]["exit_code"]["return_code"].get("number")


def follow(job_id: int, path: Path) -> int:
    """Copy the job's log to stdout until it ends, then return its exit code."""
    offset, reported = 0, None
    while True:
        try:
            states, exit_code = job_state(job_id)
        except (OSError, RuntimeError) as error:
            # A failed poll is not the end of the job. The pod's own deadline bounds this.
            log(f"could not read job {job_id}: {error}")
            states, exit_code = set(), None
        if path.exists():
            with path.open("rb") as handle:
                handle.seek(offset)
                shutil.copyfileobj(handle, sys.stdout.buffer)
                offset = handle.tell()
            sys.stdout.flush()
        if states and states != reported:
            log(f"slurm job {job_id} {' '.join(sorted(states))}")
            reported = states
        if states & TERMINAL:
            return 0 if "COMPLETED" in states else exit_code or 1
        time.sleep(POLL_SECONDS)


def cancel(job_id: int) -> None:
    """Cancel the job, retrying until the pod is about to be killed."""
    deadline = time.monotonic() + CANCEL_SECONDS
    while True:
        try:
            request("DELETE", f"/job/{job_id}", timeout=10)
            log(f"cancelled slurm job {job_id}")
            return
        except (OSError, RuntimeError) as error:
            if time.monotonic() >= deadline:
                log(f"could not cancel slurm job {job_id}: {error}")
                return
            time.sleep(5)


def main() -> int:
    """Submit the job and follow it."""
    job = json.loads(JOB.read_text())
    log_path = Path(job["standard_output"])
    if not log_path.parent.is_dir():
        # Slurm would fail the job without saying why.
        log(f"{log_path.parent} does not exist. Create it, writable by the Slurm user {USER}.")
        return 1
    # Held until the job id is known, so stopping the pod during submission still cancels the job.
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
    try:
        job_id = int(request("POST", "/job/submit", {"script": SCRIPT.read_text(), "job": job})["job_id"])
    except (OSError, RuntimeError) as error:
        log(f"could not submit the job to {API}: {error}")
        return 1
    log(f"submitted slurm job {job_id}")

    def terminate(signum: int, _frame: object) -> None:
        cancel(job_id)
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
    return follow(job_id, Path(str(log_path).replace("%j", str(job_id))))


if __name__ == "__main__":
    sys.exit(main())
