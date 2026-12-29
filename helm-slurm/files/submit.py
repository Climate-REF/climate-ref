"""
Submit the solve as a Slurm job and follow it to the end.

Uses only the standard library.
Exits with the job's exit code, and leaves none of its Slurm jobs behind.
"""

import base64
import datetime
import hashlib
import hmac
import http.client
import json
import os
import shutil
import signal
import socket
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
# The pod's name. The main job and its worker jobs all carry it, so one request can cancel them all.
NAME = socket.gethostname()
POLL_SECONDS = float(os.environ.get("POLL_SECONDS", "30"))
# Has to fit inside the pod's termination grace period, after a submission that is still in progress.
CANCEL_SECONDS = 90
INVALID_JOB_ID = 2017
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


class SlurmError(RuntimeError):
    """Slurm could not be reached, or refused the request."""

    def __init__(self, message: str, codes: frozenset[int] = frozenset()) -> None:
        super().__init__(message)
        self.codes = codes


def request(method: str, path: str, body: dict | None = None, timeout: int = 30) -> dict:
    """Call slurmrestd, raising SlurmError unless it answers without errors."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"{API}/slurm/{VERSION}{path}", data=data, method=method)  # noqa: S310
    req.add_header("Content-Type", "application/json")
    # Unredirected, so a redirect cannot carry the token to another host.
    req.add_unredirected_header("X-SLURM-USER-NAME", USER)
    req.add_unredirected_header("X-SLURM-USER-TOKEN", token())
    failure = ""
    try:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:  # noqa: S310
                payload = json.load(response)
        except urllib.error.HTTPError as error:
            failure = f"HTTP {error.code}"
            payload = json.load(error)
    except (OSError, http.client.HTTPException, ValueError) as error:
        raise SlurmError(f"{method} {path}: {failure or error}") from error
    errors = payload.get("errors") or []
    if errors or failure:
        codes = frozenset(error.get("error_number", 0) for error in errors)
        raise SlurmError(f"{method} {path}: {failure} {errors}", codes)
    return payload


def job_state(job_id: int) -> tuple[set[str], int | None]:
    """Get the job's states and its exit code, if it has one."""
    jobs = request("GET", f"/job/{job_id}").get("jobs")
    if not jobs:
        raise SlurmError("Invalid job id", frozenset({INVALID_JOB_ID}))
    return set(jobs[0]["job_state"]), jobs[0]["exit_code"]["return_code"].get("number")


def copy_log(path: Path, offset: int) -> int:
    """Copy what is new in the job's log to stdout, and return where it ends."""
    try:
        # Other users can write to the log folder, so a link there could point at this pod's signing key.
        with open(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as handle:
            handle.seek(offset)
            shutil.copyfileobj(handle, sys.stdout.buffer)
            offset = handle.tell()
        sys.stdout.flush()
    except FileNotFoundError:
        pass
    except OSError as error:
        log(f"could not read {path}: {error}")
    return offset


def follow(job_id: int, path: Path) -> int:
    """Copy the job's log to stdout until it ends, then return its exit code."""
    offset, reported = 0, None
    while True:
        try:
            states, exit_code = job_state(job_id)
        except SlurmError as error:
            # Slurm being away is not the end of the job. The pod's own deadline bounds this.
            log(f"could not read job {job_id}: {error}")
            states, exit_code = set(), None
            if INVALID_JOB_ID in error.codes:
                copy_log(path, offset)
                log(f"slurm has forgotten job {job_id}, so its result is unknown")
                return 1
        offset = copy_log(path, offset)
        if states and states != reported:
            log(f"slurm job {job_id} {' '.join(sorted(states))}")
            reported = states
        if states & TERMINAL:
            return 0 if "COMPLETED" in states else exit_code or 1
        time.sleep(POLL_SECONDS)


def describe(job: dict) -> str:
    """Name a job from a cancel response, with the reason if Slurm would not cancel it."""
    error = job.get("error") or {}
    return f"{job.get('step_id')} ({error.get('message')})" if error.get("code") else str(job.get("step_id"))


def cancel() -> None:
    """Cancel every job with this pod's name, until none is left or the pod is about to be killed."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
    deadline = time.monotonic() + CANCEL_SECONDS
    while True:
        try:
            # VERBOSE lists the jobs it cancelled as well as the ones it could not.
            matched = {"job_name": NAME, "flags": ["VERBOSE"]}
            left = request("DELETE", "/jobs/", matched, timeout=10).get("status")
            if not left:
                return
            log("cancelling slurm jobs " + ", ".join(describe(job) for job in left))
        except SlurmError as error:
            log(f"could not cancel slurm jobs named {NAME}: {error}")
        if time.monotonic() >= deadline:
            log(f"gave up cancelling. Check for slurm jobs named {NAME}")
            return
        time.sleep(min(5, POLL_SECONDS))


def main() -> int:
    """Submit the job, follow it, and cancel whatever is left of it."""
    job = json.loads(JOB.read_text()) | {"name": NAME}
    log_path = Path(job["standard_output"])
    if not log_path.parent.is_dir():
        # Slurm would fail the job without saying why.
        log(f"{log_path.parent} does not exist. Create it, writable by the Slurm user {USER}.")
        return 1
    signal.signal(signal.SIGTERM, lambda signum, _frame: sys.exit(128 + signum))
    # Held until Slurm answers, so stopping the pod during submission still cancels the job.
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
    try:
        try:
            response = request("POST", "/job/submit", {"script": SCRIPT.read_text(), "job": job})
        except SlurmError as error:
            log(f"could not submit the job to {API}: {error}")
            return 1
        job_id = int(response["job_id"])
        log(f"submitted slurm job {job_id}, named {NAME}")
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
        return follow(job_id, Path(str(log_path).replace("%j", str(job_id))))
    finally:
        cancel()


if __name__ == "__main__":
    sys.exit(main())
