"""The Slurm chart's pod script, run against a stand-in for Slurm's REST service."""

import base64
import hashlib
import hmac
import json
import os
import signal
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "helm-slurm" / "files" / "submit.py"
KEY = b"a-test-signing-key"
JOB_ID = 7


class FakeSlurm(ThreadingHTTPServer):
    """Reports each of ``states`` in turn, then keeps reporting the last one."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.states = [("RUNNING", 0)]
        self.requests: list[tuple[str, str]] = []
        self.submitted: dict = {}
        self.tokens: list[str] = []
        self.refusal: str | None = None
        self.polled = threading.Event()


class _Handler(BaseHTTPRequestHandler):
    server: FakeSlurm

    def _reply(self, payload: dict) -> None:
        self.server.requests.append((self.command, self.path))
        self.server.tokens.append(self.headers["X-SLURM-USER-TOKEN"])
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        self.server.submitted = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        refusal = self.server.refusal
        self._reply({"errors": [{"description": refusal}]} if refusal else {"job_id": JOB_ID})

    def do_GET(self) -> None:
        states = self.server.states
        state, code = states.pop(0) if len(states) > 1 else states[0]
        self._reply({"jobs": [{"job_state": [state], "exit_code": {"return_code": {"number": code}}}]})
        self.server.polled.set()

    def do_DELETE(self) -> None:
        self._reply({})

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def slurm():
    server = FakeSlurm()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    yield server
    server.shutdown()
    thread.join()
    server.server_close()


@pytest.fixture
def submit(slurm, tmp_path):
    (tmp_path / "jwt.key").write_bytes(KEY)
    job = {"partition": "small", "standard_output": str(tmp_path / "logs" / "ref-%j.out")}
    (tmp_path / "job.json").write_text(json.dumps(job))
    (tmp_path / "solve.sh").write_text("ref solve")
    (tmp_path / "logs").mkdir()
    env = {
        "PATH": os.environ["PATH"],
        "SLURM_RESTAPI": f"http://127.0.0.1:{slurm.server_port}",
        "SLURM_API_VERSION": "v0.0.44",
        "SLURM_USER": "climate-ref",
        "SLURM_JWT_KEY": str(tmp_path / "jwt.key"),
        "REF_JOB": str(tmp_path / "job.json"),
        "REF_SCRIPT": str(tmp_path / "solve.sh"),
        "POLL_SECONDS": "0.05",
    }

    def start() -> subprocess.Popen:
        return subprocess.Popen(  # noqa: S603
            [sys.executable, str(SCRIPT)], env=env, stdout=subprocess.PIPE, text=True
        )

    return start


def test_follows_the_job_to_success(slurm, submit, tmp_path):
    slurm.states = [("PENDING", 0), ("RUNNING", 0), ("COMPLETED", 0)]
    (tmp_path / "logs" / f"ref-{JOB_ID}.out").write_text("solved 3 executions\n")

    process = submit()
    output, _ = process.communicate(timeout=30)

    assert process.returncode == 0
    assert output.count("solved 3 executions") == 1
    assert slurm.submitted["script"] == "ref solve"
    assert slurm.submitted["job"]["partition"] == "small"
    assert slurm.requests[0] == ("POST", "/slurm/v0.0.44/job/submit")


def test_signs_requests_as_the_slurm_user(slurm, submit):
    slurm.states = [("COMPLETED", 0)]

    submit().communicate(timeout=30)

    signed, _, signature = slurm.tokens[0].rpartition(".")
    expected = base64.urlsafe_b64encode(hmac.new(KEY, signed.encode(), hashlib.sha256).digest())
    assert signature == expected.decode().rstrip("=")
    claims = signed.split(".")[1]
    assert json.loads(base64.urlsafe_b64decode(claims + "=" * (-len(claims) % 4)))["sun"] == "climate-ref"


@pytest.mark.parametrize(
    ("state", "job_code", "expected"), [("FAILED", 75, 75), ("FAILED", 1, 1), ("OUT_OF_MEMORY", 0, 1)]
)
def test_fails_when_the_job_fails(slurm, submit, state, job_code, expected):
    slurm.states = [(state, job_code)]

    process = submit()
    process.communicate(timeout=30)

    assert process.returncode == expected


def test_stopping_the_pod_cancels_the_job(slurm, submit):
    process = submit()
    assert slurm.polled.wait(timeout=30)
    process.send_signal(signal.SIGTERM)
    process.communicate(timeout=30)

    assert process.returncode == 128 + signal.SIGTERM
    assert slurm.requests[-1] == ("DELETE", f"/slurm/v0.0.44/job/{JOB_ID}")


def test_reports_why_slurm_refused_the_job(slurm, submit):
    slurm.refusal = "Invalid account or account/partition combination specified"

    process = submit()
    output, _ = process.communicate(timeout=30)

    assert process.returncode == 1
    assert "could not submit the job" in output
    assert "Invalid account" in output


def test_refuses_to_submit_without_a_log_folder(slurm, submit, tmp_path):
    (tmp_path / "logs").rmdir()

    process = submit()
    output, _ = process.communicate(timeout=30)

    assert process.returncode == 1
    assert "logs does not exist" in output
    assert slurm.requests == []
