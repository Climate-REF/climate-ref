"""The Slurm chart's pod script, run against a stand-in for Slurm's REST service."""

import base64
import hashlib
import hmac
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "helm-slurm" / "files" / "submit.py"
KEY = b"a-test-signing-key"
JOB_ID = 7
NAME = socket.gethostname()
CANCEL = ("DELETE", "/slurm/v0.0.44/jobs/")
UNKNOWN_JOB = {"description": "Unable to query JobId=7", "error_number": 2017}


class FakeSlurm(ThreadingHTTPServer):
    """
    Reports each of ``states`` in turn, then keeps reporting the last one.

    A state can be a whole response, given as its HTTP status and body.
    """

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.states: list = [("RUNNING", 0)]
        self.cancels: list[tuple[int, dict]] = [(200, {"status": []})]
        self.requests: list[tuple[str, str]] = []
        self.submitted: dict = {}
        self.cancelled: list[dict] = []
        self.tokens: list[str] = []
        self.refusal: str | None = None
        self.answers_submission = True
        self.trickles_submission = False
        self.polled = threading.Event()


class _Handler(BaseHTTPRequestHandler):
    server: FakeSlurm

    def _reply(self, payload: dict, status: int = 200) -> None:
        self.server.requests.append((self.command, self.path))
        self.server.tokens.append(self.headers["X-SLURM-USER-TOKEN"])
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        return json.loads(self.rfile.read(int(self.headers["Content-Length"])))

    def do_POST(self) -> None:
        self.server.submitted = self._body()
        if not self.server.answers_submission:
            self.server.requests.append((self.command, self.path))
            self.close_connection = True
        elif self.server.trickles_submission:
            self.server.requests.append((self.command, self.path))
            self.send_response(200)
            self.end_headers()
            self.server.polled.set()
            with suppress(OSError):
                for _ in range(100):
                    self.wfile.write(b" ")
                    time.sleep(0.05)
        elif self.server.refusal:
            self._reply({"errors": [{"description": self.server.refusal, "error_number": 2045}]}, 500)
        else:
            self._reply({"job_id": JOB_ID})

    def do_GET(self) -> None:
        states = self.server.states
        state, value = states.pop(0) if len(states) > 1 else states[0]
        if isinstance(state, int):
            self._reply(value, state)
        else:
            self._reply({"jobs": [{"job_state": [state], "exit_code": {"return_code": {"number": value}}}]})
        self.server.polled.set()

    def do_DELETE(self) -> None:
        self.server.cancelled.append(self._body())
        cancels = self.server.cancels
        status, payload = cancels.pop(0) if len(cancels) > 1 else cancels[0]
        self._reply(payload, status)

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
        "REQUEST_SECONDS": "1",
    }

    started: list[subprocess.Popen] = []

    def start() -> subprocess.Popen:
        process = subprocess.Popen(  # noqa: S603
            [sys.executable, str(SCRIPT)], env=env, stdout=subprocess.PIPE, text=True
        )
        started.append(process)
        return process

    yield start
    for process in started:
        process.kill()
        process.communicate()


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


def test_stopping_the_pod_cancels_every_job(slurm, submit):
    left = [
        {"step_id": "7", "error": {"code": 0}},
        {"step_id": "8", "error": {"code": 2009, "message": "Busy"}},
    ]
    slurm.cancels = [
        (503, {"detail": "proxy"}),
        (200, ["proxy"]),
        (200, {}),
        (200, {"status": left}),
        (200, {"status": []}),
    ]

    process = submit()
    assert slurm.polled.wait(timeout=30)
    process.send_signal(signal.SIGTERM)
    output, _ = process.communicate(timeout=30)

    assert process.returncode == 128 + signal.SIGTERM
    assert slurm.requests[-5:] == [CANCEL] * 5
    assert slurm.cancelled[0]["job_name"] == slurm.submitted["job"]["name"] == NAME
    assert "HTTP 503" in output
    assert "cancelling slurm jobs 7, 8 (Busy)" in output


def test_reports_why_slurm_refused_the_job(slurm, submit):
    slurm.refusal = "Invalid account or account/partition combination specified"

    process = submit()
    output, _ = process.communicate(timeout=30)

    assert process.returncode == 1
    assert "could not submit the job" in output
    assert "Invalid account" in output
    assert slurm.requests.count(CANCEL) == 1


def test_cancels_a_job_that_appears_after_an_unanswered_submission(slurm, submit):
    slurm.answers_submission = False
    late = {"status": [{"step_id": "7", "error": {"code": 0}}]}
    slurm.cancels = [(200, {"status": []}), (200, {"status": []}), (200, late), (200, {"status": []})]

    process = submit()
    output, _ = process.communicate(timeout=30)

    assert process.returncode == 1
    assert "cancelling slurm jobs 7" in output


def test_a_slow_answer_does_not_hold_up_stopping(slurm, submit):
    slurm.trickles_submission = True

    process = submit()
    assert slurm.polled.wait(timeout=30)
    process.send_signal(signal.SIGTERM)
    started = time.monotonic()
    output, _ = process.communicate(timeout=30)

    assert time.monotonic() - started < 4
    assert "no complete answer in time" in output
    assert slurm.requests[-1] == CANCEL


def test_waits_out_a_slurm_outage(slurm, submit):
    slurm.states = [("RUNNING", 0), (502, {"detail": "proxy"}), ("COMPLETED", 0)]

    process = submit()
    output, _ = process.communicate(timeout=30)

    assert process.returncode == 0
    assert "HTTP 502" in output


def test_stops_when_slurm_has_forgotten_the_job(slurm, submit):
    slurm.states = [("RUNNING", 0), (404, {"jobs": [], "errors": [UNKNOWN_JOB]})]

    process = submit()
    output, _ = process.communicate(timeout=30)

    assert process.returncode == 1
    assert "its result is unknown" in output


def test_cancels_the_job_when_following_it_fails(slurm, submit):
    slurm.states = [(200, {"jobs": [{"unexpected": True}]})]

    process = submit()
    process.communicate(timeout=30)

    assert process.returncode == 1
    assert slurm.requests[-1] == CANCEL


def test_does_not_follow_a_link_in_the_log_folder(slurm, submit, tmp_path):
    slurm.states = [("COMPLETED", 0)]
    (tmp_path / "logs" / f"ref-{JOB_ID}.out").symlink_to(tmp_path / "jwt.key")

    process = submit()
    output, _ = process.communicate(timeout=30)

    assert process.returncode == 0
    assert "could not read" in output
    assert KEY.decode() not in output


def test_does_not_wait_on_a_pipe_in_the_log_folder(slurm, submit, tmp_path):
    slurm.states = [("COMPLETED", 0)]
    os.mkfifo(tmp_path / "logs" / f"ref-{JOB_ID}.out")

    process = submit()
    output, _ = process.communicate(timeout=30)

    assert process.returncode == 0
    assert "not a regular file" in output


def test_refuses_to_submit_without_a_log_folder(slurm, submit, tmp_path):
    (tmp_path / "logs").rmdir()

    process = submit()
    output, _ = process.communicate(timeout=30)

    assert process.returncode == 1
    assert "logs does not exist" in output
    assert slurm.requests == []
