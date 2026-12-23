"""Native launcher's server shutdown with a real worker and an open SSE client.

The window callback supplies a headless close request; HTTP, the event stream,
the supervisor and CPU training are real. Native UI evidence is recorded
separately in docs/baseline/.
"""

import json
import os
import re
import signal
import subprocess
import sys
import time
from urllib.parse import urlsplit

import httpx2
import pytest

from opendpd.runtime.procs import descendants, is_same_process, kill_tree, process_identity
from opendpd.schemas import TERMINAL_STATUSES
from opendpd.server.security import CSRF_HEADER
from opendpd.services.recipes import instantiate
from opendpd.studio.launcher import LOCK_FILE, launch, port_is_free, workspace_guard
from opendpd.studio.window import Availability

pytestmark = pytest.mark.integration


def test_window_shutdown_drains_live_events_and_stops_worker_before_unlocking(tmp_path):
    workspace = tmp_path / "workspace"
    worker = None
    children = []
    run_id = None
    port = None
    stream = None
    event_lines = None
    failure = None
    client = httpx2.Client(follow_redirects=True, timeout=10)

    def close_window(url, active_runs):
        nonlocal failure
        try:
            use_window(url, active_runs)
        except BaseException as error:  # noqa: BLE001 - the launcher takes it for a broken window and serves on, in a browser
            failure = error

    def use_window(url, active_runs):
        nonlocal worker, children, run_id, port, stream, event_lines
        parts = urlsplit(url)
        origin, port = f"{parts.scheme}://{parts.netloc}", parts.port
        response = client.get(url)
        assert response.status_code == 200
        session = client.get(origin + "/api/v1/session").json()
        client.headers[CSRF_HEADER] = session["csrf_token"]
        response = client.post(origin + "/api/v1/datasets/import-builtin", json={"name": "DPA_200MHz"})
        assert response.status_code == 201, response.text

        config = instantiate("pa-gru-smoke-v1", "dpa-200mhz")
        # Leave time to close during computation without mutating recipe defaults.
        config = config.model_copy(update={"training": config.training.model_copy(update={"epochs": 3000})})
        response = client.post(origin + "/api/v1/runs", json={"config": json.loads(config.model_dump_json())})
        assert response.status_code == 201, response.text
        run_id = response.json()["run_id"]
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            record = client.get(origin + f"/api/v1/runs/{run_id}").json()
            if record.get("worker"):
                worker = record["worker"]
            if record["status"] == "running" and (record.get("progress_epoch") or 0) >= 1:
                break
            time.sleep(0.1)
        else:
            pytest.fail("worker did not begin training")
        assert worker is not None and is_same_process(worker["pid"], worker["create_time"])
        children = [identity for pid in descendants(worker["pid"]) if (identity := process_identity(pid))]
        assert active_runs() == 1

        # Deliberately retain the live stream beyond the window callback. The
        # old unbounded HTTP drain prevented lifespan shutdown from ever running.
        stream = client.stream("GET", origin + f"/api/v1/runs/{run_id}/events")
        response = stream.__enter__()
        assert response.status_code == 200
        event_lines = response.iter_lines()  # keep the reader alive until launch() has returned
        assert next(event_lines).startswith("id:")
        assert not response.is_closed

    try:
        assert launch(workspace, mode="window", availability=lambda: Availability("headless test shell"),
                      window_runner=close_window) == 0
        if failure is not None:
            raise failure
        assert worker is not None
        assert not is_same_process(worker["pid"], worker["create_time"])
        # multiprocessing's resource tracker, a child of the worker, exits on its own once the worker is gone (10 ms on Python 3.15).
        deadline = time.monotonic() + 5
        while (left := [pid for pid, created in children if is_same_process(pid, created)]) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not left
        record = json.loads((workspace / "runs" / run_id / "run.json").read_text())
        assert record["status"] in {status.value for status in TERMINAL_STATUSES}
        assert not (workspace / LOCK_FILE).exists()
        assert port_is_free(port)
        with workspace_guard(workspace):
            pass
    finally:
        if stream is not None:
            stream.__exit__(None, None, None)
        client.close()
        if worker and is_same_process(worker["pid"], worker["create_time"]):
            kill_tree(worker["pid"])


@pytest.mark.skipif(os.name == "nt", reason="a console Ctrl+C cannot be sent to one child process on Windows")
@pytest.mark.parametrize("interrupts", [1, 2])
def test_ctrl_c_with_an_open_run_page_stops_studio_and_its_worker(tmp_path, interrupts):
    workspace = tmp_path / "workspace"
    log = tmp_path / "studio.log"
    environment = dict(os.environ, PYTHONUNBUFFERED="1")
    with log.open("w") as output:
        studio = subprocess.Popen([sys.executable, "-m", "opendpd.commands", "gui", "--workspace", str(workspace),
                                   "--no-browser"], stdout=output, stderr=subprocess.STDOUT, env=environment)
    worker = None

    def wait(check, timeout=40):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if value := check():
                return value
            time.sleep(0.05)
        pytest.fail("condition not met in time:\n" + log.read_text())

    try:
        with httpx2.Client(follow_redirects=True, timeout=10) as client:
            url = wait(lambda: re.search(r"http://\S+/bootstrap\?token=\S+", log.read_text())).group()
            parts = urlsplit(url)
            api = f"{parts.scheme}://{parts.netloc}/api/v1"
            client.get(url)
            client.headers[CSRF_HEADER] = client.get(api + "/session").json()["csrf_token"]
            client.post(api + "/datasets/import-builtin", json={"name": "DPA_200MHz"})
            config = instantiate("pa-gru-smoke-v1", "dpa-200mhz")
            config = config.model_copy(update={"training": config.training.model_copy(update={"epochs": 3000})})
            run_id = client.post(api + "/runs", json={"config": json.loads(config.model_dump_json())}).json()["run_id"]
            record = wait(lambda: (r := client.get(f"{api}/runs/{run_id}").json()).get("progress_epoch") and r)
            worker = record["worker"]
            with client.stream("GET", f"{api}/runs/{run_id}/events") as events:
                lines = events.iter_lines()          # referenced until the end: a dropped iterator closes the stream
                assert next(lines).startswith("id:")
                requested = time.monotonic()
                for _ in range(interrupts):
                    studio.send_signal(signal.SIGINT)
                    time.sleep(0.3)
                assert studio.wait(timeout=20) == 0, log.read_text()
                assert time.monotonic() - requested < 15
        assert not is_same_process(worker["pid"], worker["create_time"])
        record = json.loads((workspace / "runs" / run_id / "run.json").read_text())
        assert record["status"] == "interrupted" and "shut down" in record["status_reason"]
        assert not (workspace / LOCK_FILE).exists()
        assert "Traceback" not in log.read_text() and "Cancel " not in log.read_text()
    finally:
        if studio.poll() is None:
            studio.kill()
            studio.wait(timeout=10)
        if worker and is_same_process(worker["pid"], worker["create_time"]):
            kill_tree(worker["pid"])
