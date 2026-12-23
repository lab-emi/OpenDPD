"""Stopping a run: between batches, with the best checkpoint of its finished epochs registered and usable."""
import json
import os
import signal
import sys
import time

import pytest

from opendpd.runtime.db import RunStore
from opendpd.runtime.supervisor import Supervisor
from opendpd.schemas import RunEventType, RunStatus, TERMINAL_STATUSES
from opendpd.services import experiments
from opendpd.services.evaluation import trained_model
from opendpd.services.legacy_adapter import load_checkpoint
from opendpd.services.recipes import instantiate
from opendpd.services.workspace import Workspace

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    ws = Workspace.create(tmp_path_factory.mktemp("cancel") / "ws")
    ws.register_builtin_dataset("DPA_200MHz")
    return ws


@pytest.fixture(scope="module")
def pa(ws):
    record = experiments.execute_run(ws, experiments.create_run(ws, pa_config(epochs=1)).run_id)
    assert record.status == RunStatus.succeeded, record.error
    return record


def pa_config(**training):
    config = instantiate("pa-gru-smoke-v1", "dpa-200mhz")
    return config.model_copy(update={"training": config.training.model_copy(update=training)})


def dpd_config(pa, **training):
    config = instantiate("dpd-gru-smoke-v1", "dpa-200mhz", pa_run_id=pa.run_id)
    return config.model_copy(update={"training": config.training.model_copy(update=training)})


def stop_during(ws, config, phase, epoch=None):
    """Execute in this process and request the stop as soon as ``phase`` (of ``epoch``) has started."""
    requested, batches = [], []

    def emit(kind, payload):
        if kind != RunEventType.progress or payload.get("scope") != "live":
            return
        if requested and payload.get("batch"):
            batches.append(payload)
        if payload.get("phase") == phase and epoch in (None, payload.get("epoch")):
            requested.append(phase)

    record = experiments.execute_run(ws, experiments.create_run(ws, config).run_id, emit=emit,
                                     should_cancel=lambda: bool(requested))
    assert record.status == RunStatus.cancelled, record.error
    assert not batches, "a batch was computed after the stop was requested"
    assert experiments.load_result(ws, record.run_id) is None          # nothing is scored for a stopped run
    return record, {a.artifact_id: a for a in experiments.load_artifacts(ws, record.run_id).artifacts}


def test_stop_in_the_first_epoch_says_that_nothing_was_saved(ws):
    record, artifacts = stop_during(ws, pa_config(epochs=3), "train")
    assert "stopped before training batch 1 of" in record.status_reason
    assert record.status_reason.endswith("no usable checkpoint had been saved yet")
    assert "checkpoint-best" not in artifacts and record.progress_epoch is None


@pytest.mark.parametrize("phase,name", [("train", "training"), ("val", "validation"), ("test", "test")])
def test_stop_in_a_later_epoch_keeps_and_registers_the_best_checkpoint(ws, phase, name):
    record, artifacts = stop_during(ws, pa_config(epochs=3), phase, epoch=1)
    assert f"stopped before {name} batch 1 of" in record.status_reason
    assert "checkpoint-best" in record.status_reason and record.progress_epoch == 1
    assert {"checkpoint-best", "log-history", "log-best"} <= artifacts.keys()
    assert [(p.epoch, p.split) for p in experiments.training_history(ws, record.run_id)] == [(0, "val"), (0, "test")]
    # the registered weights are usable: the evaluator's own loader rebuilds the network from them
    path = ws.run_dir(record.run_id) / artifacts["checkpoint-best"].file.path
    loaded = trained_model(ws, record.run_id).net.state_dict()
    assert all((loaded[key] == value).all() for key, value in load_checkpoint(path).items())


def test_an_epoch_whose_last_batch_is_running_is_saved_before_the_run_stops(ws, monkeypatch):
    from modules import train_funcs
    import project

    requested = []
    calculate = train_funcs.calculate_metrics

    def request_while_scoring(args, stat, *rest, **options):
        requested.append(True)
        return calculate(args, stat, *rest, **options)

    monkeypatch.setattr(project, "calculate_metrics", request_while_scoring)
    config = pa_config(epochs=2, eval_test=False)                      # validation is the last phase of an epoch here
    for epochs, reason in ((2, "stopped before training batch 1 of"), (1, "stopped after the last epoch")):
        requested.clear()
        config.training.epochs = epochs
        record = experiments.execute_run(ws, experiments.create_run(ws, config).run_id,
                                         should_cancel=lambda: bool(requested))
        assert record.status == RunStatus.cancelled and reason in record.status_reason
        assert record.progress_epoch == 1
        assert experiments.load_artifacts(ws, record.run_id).by_kind("checkpoint")


def test_stop_during_the_final_evaluation_keeps_the_trained_model(ws, pa):
    record, artifacts = stop_during(ws, dpd_config(pa, epochs=1), "evaluate")
    assert "stopped before evaluation batch 1 of" in record.status_reason and record.error is None
    assert "/train_dpd/" in artifacts["checkpoint-best"].file.path and "result" not in artifacts


def test_ilc_stop_between_plant_evaluations_of_the_ideal_reference_is_a_cancellation(ws, pa, monkeypatch):
    from opendpd.services import ilc

    config = instantiate("dpd-ilc-ila-v1", "dpa-200mhz", pa_run_id=pa.run_id)
    config.model.parameters = {"K": 3, "Q": 2, "iterations": 1, "fit_samples": 2048}
    ideal = ilc.ideal_test

    def cancelled_ideal(ws, run_dir, *args, **options):
        (run_dir / "CANCEL").write_text("now")
        return ideal(ws, run_dir, *args, **options)

    monkeypatch.setattr(ilc, "ideal_test", cancelled_ideal)
    record = experiments.execute_run(ws, experiments.create_run(ws, config).run_id)
    assert record.status == RunStatus.cancelled and record.error is None
    assert experiments.load_artifacts(ws, record.run_id).by_kind("checkpoint")


def test_least_squares_fit_polls_before_the_basis_and_before_the_solve(ws):
    config = instantiate("pa-mp-ls-v1", "dpa-200mhz")
    for polls, before in ((1, "the least-squares fit"), (2, "the least-squares solve")):
        calls = []
        record = experiments.execute_run(ws, experiments.create_run(ws, config).run_id,
                                         should_cancel=lambda: calls.append(1) or len(calls) >= polls)
        assert record.status == RunStatus.cancelled
        assert record.status_reason == f"stopped before {before}; no usable checkpoint had been saved yet"


def test_files_of_a_worker_that_died_without_a_manifest_are_found_again(ws, pa):
    dpd = experiments.execute_run(ws, experiments.create_run(ws, dpd_config(pa, epochs=1)).run_id)
    files = lambda manifest: {a.artifact_id: a.file for a in manifest.artifacts}
    for record in (pa, dpd):
        written = experiments.load_artifacts(ws, record.run_id)
        assert files(experiments.recover_artifacts(ws, record.run_id)) == files(written)
    # a checkpoint whose write was cut short is not offered as one; the epoch log still is
    path = ws.run_dir(dpd.run_id) / files(written)["checkpoint-best"].path
    path.write_bytes(path.read_bytes()[:-40])
    torn = experiments.recover_artifacts(ws, dpd.run_id)
    assert files(written).keys() - files(torn).keys() == {"checkpoint-best"} and not torn.complete


@pytest.fixture
def supervisor(ws, tmp_path):
    store = RunStore(tmp_path / "metadata.sqlite")
    sup = Supervisor(ws, store, poll_interval=0.05, cancel_grace=20)
    sup.start()
    yield sup
    sup.stop(timeout=5)
    store.close()


def wait_for(predicate, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value := predicate():
            return value
        time.sleep(0.05)
    raise AssertionError("condition not met in time")


def finished(sup, run_id):
    record = sup.store.get_run(run_id)
    return record if record.status in TERMINAL_STATUSES else None


def test_worker_stops_inside_a_long_epoch(supervisor):
    # thousands of batches per epoch: the end of the first one is minutes away
    record = supervisor.submit(pa_config(epochs=2, frame_length=200, frame_stride=1, batch_size=8))
    wait_for(lambda: any(e.payload.get("batch") for e in supervisor.store.events_after(record.run_id)
                         if e.type == RunEventType.progress))
    requested = time.monotonic()
    supervisor.cancel(record.run_id)
    final = wait_for(lambda: finished(supervisor, record.run_id))
    assert time.monotonic() - requested < 5
    assert final.status == RunStatus.cancelled and final.exit_code == 3 and final.progress_epoch is None
    assert "stopped before training batch" in final.status_reason       # the worker's own account, not a generic one
    assert experiments.load_run(supervisor.ws, record.run_id).status == RunStatus.cancelled


STAGED_WORKER = """
import json, sys, time
from datetime import datetime, timezone
from pathlib import Path
stage, answer_after = sys.argv[1], float(sys.argv[2])
event = {"ts": datetime.now(timezone.utc).isoformat(), "type": "progress", "payload": {"scope": "live", "phase": stage}}
Path("events.jsonl").write_text(json.dumps(event) + "\\n")
while not Path("CANCEL").exists():
    time.sleep(0.02)
time.sleep(answer_after)
raise SystemExit(3)
"""


@pytest.mark.parametrize("stage,answer_after", [("prepare", 60), ("train", 3.5)])
def test_a_worker_that_is_still_starting_is_ended_at_once_and_a_computing_one_may_finish_its_batch(
        supervisor, monkeypatch, stage, answer_after):
    # Loading PyTorch and the data takes seconds, sees no cancel request and has nothing to save.
    monkeypatch.setattr(supervisor, "worker_command",
                        lambda record: [sys.executable, "-c", STAGED_WORKER, stage, str(answer_after)])
    record = supervisor.submit(pa_config(epochs=2))
    wait_for(lambda: any(e.type == RunEventType.progress for e in supervisor.store.events_after(record.run_id)))
    requested = time.monotonic()
    supervisor.cancel(record.run_id)
    final = wait_for(lambda: finished(supervisor, record.run_id))
    assert final.status == RunStatus.cancelled and final.status_reason.endswith("no usable checkpoint had been saved yet")
    if stage == "prepare":
        assert time.monotonic() - requested < 5
    else:
        assert final.exit_code == 3


STUCK_WORKER = """
import sys, time, zipfile
from pathlib import Path
for name in ("save/d/train_pa/PA_X_P_1.pt", "log/d/train_pa/history/PA_X_P_1.csv", "log/d/train_pa/best/PA_X_P_1.csv"):
    Path(name).parent.mkdir(parents=True, exist_ok=True)
    Path(name).write_text("EPOCH,VAL_NMSE\\n0,-20\\n")
with zipfile.ZipFile("save/d/train_pa/PA_X_P_1.pt", "w") as archive:
    archive.writestr("data", b"weights of the first epoch")
Path("ready").touch()
time.sleep(60)
"""


def test_worker_killed_after_the_grace_period_keeps_its_checkpoint_and_real_exit_code(supervisor, monkeypatch):
    monkeypatch.setattr(supervisor, "worker_command", lambda record: [sys.executable, "-c", STUCK_WORKER])
    supervisor.cancel_grace = 0.2
    record = supervisor.submit(pa_config(epochs=2))
    wait_for(lambda: (supervisor.ws.run_dir(record.run_id) / "ready").exists())
    supervisor.cancel(record.run_id)
    final = wait_for(lambda: finished(supervisor, record.run_id))
    assert final.status == RunStatus.cancelled and "after the cancel grace period" in final.status_reason
    assert final.exit_code == (-signal.SIGTERM if os.name != "nt" else signal.SIGTERM)
    assert "checkpoint-best" in final.status_reason
    listed = json.loads((supervisor.ws.run_dir(record.run_id) / "artifacts.json").read_text())["artifacts"]
    assert {"checkpoint-best", "log-history", "log-best"} <= {a["artifact_id"] for a in listed}


def test_checkpoint_of_a_cancelled_run_is_downloadable(ws, monkeypatch):
    import hashlib

    from fastapi.testclient import TestClient

    from opendpd.server.app import create_app
    from opendpd.services import model_download

    record, artifacts = stop_during(ws, pa_config(epochs=3), "train", epoch=1)
    with TestClient(create_app(ws.root, bootstrap_token="tok"), base_url="http://127.0.0.1") as client:
        client.post("/api/v1/session/bootstrap", json={"token": "tok"})
        assert client.get(f"/api/v1/runs/{record.run_id}").json()["status"] == "cancelled"
        for snapshot in (True, False):                                # False: a model above the snapshot size limit
            if not snapshot:
                monkeypatch.setattr(model_download, "read_model", lambda root: None)
            info = client.get(f"/api/v1/runs/{record.run_id}/checkpoint").json()
            assert info["available"] and not info["final"]
            data = client.get(info["download_url"]).content
            assert hashlib.sha256(data).hexdigest() == info["sha256"] == artifacts["checkpoint-best"].file.sha256
