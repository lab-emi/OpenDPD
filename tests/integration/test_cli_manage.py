"""``opendpd runs list|show|delete`` and ``opendpd datasets edit|delete``."""

import io
import json
import shutil
import sqlite3
import sys
from datetime import datetime, timezone

import pytest

from opendpd.cli import studio_main
from opendpd.runtime.db import RunStore
from opendpd.runtime.procs import worker_info
from opendpd.schemas import RunEventType, RunStatus, SignalSpec
from opendpd.schemas.dataset import DatasetCapture
from opendpd.services import removal
from opendpd.services.experiments import RUN_FILE, create_run, execute_run, load_run, save_run
from opendpd.services.recipes import instantiate
from opendpd.services.workspace import Workspace


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """A PA run and a DPD run trained through it."""
    ws = Workspace.create(tmp_path_factory.mktemp("manage") / "ws")
    ws.register_builtin_dataset("DPA_200MHz")
    ws.register_builtin_dataset("APA_200MHz")
    pa = execute_run(ws, create_run(ws, instantiate("pa-gru-smoke-v1", "dpa-200mhz"), name="Bench PA").run_id)
    dpd = execute_run(ws, create_run(ws, instantiate("dpd-gru-smoke-v1", "dpa-200mhz", pa_run_id=pa.run_id)).run_id)
    assert pa.status == dpd.status == RunStatus.succeeded
    return ws, pa.run_id, dpd.run_id


@pytest.fixture
def copy(finished, tmp_path):
    shutil.copytree(finished[0].root, tmp_path / "ws")
    return Workspace.open(tmp_path / "ws"), finished[1], finished[2]


def cli(ws, *argv) -> int:
    return studio_main([*map(str, argv), "--workspace", str(ws.root)])


def tree(root) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def answer(monkeypatch, text: str) -> None:
    terminal = io.StringIO(text)
    terminal.isatty = lambda: True
    monkeypatch.setattr(sys, "stdin", terminal)


def index(ws, *run_ids) -> None:
    """What Studio does when it opens the workspace."""
    store = RunStore(ws.root / "metadata.sqlite")
    for run_id in run_ids:
        store.upsert_run(load_run(ws, run_id))
        store.append_event(run_id, RunEventType.log, {"line": "x"})
    store.close()


def test_runs_list_and_show(copy, capsys):
    ws, pa, dpd = copy
    assert cli(ws, "runs", "list") == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == [dpd, pa] and "succeeded" in lines[1] and lines[1].endswith("Bench PA")
    for options, expected in ((["--search", "bench"], [pa]), (["--search", "TRAIN_DPD"], [dpd]), (["--limit", "1"], [dpd]),
                              (["--status", "failed"], []), ([], [dpd, pa])):
        assert cli(ws, "runs", "list", "--json", *options) == 0
        assert [r["run_id"] for r in json.loads(capsys.readouterr().out)] == expected
    assert cli(ws, "runs", "show", pa) == 0
    out = capsys.readouterr().out
    assert "NMSE" in out and "file: checkpoint" in out and f"used by: {dpd} (pa_surrogate)" in out
    assert cli(ws, "runs", "show", dpd, "--json") == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["run"]["run_id"] == dpd and shown["result"]["metrics"] and shown["artifacts"]["artifacts"]
    assert [link["run_id"] for link in shown["lineage"]["parents"]] == [pa]
    (ws.run_dir(pa) / RUN_FILE).write_text("{half")
    assert cli(ws, "runs", "list", "--json") == 0            # one damaged run does not hide the others
    shown = capsys.readouterr()
    assert [r["run_id"] for r in json.loads(shown.out)] == [dpd] and "cannot be read" in shown.err


@pytest.mark.parametrize("name", [RUN_FILE, "config.resolved.json"])
def test_a_damaged_run_does_not_hide_the_others(copy, capsys, name):
    ws, pa, dpd = copy
    (ws.run_dir(dpd) / name).write_text("{half")
    assert cli(ws, "runs", "show", pa) == 0
    assert "NMSE" in capsys.readouterr().out


def test_a_run_without_its_record_still_needs_what_it_uses(copy, capsys):
    """What a deletion meets while another process creates a run: the configuration is written before run.json."""
    ws, pa, dpd = copy
    (ws.run_dir(dpd) / RUN_FILE).unlink()
    for argv in (["runs", "delete", pa], ["datasets", "delete", "dpa-200mhz"]):
        assert cli(ws, *argv, "--yes") == 2
        assert f"of run '{dpd}' cannot be read" in capsys.readouterr().err
    assert ws.run_dir(pa).is_dir() and ws.dataset_dir("dpa-200mhz").is_dir()
    assert cli(ws, "runs", "delete", dpd, "--yes") == 0 and cli(ws, "runs", "delete", pa, "--yes") == 0


def test_status_choices_are_the_run_states(capsys):
    from opendpd.commands import build_parser

    for status in RunStatus:
        build_parser().parse_args(["runs", "list", "--workspace", "x", "--status", status.value])


def test_deleting_a_run_asks_first_and_removes_exactly_what_it_said(copy, monkeypatch, capsys):
    ws, pa, dpd = copy
    index(ws, pa, dpd)
    (ws.root / "figures").mkdir()
    (ws.root / "figures" / "fig-1.json").write_text(json.dumps({"runs": [dpd]}))
    (ws.exports_dir / f"{dpd}-share.zip").write_bytes(b"zip")
    before = tree(ws.root)
    monkeypatch.setattr(sys, "stdin", io.StringIO("y\n"))     # not a terminal: the answer is not read
    assert cli(ws, "runs", "delete", dpd) == 2
    assert "add --yes" in capsys.readouterr().err
    answer(monkeypatch, "\n")
    assert cli(ws, "runs", "delete", dpd) == 1 and "nothing was deleted" in capsys.readouterr().out
    unchanged = tree(ws.root)
    assert {k: v for k, v in unchanged.items() if "metadata" not in k} == {k: v for k, v in before.items() if "metadata" not in k}

    answer(monkeypatch, "y\n")
    assert cli(ws, "runs", "delete", dpd) == 0
    out = capsys.readouterr().out
    files = [name for name in before if name.startswith(f"runs/{dpd}/")]
    assert f"runs/{dpd}: {len(files)} files" in out and "Studio's run list with 1 events" in out and f"deleted run '{dpd}'" in out
    assert "figures/fig-1.json stays" in out and f"exports/{dpd}-share.zip stays" in out
    after = tree(ws.root)
    assert {name for name in before if name not in after and "metadata" not in name} == set(files)
    assert not list(ws.root.glob(".delete-*"))
    store = RunStore(ws.root / "metadata.sqlite")
    assert store.run_ids() == [pa] and store.count_events(dpd) == 0 and store.count_events(pa) == 1
    store.close()

    assert cli(ws, "runs", "delete", pa, "--yes", "--json") == 0      # nothing needs it any more
    assert json.loads(capsys.readouterr().out)["directories"][0]["path"] == f"runs/{pa}"
    assert ws.list_run_ids() == []


def test_a_run_that_is_needed_or_active_is_not_deleted(copy, capsys):
    ws, pa, dpd = copy

    def refused(run_id, said):
        before = tree(ws.root / "runs")
        assert cli(ws, "runs", "delete", run_id, "--yes") == 2
        err = capsys.readouterr().err
        assert said in err and err.count("\n") == 1 and tree(ws.root / "runs") == before

    refused(pa, f"is needed by {dpd} (pa_surrogate); delete those runs first")
    refused("run-nope", "`opendpd runs list --workspace ")
    refused(pa.upper(), "does not exist")                     # also where the disk ignores case
    done = load_run(ws, dpd)
    now = datetime.now(timezone.utc)
    alive = worker_info()
    running = done.model_dump() | {"status": "running", "finished_at": None, "started_at": now, "worker": alive.model_dump()}
    save_run(ws, type(done).model_validate(running))
    refused(dpd, "is running; wait until it has finished, or cancel it first")
    save_run(ws, done)
    store = RunStore(ws.root / "metadata.sqlite")             # the service knows more than run.json
    store.upsert_run(type(done).model_validate(done.model_dump() | {"status": "queued", "started_at": None, "finished_at": None, "worker": None}))
    store.close()
    refused(dpd, "is queued; cancel it first")
    store = RunStore(ws.root / "metadata.sqlite")
    store.delete_run(dpd)
    store.close()
    (ws.run_dir(dpd) / "config.resolved.json").write_text("{half")
    refused(pa, f"configuration of run '{dpd}' cannot be read")
    gone = running | {"worker": alive.model_dump() | {"create_time": 1.0}}
    save_run(ws, type(done).model_validate(gone))             # its process ended without a word
    assert cli(ws, "runs", "delete", dpd, "--yes") == 0
    (ws.run_dir(pa) / RUN_FILE).write_text("{half")           # damaged itself: still deletable
    assert cli(ws, "runs", "delete", pa, "--yes") == 0


def test_a_retry_does_not_need_the_run_it_repeats(copy, capsys):
    ws, _, dpd = copy
    retry = create_run(ws, instantiate("pa-gru-smoke-v1", "dpa-200mhz"), parent_run_id=dpd)
    assert cli(ws, "runs", "delete", dpd, "--yes") == 0
    assert load_run(ws, retry.run_id).parent_run_id == dpd


def test_a_failed_deletion_puts_everything_back(copy, monkeypatch, capsys):
    ws, _, dpd = copy
    index(ws, dpd)
    before = tree(ws.root / "runs")

    def broken(self, run_id):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(RunStore, "delete_run", broken)
    assert cli(ws, "runs", "delete", dpd, "--yes") == 2
    assert "disk I/O error; nothing was deleted" in capsys.readouterr().err
    assert tree(ws.root / "runs") == before and not list(ws.root.glob(".delete-*"))


def test_studio_sees_what_the_command_line_deleted_and_changed(copy, capsys):
    from fastapi.testclient import TestClient

    from opendpd.server.app import create_app

    ws, pa, dpd = copy
    app = create_app(ws.root, bootstrap_token="t", supervisor_kwargs={"poll_interval": 0.1}, shutdown_timeout=3)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        client.post("/api/v1/session/bootstrap", json={"token": "t"})
        assert {r["run_id"] for r in client.get("/api/v1/runs").json()} == {pa, dpd}
        assert cli(ws, "runs", "delete", dpd, "--yes") == 0
        assert cli(ws, "datasets", "edit", "dpa-200mhz", "--name", "Lab PA") == 0
        assert [r["run_id"] for r in client.get("/api/v1/runs").json()] == [pa]
        assert client.get(f"/api/v1/runs/{dpd}").status_code == 404
        assert client.get("/api/v1/datasets/dpa-200mhz").json()["display_name"] == "Lab PA"


def test_editing_a_dataset_changes_only_what_is_given(copy, capsys):
    ws, _, _ = copy
    manifest = ws.get_dataset("dpa-200mhz")
    ws.save_dataset(manifest.model_copy(update={"signal": manifest.signal.model_copy(update={"modulation": "64QAM"})}))
    before, samples = ws.get_dataset("dpa-200mhz"), tree(ws.dataset_dir("dpa-200mhz") / "raw")
    assert cli(ws, "datasets", "edit", "dpa-200mhz", "--name", "Lab PA", "--notes", "", "--bandwidth", "100e6", "--unset", "nperseg", "--json") == 0
    changed = json.loads(capsys.readouterr().out)
    after = ws.get_dataset("dpa-200mhz")
    assert after.model_dump(mode="json") == changed
    assert after == before.model_copy(update={"display_name": "Lab PA", "notes": "", "signal": SignalSpec(
        **before.signal.model_dump() | {"bandwidth_hz": 100e6, "nperseg": None})})
    assert after.signal.modulation == "64QAM" and tree(ws.dataset_dir("dpa-200mhz") / "raw") == samples
    assert cli(ws, "datasets", "edit", "dpa-200mhz", "--nperseg", "2048") == 0
    assert "nperseg: None -> 2048" in capsys.readouterr().out
    for options, said in ((["--bandwidth", "9e12"], "--bandwidth: bandwidth_hz cannot exceed sample_rate_hz"), ([], "nothing to change"),
                          (["--fs", "1e9", "--unset", "fs"], "contradict"), (["--name", " "], "--name cannot be empty"),
                          (["--name", "x" * 201], "--name: String should have at most 200 characters")):
        assert cli(ws, "datasets", "edit", "dpa-200mhz", *options) == 2
        assert said in capsys.readouterr().err
    assert ws.get_dataset("dpa-200mhz").signal.nperseg == 2048
    assert cli(ws, "datasets", "edit", "nope", "--name", "x") == 2 and "opendpd datasets list" in capsys.readouterr().err


def test_deleting_a_dataset(copy, monkeypatch, capsys):
    ws, pa, dpd = copy
    assert cli(ws, "datasets", "delete", "dpa-200mhz", "--yes") == 2
    assert f"is used by {pa}, {dpd}; delete those runs first" in capsys.readouterr().err
    # a set of captures, as the PA library writes it
    first = ws.get_dataset("apa-200mhz")
    for name in ("set-1", "set-2"):
        shutil.copytree(ws.dataset_dir("apa-200mhz"), ws.dataset_dir(name))
    captures = [DatasetCapture(dataset_id=d, preset_id="p", label=d, n_samples=9000, sample_rate_hz=8e8, bandwidth_hz=2e8) for d in ("set-1", "set-2")]
    ws.save_dataset(first.model_copy(update={"dataset_id": "set-1", "captures": captures}))
    ws.save_dataset(first.model_copy(update={"dataset_id": "set-2", "parent_dataset_id": "set-1"}))
    assert cli(ws, "datasets", "delete", "set-2", "--yes") == 2
    assert "delete 'set-1' to remove the whole set" in capsys.readouterr().err
    answer(monkeypatch, "no\n")
    assert cli(ws, "datasets", "delete", "set-1") == 1 and ws.dataset_dir("set-1").is_dir()
    assert cli(ws, "datasets", "delete", "set-1", "--yes") == 0
    assert "datasets/set-1: " in (out := capsys.readouterr().out) and "datasets/set-2: " in out
    assert sorted(d.dataset_id for d in ws.list_datasets()) == ["apa-200mhz", "dpa-200mhz"]
    assert sorted(p.name for p in ws.datasets_dir.iterdir()) == ["apa-200mhz", "dpa-200mhz"]


def test_files_that_cannot_be_deleted_are_named(copy, monkeypatch, capsys):
    ws, _, dpd = copy

    def stuck(path):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(removal.shutil, "rmtree", stuck)
    assert cli(ws, "runs", "delete", dpd, "--yes") == 2
    left = next(ws.root.glob(".delete-*"))
    assert f"its files in {left} could not be deleted" in capsys.readouterr().err and dpd not in ws.list_run_ids()
