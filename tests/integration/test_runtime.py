"""S03 runtime tests: real worker processes, cancel, crash, restart recovery."""

import json

import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import pytest

from opendpd.runtime.db import RunStore
from opendpd.runtime.procs import is_same_process, process_identity
from opendpd.runtime.supervisor import Supervisor
from opendpd.schemas import RunEventType, RunStatus, TERMINAL_STATUSES, WorkerInfo
from opendpd.services import experiments
from opendpd.services.recipes import instantiate
from opendpd.services.workspace import Conflict, Workspace

pytestmark = pytest.mark.integration


def wait_for(predicate, timeout=120, interval=0.2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition not met in time")


@pytest.fixture
def runtime(tmp_path):
    ws = Workspace.create(tmp_path / "ws")
    ws.register_builtin_dataset("DPA_200MHz")
    store = RunStore(ws.root / "metadata.sqlite")
    sup = Supervisor(ws, store, poll_interval=0.1, cancel_grace=20)
    sup.start()
    yield ws, store, sup
    sup.stop(timeout=5)
    store.close()


def smoke(epochs=3):
    cfg = instantiate("pa-gru-smoke-v1", "dpa-200mhz")
    return cfg.model_copy(update={"training": cfg.training.model_copy(update={"epochs": epochs})})


def test_different_gpus_dispatch_together_and_same_gpu_waits(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from opendpd.services import capabilities

    monkeypatch.setattr(capabilities, "detect_devices",
                        lambda: {"cuda": {"detected": True, "count": 2}})
    ws = Workspace.create(tmp_path / "ws")
    ws.register_builtin_dataset("DPA_200MHz")
    store = RunStore(ws.root / "metadata.sqlite")
    sup = Supervisor(ws, store)
    dispatched = []

    def spawn(record):
        dispatched.append(record.run_id)
        store.transition(record.run_id, RunStatus.running)
        sup._active[record.run_id] = SimpleNamespace(device_key=sup._device_key(record))

    monkeypatch.setattr(sup, "_spawn", spawn)
    try:
        records = []
        for index in (0, 0, 1):
            config = smoke()
            config.execution.device = "cuda"
            config.execution.device_index = index
            record = experiments.create_run(ws, config)
            store.upsert_run(record)
            records.append(record)
        assert [r.device for r in records] == ["cuda:0", "cuda:0", "cuda:1"]
        sup._accepting = True
        sup._dispatch()
        assert dispatched == [records[0].run_id, records[2].run_id]
        assert store.get_run(records[1].run_id).status == RunStatus.queued
        sup._active.pop(records[0].run_id)
        sup._dispatch()
        assert dispatched[-1] == records[1].run_id
    finally:
        store.close()


def test_run_completes_through_worker_with_events(runtime):
    ws, store, sup = runtime
    record = sup.submit(smoke(), idempotency_key="k1")
    assert record.status == RunStatus.queued
    assert sup.submit(smoke(), idempotency_key="k1").run_id == record.run_id   # idempotent
    changed = smoke()
    changed.training.seed += 1
    with pytest.raises(Conflict, match=record.run_id):
        sup.submit(changed, idempotency_key="k1")
    final = wait_for(lambda: (r := store.get_run(record.run_id)) and r.status in TERMINAL_STATUSES and r)
    assert final.status == RunStatus.succeeded, final.error
    assert final.worker and final.exit_code == 0 and final.result_id and final.progress_epoch == 3
    types = [e.type for e in store.events_after(record.run_id, 0)]
    assert types[0] == RunEventType.status and RunEventType.metric in types and RunEventType.progress in types
    assert types[-1] == RunEventType.status
    seqs = [e.seq for e in store.events_after(record.run_id, 0)]
    assert seqs == list(range(1, len(seqs) + 1))
    # resume from a cursor: only later events come back
    later = store.events_after(record.run_id, seqs[-3])
    assert [e.seq for e in later] == seqs[-2:]
    # file-side record and artifacts agree with the store
    assert experiments.load_run(ws, record.run_id).status == RunStatus.succeeded
    assert experiments.load_artifacts(ws, record.run_id).complete
    assert (ws.run_dir(record.run_id) / "logs" / "worker.log").stat().st_size > 0
    assert (ws.run_dir(record.run_id) / "events.jsonl").exists()
    assert not is_same_process(final.worker.pid, final.worker.create_time)
    # started_at / finished_at are the executor's own clock (the worker's status events), not the
    # supervisor's spawn time and exit detection: durations compare with `opendpd run` in-process
    worker_status = [json.loads(line) for line in (ws.run_dir(record.run_id) / "events.jsonl").read_text().splitlines()
                     if '"status"' in line]
    worker_status = [e for e in worker_status if e["type"] == "status"]
    assert worker_status[0]["payload"]["to"] == "running" and worker_status[-1]["payload"]["to"] == "succeeded"
    first_ts, last_ts = (datetime.fromisoformat(worker_status[i]["ts"]) for i in (0, -1))
    # the executor stamps, saves run.json, then emits: its stamp sits a few ms *before* the event, whereas
    # the supervisor's spawn time is ≥ an interpreter start-up earlier and its exit detection is *after*
    assert 0 <= (first_ts - final.started_at).total_seconds() < 0.1
    assert 0 <= (last_ts - final.finished_at).total_seconds() < 1.0
    assert final.created_at <= final.started_at <= final.finished_at


def test_api_stays_responsive_and_queue_is_serial(runtime):
    ws, store, sup = runtime
    first = sup.submit(smoke(epochs=40))
    wait_for(lambda: store.get_run(first.run_id).status == RunStatus.running)
    t0 = time.perf_counter()
    second = sup.submit(smoke())
    listed = store.list_runs()
    assert time.perf_counter() - t0 < 1.0
    assert {r.run_id for r in listed} == {first.run_id, second.run_id}
    assert store.get_run(second.run_id).status == RunStatus.queued     # same device -> waits
    assert sup.active_run_ids() == [first.run_id]
    # cancelling the queued run is immediate; cancelling the running one is cooperative
    assert sup.cancel(second.run_id).status == RunStatus.cancelled
    wait_for(lambda: store.get_run(first.run_id).progress_epoch and store.get_run(first.run_id).progress_epoch >= 1)
    t0 = time.perf_counter()
    requested = sup.cancel(first.run_id)
    assert requested.status == RunStatus.cancel_requested and time.perf_counter() - t0 < 1.0
    assert sup.cancel(first.run_id).status == RunStatus.cancel_requested      # idempotent
    final = wait_for(lambda: (r := store.get_run(first.run_id)) and r.status in TERMINAL_STATUSES and r)
    assert final.status == RunStatus.cancelled and final.progress_epoch < 40
    assert not is_same_process(final.worker.pid, final.worker.create_time)
    assert experiments.load_run(ws, first.run_id).status == RunStatus.cancelled
    assert not (ws.run_dir(first.run_id) / "CANCEL").exists()
    # a late completion can never resurrect a cancelled run
    with pytest.raises(ValueError):
        store.transition(first.run_id, RunStatus.succeeded)


def test_cancel_marker_is_cleared_before_the_terminal_state_is_visible(tmp_path, monkeypatch):
    ws = Workspace.create(tmp_path / "ws")
    ws.register_builtin_dataset("DPA_200MHz")
    store = RunStore(ws.root / "metadata.sqlite")
    try:
        sup = Supervisor(ws, store)
        run_id = experiments.create_run(ws, smoke()).run_id
        store.upsert_run(experiments.load_run(ws, run_id))
        store.transition(run_id, RunStatus.running, started_at=datetime.now(timezone.utc))
        store.transition(run_id, RunStatus.cancel_requested)
        marker = ws.run_dir(run_id) / "CANCEL"
        marker.touch()
        transition = store.transition

        def publish(*args, **kwargs):
            final = transition(*args, **kwargs)
            assert final.status == RunStatus.cancelled
            assert not marker.exists()  # a concurrent poll can already see this status
            return final

        monkeypatch.setattr(store, "transition", publish)
        sup._settle(run_id, 3)
        assert store.get_run(run_id).status == RunStatus.cancelled
    finally:
        store.close()


def test_killed_worker_is_reported_as_failed(runtime):
    ws, store, sup = runtime
    record = sup.submit(smoke(epochs=40))
    running = wait_for(lambda: (r := store.get_run(record.run_id)) and r.status == RunStatus.running and r.worker and r)
    os.kill(running.worker.pid, signal.SIGKILL)
    final = wait_for(lambda: (r := store.get_run(record.run_id)) and r.status in TERMINAL_STATUSES and r)
    assert final.status == RunStatus.failed
    assert final.error.code == "worker_died" and final.exit_code not in (0, None)
    assert "out-of-memory" in final.error.hint


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="permission bits are not enforced here")
def test_unwritable_run_directory_fails_explicitly(runtime):
    ws, store, sup = runtime
    sup._accepting = False    # create the run without dispatching it yet
    record = experiments.create_run(ws, smoke())
    store.upsert_run(record)
    run_dir = ws.run_dir(record.run_id)
    os.chmod(run_dir, 0o500)
    try:
        sup._accepting = True
        final = wait_for(lambda: (r := store.get_run(record.run_id)) and r.status in TERMINAL_STATUSES and r)
    finally:
        os.chmod(run_dir, 0o700)
    assert final.status == RunStatus.failed and final.error is not None


def test_restart_recovery_marks_interrupted(tmp_path):
    ws = Workspace.create(tmp_path / "ws")
    store = RunStore(ws.root / "metadata.sqlite")
    now = datetime.now(timezone.utc)
    dead = experiments.RunRecord(run_id="run-dead", task="train_pa", status=RunStatus.running, created_at=now,
                                 started_at=now, worker=WorkerInfo(pid=2 ** 22 - 1, create_time=1.0, host="h"))
    queued = experiments.RunRecord(run_id="run-queued", task="train_pa", status=RunStatus.queued, created_at=now)
    orphan_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    ident = process_identity(orphan_proc.pid)
    orphan = experiments.RunRecord(run_id="run-orphan", task="train_pa", status=RunStatus.running, created_at=now,
                                   started_at=now, worker=WorkerInfo(pid=orphan_proc.pid, create_time=ident[1], host="h"))
    for r in (dead, queued, orphan):
        store.upsert_run(r)
    sup = Supervisor(ws, store, poll_interval=0.1)
    sup.recover()
    assert store.get_run("run-dead").status == RunStatus.interrupted
    assert "not found alive" in store.get_run("run-dead").status_reason
    assert store.get_run("run-queued").status == RunStatus.interrupted
    assert store.get_run("run-orphan").status == RunStatus.interrupted
    assert "terminated" in store.get_run("run-orphan").status_reason
    # psutil already reaped the orphan inside kill_tree, so Popen.wait() cannot
    # see the signal; liveness (pid + start time) is the meaningful check.
    orphan_proc.wait(timeout=10)
    assert not is_same_process(orphan_proc.pid, ident[1])
    assert store.count_runs(RunStatus.running) == 0
    store.close()


@pytest.mark.parametrize("known,final", [(RunStatus.running, RunStatus.succeeded),
                                         (RunStatus.cancel_requested, RunStatus.cancelled)])
def test_a_run_that_finished_after_the_service_was_gone_keeps_its_result(tmp_path, known, final):
    # A closed terminal ends Studio at once; its workers have their own session and compute on.
    ws = Workspace.create(tmp_path / "ws")
    ws.register_builtin_dataset("DPA_200MHz")
    store = RunStore(ws.root / "metadata.sqlite")
    queued = experiments.create_run(ws, smoke(epochs=1))
    done = experiments.execute_run(ws, queued.run_id)
    assert done.status == RunStatus.succeeded, done.error
    store.upsert_run(queued.model_copy(update={"status": known, "started_at": done.started_at,
                                               "worker": WorkerInfo(pid=2 ** 22 - 1, create_time=1.0, host="h")}))
    Supervisor(ws, store).recover()
    for record in (store.get_run(done.run_id), experiments.load_run(ws, done.run_id)):
        assert record.status == final and record.result_id == done.result_id
        assert record.finished_at == done.finished_at and record.exit_code == 0
    assert experiments.load_result(ws, done.run_id) is not None
    store.close()


def test_the_service_ends_within_ten_seconds_when_a_worker_does_not_react(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from opendpd.server.app import create_app

    ws = Workspace.create(tmp_path / "ws")
    ws.register_builtin_dataset("DPA_200MHz")
    stuck = ("import json, pathlib, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
             "pathlib.Path('events.jsonl').write_text(json.dumps({'ts': '2026-01-01T00:00:00+00:00', 'type': 'progress', "
             "'payload': {'scope': 'live', 'phase': 'train'}}) + chr(10)); time.sleep(60)")
    monkeypatch.setattr(Supervisor, "worker_command", lambda self, record: [sys.executable, "-c", stuck])
    app = create_app(ws.root, bootstrap_token="tok")
    with TestClient(app, base_url="http://127.0.0.1"):
        sup = app.state.supervisor
        record = sup.submit(smoke())
        wait_for(lambda: any(e.type == RunEventType.progress for e in sup.store.events_after(record.run_id)))
        process = sup._active[record.run_id].process
        requested = time.monotonic()
    assert time.monotonic() - requested < 9                           # one second of the ten is the HTTP drain
    assert process.poll() is not None
    assert experiments.load_run(ws, record.run_id).status == RunStatus.interrupted


@pytest.mark.parametrize("timeout", [0.2, 20])
def test_stop_terminates_workers_and_marks_interrupted(tmp_path, timeout):
    ws = Workspace.create(tmp_path / "ws")
    ws.register_builtin_dataset("DPA_200MHz")
    store = RunStore(ws.root / "metadata.sqlite")
    sup = Supervisor(ws, store, poll_interval=0.1, cancel_grace=60)
    sup.start()
    record = sup.submit(smoke(epochs=3000))
    running = wait_for(lambda: (r := store.get_run(record.run_id)) and r.status == RunStatus.running and r.worker
                       and (timeout < 1 or r.progress_epoch) and r)
    t0 = time.perf_counter()
    sup.stop(timeout=timeout)
    assert time.perf_counter() - t0 < 15
    with pytest.raises(RuntimeError):
        sup.submit(smoke())
    # The worker was terminated, or it followed the CANCEL file and called its run cancelled. Nobody
    # cancelled it: the service stopped, and the database and run.json say so in the same words.
    final = store.get_run(record.run_id)
    assert final.status == RunStatus.interrupted and "shut down" in final.status_reason
    assert experiments.load_run(ws, record.run_id).status == RunStatus.interrupted
    assert experiments.load_run(ws, record.run_id).status_reason == final.status_reason
    assert final.exit_code                                            # a signal, or 3 when it stopped by itself
    if timeout > 1:
        assert final.exit_code == 3 and "checkpoint-best" in final.status_reason
        assert experiments.load_artifacts(ws, record.run_id).by_kind("checkpoint")
    assert not is_same_process(running.worker.pid, running.worker.create_time)
    store.close()


@pytest.mark.parametrize("broken", ["_request_cancel_file", "_drain_events", "_finalize", "kill_tree"])
def test_a_failing_run_does_not_keep_another_worker_alive_on_stop(tmp_path, monkeypatch, broken):
    from opendpd.runtime import supervisor as module

    ws = Workspace.create(tmp_path / "ws")
    ws.register_builtin_dataset("DPA_200MHz")
    store = RunStore(ws.root / "metadata.sqlite")
    sup = Supervisor(ws, store, poll_interval=0.1)
    monkeypatch.setattr(sup, "_device_key", lambda record: record.run_id)              # two devices, two workers at once
    monkeypatch.setattr(sup, "worker_command", lambda record: [sys.executable, "-c", "import time; time.sleep(60)"])
    sup.start()
    first, second = sup.submit(smoke()), sup.submit(smoke())
    workers = wait_for(lambda: len(sup.active_run_ids()) == 2 and [a.process for a in sup._active.values()])

    def failing(original, is_first):
        def step(target, *args, **kwargs):
            if is_first(target):
                raise RuntimeError("injected")
            return original(target, *args, **kwargs)
        step.__name__ = broken
        return step

    if broken == "kill_tree":
        monkeypatch.setattr(module, broken, failing(module.kill_tree, lambda pid: pid == workers[0].pid))
    else:
        monkeypatch.setattr(sup, broken, failing(getattr(sup, broken), lambda active: active.run_id == first.run_id))
    sup.stop(timeout=0.2)
    assert all(process.poll() is not None for process in workers)
    assert store.get_run(second.run_id).status == RunStatus.interrupted
    if broken != "_finalize":
        assert store.get_run(first.run_id).status == RunStatus.interrupted
    store.close()


def test_a_failing_run_does_not_stop_the_supervisor_from_watching_the_others(runtime, monkeypatch):
    ws, store, sup = runtime
    monkeypatch.setattr(sup, "_device_key", lambda record: record.run_id)
    monkeypatch.setattr(sup, "worker_command", lambda record: [sys.executable, "-c", "raise SystemExit(5)"])
    finalize, broken = sup._finalize, []

    def failing(active, **kwargs):
        if active.run_id in broken:
            raise RuntimeError("injected")
        finalize(active, **kwargs)

    monkeypatch.setattr(sup, "_finalize", failing)
    with sup._lock:
        first = sup.submit(smoke())
        broken.append(first.run_id)
        second = sup.submit(smoke())
    final = wait_for(lambda: (r := store.get_run(second.run_id)).status in TERMINAL_STATUSES and r, timeout=20)
    assert final.exit_code == 5 and final.status == RunStatus.failed
    broken.clear()                                                    # the record is written as soon as it can be
    assert wait_for(lambda: (r := store.get_run(first.run_id)).status in TERMINAL_STATUSES and r, timeout=20).exit_code == 5


def test_store_state_machine_and_schema_version(tmp_path):
    store = RunStore(tmp_path / "m.sqlite")
    now = datetime.now(timezone.utc)
    rec = experiments.RunRecord(run_id="r1", task="train_pa", status=RunStatus.queued, created_at=now)
    store.upsert_run(rec)
    store.transition("r1", RunStatus.running, started_at=now)
    with pytest.raises(ValueError):
        store.transition("r1", RunStatus.queued)
    store.transition("r1", RunStatus.succeeded, finished_at=now)
    assert store.get_run("r1").last_event_seq == 2
    store.close()
    import sqlite3
    conn = sqlite3.connect(tmp_path / "m.sqlite")
    conn.execute("UPDATE meta SET value='99' WHERE key='schema_version'"); conn.commit(); conn.close()
    with pytest.raises(RuntimeError, match="schema 99"):
        RunStore(tmp_path / "m.sqlite")


def test_heartbeat_staleness_uses_store_timestamps(tmp_path):
    from opendpd.schemas import heartbeat_is_stale
    store = RunStore(tmp_path / "m.sqlite")
    now = datetime.now(timezone.utc)
    rec = experiments.RunRecord(run_id="r1", task="train_pa", status=RunStatus.running, created_at=now,
                                started_at=now - timedelta(minutes=5),
                                last_heartbeat_at=now - timedelta(minutes=4))
    store.upsert_run(rec)
    assert heartbeat_is_stale(store.get_run("r1"), now, timedelta(seconds=60))
    store.append_event("r1", RunEventType.heartbeat, {}, last_heartbeat_at=now)
    assert not heartbeat_is_stale(store.get_run("r1"), now, timedelta(seconds=60))
    store.close()


def test_missing_worker_executable_fails_once_and_releases_dispatch_slot(tmp_path, monkeypatch):
    import threading
    ws = Workspace.create(tmp_path / 'workspace')
    ws.register_builtin_dataset('DPA_200MHz')
    store = RunStore(ws.root / 'metadata.sqlite')
    slots = threading.BoundedSemaphore(1)
    supervisor = Supervisor(ws, store, dispatch_slots=slots)
    calls = []
    def command(record):
        calls.append(record.run_id)
        return [str(tmp_path / 'nonexistent-worker')]
    monkeypatch.setattr(supervisor, 'worker_command', command)
    try:
        record = supervisor.submit(smoke())
        supervisor._tick()
        supervisor._tick()
        final = store.get_run(record.run_id)
        assert final.status == RunStatus.failed and final.error.code == 'spawn_failed'
        assert final.finished_at and calls == [record.run_id]
        assert experiments.load_run(ws, record.run_id).status == RunStatus.failed
        assert slots.acquire(blocking=False)
        slots.release()
    finally:
        store.close()


def test_two_runs_with_one_key_do_not_keep_the_service_from_starting(tmp_path):
    """The same command started twice, or an imported run whose key is in use: the index used to refuse the second one."""
    ws = Workspace.create(tmp_path / "ws")
    ws.register_builtin_dataset("DPA_200MHz")
    records = []
    for _ in range(2):
        now = datetime.now(timezone.utc)
        record = experiments.create_run(ws, smoke()).model_copy(update={
            "idempotency_key": "both", "status": RunStatus.cancelled, "started_at": now, "finished_at": now, "status_reason": "test"})
        experiments.save_run(ws, record)
        records.append(record)
    store = RunStore(ws.root / "metadata.sqlite")
    sup = Supervisor(ws, store)
    try:
        sup.recover()
        assert {r.run_id for r in store.list_runs()} == {r.run_id for r in records}
        assert sup.submit(smoke(), idempotency_key="both").run_id in {r.run_id for r in records}
        assert len(ws.list_run_ids()) == 2
    finally:
        store.close()


def test_a_key_used_on_the_command_line_is_known_before_the_run_is_indexed(tmp_path):
    ws = Workspace.create(tmp_path / "ws")
    ws.register_builtin_dataset("DPA_200MHz")
    store = RunStore(ws.root / "metadata.sqlite")
    sup = Supervisor(ws, store)
    try:
        sup.recover()
        made = experiments.create_run(ws, smoke(), idempotency_key="cli")
        assert sup.submit(smoke(), idempotency_key="cli").run_id == made.run_id
        with pytest.raises(Conflict):
            sup.submit(smoke(epochs=4), idempotency_key="cli")
        assert ws.list_run_ids() == [made.run_id]
    finally:
        store.close()


def test_the_command_line_leaves_a_run_that_waits_in_studio(tmp_path, capsys):
    from opendpd.commands import main

    ws = Workspace.create(tmp_path / "ws")
    ws.register_builtin_dataset("DPA_200MHz")
    store = RunStore(ws.root / "metadata.sqlite")
    sup = Supervisor(ws, store)                     # not started: the run stays queued
    try:
        waiting = sup.submit(smoke(), idempotency_key="shared")
        (tmp_path / "config.json").write_text(smoke().model_dump_json(), encoding="utf-8")
        argv = ["run", "--config", str(tmp_path / "config.json"), "--idempotency-key", "shared", "--workspace", str(ws.root)]
        assert main(argv) == 1
        assert f"run {waiting.run_id} already exists" in (out := capsys.readouterr().out) and "it waits in Studio" in out
        assert experiments.load_run(ws, waiting.run_id).status == RunStatus.queued
    finally:
        store.close()


def test_a_run_that_cannot_be_written_leaves_no_folder(tmp_path):
    ws = Workspace.create(tmp_path / "ws")
    ws.register_builtin_dataset("DPA_200MHz")
    with pytest.raises(ValueError):
        experiments.create_run(ws, smoke().model_copy(update={"notes": "\ud800"}))         # cannot be stored as UTF-8
    assert ws.list_run_ids() == [] and not any(ws.runs_dir.iterdir())


def test_a_command_line_run_whose_process_was_killed_is_interrupted(tmp_path, capsys):
    """A closed terminal or a kill leaves run.json at 'running'; nobody corrected it, and Studio did not know the run."""
    from opendpd.commands import main

    root = tmp_path / "ws"
    ws = Workspace.create(root)
    ws.register_builtin_dataset("DPA_200MHz")
    (tmp_path / "config.json").write_text(smoke(epochs=200).model_dump_json(), encoding="utf-8")
    process = subprocess.Popen([sys.executable, "-c", "import sys; from opendpd.commands import main; sys.exit(main(sys.argv[1:]))",
                                "run", "--config", str(tmp_path / "config.json"), "--workspace", str(root)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        run_id = wait_for(lambda: next(iter(ws.list_run_ids()), None))
        wait_for(lambda: list((ws.run_dir(run_id) / "save").rglob("*.pt")))
        store = RunStore(root / "metadata.sqlite")
        sup = Supervisor(ws, store)
        sup.recover()
        assert store.get_run(run_id) is None                    # still computing: left to the process that owns it
    finally:
        process.kill()
        process.wait(timeout=20)
    assert experiments.load_run(ws, run_id).status == RunStatus.running
    capsys.readouterr()
    assert main(["runs", "list", "--status", "interrupted", "--workspace", str(root)]) == 0
    assert run_id in capsys.readouterr().out
    assert main(["runs", "show", run_id, "--workspace", str(root)]) == 0
    assert "its process ended without a final status" in capsys.readouterr().out
    assert experiments.load_run(ws, run_id).status == RunStatus.running        # reading commands write nothing
    try:
        Supervisor(ws, store).recover()                         # Studio starts again
        known, stored = store.get_run(run_id), experiments.load_run(ws, run_id)
        assert known.status == stored.status == RunStatus.interrupted
        assert "checkpoint-best" in stored.status_reason and stored.started_at <= stored.finished_at
        assert experiments.load_artifacts(ws, run_id) is not None
    finally:
        store.close()
