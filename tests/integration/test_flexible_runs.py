"""Hosted study quotas use the same serial compute budget across ordinary jobs."""

import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from opendpd.schemas import RunStatus
from opendpd.services.recipes import instantiate
from opendpd.web import gpu_agent, runtime
from opendpd.web.app import create_web_app
from opendpd.web.gpu_broker import GpuBroker
from opendpd.web.policy import WebConfig

pytestmark = pytest.mark.integration
TUNNEL = "a" * 48 + ".internal"


@pytest.fixture
def config(tmp_path):
    return WebConfig(tmp_path / "web", "https://opendpd.com", "api.opendpd.com", TUNNEL)


def test_separate_host_opt_in_and_expiry(config, monkeypatch):
    assert (config.ordinary_run_limit, config.ordinary_timeout) == (8, 1800)
    monkeypatch.delenv("OPENDPD_WEB_FLEXIBLE_RUNS", raising=False)
    assert gpu_agent.container_timeout_seconds("run", 9999, now=0) == 1800
    monkeypatch.setenv("OPENDPD_WEB_FLEXIBLE_RUNS", "1")
    assert gpu_agent.container_timeout_seconds("run", 9999, now=0) == 3600
    assert gpu_agent.container_timeout_seconds("run", 125, now=100) == 25
    assert gpu_agent.container_timeout_seconds("arena", 9999, now=0) == 9999
    extended = replace(config, flexible_runs=True)
    for overrides in (dict(max_parallel=2), dict(runs_per_session=3), dict(max_runtime_seconds=90)):
        with pytest.raises(ValueError, match="serial compute"):
            replace(extended, **overrides)
    assert (extended.ordinary_run_limit, extended.ordinary_timeout) == (36, 3600)
    assert extended.max_pending == 2 and extended.max_workspace_bytes == 256 * 1024**2
    assert (extended.runs_per_session, extended.runs_per_ip, extended.runs_per_day) == (8, 96, 512)
    # A CUDA job must also inherit the last few seconds of the shared allowance.
    now = time.time()
    owner = SimpleNamespace(manager=SimpleNamespace(config=extended), expires_at=now + 7200, max_runtime_seconds=90)
    job = GpuBroker().enqueue(owner, SimpleNamespace(run_id="r"))
    assert now + 90 <= job.expires_at <= time.time() + 90


def test_study_isolation_queue_retry_and_exhaustion(config):
    wall = runtime.DAY * 20000 + 3600
    app = create_web_app(replace(config, flexible_runs=True), now=lambda: wall)
    with TestClient(app, base_url="http://" + TUNNEL, client=("127.0.0.1", 10)) as client:
        client.headers.update({"Origin": config.origin, "X-Forwarded-Proto": "https", "CF-Connecting-IP": "203.0.113.1"})

        def enter():
            info = client.post("/api/v1/web/sessions", json={}).json()
            assert info["compute_budget"] == dict(remaining_runs=36, run_seconds=3600, remaining_seconds=14400)
            return {"Authorization": "Bearer " + info["access_token"]}

        auth, other = enter(), enter()
        manager = app.state.manager
        supervisor = manager.authenticate(auth["Authorization"][7:]).app.state.supervisor
        assert client.post("/api/v1/datasets/import-builtin", json={"name": "MyCustomPA"}, headers=auth).status_code == 201
        cfg = instantiate("pa-gru-smoke-v1", "mycustompa").model_dump(mode="json")

        def submit(key):
            return client.post("/api/v1/runs", headers=auth, json={"config": cfg, "idempotency_key": key})

        # Hold the only slot so no real training or queue race affects the test.
        assert manager.slots.acquire(blocking=False)
        try:
            a = submit("study-seed-001").json()["run_id"]
            b = submit("study-seed-002").json()["run_id"]
            assert submit("study-seed-003").json()["error"]["code"] == "queue_full"
            assert manager.total_runs == 2
            with manager.budget_lock:
                # Model a failed or cancelled worker occupying the remaining time.
                supervisor._budget = (10, time.monotonic() - 11, "previous")
                supervisor._spawn(supervisor.store.get_run(a))
                assert supervisor.store.get_run(a).status == RunStatus.interrupted
                assert not supervisor._active
            assert submit("study-seed-001").json()["run_id"] == a
            assert submit("study-seed-003").json()["error"]["code"] == "run_quota"
            assert client.post(f"/api/v1/runs/{b}/cancel", json={}, headers=auth).is_success
            assert manager.total_runs == 2
            for headers, left in ((auth, 0), (other, 14400)):
                info = client.get("/api/v1/session", headers=headers).json()
                assert info["compute_budget"]["remaining_seconds"] == left
                assert info["inactivity_seconds"] == 7200
        finally:
            manager.slots.release()


def test_completed_runs_charge_only_occupied_time(monkeypatch):
    # The scheduler serializes these callbacks under the shared budget lock.
    supervisor = object.__new__(runtime.WebSupervisor)
    supervisor.manager = SimpleNamespace(config=SimpleNamespace(flexible_runs=True, ordinary_timeout=3600, gpu_token=None))
    supervisor._active = {}
    supervisor._budget = (14400, None, None)
    clock = [1000.]
    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(runtime.Supervisor, "_spawn", lambda self, record: self._active.update({record.run_id: record}))
    monkeypatch.setattr(runtime.Supervisor, "_finalize", lambda self, active, shutdown: None)
    for i, duration in enumerate((3600, 3600, 3600, 3500, 100)):
        clock[0] += 300  # queued time
        record = SimpleNamespace(run_id=str(i), device="cpu")
        supervisor._spawn(record)
        assert supervisor.max_runtime_seconds == (100 if i == 4 else 3600)
        if i:
            # Finalization can be retried when persisting a previous result failed.
            supervisor._finalize(SimpleNamespace(run_id=str(i - 1)))
        clock[0] += duration
        supervisor._finalize(supervisor._active.pop(record.run_id))
    assert supervisor.remaining_seconds() == 0


def test_full_session_refuses_the_37th_run_and_counts_arena_units(config):
    app = create_web_app(replace(config, flexible_runs=True), now=lambda: runtime.DAY * 20000 + 3600)
    with TestClient(app, base_url="http://" + TUNNEL, client=("127.0.0.1", 10)) as client:
        client.headers.update({"Origin": config.origin, "X-Forwarded-Proto": "https", "CF-Connecting-IP": "203.0.113.1"})
        token = client.post("/api/v1/web/sessions", json={}).json()["access_token"]
        client.headers["Authorization"] = "Bearer " + token
        manager = app.state.manager
        state = manager.authenticate(token).app.state
        assert client.post("/api/v1/datasets/import-builtin", json={"name": "MyCustomPA"}).status_code == 201
        state.arena.admitted_units = 3
        assert client.get("/api/v1/session").json()["compute_budget"]["remaining_runs"] == 33
        state.arena.admitted_units = 0
        assert manager.slots.acquire(blocking=False)
        try:
            cfg = instantiate("pa-gru-smoke-v1", "mycustompa").model_dump(mode="json")
            for seed in range(36):
                cfg["training"]["seed"] = seed
                response = client.post("/api/v1/runs", json={"config": cfg})
                assert response.status_code == 201, response.text
                assert client.post("/api/v1/runs/" + response.json()["run_id"] + "/cancel", json={}).is_success
            assert client.get("/api/v1/session").json()["compute_budget"]["remaining_runs"] == 0
            refused = client.post("/api/v1/runs", json={"config": cfg})
            assert refused.status_code == 429 and refused.json()["error"]["code"] == "run_quota"
            assert manager.total_runs == 36
        finally:
            manager.slots.release()
