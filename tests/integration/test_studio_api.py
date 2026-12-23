"""S04 API tests through the real ASGI app (real supervisor, real workers)."""

import io
import json
import time
import zipfile

import pytest
from fastapi.testclient import TestClient

from opendpd.schemas import TERMINAL_STATUSES
from opendpd.server.app import create_app
from opendpd.server.security import CSRF_HEADER
from opendpd.services.recipes import instantiate

pytestmark = pytest.mark.integration
TOKEN = "test-bootstrap-token"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    app = create_app(tmp_path_factory.mktemp("ws"), bootstrap_token=TOKEN, allow_custom_datasets=True,
                     supervisor_kwargs={"poll_interval": 0.1, "cancel_grace": 20}, shutdown_timeout=3)
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        yield c


@pytest.fixture(scope="module")
def session(client):
    r = client.post("/api/v1/session/bootstrap", json={"token": TOKEN})
    assert r.status_code == 200, r.text
    csrf = r.json()["csrf_token"]
    client.headers[CSRF_HEADER] = csrf
    r = client.post("/api/v1/datasets/import-builtin", json={"name": "DPA_200MHz"})
    assert r.status_code == 201, r.text
    return csrf


def smoke_config(epochs=3):
    cfg = instantiate("pa-gru-smoke-v1", "dpa-200mhz")
    cfg = cfg.model_copy(update={"training": cfg.training.model_copy(update={"epochs": epochs})})
    return json.loads(cfg.model_dump_json())


def wait_terminal(client, run_id, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        r = client.get(f"/api/v1/runs/{run_id}")
        assert r.status_code == 200
        if r.json()["status"] in {s.value for s in TERMINAL_STATUSES}:
            return r.json()
        time.sleep(0.2)
    raise AssertionError("run did not finish")


# --- liveness, sessions, boundary ------------------------------------------------

def test_health_and_ready(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    r = client.get("/readyz")
    assert r.status_code in (200, 503)
    body = r.json()
    assert "frontend" in body and "problems" in body
    if not body["frontend"]["present"]:
        assert any("frontend" in p for p in body["problems"])


def test_unauthenticated_requests_are_rejected_with_error_shape(client):
    anonymous = TestClient(client.app, base_url="http://127.0.0.1:8765")
    r = anonymous.get("/api/v1/runs")
    assert r.status_code == 401
    err = r.json()["error"]
    assert err["code"] == "unauthorized" and "hint" in err and err["details"] == []
    assert anonymous.post("/api/v1/session/bootstrap", json={"token": "wrong"}).status_code == 401
    assert anonymous.get("/api/v1/session").json()["authenticated"] is False


def test_bootstrap_redirect_strips_token(client):
    fresh = TestClient(client.app, base_url="http://127.0.0.1:8765")
    store = client.app.state.sessions
    token = store.mint(store.launcher_secret)
    r = fresh.get("/bootstrap", params={"token": token}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    assert "opendpd_session" in r.cookies
    assert "token" not in r.headers["location"]
    assert fresh.get("/api/v1/session").json()["authenticated"] is True
    assert fresh.get("/bootstrap", params={"token": "nope"}).status_code == 401
    assert fresh.get("/bootstrap", params={"token": token}).status_code == 401


def test_launcher_mint_requires_private_header(client):
    store = client.app.state.sessions
    assert client.post('/bootstrap/mint').status_code == 401
    assert client.post('/bootstrap/mint', headers={'X-OpenDPD-Launcher': 'wrong'}).status_code == 401
    result = client.post('/bootstrap/mint', headers={'X-OpenDPD-Launcher': store.launcher_secret})
    assert result.status_code == 200
    assert store.exchange(result.json()['token']) is not None


def test_same_site_other_port_cannot_read_api(client, session):
    response = client.get('/api/v1/session', headers={'Sec-Fetch-Site': 'same-site'})
    assert response.status_code == 403


def test_cross_origin_and_csrf(client, session):
    # write without CSRF header
    bare = TestClient(client.app, base_url="http://127.0.0.1:8765")
    bare.cookies = client.cookies
    r = bare.post("/api/v1/runs", json={"config": smoke_config()})
    assert r.status_code == 403 and r.json()["error"]["code"] == "csrf_required"
    # foreign origin, even with a valid CSRF header
    r = client.post("/api/v1/runs", json={"config": smoke_config()}, headers={"Origin": "http://evil.example"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "cross_origin_write"
    # preflight is refused: no CORS support at all
    r = client.options("/api/v1/runs", headers={"Origin": "http://evil.example",
                                                "Access-Control-Request-Method": "POST"})
    assert r.status_code == 403 and "access-control-allow-origin" not in {k.lower() for k in r.headers}
    # same origin + CSRF header works (validated later in the run tests)
    r = client.post("/api/v1/experiments/validate", json={"config": smoke_config()},
                    headers={"Origin": "http://127.0.0.1:8765"})
    assert r.status_code == 200


def test_host_header_enforced(client, session):
    r = client.get("/api/v1/runs", headers={"Host": "evil.example"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "host_not_allowed"
    assert client.get("/api/v1/runs", headers={"Host": "localhost:8765"}).status_code == 200


def test_duplicate_security_headers_and_non_ascii_csrf_are_refused(client, session):
    response = client.get('/api/v1/runs', headers=[('Host', '127.0.0.1:8765'), ('Host', 'localhost:8765')])
    assert response.status_code == 400
    assert response.json()['error']['code'] == 'ambiguous_headers'
    assert response.headers['cache-control'] == 'no-store'
    response = client.put('/api/v1/settings', json={'language': 'en'}, headers=[(CSRF_HEADER.encode(), b'\xff')])
    assert response.status_code == 403
    assert response.headers['cache-control'] == 'no-store'


def test_payload_too_large(client, session):
    big = {"config": smoke_config(), "name": "x" * (3 * 1024 * 1024)}
    r = client.post("/api/v1/runs", json=big)
    assert r.status_code == 413


def test_unknown_api_route_is_json_not_index(client, session):
    r = client.get("/api/v1/does-not-exist")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    r = client.get("/some/spa/route")
    assert r.status_code in (200, 503) and r.headers["content-type"].startswith("text/html")


# --- capabilities and catalogues ----------------------------------------------------

def test_capabilities_separate_detected_from_tested(client, session):
    body = client.get("/api/v1/system/capabilities").json()
    devices = {d["device"]: d for d in body["devices"]}
    assert devices["cpu"]["detected"] is True and "gru" in devices["cpu"]["tested_models"]
    assert "tres_deltagru" in devices["cuda"]["tested_models"]
    assert "does not imply" in body["note"]
    assert any(m["key"] == "gru" for m in client.get("/api/v1/models").json())
    assert any(r["recipe_id"] == "pa-gru-smoke-v1" for r in client.get("/api/v1/recipes").json())
    assert client.get("/api/v1/datasets/dpa-200mhz").json()["n_samples"] == 38400


# --- validation, runs, events ----------------------------------------------------------

def test_validate_reports_structured_errors_without_starting(client, session):
    bad = smoke_config()
    bad["model"]["key"] = "transformer"
    r = client.post("/api/v1/experiments/validate", json={"config": bad})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False and body["errors"][0]["field"] == "model.key" and "gru" in body["errors"][0]["hint"]
    assert client.get("/api/v1/runs").json() == []
    bad = smoke_config()
    bad["dataset"]["id"] = "missing-dataset"
    body = client.post("/api/v1/experiments/validate", json={"config": bad}).json()
    assert not body["ok"] and body["errors"][0]["field"] == "dataset.id"
    # submitting an invalid config is a 422 with the same detail shape
    r = client.post("/api/v1/runs", json={"config": {"task": "train_pa"}})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"
    bad = smoke_config()
    bad["model"]["key"] = "transformer"
    r = client.post("/api/v1/runs", json={"config": bad})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_config"
    assert r.json()["error"]["details"][0]["field"] == "model.key"
    # an unknown dataset is the caller's mistake, not a service that is shutting down (503 invites a retry)
    bad = smoke_config()
    bad["dataset"]["id"] = "missing-dataset"
    r = client.post("/api/v1/runs", json={"config": bad})
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found" and "missing-dataset" in r.json()["error"]["message"]
    assert client.get("/api/v1/runs").json() == []


@pytest.mark.parametrize("body, code", [
    (b'{"config": {"name": "\xff\xfe"}}', "invalid_json"),
    (b'{"config": {"task": "train_pa", "dataset": {"id": "dpa-200mhz"}, "model": {"key": "gru"}, "training": {"learning_rate": 1e999}}}',
     "invalid_request"),
])
def test_bodies_that_could_not_be_stored_are_refused(client, session, body, code):
    before = client.get("/api/v1/runs/count").json()
    r = client.post("/api/v1/runs", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code in (400, 422) and r.json()["error"]["code"] == code
    assert client.get("/api/v1/runs/count").json() == before


def test_run_lifecycle_events_logs_artifacts_result(client, session):
    r = client.post("/api/v1/runs", json={"config": smoke_config(), "idempotency_key": "api-1", "name": "api smoke"})
    assert r.status_code == 201, r.text
    run_id = r.json()["run_id"]
    assert r.json()["status"] == "queued"
    again = client.post("/api/v1/runs", json={"config": smoke_config(), "idempotency_key": "api-1"})
    assert again.status_code == 200 and again.json()["run_id"] == run_id
    changed = smoke_config()
    changed["training"]["seed"] = 7
    refused = client.post("/api/v1/runs", json={"config": changed, "idempotency_key": "api-1"})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "conflict" and run_id in refused.json()["error"]["message"]
    assert [r["run_id"] for r in client.get("/api/v1/runs").json()] == [run_id]

    final = wait_terminal(client, run_id)
    assert final["status"] == "succeeded", final
    assert final["heartbeat_stale"] is False and final["result_id"]

    page = client.get(f"/api/v1/runs/{run_id}/events/list", params={"after": 0}).json()
    seqs = [e["seq"] for e in page["events"]]
    assert seqs == list(range(1, len(seqs) + 1)) and page["terminal"] is True
    types = {e["type"] for e in page["events"]}
    assert {"status", "progress", "metric"} <= types
    resumed = client.get(f"/api/v1/runs/{run_id}/events/list", params={"after": seqs[-2]}).json()
    assert [e["seq"] for e in resumed["events"]] == [seqs[-1]]
    r = client.get(f"/api/v1/runs/{run_id}/events/list", params={"after": seqs[-1] + 100})
    assert r.status_code == 409 and r.json()["error"]["code"] == "cursor_out_of_range"

    # SSE replay of a finished run ends with an `end` event
    with client.stream("GET", f"/api/v1/runs/{run_id}/events", params={"after": seqs[-3]}) as stream:
        assert stream.headers["content-type"].startswith("text/event-stream")
        text = "".join(stream.iter_text())
    assert f"id: {seqs[-1]}" in text and "event: end" in text and '"status": "succeeded"' in text

    logs = client.get(f"/api/v1/runs/{run_id}/logs", params={"limit": 5}).json()
    assert len(logs["lines"]) == 5 and logs["next_offset"] > 0
    rest = client.get(f"/api/v1/runs/{run_id}/logs", params={"offset": logs["next_offset"], "limit": 2000}).json()
    assert rest["eof"] is True and any("Training Completed" in line for line in rest["lines"])

    manifest = client.get(f"/api/v1/runs/{run_id}/artifacts").json()
    assert manifest["complete"] is True
    ckpt = next(a for a in manifest["artifacts"] if a["kind"] == "checkpoint")
    download = client.get(f"/api/v1/artifacts/{run_id}/{ckpt['artifact_id']}")
    assert download.status_code == 200 and len(download.content) == ckpt["file"]["size_bytes"]

    result = client.get(f"/api/v1/results/{run_id}").json()
    assert result["evidence_type"] == "pa_modeling" and result["source"] == "opendpd-studio"
    assert all(m["value"] is not None for m in result["metrics"])
    # S08: the definition behind every score is served, and every registered profile has a stored result
    profiles = {p["profile_id"]: p for p in client.get("/api/v1/metrics/profiles").json()}
    assert profiles["legacy-opendpd-v1"]["frozen"] is True and "ACPR_L" in [m["name"] for m in profiles["general-spectral-v1"]["metrics"]]
    assert client.get("/api/v1/metrics/profiles/nope").status_code == 404
    expected_profiles = {"opendpd-spectral-v2", "general-spectral-v1", "legacy-opendpd-v1", "ofdm-lte20-evm-v1",
                         "ofdm-lte20-evm-v2", "ofdm-lte20-evm-auto-v2"}
    assert client.get(f"/api/v1/results/{run_id}/profiles").json() == ["opendpd-spectral-v2", *sorted(expected_profiles - {"opendpd-spectral-v2"})]
    for identifier in ("ofdm-lte20-evm-v2", "ofdm-lte20-evm-auto-v2"):
        assert profiles[identifier]["validation"] == "cross_validated" and profiles[identifier]["version"] == 2
        unavailable = client.get(f"/api/v1/results/{run_id}", params={"profile": identifier}).json()
        assert {m["status"] for m in unavailable["metrics"]} == {"missing_reference"}
    assert profiles["ofdm-lte20-evm-v1"]["validation"] == "pending_cross_validation"    # the GUI hides it; the API serves it
    pending = client.get(f"/api/v1/results/{run_id}", params={"profile": "ofdm-lte20-evm-v1"}).json()
    assert {m["status"] for m in pending["metrics"]} == {"missing_reference"}
    general = client.get(f"/api/v1/results/{run_id}", params={"profile": "general-spectral-v1"}).json()
    assert general["metric_profile_id"] == "general-spectral-v1" and general["metrics"][0]["name"] == "NMSE"
    missing = client.get(f"/api/v1/results/{run_id}", params={"profile": "nope-v1"})
    assert missing.status_code == 404 and "stored profiles" in missing.json()["error"]["hint"]
    cfg = client.get(f"/api/v1/runs/{run_id}/config").json()
    assert cfg["resolution"]["config_sha256"] == final["config_sha256"]


def test_artifact_download_by_id_only(client, session):
    run_id = client.get("/api/v1/runs").json()[-1]["run_id"]
    assert client.get(f"/api/v1/artifacts/{run_id}/..%2F..%2Fworkspace.json").status_code == 404
    assert client.get(f"/api/v1/artifacts/{run_id}/nope").status_code == 404
    assert client.get("/api/v1/artifacts/run-none/x").status_code == 404
    assert client.get("/api/v1/results/run-none").status_code == 404


def test_the_event_stream_of_a_deleted_run_closes(client, session, monkeypatch):
    store, app = client.app.state.store, client.app
    run_id = store.list_runs(limit=1)[0].run_id
    known = [store.get_run(run_id)]                                # known when the stream opens, gone afterwards
    monkeypatch.setattr(store, "get_run", lambda _run_id: known.pop() if known else None)
    deadline = time.monotonic() + 5
    monkeypatch.setattr(app.state, "stopping", lambda: time.monotonic() > deadline, raising=False)
    assert client.get(f"/api/v1/runs/{run_id}/events").status_code == 200
    assert time.monotonic() < deadline, "the stream stayed open"


def test_cancel_through_api(client, session):
    r = client.post("/api/v1/runs", json={"config": smoke_config(epochs=40)})
    run_id = r.json()["run_id"]
    deadline = time.monotonic() + 60
    while client.get(f"/api/v1/runs/{run_id}").json().get("progress_epoch") is None and time.monotonic() < deadline:
        time.sleep(0.2)
    t0 = time.perf_counter()
    r = client.post(f"/api/v1/runs/{run_id}/cancel")
    assert r.status_code == 200 and r.json()["status"] == "cancel_requested"
    assert time.perf_counter() - t0 < 1.0
    assert client.post(f"/api/v1/runs/{run_id}/cancel").json()["status"] in ("cancel_requested", "cancelled")
    final = wait_terminal(client, run_id)
    assert final["status"] == "cancelled" and final["progress_epoch"] < 40
    assert client.get("/api/v1/results/" + run_id).status_code == 404
    retry = client.post(f"/api/v1/runs/{run_id}/retry")
    assert retry.status_code == 201 and retry.json()["parent_run_id"] == run_id
    assert client.post(f"/api/v1/runs/{retry.json()['run_id']}/cancel").json()["status"] in ("cancelled", "cancel_requested")
    wait_terminal(client, retry.json()["run_id"])


def test_openapi_is_exportable_and_committed(client):
    schema = client.app.openapi()
    assert "/api/v1/runs/{run_id}/events" in schema["paths"]
    import pydantic
    from pathlib import Path
    if tuple(map(int, pydantic.VERSION.split(".")[:2])) < (2, 13):
        pytest.skip("pydantic 2.12 names the input and output variants of some schemas apart; the document is generated with 2.13 or newer")
    target = Path(__file__).resolve().parents[2] / "docs" / "contracts" / "openapi.json"
    committed = json.loads(target.read_text())
    assert committed == json.loads(json.dumps(schema)), "docs/contracts/openapi.json is stale; run scripts/export_openapi.py"


def test_minimal_frontend_payload_validates_and_submits(client, session):
    """The form sends only what the user chose; every default comes from the server."""
    minimal = {"task": "train_pa", "recipe_id": "pa-gru-smoke-v1", "dataset": {"id": "dpa-200mhz"},
               "model": {"key": "gru", "parameters": {"hidden_size": 23, "num_layers": 1}},
               "training": {"epochs": 1, "frame_length": 50, "frame_stride": 16, "batch_size_eval": 256},
               "execution": {"device": "cpu"}}
    report = client.post("/api/v1/experiments/validate", json={"config": minimal}).json()
    assert report["ok"], report["errors"]
    resolved = report["resolved"]
    assert resolved["evaluation"]["evidence_type"] == "pa_modeling"
    assert resolved["evaluation"]["checkpoint_selection_metric"] == "NMSE"
    assert resolved["training"]["learning_rate"] == 0.005 and resolved["dataset"]["split_version"]
    wrong = dict(minimal, evaluation={"evidence_type": "dpd_measured"})
    assert client.post("/api/v1/experiments/validate", json={"config": wrong}).json()["ok"] is False
    r = client.post("/api/v1/runs", json={"config": minimal, "name": "minimal payload"})
    assert r.status_code == 201, r.text
    final = wait_terminal(client, r.json()["run_id"])
    assert final["status"] == "succeeded", final


def test_runs_are_paged_and_searchable_on_the_server(client, session):
    runs = client.get("/api/v1/runs?limit=500").json()
    assert runs, "earlier tests created runs"
    total = client.get("/api/v1/runs/count").json()["count"]
    assert total == len(runs)
    first = client.get("/api/v1/runs?limit=1&offset=0").json()
    second = client.get("/api/v1/runs?limit=1&offset=1").json()
    assert first[0]["run_id"] == runs[0]["run_id"] and second[0]["run_id"] == runs[1]["run_id"]
    needle = runs[0]["run_id"][-6:]
    hits = client.get(f"/api/v1/runs?q={needle}").json()
    assert [r["run_id"] for r in hits] == [r["run_id"] for r in runs if needle in r["run_id"]]
    assert client.get(f"/api/v1/runs/count?q={needle}").json()["count"] == len(hits)
    assert client.get("/api/v1/runs?q=%25").json() == []          # LIKE wildcards are literal characters
    assert client.get("/api/v1/runs?q=" + "x" * 201).status_code == 422


def test_runs_made_by_the_cli_are_visible_to_the_service(client, session):
    """One workspace, three entry points: a run written by `opendpd run` shows up in the API and in lineage."""
    from opendpd.services.experiments import create_run, execute_run
    from opendpd.services.workspace import Workspace

    ws = Workspace.open(client.app.state.ws.root)
    record = execute_run(ws, create_run(ws, instantiate("pa-gru-smoke-v1", "dpa-200mhz", name="from the CLI")).run_id)
    assert record.status.value == "succeeded"
    r = client.get(f"/api/v1/runs/{record.run_id}")
    assert r.status_code == 200 and r.json()["name"] == "from the CLI"
    assert record.run_id in {x["run_id"] for x in client.get("/api/v1/runs").json()}
    assert client.get(f"/api/v1/results/{record.run_id}").status_code == 200
    # a run another process still owns is not adopted
    queued = create_run(ws, instantiate("pa-gru-smoke-v1", "dpa-200mhz", name="cli queued"))
    assert client.get(f"/api/v1/runs/{queued.run_id}").status_code == 404


def test_history_plots_and_comparison_routes(client, session):
    runs = [r for r in client.get("/api/v1/runs", params={"status": "succeeded"}).json() if r["task"] == "train_pa"]
    assert len(runs) >= 2
    a, b = runs[0]["run_id"], runs[1]["run_id"]
    history = client.get(f"/api/v1/runs/{a}/history").json()
    assert history and history[0]["split"] == "val" and "NMSE" in history[0]["values"]
    r = client.get(f"/api/v1/artifacts/{a}/plot-spectrum")
    assert r.status_code == 200 and r.json()["version"] == "plots-v1"
    report = client.get("/api/v1/results/compare", params={"runs": [a, b]}).json()
    assert report["comparable"] is True and [x["run_id"] for x in report["results"]] == [a, b]
    csv_text = client.get("/api/v1/results/compare", params={"runs": [a, b], "format": "csv"}).text
    assert csv_text.startswith(f"field,{a},{b}")
    r = client.get("/api/v1/results/compare", params={"runs": [a]})
    assert r.status_code == 422
    r = client.get("/api/v1/results/compare", params={"runs": [a, "run-does-not-exist"]})
    assert r.status_code == 404 and r.json()["error"]["code"] == "run_not_found"


def test_export_download_import_and_report_routes(client, session):
    # a run made by the worker (it has a worker log to leave out), not the one the CLI made in-process
    runs = [r for r in client.get("/api/v1/runs", params={"status": "succeeded"}).json() if r["task"] == "train_pa"]
    run_id = next(r["run_id"] for r in runs
                  if any(a["kind"] == "worker_log" for a in client.get(f"/api/v1/runs/{r['run_id']}/artifacts").json()["artifacts"]))
    r = client.post("/api/v1/exports", json={"run_id": run_id, "kind": "share"})
    assert r.status_code == 201, r.text
    info = r.json()
    assert info["manifest"]["kind"] == "share" and info["manifest"]["run_id"] == run_id and info["size_bytes"] > 0
    assert not info["manifest"]["dataset"]["included"] and info["manifest"]["redaction"]
    download = client.get(info["download_url"])
    assert download.status_code == 200 and download.headers["content-type"] == "application/zip"
    # the worker log stays behind and the packaged artifact manifest no longer lists it
    assert any(line.startswith("artifacts.json:") and "worker-log" in line for line in info["manifest"]["redaction"])
    with zipfile.ZipFile(io.BytesIO(download.content)) as zf:
        packaged = json.loads(zf.read(f"run/{run_id}/artifacts.json"))
        assert packaged["complete"] and not any(a["kind"] == "worker_log" for a in packaged["artifacts"])
        assert not any(n.startswith(f"run/{run_id}/logs/") for n in zf.namelist())
    assert client.get("/api/v1/exports/does-not-exist").status_code == 404
    # importing into the same workspace is refused with the specific code, nothing is written
    r = client.post("/api/v1/imports", files={"file": (info["filename"], download.content, "application/zip")})
    assert r.status_code == 422 and r.json()["error"]["code"] == "run_exists", r.text
    r = client.post("/api/v1/imports", files={"file": ("x.zip", b"not a zip", "application/zip")})
    assert r.status_code == 422 and r.json()["error"]["code"] == "not_a_package"
    report = client.get(f"/api/v1/results/{run_id}/report", params={"format": "md"})
    assert report.status_code == 200 and report.text.startswith("# OpenDPD Studio report")
    assert "text/markdown" in report.headers["content-type"]
    assert client.get(f"/api/v1/results/{run_id}/report").headers["content-type"].startswith("text/html")
    assert client.post("/api/v1/exports", json={"run_id": "run-does-not-exist", "kind": "full"}).status_code == 404


def test_lineage_route_reads_the_graph_from_resolved_configs(client, session):
    runs = client.get("/api/v1/runs", params={"status": "succeeded"}).json()
    pa = next(r for r in runs if r["task"] == "train_pa")
    graph = client.get(f"/api/v1/runs/{pa['run_id']}/lineage").json()
    assert graph == {"run_id": pa["run_id"], "parents": [], "children": []}
    r = client.get("/api/v1/runs/run-does-not-exist/lineage")
    assert r.status_code == 404 and r.json()["error"]["code"] == "run_not_found"


def test_undetected_device_is_refused_never_switched(client, session, monkeypatch):
    from opendpd.services import capabilities

    monkeypatch.setattr(capabilities, "detect_devices",
                        lambda: {"cuda": {"detected": False, "count": 0, "name": None}, "mps": {"detected": False}})
    cfg = smoke_config()
    cfg["execution"] = {"device": "cuda"}
    report = client.post("/api/v1/experiments/validate", json={"config": cfg}).json()
    assert not report["ok"]
    issue = next(e for e in report["errors"] if e["field"] == "execution.device")
    assert "not available" in issue["message"] and "never switches" in issue["hint"]
    r = client.post("/api/v1/runs", json={"config": cfg, "idempotency_key": "cuda-refused"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_config"
    assert r.json()["error"]["details"][0]["field"] == "execution.device"


# --- S16: measured captures through the service ---------------------------------------------

def test_capabilities_include_gpu_names_and_indices(client, session, monkeypatch):
    from opendpd.services import capabilities

    instances = [{"index": 0, "name": "RTX 4090"}, {"index": 1, "name": "RTX 3090"}]
    monkeypatch.setattr(capabilities, "detect_devices", lambda: {
        "cuda": {"detected": True, "count": 2, "name": "RTX 4090", "instances": instances},
        "mps": {"detected": False},
    })
    devices = client.get("/api/v1/system/capabilities").json()["devices"]
    cuda = next(device for device in devices if device["device"] == "cuda")
    assert cuda["instances"] == instances and cuda["count"] == 2
    assert "gru" in cuda["tested_models"]


def test_gpu_index_validated_before_submission(client, session, monkeypatch):
    from opendpd.services import capabilities

    monkeypatch.setattr(capabilities, "detect_devices",
                        lambda: {"cuda": {"detected": True, "count": 2}})
    config = smoke_config()
    config["execution"] = {"device": "cuda", "device_index": 1}
    valid = client.post("/api/v1/experiments/validate", json={"config": config}).json()
    assert valid["ok"], valid
    assert valid["resolved"]["execution"]["device_index"] == 1
    config["execution"]["device_index"] = 2
    invalid = client.post("/api/v1/experiments/validate", json={"config": config}).json()
    assert not invalid["ok"]
    assert any("cuda:2" in issue["message"] for issue in invalid["errors"])
    response = client.post("/api/v1/runs", json={"config": config})
    assert response.status_code == 422 and "cuda:2" in response.text
    config["execution"]["device_index"] = -1
    assert client.post("/api/v1/runs", json={"config": config}).status_code == 422

def test_measured_captures_are_uploaded_bound_and_scored_as_dpd_measured(client, session, tmp_path):
    import numpy as np

    from opendpd.core.measurement import to_iq
    from opendpd.services.measurements import read_played

    ws = client.app.state.ws
    pa = client.post("/api/v1/runs", json={"config": smoke_config(), "idempotency_key": "s16-pa"}).json()
    assert wait_terminal(client, pa["run_id"])["status"] == "succeeded"
    dpd_cfg = json.loads(instantiate("dpd-gru-smoke-v1", "dpa-200mhz", pa_run_id=pa["run_id"]).model_dump_json())
    dpd = client.post("/api/v1/runs", json={"config": dpd_cfg, "idempotency_key": "s16-dpd"}).json()
    assert wait_terminal(client, dpd["run_id"])["status"] == "succeeded"
    apply_cfg = {"task": "run_dpd", "dataset": {"id": "dpa-200mhz"}, "model": {"key": "gru"},
                 "evaluation": {"evidence_type": "dpd_surrogate"}, "dpd_reference": {"run_id": dpd["run_id"]}}
    applied = client.post("/api/v1/runs", json={"config": apply_cfg, "idempotency_key": "s16-apply"}).json()
    assert wait_terminal(client, applied["run_id"])["status"] == "succeeded"
    out = next(a for a in client.get(f"/api/v1/runs/{applied['run_id']}/artifacts").json()["artifacts"]
               if a["artifact_id"] == "dpd-output")
    x, u = read_played(ws.run_dir(applied["run_id"]) / out["file"]["path"])

    rng = np.random.default_rng(0)
    y = np.roll(np.tile(2.5 * (u - 0.1 * np.abs(u) ** 2 * u), 2), 77)
    y = y + 1e-4 * (rng.normal(size=y.size) + 1j * rng.normal(size=y.size))
    buf = io.StringIO()
    np.savetxt(buf, to_iq(y), delimiter=",", header="re,im", comments="")
    up = client.post("/api/v1/datasets/upload", files={"file": ("with_dpd.csv", buf.getvalue().encode(), "text/csv")})
    assert up.status_code == 201, up.text
    conditions = {"pa": "API test PA", "capture_chain": "synthetic through the upload path", "sample_rate_hz": 800e6,
                  "drive": "digital full scale", "calibration": "none", "measured_at": "2026-09-06T12:00:00Z", "operator": "api"}
    cfg = {"task": "evaluate_measured", "dataset": {"id": "dpa-200mhz"}, "model": {"key": "gru"},
           "evaluation": {"evidence_type": "dpd_measured"},
           "measurement": {"apply_run_id": applied["run_id"], "with_dpd": {"path": up.json()["path"], "declared_output_power_dbm": 27.5},
                           "conditions": conditions}}

    # validation binds the played run: dataset, DPD weights and the capture hash appear in the resolved configuration
    validated = client.post("/api/v1/experiments/validate", json={"config": cfg}).json()
    assert validated["ok"], validated
    bound = validated["resolved"]
    assert bound["dpd_reference"]["run_id"] == dpd["run_id"] and bound["measurement"]["played_sha256"] == out["file"]["sha256"]
    assert len(bound["measurement"]["with_dpd"]["sha256"]) == 64 and bound["pa_reference"] is None

    # a capture path outside the imports directory, or a missing file, is refused as configuration data
    bad = dict(cfg, measurement=dict(cfg["measurement"], with_dpd={"path": "../workspace.json"}))
    refused = client.post("/api/v1/experiments/validate", json={"config": bad}).json()
    assert not refused["ok"] and any("escapes" in e["message"] for e in refused["errors"])

    created = client.post("/api/v1/runs", json={"config": cfg, "idempotency_key": "s16-measured"})
    assert created.status_code == 201, created.text
    run = wait_terminal(client, created.json()["run_id"])
    assert run["status"] == "succeeded" and run["task"] == "evaluate_measured", run
    result = client.get(f"/api/v1/results/{run['run_id']}").json()
    assert result["evidence_type"] == "dpd_measured" and result["is_mock"] is False and result["source"] == "opendpd-studio"
    m = result["measurement"]
    assert m["attestation"].startswith("user-provided measurement") and m["conditions"]["pa"] == "API test PA"
    assert [c["role"] for c in m["captures"]] == ["with_dpd"] and m["captures"][0]["delay_samples"] == 77
    assert m["captures"][0]["declared_output_power_dbm"] == 27.5 and m["level_difference_db"] is None
    assert result["baselines"] == [] and [mdl["role"] for mdl in result["models"]] == ["dpd"]
    assert all(not s["simulated"] for s in result["signal_chain"])
    # traceability through the API: the capture copy downloads and hashes to the recorded raw file hash
    import hashlib
    download = client.get(f"/api/v1/artifacts/{run['run_id']}/capture-with-dpd")
    assert download.status_code == 200 and hashlib.sha256(download.content).hexdigest() == m["captures"][0]["raw_sha256"]
    lineage = client.get(f"/api/v1/runs/{run['run_id']}/lineage").json()
    assert {(p["run_id"], p["relation"]) for p in lineage["parents"]} >= {(applied["run_id"], "measured_playback"), (dpd["run_id"], "dpd_model")}
    compare = client.get("/api/v1/results/compare", params=[("runs", applied["run_id"]), ("runs", run["run_id"])])
    assert compare.status_code == 200, compare.text
    assert compare.json()["comparable"] is False
    assert any("evidence type: dpd_surrogate vs dpd_measured" in reason for pair in compare.json()["pairs"] for reason in pair["incompatibilities"])
    # a dry-run capture converted for the upload has no session record next to it; its samples still name the mock adapter
    from opendpd.commands import main as studio_main
    dry = tmp_path / "dry"
    assert studio_main(["instruments", "dry-run", "--apply-run", applied["run_id"], "--out", str(dry), "--workspace", str(ws.root), "--arm", "api"]) == 0
    buf = io.StringIO()
    np.savetxt(buf, np.load(dry / "with_dpd.npy"), delimiter=",", header="I,Q", comments="")
    mock_up = client.post("/api/v1/datasets/upload", files={"file": ("converted.csv", buf.getvalue().encode(), "text/csv")}).json()
    mock_cfg = dict(cfg, measurement=dict(cfg["measurement"], with_dpd={"path": mock_up["path"]}))
    checked = client.post("/api/v1/experiments/validate", json={"config": mock_cfg}).json()
    assert checked["ok"] and checked["resolved"]["measurement"]["source"] == "mock_adapter"
    assert [w["field"] for w in checked["warnings"]] == ["measurement.source"] and "mock" in checked["warnings"][0]["message"]
    assert validated["resolved"]["measurement"]["source"] == "manual" and validated["warnings"] == []
    mocked = wait_terminal(client, client.post("/api/v1/runs", json={"config": mock_cfg}).json()["run_id"])
    assert mocked["status"] == "succeeded" and client.get(f"/api/v1/results/{mocked['run_id']}").json()["is_mock"] is True
    listed = {r["run_id"]: r["is_mock"] for r in client.get("/api/v1/runs").json()}
    assert listed[mocked["run_id"]] is True and listed[run["run_id"]] is False and listed[applied["run_id"]] is False

    report = client.get(f"/api/v1/results/{run['run_id']}/report", params={"format": "md"})
    assert report.status_code == 200 and "not independently verified" in report.text


def test_an_uploaded_copy_of_a_mock_capture_is_never_a_real_measurement(client, session, tmp_path):
    """Studio takes CSV only, so the session record of the dry run does not arrive with the capture."""
    import numpy as np

    from opendpd.commands import main

    pa = client.post("/api/v1/runs", json={"config": smoke_config(), "idempotency_key": "s16-pa"}).json()
    assert wait_terminal(client, pa["run_id"])["status"] == "succeeded"
    dpd_cfg = json.loads(instantiate("dpd-gru-smoke-v1", "dpa-200mhz", pa_run_id=pa["run_id"]).model_dump_json())
    dpd = client.post("/api/v1/runs", json={"config": dpd_cfg, "idempotency_key": "s16-dpd"}).json()
    assert wait_terminal(client, dpd["run_id"])["status"] == "succeeded"
    apply_cfg = {"task": "run_dpd", "dataset": {"id": "dpa-200mhz"}, "model": {"key": "gru"},
                 "evaluation": {"evidence_type": "dpd_surrogate"}, "dpd_reference": {"run_id": dpd["run_id"]}}
    applied = client.post("/api/v1/runs", json={"config": apply_cfg, "idempotency_key": "s16-apply"}).json()
    assert wait_terminal(client, applied["run_id"])["status"] == "succeeded"
    assert main(["instruments", "dry-run", "--apply-run", applied["run_id"], "--out", str(tmp_path / "dry"), "--arm", "ci",
                 "--workspace", str(client.app.state.ws.root)]) == 0
    samples = np.load(tmp_path / "dry" / "with_dpd.npy")
    conditions = json.loads((tmp_path / "dry" / "conditions.json").read_text())

    def submitted(capture):
        buf = io.StringIO()
        np.savetxt(buf, capture, delimiter=",", fmt="%.9g", header="re,im", comments="")
        up = client.post("/api/v1/datasets/upload", files={"file": ("capture.csv", buf.getvalue().encode(), "text/csv")})
        cfg = {"task": "evaluate_measured", "dataset": {"id": "dpa-200mhz"}, "model": {"key": "gru"},
               "evaluation": {"evidence_type": "dpd_measured"},
               "measurement": {"apply_run_id": applied["run_id"], "with_dpd": {"path": up.json()["path"]}, "conditions": conditions,
                               "source": "manual"}}
        run = wait_terminal(client, client.post("/api/v1/runs", json={"config": cfg}).json()["run_id"])
        assert run["status"] == "succeeded", run
        return client.get(f"/api/v1/results/{run['run_id']}").json()

    result = submitted(samples)
    assert result["is_mock"] is True and result["source"] == "mock" and "mock instrument adapter" in result["measurement"]["attestation"]
    assert submitted(samples * np.float32(1.01))["is_mock"] is False


def test_reference_validation_matches_submission_and_cli(client, session, capsys, monkeypatch):
    from datetime import datetime, timezone
    from functools import partial

    from opendpd.commands import main
    from opendpd.schemas import ResolutionInfo
    from opendpd.services import experiments
    from opendpd.services import config as config_service

    # Both entry points resolve independently; control the audit timestamp for exact report comparison.
    monkeypatch.setattr(config_service, "ResolutionInfo", partial(ResolutionInfo, resolved_at=datetime.now(timezone.utc)))

    ws = client.app.state.ws
    pa = client.post("/api/v1/runs", json={"config": smoke_config()}).json()
    assert wait_terminal(client, pa["run_id"])["status"] == "succeeded"
    cfg = json.loads(instantiate("dpd-gru-smoke-v1", "dpa-200mhz", pa_run_id=pa["run_id"]).model_dump_json())
    before = len(experiments.list_runs(ws))
    response = client.post("/api/v1/experiments/validate", json={"config": cfg})
    assert response.status_code == 200
    validated = response.json()
    assert validated["ok"], validated
    assert validated["resolved"]["pa_reference"]["checkpoint_sha256"]
    assert len(experiments.list_runs(ws)) == before

    assert main(["validate", "--workspace", str(ws.root), "--recipe", "dpd-gru-smoke-v1",
                 "--dataset", "dpa-200mhz", "--pa-run", pa["run_id"], "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == validated
    assert len(experiments.list_runs(ws)) == before

    for bad, field in (
        (dict(cfg, pa_reference={"run_id": "missing-pa"}), "pa_reference.run_id"),
        (dict(cfg, model={"key": "unknown-model"}), "model.key"),
        (dict(cfg, training=dict(cfg["training"], seed=cfg["training"]["seed"] + 1)), "training"),
        (dict(cfg, model={"key": "gru", "parameters": {"num_layers": 1.5}}), "model.parameters.num_layers"),
    ):
        report = client.post("/api/v1/experiments/validate", json={"config": bad})
        assert report.status_code == 200, report.text
        assert not report.json()["ok"] and report.json()["resolved"] is None
        assert any(e["field"] == field for e in report.json()["errors"]), report.json()
        refused = client.post("/api/v1/runs", json={"config": bad})
        assert refused.status_code == 422, refused.text
    assert len(experiments.list_runs(ws)) == before

    created = client.post("/api/v1/runs", json={"config": cfg})
    assert created.status_code == 201, created.text
    dpd = created.json()
    assert dpd["config_sha256"] == validated["resolved"]["resolution"]["config_sha256"]
    assert wait_terminal(client, dpd["run_id"])["status"] == "succeeded"
    applied_cfg = {"task": "run_dpd", "dataset": {"id": "dpa-200mhz"}, "model": {"key": "gru"},
                   "evaluation": {"evidence_type": "dpd_surrogate"}, "dpd_reference": {"run_id": dpd["run_id"]}}
    preview = client.post("/api/v1/experiments/validate", json={"config": applied_cfg}).json()
    assert preview["ok"], preview
    applied = client.post("/api/v1/runs", json={"config": applied_cfg})
    assert applied.status_code == 201, applied.text
    assert applied.json()["config_sha256"] == preview["resolved"]["resolution"]["config_sha256"]
    assert wait_terminal(client, applied.json()["run_id"])["status"] == "succeeded"


def test_polynomial_preview_normalizes_parameters_before_workspace_checks(client, session):
    from opendpd.services.experiments import list_runs

    ws = client.app.state.ws
    before = len(list_runs(ws))
    cfg = {"task": "train_pa", "dataset": {"id": "dpa-200mhz"}, "model": {"key": "mp_ls"}}
    response = client.post("/api/v1/experiments/validate", json={"config": cfg})
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["ok"] and report["resolved"]["model"]["parameters"]["Q"] > 0, report
    cfg["model"]["parameters"] = {"Q": "invalid"}
    refused = client.post("/api/v1/experiments/validate", json={"config": cfg})
    assert refused.status_code == 200, refused.text
    assert not refused.json()["ok"] and refused.json()["resolved"] is None
    assert any(e["field"] == "model.parameters.Q" for e in refused.json()["errors"])
    assert client.post("/api/v1/runs", json={"config": cfg}).status_code == 422
    assert len(list_runs(ws)) == before


# --- workbench settings ----------------------------------------------------------

def test_settings_default_roundtrip_validation_and_csrf(client, session):
    from pathlib import Path
    assert client.get("/api/v1/settings").json() == {"language": None}
    r = client.put("/api/v1/settings", json={"language": "de"})
    assert r.status_code == 200 and r.json() == {"language": "de"}
    stored = json.loads((Path(client.app.state.ws.root) / "settings.json").read_text())
    assert stored == {"language": "de"}
    assert client.get("/api/v1/settings").json()["language"] == "de"
    r = client.put("/api/v1/settings", json={"language": "xx"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"
    r = client.put("/api/v1/settings", json={"language": "fr", "theme": "dark"})
    assert r.status_code == 422, "unknown settings are refused, not ignored"
    bare = TestClient(client.app, base_url="http://127.0.0.1:8765")
    bare.cookies = client.cookies
    assert bare.put("/api/v1/settings", json={"language": "fr"}).status_code == 403
    assert client.put("/api/v1/settings", json={"language": None}).json() == {"language": None}
