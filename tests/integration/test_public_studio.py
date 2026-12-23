"""Public boundary tests: real ASGI routing, independent runtimes and disk cleanup."""

import json
import time

import pytest
from fastapi.testclient import TestClient

from opendpd.schemas import ExperimentConfig
from opendpd.services.recipes import instantiate
from opendpd.services.workspace import Conflict
from opendpd.web.app import create_web_app
from opendpd.web.policy import WebConfig
from opendpd.web.runtime import DAY, prepare_root

pytestmark = pytest.mark.integration
ORIGIN = "https://opendpd.com"
TUNNEL_HOST = "a" * 48 + ".internal"


@pytest.fixture
def public(tmp_path):
    now = [DAY * 20000 + 3600]
    config = WebConfig(root=tmp_path / "web", origin=ORIGIN, api_host="api.opendpd.com", tunnel_host=TUNNEL_HOST)
    app = create_web_app(config, now=lambda: now[0])
    with TestClient(app, base_url="http://" + TUNNEL_HOST, client=("127.0.0.1", 10000)) as client:
        client.headers.update({"Origin": ORIGIN, "X-Forwarded-Proto": "https", "CF-Connecting-IP": "203.0.113.10"})
        yield client, app.state.manager, now


def new_session(client):
    response = client.post("/api/v1/web/sessions", json={})
    assert response.status_code == 201, response.text
    return {"Authorization": "Bearer " + response.json()["access_token"]}


def test_public_pa_fits_offer_only_bounded_forward_presets(public):
    client, _, _ = public
    auth = new_session(client)
    models = client.get('/api/v1/models', headers=auth).json()
    recipes = client.get('/api/v1/recipes', headers=auth).json()
    assert {'mp_ls', 'gmp_ls'} <= {m['key'] for m in models}
    fits = [r for r in recipes if r['model']['key'] in {'mp_ls', 'gmp_ls'}]
    assert {r['recipe_id'] for r in fits} == {'pa-mp-studio-v1', 'pa-gmp-studio-v1'}
    assert all(r['task'] == 'train_pa' and r['training']['train_samples'] == 32768 for r in fits)

def test_full_network_table_keeps_existing_networks_usable(public, monkeypatch):
    from opendpd.web import runtime
    client, manager, _ = public
    monkeypatch.setattr(runtime, "IP_TABLE_CAPACITY", 2)
    owner = manager.ip_key("203.0.113.10")
    manager.ip_sessions = {owner: 0, "another-network": 1}
    assert client.post("/api/v1/web/sessions", json={}).status_code == 201
    assert client.post("/api/v1/web/sessions", json={}, headers={"CF-Connecting-IP": "203.0.113.11"}).status_code == 429
    assert manager.ip_key("2001:db8:1234:1::1") == manager.ip_key("2001:db8:1234:ffff::2")
    assert manager.ip_key("2001:db8:1235::1") != manager.ip_key("2001:db8:1234::1")


@pytest.mark.parametrize("path", ["/signal-generator/signals/sg-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/input.csv", "/signal-generator/signals/sg-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/metadata.json",
    "/signal-generator/signals/sg-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/download", "/pa-library/simulations/vpa-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/output.csv",
    "/pa-library/simulations/vpa-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/paired.csv", "/pa-library/simulations/vpa-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/metadata.json"])
def test_every_generated_export_consumes_heavy_capacity(public, path):
    client, manager, _ = public
    auth = new_session(client)
    manager.expensive_requests = manager.config.max_expensive_requests
    response = client.get("/api/v1" + path, headers=auth)
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "compute_busy"
    assert manager.expensive_requests == manager.config.max_expensive_requests
    assert not manager.ip_inflight and not manager.ip_expensive


def test_export_csv_is_cached_and_workspace_locks_are_independent(public, monkeypatch):
    from opendpd.services import signal_generator
    from opendpd.services.workspace import workspace_lock
    client, manager, _ = public
    auth = new_session(client)
    other = new_session(client)
    presets = client.get('/api/v1/signal-generator/presets', headers=auth).json()
    generated = client.post('/api/v1/signal-generator/signals', json={**presets[0]['config'], 'n_samples': 8192}, headers=auth)
    signal_id = generated.json()['signal_id']
    first, second = [t.app.state.ws for t in manager.tenants.values()]
    first_lock = workspace_lock(first)
    with first_lock:
        assert workspace_lock(second) is not first_lock
        assert workspace_lock(first) is first_lock
    base = '/api/v1/signal-generator/signals/' + signal_id
    assert client.get(base + '/input.csv', headers=auth).status_code == 200
    monkeypatch.setattr(signal_generator.np, 'savetxt', lambda *_a, **_k: pytest.fail('cached CSV was rendered again'))
    assert client.get(base + '/input.csv', headers=auth).status_code == 200
    assert client.get(base + '/metadata.json', headers=auth).status_code == 200


def test_no_auth_and_no_origin_bypass(public):
    client, manager, _ = public
    assert client.get("/api/v1/runs").status_code == 401
    auth = new_session(client)
    for bad in [{"Origin": "https://evil.example"}, {"Origin": "null"}, {"Host": "api.opendpd.com"},
                {"X-Forwarded-Proto": "http"}, {"CF-Connecting-IP": "garbage"}]:
        assert client.get("/api/v1/runs", headers={**auth, **bad}).status_code == 403
    assert len(manager.tenants) == 1
    result = client.get("/api/v1/runs", headers=auth)
    assert result.status_code == 200
    assert result.headers["access-control-allow-origin"] == ORIGIN
    assert result.headers["cache-control"] == "no-store"
    assert "set-cookie" not in result.headers
    assert "access-control-allow-credentials" not in result.headers
    assert client.get("/api/v1/runs?access_token=" + auth["Authorization"][7:]).status_code == 401


def test_public_synthetic_and_contribution_preview_are_private_and_tenant_scoped(public):
    client, manager, _ = public
    auth, other = new_session(client), new_session(client)
    generated = client.post('/api/v1/datasets/synthetic', json={'prefix': 'synthetic-public', 'samples_per_capture': 8192, 'repeats': 1}, headers=auth)
    assert generated.status_code == 201, generated.text
    data = generated.json()
    assert len(data['datasets']) == 3 and all(d['origin'] == 'synthetic' for d in data['datasets'])
    draft = {'dataset_id': data['datasets'][0]['dataset_id'], 'description': 'Synthetic review fixture', 'attribution': 'Test contributor', 'license': 'CC0-1.0'}
    assert client.post('/api/v1/dataset-publications/prepare', json=draft, headers=other).status_code == 404
    prepared = client.post('/api/v1/dataset-publications/prepare', json=draft, headers=auth)
    assert prepared.status_code == 201, prepared.text
    record = prepared.json()
    assert record['status'] == 'prepared'
    assert client.get('/api/v1/dataset-publications', headers=other).json() == []
    assert client.get(f"/api/v1/dataset-publications/{record['publication_id']}/download", headers=other).status_code != 200
    capability = client.get('/api/v1/dataset-publications/capability', headers=auth).json()
    assert not capability['available']
    submitted = client.post(f"/api/v1/dataset-publications/{record['publication_id']}/submit", json={
        'package_sha256': record['package_sha256'], 'publish_publicly': True, 'rights_confirmed': True}, headers=auth)
    assert submitted.status_code == 403
    assert not manager.publication_reservations
    assert client.post('/api/v1/datasets/synthetic', json={'samples_per_capture': 2**40}, headers=auth).status_code == 422


def test_public_signal_generator_is_private_and_bounded(public):
    client, manager, _ = public
    auth, other = new_session(client), new_session(client)
    presets = client.get('/api/v1/signal-generator/presets', headers=auth).json()
    config = {**presets[0]['config'], 'n_samples': 8192}
    generated = client.post('/api/v1/signal-generator/signals', json=config, headers=auth)
    assert generated.status_code == 201, generated.text
    signal = generated.json()
    assert client.get(signal['download_url'], headers=auth).status_code == 200
    assert client.get(signal['download_url'], headers=other).status_code != 200
    endpoint = f"/api/v1/signal-generator/signals/{signal['signal_id']}/dataset"
    assert client.post(endpoint, json={'dataset_id': 'waveform'}, headers=other).status_code == 404
    created = client.post(endpoint, json={'dataset_id': 'waveform'}, headers=auth)
    assert created.status_code == 201, created.text
    assert created.json()['dataset']['origin'] == 'synthetic'
    assert client.get('/api/v1/datasets/waveform/sample-counts', headers=auth).json()['counts']['test'] > 0
    assert client.get('/api/v1/datasets/waveform/sample-counts', headers=other).status_code != 200
    assert not manager.publication_reservations
    assert client.post('/api/v1/signal-generator/signals', json={**config, 'n_samples': 1000001}, headers=auth).status_code == 422


def test_public_signal_csv_analysis_preserves_isolation_and_upload_limits(public):
    client, manager, _ = public
    auth, other = new_session(client), new_session(client)
    path = '/api/v1/signal-analyzer/upload?filename=iq.csv'
    data = b'I,Q\n' + b'0.2,0.3\n'*1024
    uploaded = client.post(path, content=data, headers={**auth, 'Content-Type': 'text/csv'})
    assert uploaded.status_code == 201, uploaded.text
    source = uploaded.json()['source']
    assert client.get('/api/v1/signal-analyzer/sources', headers=other).json() == []
    request = {'source': source}
    response = client.post('/api/v1/signal-analyzer/analyze', json=request, headers=auth)
    assert response.status_code == 200, response.text
    assert response.json()['sample_count'] == 1024
    denied = client.post('/api/v1/signal-analyzer/analyze', json=request, headers=other)
    assert denied.status_code == 409
    assert str(manager.config.root) not in denied.text
    assert client.post(path, content=data+b'nan,0\n', headers={**auth, 'Content-Type': 'text/csv'}).status_code == 422
    assert client.post(path, content=data, headers={**auth, 'Content-Type': 'application/octet-stream'}).status_code == 415
    assert client.post('/api/v1/signal-analyzer/analyze', json={**request, 'config': {'fft_size': 2**30}}, headers=auth).status_code == 422
    manager.expensive_requests = manager.config.max_expensive_requests
    try:
        assert client.post('/api/v1/signal-analyzer/analyze', json=request, headers=auth).status_code == 429
        assert client.get('/api/v1/session', headers=auth).status_code == 200
    finally:
        manager.expensive_requests = 0
    assert manager.inflight == 0 and not manager.storage_reserved


def test_public_custom_pa_inputs_are_private_bounded_and_simulatable(public):
    client, manager, _ = public
    auth, other = new_session(client), new_session(client)
    path = '/api/v1/signal-analyzer/upload?filename=custom.csv'
    uploaded = client.post(path, content=b'I,Q\n' + b'0.2,0.3\n' * 8192,
        headers={**auth, 'Content-Type': 'text/csv'})
    assert uploaded.status_code == 201, uploaded.text
    request = {'upload_id': uploaded.json()['source']['source_id'], 'dataset_name': 'usr_pa_in_custom_n1',
        'sample_rate_hz': 20e6, 'bandwidth_hz': 5e6}
    assert client.post('/api/v1/signal-generator/import', json=request).status_code == 401
    assert client.post('/api/v1/signal-generator/import', json=request, headers=other).status_code == 404
    invalid = client.post('/api/v1/signal-generator/import', json={**request, 'sample_rate_hz': 3e9}, headers=auth)
    assert invalid.status_code == 422
    imported = client.post('/api/v1/signal-generator/import', json=request, headers=auth)
    assert imported.status_code == 201, imported.text
    info = imported.json()
    assert info['origin'] == 'uploaded'
    assert client.get(info['csv_url'], headers=other).status_code != 200
    simulated = client.post('/api/v1/pa-library/datasets', json={
        'input_signal_ids': [info['signal_id']], 'model_id': 'rapp-am-pm'}, headers=auth)
    assert simulated.status_code == 201, simulated.text
    assert simulated.json()['dataset']['simulation']['input_origin'] == 'uploaded'
    original_limit = manager.config.max_workspace_bytes
    object.__setattr__(manager.config, 'max_workspace_bytes', 1024)
    try:
        assert client.post('/api/v1/signal-generator/import', json=request, headers=auth).status_code == 413
    finally:
        object.__setattr__(manager.config, 'max_workspace_bytes', original_limit)
    for _ in range(9):
        assert client.post('/api/v1/signal-generator/import', json=request, headers=auth).status_code == 201
    assert client.post('/api/v1/signal-generator/import', json=request, headers=auth).status_code == 429
    assert manager.inflight == 0 and not manager.storage_reserved


def test_public_virtual_pa_input_output_and_pairing_are_tenant_scoped(public):
    client, manager, _ = public
    auth, other = new_session(client), new_session(client)
    preset = client.get('/api/v1/signal-generator/presets', headers=auth).json()[0]['config']
    signal = client.post('/api/v1/signal-generator/signals', json={**preset, 'n_samples': 8192}, headers=auth).json()
    inputs = client.get('/api/v1/signal-generator/signals', headers=auth).json()
    assert inputs[0]['kind'] == 'pa_input'
    assert client.get('/api/v1/signal-generator/signals', headers=other).json() == []
    for url in [inputs[0]['csv_url'], inputs[0]['metadata_url']]:
        assert client.get(url, headers=auth).status_code == 200
        assert client.get(url, headers=other).status_code != 200
    assert len(client.get('/api/v1/pa-library/models', headers=auth).json()) == 9
    config = {'input_signal_id': signal['signal_id'], 'model_id': 'gan-trap-thermal'}
    assert client.post('/api/v1/pa-library/simulations', json=config, headers=other).status_code == 404
    result = client.post('/api/v1/pa-library/simulations', json=config, headers=auth)
    assert result.status_code == 201, result.text
    simulation = result.json()
    assert client.get('/api/v1/datasets', headers=auth).json() == []
    for url in [simulation['output_csv_url'], simulation['paired_csv_url'], simulation['metadata_url']]:
        assert client.get(url, headers=auth).status_code == 200
        assert client.get(url, headers=other).status_code != 200
    endpoint = '/api/v1/pa-library/simulations/' + simulation['simulation_id'] + '/dataset'
    assert client.post(endpoint, json={'dataset_id': 'virtual-pair'}, headers=other).status_code == 404
    result = client.post(endpoint, json={'dataset_id': 'virtual-pair'}, headers=auth)
    assert result.status_code == 201, result.text
    assert result.json()['dataset']['origin'] == 'synthetic'
    assert not manager.publication_reservations
    assert client.post('/api/v1/pa-library/simulations', json={**config, 'parameters': {'capture_us': 'bad'}}, headers=auth).status_code == 422
    remove = '/api/v1/signal-generator/signals/' + signal['signal_id']
    assert client.post(remove + '/archive', json={}, headers=other).status_code in (404, 409)
    assert client.post(remove + '/archive', json={}, headers=auth).status_code == 200
    assert client.get('/api/v1/signal-generator/signals', headers=auth).json() == []
    assert client.get(simulation['paired_csv_url'], headers=auth).status_code == 200
    assert client.post(remove + '/restore', json={}, headers=other).status_code in (404, 409)
    assert client.post(remove + '/restore', json={}, headers=auth).status_code == 200
    assert len(client.get('/api/v1/signal-generator/signals', headers=auth).json()) == 1
    models = client.get('/api/v1/models', headers=auth).json()
    recipes = client.get('/api/v1/recipes', headers=auth).json()
    assert any(model['key'] == 'ilc_dpd' for model in models)
    assert any(recipe['model']['key'] == 'ilc_dpd' for recipe in recipes)



def test_hosted_publication_consent_and_quota_preserve_retries(tmp_path):
    config = WebConfig(root=tmp_path / 'web-publish', origin=ORIGIN, api_host='api.opendpd.com', tunnel_host=TUNNEL_HOST,
                       dataset_publications=True, publications_per_ip=1)
    app = create_web_app(config, now=lambda: DAY * 20000 + 3600)
    with TestClient(app, base_url='http://' + TUNNEL_HOST, client=('127.0.0.1', 10000)) as client:
        client.headers.update({'Origin': ORIGIN, 'X-Forwarded-Proto': 'https', 'CF-Connecting-IP': '203.0.113.10'})
        auth = new_session(client)
        tenant = next(iter(app.state.manager.tenants.values()))
        class FakePublisher:
            def publish(self, record, package, progress):
                return {'url': 'https://github.com/lab-emi/OpenDPD/pull/123', 'state': 'OPEN'}
        tenant.app.state.dataset_publications.publisher = FakePublisher()
        generated = client.post('/api/v1/datasets/synthetic', json={'samples_per_capture': 8192, 'repeats': 1}, headers=auth).json()
        def preview(dataset):
            response = client.post('/api/v1/dataset-publications/prepare', json={'dataset_id': dataset['dataset_id'],
                'description': 'Synthetic test', 'attribution': 'Test contributor', 'license': 'CC0-1.0'}, headers=auth)
            assert response.status_code == 201, response.text
            return response.json()
        first, second = (preview(d) for d in generated['datasets'][:2])
        endpoint = f"/api/v1/dataset-publications/{first['publication_id']}/submit"
        permission = {'package_sha256': first['package_sha256'], 'publish_publicly': True, 'rights_confirmed': True}
        assert client.post(endpoint, json={**permission, 'rights_confirmed': False}, headers=auth).status_code == 422
        assert not app.state.manager.publication_reservations
        assert client.post(endpoint, json=permission, headers=auth).status_code == 200
        assert client.post(endpoint, json=permission, headers=auth).status_code == 200
        response = client.post(f"/api/v1/dataset-publications/{second['publication_id']}/submit", json={**permission, 'package_sha256': second['package_sha256']}, headers=auth)
        assert response.status_code == 429
        assert len(app.state.manager.publication_reservations) == 1


def test_preflight_and_body_limits(public):
    client, _, _ = public
    headers = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization,content-type"}
    response = client.options("/api/v1/runs", headers=headers)
    assert response.status_code == 204
    assert response.content == b""
    assert client.options("/api/v1/datasets/upload", headers=headers).status_code == 204
    assert client.options("/api/v1/runs", headers={**headers, "Access-Control-Request-Headers": "x-forwarded-for"}).status_code == 403
    auth = new_session(client)
    assert client.post("/api/v1/runs", content="x" * 65537, headers={**auth, "Content-Type": "application/json"}).status_code == 413
    assert client.post("/api/v1/runs", content=iter([b"x" * 32000, b"x" * 34000]), headers={**auth, "Content-Type": "application/json"}).status_code == 413
    assert client.post("/api/v1/runs", content=b"x", headers=auth).status_code == 415


def test_same_ip_sessions_have_independent_files_and_auth(public):
    client, manager, _ = public
    a, b = new_session(client), new_session(client)
    response = client.post("/api/v1/datasets/import-builtin", json={"name": "MyCustomPA"}, headers=a)
    assert response.status_code == 201, response.text
    dataset_id = response.json()["dataset_id"]
    assert len(client.get("/api/v1/datasets", headers=a).json()) == 1
    assert client.get("/api/v1/datasets", headers=b).json() == []
    assert client.get(f"/api/v1/datasets/{dataset_id}", headers=b).status_code != 200
    roots = [t.root for t in manager.tenants.values()]
    assert roots[0] != roots[1]
    assert all("203.0.113" not in str(p) and (p.stat().st_mode & 0o777) == 0o700 for p in roots)
    client.put("/api/v1/settings", json={"language": "zh"}, headers=a)
    assert client.get("/api/v1/settings", headers=b).json()["language"] != "zh"
    # Even a known artifact ID cannot select another session's run or file.
    first = next(iter(manager.tenants.values()))
    path = first.app.state.ws.exports_dir / "private.zip"
    path.write_bytes(b"secret result")
    assert client.get("/api/v1/exports/private", headers=a).content == b"secret result"
    assert client.get("/api/v1/exports/private", headers=b).status_code == 404


def test_public_surface_blocks_upload_code_paths_and_huge_configs(public):
    client, _, _ = public
    auth = new_session(client)
    for path in ["/datasets/inspect", "/datasets/import", "/imports",
                 "/session/bootstrap", "/deploy/exports"]:
        assert client.post("/api/v1" + path, json={}, headers=auth).status_code == 403
    for path in ["/datasets/a/analysis?version=../../other", "/results/a?profile=../../other"]:
        assert client.get("/api/v1" + path, headers=auth).status_code == 422
    assert client.post("/api/v1/datasets/import-builtin", json={"name": "MyCustomPA", "dataset_id": "../../escape"}, headers=auth).status_code == 422
    config = json.loads(instantiate("pa-gru-smoke-v1", "mycustompa").model_dump_json())
    config["model"]["parameters"]["hidden_size"] = 1000000
    assert client.post("/api/v1/runs", json={"config": config}, headers=auth).status_code == 422
    assert client.post("/api/v1/experiments/validate", json={"config": config}, headers=auth).status_code == 422


@pytest.mark.parametrize('filename,data', [
    ('capture.py', b'1,2\n'), ('capture.csv.exe', b'1,2\n'), ('../capture.csv', b'1,2\n'),
    ('capture.csv', b'PK\x03\x04\x00\x00'), ('capture.csv', b'I_in,Q_in,I_out,Q_out\n1,2,3,=HYPERLINK("x")\n'),
    ('capture.csv', b'import os\nos.system("echo malicious")\n'), ('capture.csv', b'<script>alert(1)</script>\n'),
    ('capture.csv', b'input,output\n1,NaN\n'), ('capture.csv', b'input,output\n1,2,3\n'),
    ('capture.csv', b'input,output\n"1,2\n'), ('capture.csv', b'input,output\n\xff,2\n'),
    ('capture.csv', b'input,output\n1\x00,2\n'), ('capture.csv', b'input,output\n'+b'1'*4097+b',2\n'),
])
def test_rejected_csv_is_deleted_without_exposing_preview(public, filename, data):
    client, manager, _ = public
    auth = new_session(client)
    response = client.post('/api/v1/datasets/upload', params={'filename': filename}, content=data,
                           headers={**auth, 'Content-Type': 'text/csv'})
    assert response.status_code == 422, response.text
    assert response.json()['error']['code'] == 'csv_rejected'
    root = next(iter(manager.tenants.values())).app.state.ws.imports_dir
    assert not [p for p in root.rglob('*') if p.is_file()]
    assert 'preview' not in response.json()


@pytest.mark.parametrize('data', [b'I_in,Q_in,I_out,Q_out\n'+b'.1,.2,.3,.4\n'*4096,
                                b'input,output\n'+b'.1+.2j,.3-.4i\n'*4096], ids=['real-iq', 'complex-pairs'])
def test_public_csv_validation_import_and_tenant_isolation(public, data):
    client, manager, _ = public
    auth, other = new_session(client), new_session(client)
    response = client.post('/api/v1/datasets/upload?filename=capture.csv', content=data,
                           headers={**auth, 'Content-Type': 'text/csv'})
    assert response.status_code == 201, response.text
    result = response.json()
    assert result['validation']['status'] == 'passed' and result['validation']['n_samples'] == 4096
    source = {k: result[k] for k in ('root_id', 'path')}
    body = {'source': source}
    assert client.post('/api/v1/datasets/csv/preview', json=body, headers=other).status_code == 422
    assert client.post('/api/v1/datasets/csv/preview', json={'source': {'root_id': 'imports', 'path': '../lease.json'}}, headers=auth).status_code == 422
    preview = client.post('/api/v1/datasets/csv/preview', json=body, headers=auth)
    assert preview.status_code == 200 and preview.json()['valid'], preview.text
    response = client.post('/api/v1/datasets/csv', json={**body, 'dataset_id': 'my-capture', 'display_name': 'My capture',
                           'origin': 'synthetic', 'expected_sha256': result['validation']['sha256']}, headers=auth)
    assert response.status_code == 201, response.text
    assert client.get('/api/v1/datasets', headers=other).json() == []
    signal = {'sample_rate_hz': 800e6, 'bandwidth_hz': 200e6, 'nperseg': 256, 'n_sub_ch': 3}
    assert client.post('/api/v1/datasets/my-capture/manifest', json={'signal': signal}, headers=auth).status_code == 200
    assert client.post('/api/v1/datasets/my-capture/manifest', json={'signal': signal}, headers=other).status_code == 404
    assert client.post('/api/v1/datasets/my-capture/manifest', json={'signal': {'nperseg': 2**40}}, headers=auth).status_code == 422
    assert client.post('/api/v1/datasets/my-capture/manifest', json={'signal': {'waveform': {}}}, headers=auth).status_code == 422
    assert client.get('/api/v1/system/capabilities', headers=auth).json()['custom_dataset_imports'] is True
    root = next(iter(manager.tenants.values())).app.state.ws.imports_dir
    assert not list((root / 'quarantine').iterdir())


def test_public_upload_size_and_unvalidated_paths_fail_closed(public):
    client, manager, _ = public
    auth = new_session(client)
    assert client.post('/api/v1/datasets/upload?filename=a.csv', content=b'1,2\n', headers={**auth, 'Content-Type': 'text/csv', 'Content-Length': str(26 * 1024 * 1024)}).status_code == 413
    assert client.post('/api/v1/datasets/upload?filename=a.csv', json={}, headers=auth).status_code == 415
    for source in ({'root_id': 'imports', 'path': None}, {'root_id': 'imports', 'path': 'uploads/'+'0'*32+'.csv'}):
        assert client.post('/api/v1/datasets/csv/preview', json={'source': source}, headers=auth).status_code == 422
    assert not [p for p in next(iter(manager.tenants.values())).app.state.ws.imports_dir.rglob('*') if p.is_file()]


@pytest.mark.parametrize('signal', [{'nperseg': 2**40}, {'n_sub_ch': 2**40}, {'sample_rate_hz': 'Infinity'},
                                    {'waveform': {}}, {'modulation': 'x' * 129}, None])
def test_public_csv_metadata_cannot_allocate_unbounded_compute(public, signal):
    client, _, _ = public
    auth = new_session(client)
    for path in ('/datasets/csv', '/datasets/csv/preview'):
        response = client.post('/api/v1' + path, json={'signal': signal}, headers=auth)
        assert response.status_code == 422
        assert response.json()['error']['code'] in {'compute_limit', 'feature_unavailable', 'invalid_request'}


def test_fixed_expiry_is_not_extended_and_purges_all_files(public):
    client, manager, now = public
    auth = new_session(client)
    tenant = next(iter(manager.tenants.values()))
    expiry = tenant.expires_at
    (tenant.root / "future-upload").write_bytes(b"future upload")
    (tenant.app.state.ws.cache_dir / "analysis").write_bytes(b"analysis")
    assert expiry - now[0] < DAY / 2
    now[0] += 3600
    assert client.get("/api/v1/session", headers=auth).status_code == 200
    assert tenant.expires_at == expiry
    now[0] = expiry
    assert client.get("/api/v1/runs", headers=auth).status_code == 401
    client.portal.call(manager.sweep)
    assert not tenant.root.exists()
    assert not manager.tenants
    waiting = client.post("/api/v1/web/sessions", json={})
    assert waiting.status_code == 202
    assert waiting.json()['reason'] == 'cleanup'


def test_new_sessions_cannot_bypass_ip_quota_with_forged_forwarding(public):
    client, manager, _ = public
    for i in range(manager.config.sessions_per_ip):
        response = client.post("/api/v1/web/sessions", json={}, headers={"X-Forwarded-For": f"203.0.113.{i}"})
        assert response.status_code == 201
    assert client.post("/api/v1/web/sessions", json={}).status_code == 429
    assert manager.ip_key("2001:db8::1") == manager.ip_key("2001:db8::abcd")


def test_startup_cleans_orphans_and_refuses_shared_root(tmp_path):
    config = WebConfig(tmp_path / "web", ORIGIN, "api.opendpd.com", TUNNEL_HOST)
    first = create_web_app(config)
    with TestClient(first) as _:
        orphan = config.root / "sessions" / "orphan"
        orphan.mkdir()
        (orphan / "data").write_bytes(b"old data")
        with pytest.raises(RuntimeError, match="another public service"):
            prepare_root(config.root)
    with TestClient(create_web_app(config)):
        assert not orphan.exists()
    ordinary = tmp_path / "ordinary"
    ordinary.mkdir()
    (ordinary / "keep").write_text("user file")
    with pytest.raises(ValueError, match="not empty"):
        prepare_root(ordinary)
    assert (ordinary / "keep").read_text() == "user file"


@pytest.mark.parametrize("recipe", ["pa-gru-smoke-v1", "pa-mp-studio-v1", "pa-gmp-studio-v1"])
def test_real_training_is_private_and_global_dispatch_is_serial(public, recipe):
    client, manager, _ = public
    a, b = new_session(client), new_session(client)
    for auth in [a, b]:
        assert client.post("/api/v1/datasets/import-builtin", json={"name": "MyCustomPA"}, headers=auth).status_code == 201
    cfg = json.loads(instantiate(recipe, "mycustompa").model_dump_json())
    cfg["training"]["epochs"] = 1
    cfg["execution"]["num_threads"] = 1
    # All supervisors share the same semaphore, independent of selected device.
    assert manager.slots.acquire(blocking=False)
    response = client.post("/api/v1/runs", json={"config": cfg, "idempotency_key": "once"}, headers=a)
    assert response.status_code == 201, response.text
    rid = response.json()["run_id"]
    assert client.post("/api/v1/runs", json={"config": cfg, "idempotency_key": "once"}, headers=a).status_code == 200
    # two requests can pass the look-up of the route together: the supervisor decides, and compares as well
    supervisor = next(t.app.state.supervisor for t in manager.tenants.values() if t.app.state.supervisor.store.get_run(rid))
    config = ExperimentConfig.model_validate(cfg)
    assert supervisor.submit(config, idempotency_key="once").run_id == rid
    with pytest.raises(Conflict, match="different configuration"):
        supervisor.submit(config.model_copy(update={"training": config.training.model_copy(update={"seed": 9})}), idempotency_key="once")
    assert manager.total_runs == 1
    second = client.post("/api/v1/runs", json={"config": cfg}, headers=b)
    assert second.status_code == 201
    status = client.get('/api/v1/system/status', headers=a).json()
    assert status['queued_jobs'] == 2 and status['running_jobs'] == 0
    assert all(not t.app.state.supervisor.active_run_ids() for t in manager.tenants.values())
    assert client.get(f"/api/v1/runs/{rid}", headers=b).status_code == 404
    assert client.get(f"/api/v1/runs/{rid}/events/list", headers=b).status_code == 404
    assert client.post(f"/api/v1/runs/{rid}/cancel", json={}, headers=b).status_code == 404
    manager.slots.release()
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        assert sum(len(t.app.state.supervisor.active_run_ids()) for t in manager.tenants.values()) <= 1
        record = client.get(f"/api/v1/runs/{rid}", headers=a).json()
        if record.get("status") in {"succeeded", "failed", "cancelled"}:
            assert record["status"] == "succeeded", record
            break
        time.sleep(0.5)
    else:
        pytest.fail("training did not finish")
    assert client.get(f"/api/v1/results/{rid}", headers=a).status_code == 200
    assert client.get(f"/api/v1/results/{rid}", headers=b).status_code == 404


def test_cleanup_recovers_after_success_without_hiding_dispatch_failure(public, monkeypatch):
    client, manager, _ = public
    manager.scheduler_stop.set()
    manager.scheduler_wake.set()
    manager.scheduler.join(timeout=5)
    assert not manager.scheduler.is_alive()
    original = manager.gpu.sweep
    def fail():
        raise OSError('transient maintenance failure')
    monkeypatch.setattr(manager.gpu, 'sweep', fail)
    client.portal.call(manager.sweep)
    assert not manager.cleanup_healthy
    monkeypatch.setattr(manager.gpu, 'sweep', original)
    client.portal.call(manager.sweep)
    assert manager.cleanup_healthy
    manager.dispatch_healthy = False
    client.portal.call(manager.sweep)
    assert manager.cleanup_healthy and not manager.dispatch_healthy
    # A healthy cleanup must not clear an independent dispatcher failure.
    assert client.post('/api/v1/web/sessions', json={}).status_code == 503
    manager.dispatch_healthy = True


def test_public_collections_are_bounded_private_and_downloadable(public):
    client, manager, _ = public
    auth, other = new_session(client), new_session(client)
    configs = [{'preset_id': 'capture-one', 'n_samples': 8192}, {'preset_id': 'capture-two', 'n_samples': 12288}]
    generated = client.post('/api/v1/signal-generator/batches', json={'configs': configs}, headers=auth)
    assert generated.status_code == 201, generated.text
    ids = [s['signal_id'] for s in generated.json()]
    request = {'input_signal_ids': ids, 'model_id': 'rapp-am-pm'}
    assert client.post('/api/v1/pa-library/datasets', json=request, headers=other).status_code == 404
    created = client.post('/api/v1/pa-library/datasets', json=request, headers=auth)
    assert created.status_code == 201, created.text
    ds = created.json()['dataset']
    url = '/api/v1/datasets/' + ds['dataset_id'] + '/download'
    assert client.get(url, headers=auth).headers['content-type'] == 'application/zip'
    assert client.get(url + '?collection=false', headers=auth).headers['content-type'] == 'text/csv; charset=utf-8'
    assert client.get(url, headers=other).status_code != 200
    assert client.get(url + '?version=../../etc/passwd', headers=auth).status_code == 422
    assert client.post('/api/v1/signal-generator/batches', json={'configs': [{}]*17}, headers=auth).status_code == 422
    huge = [{'preset_id': str(i), 'n_samples': 1_000_000} for i in range(4)]
    assert client.post('/api/v1/signal-generator/batches', json={'configs': huge}, headers=auth).status_code == 413
