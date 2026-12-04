"""Published IQ remains byte-faithful through local and hosted PA input paths."""
from hashlib import sha256
import io
from pathlib import Path
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from opendpd.server.app import create_app
from opendpd.server.security import CSRF_HEADER
from opendpd.web.app import create_web_app
from opendpd.web.policy import WebConfig
from opendpd.web.runtime import DAY

pytestmark = pytest.mark.integration
CATALOG = "/api/v1/signal-generator/pa-standard-signals"
QAM = "qam16-rrc035-10k-avg"
NR = "nr-dl-400mhz"


def test_local_pa_standard_preserves_samples_rate_and_attribution(tmp_path):
    host = "http://127.0.0.1:8877"
    ws = tmp_path / "workspace"
    with TestClient(create_app(ws, bootstrap_token="test-signals"), base_url=host) as client:
        assert client.get(CATALOG).status_code == 401
        token = client.post("/api/v1/session/bootstrap", json={"token": "test-signals"}).json()["csrf_token"]
        assert client.post(CATALOG, json={"signal_id": NR}).status_code == 403
        client.headers.update({CSRF_HEADER: token, "origin": host})
        catalog = client.get(CATALOG).json()
        assert len(catalog["signals"]) == 16
        assert {entry["family"] for entry in catalog["signals"]} == {"nr", "wifi", "qam"}
        signatures = {entry["signal_id"]: entry["source_sha256"] for entry in catalog["signals"]}
        for invalid in (
            {"signal_id": "unlisted"}, {"signal_id": "../other"}, {"signal_id": QAM},
            {"signal_id": QAM, "symbol_rate_hz": 500_000_001}, {"signal_id": NR, "symbol_rate_hz": 1},
        ):
            assert client.post(CATALOG, json=invalid).status_code == 422

        requests = [({"signal_id": NR}, 600e6, 400e6, 523750),
                    ({"signal_id": QAM, "symbol_rate_hz": 10e6}, 40e6, 13.5e6, 40000)]
        for request, fs, bw, count in requests:
            response = client.post(CATALOG, json=request)
            assert response.status_code == 201, response.text
            info = response.json()
            assert info["origin"] == "reference" and info["n_samples"] == count
            assert info["sample_rate_hz"] == fs and info["bandwidth_hz"] == bw
            assert client.post(CATALOG, json=request).json() == info
            signal_id = info["signal_id"]
            original_hash = signatures[request["signal_id"]]
            raw = np.load(ws / "signals" / signal_id / "iq.npy", allow_pickle=False)
            assert sha256(raw.astype("<f4", copy=False).tobytes()).hexdigest() == original_hash

        metadata = client.get(info["metadata_url"]).json()
        assert metadata["generator_config"] is None and metadata["has_pa_output"] is False
        provenance = metadata["provenance"]
        assert provenance["source_sha256"] == original_hash
        assert provenance["source_revision"] == catalog["source_revision"]
        assert provenance["source_url"].startswith(catalog["repository_url"] + "/blob/")
        assert provenance["paper_url"] == catalog["paper_url"]
        assert provenance["dataset_url"] == catalog["dataset_url"]
        download = client.get("/api/v1/signal-generator/datasets/" + info["dataset_id"] + "/download")
        with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
            assert "PA-Standard-Signal-Library-LICENSE.txt" in archive.namelist()
            with archive.open("01.csv") as values:
                np.testing.assert_array_equal(np.loadtxt(values, delimiter=",", skiprows=1, dtype="f4"), raw)

        paired = client.post("/api/v1/pa-library/datasets", json={
            "input_signal_ids": [signal_id], "model_id": "rapp-am-pm",
            "dataset_name": "syn_pa_inout_reference_n1",
        })
        assert paired.status_code == 201, paired.text
        simulation = paired.json()["dataset"]["simulation"]
        assert simulation["input_origin"] == "reference"
        assert simulation["input_provenance"] == provenance


def test_hosted_pa_standard_is_allowlisted_bounded_and_private(tmp_path: Path):
    tunnel = "a" * 48 + ".internal"
    origin = "https://opendpd.com"
    config = WebConfig(tmp_path / "web", origin, "api.opendpd.com", tunnel, max_workspace_bytes=16 * 1024**2)
    app = create_web_app(config, now=lambda: DAY * 20000 + 3600)
    with TestClient(app, base_url="http://" + tunnel, client=("127.0.0.1", 1234)) as client:
        client.headers.update({"Origin": origin, "X-Forwarded-Proto": "https", "CF-Connecting-IP": "203.0.113.10"})
        assert client.get(CATALOG).status_code == 401
        owner = client.post("/api/v1/web/sessions", json={}).json()["access_token"]
        other = client.post("/api/v1/web/sessions", json={}).json()["access_token"]
        auth = {"Authorization": f"Bearer {owner}"}
        assert client.get(CATALOG, headers=auth).status_code == 200
        assert client.post(CATALOG, headers=auth, json={"signal_id": NR}).status_code == 413
        response = client.post(CATALOG, headers=auth, json={"signal_id": QAM, "symbol_rate_hz": 20e6})
        assert response.status_code == 201, response.text
        signal_url = "/api/v1/signal-generator/signals/" + response.json()["signal_id"]
        assert client.get(signal_url, headers=auth).json()["coverage"] == "published_reference"
        denied = client.get(signal_url, headers={"Authorization": f"Bearer {other}"})
        assert denied.status_code == 409
