"""L2 packaging test: the built wheel works from outside the repository.

Builds the wheel, installs it (without the ``gui`` extra) into a fresh venv
that borrows the already-installed heavy dependencies through
``--system-site-packages``, then runs a headless experiment from a temporary
workspace with the repository *not* on sys.path. This proves that the wheel
ships the datasets and top-level modules, that ``import opendpd`` has no GUI
dependency, and that runs never write into the installation directory.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.packaging

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run(cmd, cwd, env, timeout=900):
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    assert proc.returncode == 0, f"{' '.join(map(str, cmd))}\n--- stdout ---\n{proc.stdout[-3000:]}\n--- stderr ---\n{proc.stderr[-3000:]}"
    return proc


@pytest.fixture(scope="module")
def installed_python(tmp_path_factory):
    work = tmp_path_factory.mktemp("pkg")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(MPLBACKEND="Agg", TQDM_DISABLE="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    # Build the wheel from an isolated sdist, including its manifest rules.
    _run([sys.executable, "-m", "build", "--outdir", str(work / "dist"), str(REPO_ROOT)], work, env)
    wheel = next((work / "dist").glob("opendpd-*.whl"))
    venv = work / "venv"
    _run([sys.executable, "-m", "venv", str(venv)], work, env)
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    # Borrow the heavy dependencies (torch, numpy, pydantic ...) already present
    # in the developer environment instead of downloading them: a plain path
    # entry in a .pth file adds the directory without activating its editable
    # installs, so the wheel copy of opendpd is the one that gets imported.
    site_packages = Path(subprocess.run([str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                                        capture_output=True, text=True, env=env).stdout.strip())
    (site_packages / "zz_borrowed_deps.pth").write_text(sysconfig_purelib() + "\n")
    _run([str(python), "-m", "pip", "install", "--quiet", "--no-deps", str(wheel)], work, env)
    return python, work, env


def sysconfig_purelib() -> str:
    import sysconfig
    return sysconfig.get_paths()["purelib"]


def test_wheel_imports_without_gui_deps_and_ships_datasets(installed_python):
    python, work, env = installed_python
    check = (
        "import sys, opendpd, opendpd.schemas, opendpd.core.registry, opendpd.commands; "
        "assert opendpd.__file__.startswith(sys.prefix), opendpd.__file__; "
        "assert not any(m in sys.modules for m in ('fastapi', 'uvicorn', 'torch')); "
        "from opendpd.services.workspace import BUILTIN_DATASETS_DIR; "
        "assert (BUILTIN_DATASETS_DIR / 'DPA_200MHz' / 'spec.json').is_file(), BUILTIN_DATASETS_DIR; "
        "print('ok', opendpd.__version__)"
    )
    proc = _run([str(python), "-c", check], work, env)
    assert proc.stdout.startswith("ok")


def test_wheel_ships_only_current_measured_arena_assets(installed_python):
    python, work, env = installed_python
    check = """
import sys
from opendpd.core import arena

assert str(arena.ASSETS).startswith(sys.prefix)
assert {board.dataset for board in arena.protocol().boards} == {
    'APA_200MHz_b'}
expected = {arena.CALIBRATION_FILE, arena.RESULTS_FILE}
for condition in arena.active_calibration().values():
    for name, digest in (
        (condition['data_file'], condition['data_sha256']),
        (condition['source_capture_file'], condition['source_capture_sha256']),
        (condition['teacher']['file'], condition['teacher']['sha256']),
    ):
        assert arena.file_hash(arena.ASSETS / name) == digest
        expected.add(name)
assert len(expected) == 5  # APA B capture, partition, PA, and two manifests.
assert {p.name for p in arena.ASSETS.iterdir() if p.is_file()} == expected
rows = arena.load_official_rows()
assert len(rows) == 23 and sum(row.completed_cases for row in rows) == 233
assert all(row.status == 'succeeded' for row in rows)
"""
    _run([str(python), "-c", check], work, env)


def test_wheel_runs_headless_from_external_workspace(installed_python):
    python, work, env = installed_python
    ws = work / "workspace with spaces"
    opendpd_cli = [str(python), "-m", "opendpd.commands"]
    _run(opendpd_cli + ["datasets", "import-builtin", "DPA_200MHz", "--workspace", str(ws)], work, env)
    proc = _run(opendpd_cli + ["run", "--recipe", "pa-gru-smoke-v1", "--dataset", "dpa-200mhz",
                               "--workspace", str(ws)], work, env)
    assert "succeeded" in proc.stdout and "NMSE" in proc.stdout
    runs = list((ws / "runs").glob("run-*"))
    assert len(runs) == 1 and (runs[0] / "result.json").exists()
    # nothing was written next to the installed package or in the cwd
    site = Path(subprocess.run([str(python), "-c", "import opendpd, os; print(os.path.dirname(opendpd.__file__))"],
                               capture_output=True, text=True, env=env).stdout.strip())
    assert not (site.parent / "save").exists() and not (work / "save").exists()


def test_wheel_carries_original_pa_standard_signals(installed_python):
    python, work, env = installed_python
    check = """
from hashlib import sha256
import sys
from opendpd.core.waveforms.pa_standard import ASSETS, LICENSE_PATH, catalog, load_signal

assert str(ASSETS).startswith(sys.prefix)
assert 'MIT License' in LICENSE_PATH.read_text()
assert len(catalog().signals) == 16
for entry in catalog().signals:
    data, replay = load_signal(entry.signal_id, symbol_rate_hz=20e6 if entry.family == 'qam' else None)
    assert data.shape == (entry.n_samples, 2)
    assert sha256(data.astype('<f4', copy=False).tobytes()).hexdigest() == entry.source_sha256
"""
    _run([str(python), "-c", check], work, env)


STATIC_INDEX = REPO_ROOT / "opendpd" / "studio" / "static" / "index.html"


@pytest.mark.skipif(not STATIC_INDEX.exists(), reason="frontend not built (run `npm run build` in frontend/)")
def test_wheel_ships_gui_and_one_command_serves_it(installed_python):
    """`opendpd gui --no-browser` from the wheel: healthy, ready, serves the page, exits clean."""
    import json
    import socket
    import time
    import urllib.request

    python, work, env = installed_python
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ws = work / "gui 工作区 with spaces"
    env_gui = dict(env, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen([str(python), "-m", "opendpd.commands", "gui", "--no-browser", "--port", str(port),
                             "--workspace", str(ws)], cwd=work, env=env_gui, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + 60
        healthy = None
        while time.monotonic() < deadline and healthy is None:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1) as r:
                    healthy = json.loads(r.read())
            except Exception:
                time.sleep(0.2)
        assert healthy == {"status": "ok"}, "service never became healthy"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/readyz", timeout=5) as r:
            ready = json.loads(r.read())
        assert ready["ready"] is True and ready["frontend"]["present"] is True, ready
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
            html = r.read().decode()
        assert "<div id=\"root\">" in html and "/assets/" in html
        # lock file exists while running, printed URL carries the bootstrap token
        assert (ws / ".studio.lock").exists()
        _train_export_through_the_packaged_service(port, ws)
    finally:
        proc.terminate()
        try:
            out, _ = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
            pytest.fail("gui did not stop within 30 s after SIGTERM")
    assert "OpenDPD Studio: http://127.0.0.1:" in out and "/bootstrap?token=" in out, out[-2000:]
    assert not (ws / ".studio.lock").exists(), "lock must be released on exit"
    site = Path(subprocess.run([str(python), "-c", "import opendpd.studio, os; print(os.path.dirname(opendpd.studio.__file__))"],
                               capture_output=True, text=True, env=env).stdout.strip())
    assert (Path(site) / "static" / "build-info.json").exists(), "wheel must carry the built frontend"


def _train_export_through_the_packaged_service(port: int, ws: Path) -> None:
    """S13: the packaged GUI must train a smoke run, export it and stay healthy — not only serve a page.
    Driven over HTTP exactly as the browser does (bootstrap token → session cookie → CSRF header)."""
    import http.cookiejar
    import json
    import time
    import urllib.parse
    import urllib.request

    lock = json.loads((ws / ".studio.lock").read_text())
    assert "token=" not in lock["url"]
    mint = urllib.request.Request(f"http://127.0.0.1:{port}/bootstrap/mint", data=b"", method="POST",
                                  headers={"X-OpenDPD-Launcher": lock["launcher_secret"]})
    with urllib.request.urlopen(mint, timeout=5) as response:
        token = json.loads(response.read())["token"]
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    base = f"http://127.0.0.1:{port}"
    headers = {"Content-Type": "application/json"}

    def call(method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(base + path, data=data, method=method, headers=headers)
        with opener.open(req, timeout=30) as r:
            return r.status, json.loads(r.read() or b"null")

    status, session = call("POST", "/api/v1/session/bootstrap", {"token": token})
    assert status == 200, session
    headers["X-OpenDPD-CSRF"] = session["csrf_token"]
    status, _ = call("POST", "/api/v1/datasets/import-builtin", {"name": "DPA_200MHz"})
    assert status == 201
    status, recipes = call("GET", "/api/v1/recipes")
    assert status == 200 and any(r["recipe_id"] == "pa-gru-smoke-v1" for r in recipes), recipes
    from opendpd.services.recipes import instantiate          # same contract version as the packaged service
    cfg = json.loads(instantiate("pa-gru-smoke-v1", "dpa-200mhz").model_dump_json())
    cfg["training"]["epochs"] = 2
    status, run = call("POST", "/api/v1/runs", {"config": cfg, "name": "packaged smoke"})
    assert status == 201, run
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        status, run = call("GET", f"/api/v1/runs/{run['run_id']}")
        if run["status"] in ("succeeded", "failed", "cancelled", "interrupted"):
            break
        time.sleep(0.5)
    assert run["status"] == "succeeded", run.get("error")
    status, result = call("GET", f"/api/v1/results/{run['run_id']}")
    assert status == 200 and result["metrics"], result
    status, export = call("POST", "/api/v1/exports", {"run_id": run["run_id"], "kind": "share"})
    assert status == 201, export
    req = urllib.request.Request(base + export["download_url"], headers=headers)
    with opener.open(req, timeout=30) as r:
        assert r.status == 200 and r.headers["Content-Type"] == "application/zip"
        assert len(r.read()) == export["size_bytes"]
    with urllib.request.urlopen(f"{base}/healthz", timeout=5) as r:
        assert json.loads(r.read()) == {"status": "ok"}
