"""Headless end-to-end runs through the experiments service (L1 integration).

Covers plan S02 acceptance: sequential runs do not leak configuration, the new
path never touches sys.argv, GUI/CLI/API share one resolver and one executor,
and the numbers equal what the legacy ``python main.py`` produces for the same
resolved configuration.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from opendpd.cli import studio_main
from opendpd.schemas import ArtifactKind, ExperimentConfig, PAReference, RunStatus, TaskType
from opendpd.services.config import ConfigError
from opendpd.services.experiments import (
    bind_references,
    create_run,
    execute_run,
    lineage,
    load_artifacts,
    load_resolved,
    load_result,
    load_run,
    validate_experiment,
)
from opendpd.services.legacy_adapter import build_namespace, legacy_cli_tokens
from opendpd.services.recipes import instantiate, run_dpd_config
from opendpd.services.workspace import Conflict, Workspace

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET = "DPA_200MHz"


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    ws = Workspace.create(tmp_path_factory.mktemp("ws"))
    ws.register_builtin_dataset(DATASET)
    return ws


def pa_config():
    config = instantiate("pa-gru-smoke-v1", "dpa-200mhz")
    config.evaluation.profile_id = "legacy-opendpd-v1"  # The PA fixture checks historical trainer equivalence.
    config.training.epochs = 3  # Fixed regression budget, independent of UI presets.
    # The in-process worker can inherit the Arena runner's thread pool.
    # Pin both trainers to the same reduction order on every host.
    config.execution.num_threads = 2
    return config


def rescoring_config(pa_run):
    """An evaluate_pa run: the executor's whole path without a training step."""
    config = pa_config()
    return ExperimentConfig(task=TaskType.evaluate_pa, dataset=config.dataset, model=config.model, evaluation=config.evaluation,
                            pa_reference=PAReference(run_id=pa_run.run_id))


@pytest.fixture(scope="module")
def pa_run(workspace):
    argv_before = list(sys.argv)
    record = create_run(workspace, pa_config(), idempotency_key="pa-smoke")
    record = execute_run(workspace, record.run_id)
    assert sys.argv == argv_before, "the explicit-config path must not touch sys.argv"
    assert record.status == RunStatus.succeeded, record.error
    return record


def test_pa_run_produces_verified_artifacts_and_result(workspace, pa_run):
    run_dir = workspace.run_dir(pa_run.run_id)
    for name in ("config.user.json", "config.resolved.json", "provenance.json", "run.json",
                 "artifacts.json", "result.json"):
        assert (run_dir / name).exists(), name
    manifest = load_artifacts(workspace, pa_run.run_id)
    assert manifest.complete
    ckpt = manifest.by_kind(ArtifactKind.checkpoint)[0]
    assert (run_dir / ckpt.file.path).exists() and ckpt.file.sha256
    assert ckpt.file.path.startswith("save/dpa-200mhz/train_pa/PA_S_0_M_GRU_H_23_F_50_P_")
    result = load_result(workspace, pa_run.run_id)
    assert result.evidence_type.value == "pa_modeling" and result.source == "opendpd-studio"
    assert result.metric("NMSE").value < 0 and result.metric("ACLR_AVG").value < 0
    assert result.models[0].weights_sha256 == ckpt.file.sha256
    assert any("smoke" in lim for lim in result.limitations)
    assert pa_run.progress_epoch == 3 and pa_run.worker is not None
    provenance = json.loads((run_dir / "provenance.json").read_text())
    assert provenance["legacy_equivalent_command"].startswith("python main.py")


def test_result_metrics_come_from_the_registry_and_agree_with_the_training_log(workspace, pa_run, capsys):
    """The stored result re-scores the best checkpoint; under the legacy profile that reproduces the
    trainer's own TEST_* numbers, and every registered profile is stored next to it (S08)."""
    import csv
    from opendpd.core.metric_profiles import PROFILES
    from opendpd.services.evaluation import available_profiles, evaluate_run

    run_dir = workspace.run_dir(pa_run.run_id)
    manifest = load_artifacts(workspace, pa_run.run_id)
    with open(run_dir / manifest.by_kind(ArtifactKind.log_best)[0].file.path, newline="") as f:
        best = list(csv.DictReader(f))[-1]
    result = load_result(workspace, pa_run.run_id)
    assert result.metric_profile_id == "legacy-opendpd-v1"
    for name in ("NMSE", "EVM", "ACLR_L", "ACLR_R", "ACLR_AVG"):
        assert result.metric(name).value == pytest.approx(float(best[f"TEST_{name}"]), abs=1e-4), name
    assert result.valid_sample_range == (0, 7680) and result.n_segments == 3 and result.dataset.n_samples == 7680
    # the checkpoint is the best *validation* epoch of the protocol metric, never chosen on the test split
    with open(run_dir / manifest.by_kind(ArtifactKind.log_history)[0].file.path, newline="") as f:
        history = list(csv.DictReader(f))
    assert result.selected_epoch == int(min(history, key=lambda row: float(row["VAL_NMSE"]))["EPOCH"])

    # every registered profile is stored; the waveform profile (S15) has no binding on the built-in data and says so
    assert available_profiles(workspace, pa_run.run_id) == ["legacy-opendpd-v1", "general-spectral-v1", "ofdm-lte20-evm-auto-v2", "ofdm-lte20-evm-v1", "ofdm-lte20-evm-v2", "opendpd-spectral-v2"]
    pending = load_result(workspace, pa_run.run_id, "ofdm-lte20-evm-v1")
    assert {m.status.value for m in pending.metrics} == {"missing_reference"}
    assert any("pending cross-validation" in lim for lim in pending.limitations)
    general = load_result(workspace, pa_run.run_id, "general-spectral-v1")
    assert general.metric_profile_id == "general-spectral-v1" and general.result_id != result.result_id
    assert {m.name for m in general.metrics} == {"NMSE", "IBE", "ACPR_L", "ACPR_R"}
    assert all(m.status.value == "ok" for m in general.metrics), [m.reason for m in general.metrics]
    # pooled NMSE and the legacy mean-of-segment-dB NMSE are different numbers by design
    assert general.metric("NMSE").value != result.metric("NMSE").value
    assert set(PROFILES) == {"opendpd-spectral-v2", "legacy-opendpd-v1", "general-spectral-v1", "ofdm-lte20-evm-v1",
                             "ofdm-lte20-evm-v2", "ofdm-lte20-evm-auto-v2"}
    # New validated profiles must still refuse a capture without a waveform binding.
    for profile_id in ("ofdm-lte20-evm-v2", "ofdm-lte20-evm-auto-v2"):
        unbound = load_result(workspace, pa_run.run_id, profile_id)
        assert {m.status.value for m in unbound.metrics} == {"missing_reference"}
        assert unbound.metric_profile_id == profile_id

    # re-evaluation from the checkpoint is deterministic on CPU and available from the CLI
    again = evaluate_run(workspace, pa_run.run_id, "general-spectral-v1")
    assert again.metric("NMSE").value == pytest.approx(general.metric("NMSE").value, abs=1e-9)
    capsys.readouterr()
    assert studio_main(["evaluate", pa_run.run_id, "--workspace", str(workspace.root), "--profile", "legacy-opendpd-v1",
                        "--json"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["metric_profile_id"] == "legacy-opendpd-v1"
    assert printed["metrics"][0]["value"] == pytest.approx(result.metric("NMSE").value, abs=1e-9)
    assert studio_main(["profiles"]) == 0
    out = capsys.readouterr().out
    assert "legacy-opendpd-v1 v1 (frozen)" in out and "general-spectral-v1 v1" in out and "ACPR_L" in out


def test_a_run_is_usable_on_a_machine_without_its_accelerator(workspace, pa_run, monkeypatch, capsys):
    """Weights trained on CUDA / MPS are scored and loaded on the CPU elsewhere, and the result names the CPU."""
    import torch
    from opendpd.services import capabilities
    from opendpd.services.evaluation import trained_model

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(capabilities, "_device_cache", {"cuda": {"detected": False, "count": 0}, "mps": {"detected": False}})
    path = workspace.run_dir(pa_run.run_id) / "config.resolved.json"
    original = path.read_text()
    moved = json.loads(original)
    moved["execution"].update(device="cuda", device_index=1)
    path.write_text(json.dumps(moved))
    try:
        core = trained_model(workspace, pa_run.run_id).evaluated
        assert {p.device.type for p in core.parameters()} == {"cpu"}
        capsys.readouterr()
        assert studio_main(["evaluate", pa_run.run_id, "--workspace", str(workspace.root), "--profile", "legacy-opendpd-v1", "--json"]) == 0
    finally:
        path.write_text(original)
    scored = json.loads(capsys.readouterr().out)
    assert scored["device"] == "cpu" and any("re-scored on cpu" in lim and "cuda:1" in lim for lim in scored["limitations"])
    stored = load_result(workspace, pa_run.run_id)
    assert {m["name"]: m["value"] for m in scored["metrics"]} == pytest.approx({m.name: m.value for m in stored.metrics}, abs=1e-9)
    assert not any("re-scored" in lim for lim in stored.limitations)


def test_thread_budget_is_applied_by_the_executor(workspace):
    """``execution.num_threads`` is not decoration: the executor hands it to torch before training,
    on every launch path (CLI, API and the GUI worker all call ``execute_run``)."""
    import torch

    before = torch.get_num_threads()
    budget = 2 if before != 2 else 1
    config = instantiate("pa-gru-smoke-v1", "dpa-200mhz")
    config = config.model_copy(update={"training": config.training.model_copy(update={"epochs": 1}),
                                       "execution": config.execution.model_copy(update={"num_threads": budget})})
    try:
        record = execute_run(workspace, create_run(workspace, config, idempotency_key="thread-budget").run_id)
        assert record.status == RunStatus.succeeded, record.error
        assert torch.get_num_threads() == budget
        assert load_resolved(workspace, record.run_id).execution.num_threads == budget
    finally:
        torch.set_num_threads(before)


def test_idempotency_key_returns_existing_run_for_the_same_configuration_only(workspace, pa_run, tmp_path, capsys):
    relabelled = pa_config().model_copy(update={"name": "another label", "notes": "why"})
    for config in (pa_config(), relabelled):
        assert create_run(workspace, config, idempotency_key="pa-smoke").run_id == pa_run.run_id
    changed = pa_config()
    changed.training.seed = 5
    before = workspace.list_run_ids()
    with pytest.raises(Conflict, match=f"already used by run {pa_run.run_id}"):
        create_run(workspace, changed, idempotency_key="pa-smoke")
    path = tmp_path / "changed.json"
    path.write_text(changed.model_dump_json())
    capsys.readouterr()
    assert studio_main(["run", "--config", str(path), "--workspace", str(workspace.root), "--idempotency-key", "pa-smoke"]) == 2
    out = capsys.readouterr()
    assert "different configuration" in out.err and "NMSE" not in out.out
    assert workspace.list_run_ids() == before


def test_sequential_runs_do_not_leak_configuration(workspace, pa_run):
    """A second experiment with different parameters must not inherit anything."""
    cfg = instantiate("pa-gru-smoke-v1", "dpa-200mhz")
    cfg = cfg.model_copy(update={"model": cfg.model.model_copy(update={"parameters": {"hidden_size": 8}})})
    second = execute_run(workspace, create_run(workspace, cfg).run_id)
    assert second.status == RunStatus.succeeded
    first_cfg, second_cfg = load_resolved(workspace, pa_run.run_id), load_resolved(workspace, second.run_id)
    assert first_cfg.model.parameters["hidden_size"] == 23
    assert second_cfg.model.parameters["hidden_size"] == 8
    assert first_cfg.resolution.config_sha256 != second_cfg.resolution.config_sha256
    first_ckpt = load_artifacts(workspace, pa_run.run_id).by_kind(ArtifactKind.checkpoint)[0]
    second_ckpt = load_artifacts(workspace, second.run_id).by_kind(ArtifactKind.checkpoint)[0]
    assert "_H_23_" in first_ckpt.file.path and "_H_8_" in second_ckpt.file.path
    assert (workspace.run_dir(pa_run.run_id) / first_ckpt.file.path).exists()


def test_matches_legacy_cli_numerically(workspace, pa_run, tmp_path):
    """Same resolved config through `python main.py` must give the same log row."""
    resolved = load_resolved(workspace, pa_run.run_id)
    ns = build_namespace(resolved, dataset_dir=workspace.dataset_raw_dir("dpa-200mhz"), dataset_name="dpa-200mhz")
    cmd = [sys.executable, str(REPO_ROOT / "main.py"), *legacy_cli_tokens(ns)]
    threads = str(resolved.execution.num_threads)
    env = dict(os.environ, MPLBACKEND="Agg", TQDM_DISABLE="1", KMP_DUPLICATE_LIB_OK="TRUE",
               OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads)
    proc = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    import pandas as pd
    legacy = pd.read_csv(next((tmp_path / "log").rglob("best/*.csv"))).iloc[-1]
    studio = load_result(workspace, pa_run.run_id)
    for name in ("NMSE", "EVM", "ACLR_AVG"):
        assert studio.metric(name).value == pytest.approx(float(legacy[f"TEST_{name}"]), abs=1e-6)


@pytest.fixture(scope="module")
def dpd_run(workspace, pa_run):
    cfg = instantiate("dpd-gru-smoke-v1", "dpa-200mhz", pa_run_id=pa_run.run_id)
    cfg.training.epochs = 3  # Keep the regression's original numerical fixture.
    record = execute_run(workspace, create_run(workspace, cfg).run_id)
    assert record.status == RunStatus.succeeded, record.error
    return record


def test_dpd_run_binds_pa_surrogate(workspace, pa_run, dpd_run):
    resolved = load_resolved(workspace, dpd_run.run_id)
    pa_ckpt = load_artifacts(workspace, pa_run.run_id).by_kind(ArtifactKind.checkpoint)[0]
    assert resolved.pa_reference.run_id == pa_run.run_id
    assert resolved.pa_reference.checkpoint_sha256 == pa_ckpt.file.sha256
    assert resolved.pa_reference.model.key == "gru" and resolved.pa_reference.model.parameters["hidden_size"] == 23
    assert resolved.evaluation.checkpoint_selection_metric == "ACLR_AVG"
    result = load_result(workspace, dpd_run.run_id)
    assert result.evidence_type.value == "dpd_surrogate"
    assert {m.role for m in result.models} == {"pa", "dpd"}
    assert result.reference.kind == "linear_gain_target" and result.reference.gain_value > 0
    assert any("surrogate" in lim for lim in result.limitations)


def test_dpd_rejects_incompatible_pa(workspace, pa_run):
    """Without a compatible surrogate a DPD recipe cannot start, and the issue names the remedy."""
    cfg = instantiate("dpd-gru-smoke-v1", "dpa-200mhz", pa_run_id=pa_run.run_id, seed=1)
    with pytest.raises(ConfigError) as info:
        bind_references(workspace, cfg)
    issue = info.value.issues[0]
    assert "seed" in issue.message and "training.seed=0" in issue.hint and "frame_length=50" in issue.hint
    with pytest.raises(ConfigError) as info:
        bind_references(workspace, instantiate("dpd-gru-smoke-v1", "dpa-200mhz", pa_run_id="run-does-not-exist"))
    issue = info.value.issues[0]
    assert issue.field == "pa_reference.run_id" and "train a PA model" in issue.hint


def test_fixed_surrogate_allows_dpd_seed_sweep_with_the_exact_same_pa_checkpoint(workspace, pa_run):
    cfg = instantiate("dpd-gru-smoke-v1", "dpa-200mhz", pa_run_id=pa_run.run_id, seed=1)
    cfg.pa_reference.seed_policy = "fixed_surrogate"
    cfg.training.epochs = 1
    run = execute_run(workspace, create_run(workspace, cfg).run_id)
    assert run.status == RunStatus.succeeded, run.error
    resolved = load_resolved(workspace, run.run_id)
    assert resolved.training.seed == 1 and load_resolved(workspace, pa_run.run_id).training.seed == 0
    assert resolved.pa_reference.seed_policy == "fixed_surrogate"
    pa_hash = load_artifacts(workspace, pa_run.run_id).by_kind(ArtifactKind.checkpoint)[0].file.sha256
    assert resolved.pa_reference.checkpoint_sha256 == pa_hash
    assert next(m for m in load_result(workspace, run.run_id).models if m.role == "pa").weights_sha256 == pa_hash
    from opendpd.schemas.experiment import PAReference
    assert "seed_policy" not in PAReference(run_id=pa_run.run_id).model_dump(mode="json")


@pytest.fixture(scope="module")
def apply_run(workspace, dpd_run):
    """run_dpd through the DPD's own training surrogate."""
    record = execute_run(workspace, create_run(workspace, run_dpd_config("dpa-200mhz", dpd_run.run_id)).run_id)
    assert record.status == RunStatus.succeeded, record.error
    return record


def test_budgeted_dpd_can_be_tested_on_the_full_test_split(workspace, pa_run):
    """A training-only budget must not prevent validation or truncate DPD testing."""
    import numpy as np
    import pandas as pd

    config = instantiate("dpd-gru-smoke-v1", "dpa-200mhz", pa_run_id=pa_run.run_id)
    config.training.epochs = 1
    config.training.train_samples = 4096
    trained = execute_run(workspace, create_run(workspace, config).run_id)
    assert trained.status == RunStatus.succeeded, trained.error

    testing = run_dpd_config("dpa-200mhz", trained.run_id)
    # Testing must recover the checkpoint settings, even from different UI defaults.
    testing.training.seed = 17
    testing.training.frame_length = 10
    report = validate_experiment(workspace, testing.model_dump(mode="json"))
    assert report.ok, report.errors
    applied = execute_run(workspace, create_run(workspace, testing).run_id)
    assert applied.status == RunStatus.succeeded, applied.error
    training_settings = load_resolved(workspace, trained.run_id).training
    testing_settings = load_resolved(workspace, applied.run_id).training
    assert training_settings.train_samples == 4096
    assert testing_settings.train_samples is None
    assert testing_settings.model_dump(exclude={"train_samples"}) == training_settings.model_dump(exclude={"train_samples"})

    artifact = load_artifacts(workspace, applied.run_id).by_kind(ArtifactKind.dpd_output)[0]
    frame = pd.read_csv(workspace.run_dir(applied.run_id) / artifact.file.path)
    x_test, expected = _single_pass_u(workspace, trained)
    assert len(frame) == len(x_test) > training_settings.train_samples
    np.testing.assert_array_equal(frame[["I", "Q"]].to_numpy(dtype=np.float32), x_test.astype(np.float32))
    np.testing.assert_allclose(frame[["I_dpd", "Q_dpd"]].to_numpy(dtype=np.float32), expected.astype(np.float32),
                               rtol=0, atol=1e-6)


def _single_pass_u(workspace, dpd_run):
    """u = DPD(x) over the whole test split in one pass, rebuilt independently of the services."""
    import torch
    import models as model
    from modules.data_collector import load_dataset

    resolved = load_resolved(workspace, dpd_run.run_id)
    params = resolved.model.parameters
    ckpt = load_artifacts(workspace, dpd_run.run_id).by_kind(ArtifactKind.checkpoint)[0]
    net = model.CoreModel(input_size=2, hidden_size=int(params["hidden_size"]), num_layers=int(params["num_layers"]),
                          backbone_type="gru")
    net.load_state_dict(torch.load(workspace.run_dir(dpd_run.run_id) / ckpt.file.path, map_location="cpu", weights_only=True))
    x_test = load_dataset(dataset_path=str(workspace.dataset_version_dir("dpa-200mhz", "raw-v1")))[4]
    with torch.no_grad():
        u = net.eval()(torch.Tensor(x_test).unsqueeze(0)).squeeze(0).numpy()
    return x_test, u


def test_run_dpd_exports_predistorted_input(workspace, dpd_run, apply_run):
    """The exported array reloads with the same order, dtype, amplitude and metadata, and is labelled as a PA input."""
    import json
    import numpy as np
    import pandas as pd

    manifest = load_artifacts(workspace, apply_run.run_id)
    out = manifest.by_kind(ArtifactKind.dpd_output)
    assert out and "PA *input*" in out[0].description
    csv_path = workspace.run_dir(apply_run.run_id) / out[0].file.path
    assert csv_path.read_text().splitlines()[0] == "I,Q,I_dpd,Q_dpd"
    meta_artifact = next(a for a in manifest.artifacts if a.artifact_id == "dpd-output-meta")
    meta = json.loads((workspace.run_dir(apply_run.run_id) / meta_artifact.file.path).read_text())
    assert meta["signal_role"] == "pa_input_predistorted" and "not a PA output" in meta["statement"]
    assert meta["dtype"] == "float32" and meta["dpd"]["run_id"] == dpd_run.run_id
    resolved = load_resolved(workspace, apply_run.run_id)
    assert meta["dpd"]["checkpoint_sha256"] == resolved.dpd_reference.checkpoint_sha256
    assert meta["pa_surrogate"]["checkpoint_sha256"] == resolved.pa_reference.checkpoint_sha256
    assert meta["physical_calibration"] is False and meta["amplitude_units"] == "normalized"

    frame = pd.read_csv(csv_path)
    x_test, u = _single_pass_u(workspace, dpd_run)
    assert len(frame) == meta["n_samples"] == len(x_test)
    np.testing.assert_array_equal(frame[["I", "Q"]].to_numpy(dtype=np.float32), x_test.astype(np.float32))
    np.testing.assert_allclose(frame[["I_dpd", "Q_dpd"]].to_numpy(dtype=np.float32), u.astype(np.float32),
                               rtol=0, atol=1e-6)
    assert meta["peak_abs_u"] == pytest.approx(float(np.max(np.hypot(u[:, 0], u[:, 1]))), rel=1e-5)

    result = load_result(workspace, apply_run.run_id)
    assert result.evidence_type.value == "dpd_surrogate"
    stages = {s.symbol: s for s in result.signal_chain}
    assert list(stages) == ["x", "u", "y"]
    assert stages["u"].artifact_id == "dpd-output" and "PA input" in stages["u"].role
    assert stages["y"].simulated and "simulated" in stages["y"].source
    assert stages["u"].peak_abs == pytest.approx(meta["peak_abs_u"], rel=1e-5)
    assert result.reference.gain_value == pytest.approx(meta["reference_gain"])
    assert result.scaling.reference_gain == result.reference.gain_value and not result.scaling.physical_calibration
    assert any("no physical calibration" in lim for lim in result.limitations)


def test_apply_through_the_training_surrogate_reproduces_the_dpd_result(workspace, dpd_run, apply_run):
    """Same DPD weights, same surrogate, same reference: the metrics agree; baselines share the reference."""
    trained = load_result(workspace, dpd_run.run_id)
    applied = load_result(workspace, apply_run.run_id)
    assert {m.role: m.weights_sha256 for m in applied.models} == {m.role: m.weights_sha256 for m in trained.models}
    assert applied.reference.gain_value == pytest.approx(trained.reference.gain_value)
    for m in trained.metrics:
        assert applied.metric(m.name).value == pytest.approx(m.value, abs=1e-3), m.name
    for result in (trained, applied):
        kinds = [b.kind for b in result.baselines]
        assert kinds == ["surrogate_without_dpd", "measured_without_dpd"]
        for baseline in result.baselines:
            assert [m.name for m in baseline.metrics] == [m.name for m in result.metrics]
            assert baseline.metrics[0].status.value == "ok"
            assert "same linear target" in baseline.description
        assert 0 <= result.surrogate_coverage.fraction_above_fitted_peak <= 1
        assert "does not prove the surrogate accurate" in result.surrogate_coverage.note
    # the DPD's own result and the applied one agree on the baselines too (same x, same surrogate)
    for kind in ("surrogate_without_dpd", "measured_without_dpd"):
        a = next(b for b in trained.baselines if b.kind == kind).metrics
        b = next(b for b in applied.baselines if b.kind == kind).metrics
        assert [m.value for m in a] == pytest.approx([m.value for m in b], abs=1e-3)


def test_dpd_results_state_the_output_power_change(workspace, pa_run, dpd_run, apply_run, monkeypatch, capsys):
    """A lower output power improves ACLR by itself: the result says how far it moved with the DPD."""
    import numpy as np
    from opendpd.services import measurements
    from opendpd.services.evaluation import evaluate_run, predict_test_split
    from opendpd.services.reports import report_html, report_markdown

    result = load_result(workspace, dpd_run.run_id)
    p = predict_test_split(workspace, dpd_run.run_id, load_resolved(workspace, dpd_run.run_id), load_artifacts(workspace, dpd_run.run_id))
    with_dpd, without = (np.asarray(a, dtype=np.float64).reshape(-1, 2)[:p.n_valid] for a in (p.prediction, p.surrogate_without_dpd))
    change = result.output_power_change_db
    assert change == pytest.approx(10 * np.log10(np.sum(with_dpd ** 2) / np.sum(without ** 2)), abs=1e-4)
    assert load_result(workspace, apply_run.run_id).output_power_change_db == pytest.approx(change, abs=1e-3)
    assert load_result(workspace, pa_run.run_id).output_power_change_db is None

    figure = f"utput RMS power with DPD relative to the same PA surrogate without DPD: {change:+.2f} dB"
    sentence = f"output RMS power with DPD is {change:+.2f} dB relative to the same PA surrogate without DPD; part of any improvement"
    # a tolerance just below or just above the change decides whether the drop is worth the sentence
    for tolerance, said in ((-change - 0.01, True), (-change + 0.01, False)):
        monkeypatch.setattr(measurements, "LEVEL_TOLERANCE_DB", tolerance)
        again = evaluate_run(workspace, dpd_run.run_id, "legacy-opendpd-v1")
        assert any(lim.startswith(sentence) for lim in again.limitations) is said
        capsys.readouterr()
        assert studio_main(["evaluate", dpd_run.run_id, "--workspace", str(workspace.root), "--profile", "legacy-opendpd-v1"]) == 0
        printed = capsys.readouterr().out
        assert figure in printed and (sentence in printed) is said
        metrics = report_markdown(workspace, dpd_run.run_id).split("## Metrics")[1].split("## ")[0]
        assert figure in metrics and (sentence in metrics) is said
        html = report_html(workspace, dpd_run.run_id, language="zh").split("<h2>")[2]      # facts, metrics, ...
        assert f"不使用 DPD 时：{change:+.2f} dB" in html and ("功率回退" in html) is said


def test_swapping_the_surrogate_yields_a_separate_result(workspace, pa_run, dpd_run, apply_run):
    from opendpd.schemas import ModelSpec
    from opendpd.services.experiments import lineage

    cfg = instantiate("pa-gru-smoke-v1", "dpa-200mhz", name="second surrogate")
    cfg = cfg.model_copy(update={"model": ModelSpec(key="gru", parameters={"hidden_size": 16, "num_layers": 1})})
    pa2 = execute_run(workspace, create_run(workspace, cfg, idempotency_key="pa-smoke-16").run_id)
    assert pa2.status == RunStatus.succeeded, pa2.error
    before = (workspace.run_dir(dpd_run.run_id) / "result.json").read_bytes()

    swapped = execute_run(workspace, create_run(workspace, run_dpd_config("dpa-200mhz", dpd_run.run_id, pa_run_id=pa2.run_id)).run_id)
    assert swapped.status == RunStatus.succeeded, swapped.error
    result = load_result(workspace, swapped.run_id)
    original = load_result(workspace, apply_run.run_id)
    pa_of = lambda r: next(m for m in r.models if m.role == "pa")  # noqa: E731
    assert pa_of(result).run_id == pa2.run_id and pa_of(original).run_id == pa_run.run_id
    assert pa_of(result).weights_sha256 != pa_of(original).weights_sha256
    assert result.metric_profile_id == original.metric_profile_id
    assert result.result_id != original.result_id
    assert (workspace.run_dir(dpd_run.run_id) / "result.json").read_bytes() == before, "old results are never overwritten"
    assert load_result(workspace, apply_run.run_id) == original

    graph = lineage(workspace, dpd_run.run_id)
    assert [(l.run_id, l.relation.value) for l in graph.parents] == [(pa_run.run_id, "pa_surrogate")]
    children = {(l.run_id, l.relation.value) for l in graph.children}
    assert (apply_run.run_id, "dpd_model") in children and (swapped.run_id, "dpd_model") in children
    graph = lineage(workspace, swapped.run_id)
    assert {(l.run_id, l.relation.value) for l in graph.parents} == {(dpd_run.run_id, "dpd_model"), (pa2.run_id, "pa_surrogate")}
    assert next(l for l in graph.parents if l.relation.value == "pa_surrogate").checkpoint_sha256 == pa_of(result).weights_sha256
    with pytest.raises(ConfigError) as info:
        bind_references(workspace, run_dpd_config("dpa-200mhz", dpd_run.run_id, pa_run_id="run-does-not-exist"))
    assert info.value.issues[0].field == "pa_reference.run_id"


def test_plots_history_and_comparison_are_bound_to_the_results(workspace, pa_run, dpd_run, apply_run):
    """S11: derived plot data is written by the worker, history is read from the log, comparison names protocol gaps."""
    import json
    from opendpd.services.evaluation import compare_results, comparison_csv
    from opendpd.services.experiments import training_history

    manifest = load_artifacts(workspace, dpd_run.run_id)
    plots = {a.artifact_id: a for a in manifest.by_kind(ArtifactKind.plot)}
    assert set(plots) == {"plot-spectrum", "plot-time", "plot-amam", "plot-error_distribution"} and all(a.file.sha256 for a in plots.values())
    spectrum = json.loads((workspace.run_dir(dpd_run.run_id) / plots["plot-spectrum"].file.path).read_text())
    assert spectrum["version"] == "plots-v1" and spectrum["axis"] == "hz" and spectrum["nperseg"] == 2560
    roles = {t["name"]: t["role"] for t in spectrum["traces"]}
    assert roles["with DPD: PA_surrogate(u)"] == "primary" and roles["linear target gain*x"] == "reference"
    assert roles["u = DPD(x)"] == "predistorted" and roles["measured PA without DPD"] == "baseline"
    assert all(len(t["psd_db"]) == len(spectrum["frequency"]) for t in spectrum["traces"])
    am = json.loads((workspace.run_dir(dpd_run.run_id) / plots["plot-amam"].file.path).read_text())
    assert am["n_points"] <= 4000 and {t["name"] for t in am["traces"]} >= {"with DPD: PA_surrogate(u)", "measured PA without DPD"}
    assert {a.artifact_id for a in manifest.by_kind(ArtifactKind.result)} >= {"result", "result-legacy-opendpd-v1"}
    pa_plots = {a.artifact_id for a in load_artifacts(workspace, pa_run.run_id).by_kind(ArtifactKind.plot)}
    assert pa_plots == {"plot-spectrum", "plot-time", "plot-amam", "plot-error_distribution"}

    history = training_history(workspace, pa_run.run_id)
    assert [(h.epoch, h.split) for h in history] == [(0, "val"), (0, "test"), (1, "val"), (1, "test"), (2, "val"), (2, "test")]
    assert set(history[0].values) == {"NMSE", "EVM", "ACLR_L", "ACLR_R", "ACLR_AVG"} and history[0].train_loss is not None
    with pytest.raises(Exception, match="no training history"):
        training_history(workspace, apply_run.run_id)

    report = compare_results(workspace, [dpd_run.run_id, apply_run.run_id])
    assert report.comparable and report.pairs[0].incompatibilities == []
    mixed = compare_results(workspace, [pa_run.run_id, dpd_run.run_id])
    assert not mixed.comparable
    reasons = mixed.pairs[0].incompatibilities
    assert any(r.startswith("evidence type: pa_modeling vs dpd_surrogate") for r in reasons)
    assert any(r.startswith("reference kind:") for r in reasons)
    csv_text = comparison_csv(mixed)
    lines = csv_text.splitlines()
    assert lines[0] == f"field,{pa_run.run_id},{dpd_run.run_id}" and lines[2].startswith("evidence_type,pa_modeling,dpd_surrogate")
    assert any(line.startswith("NMSE,") for line in lines) and any(line.startswith("incompatible ") for line in lines)
    with pytest.raises(Exception, match="no stored result"):
        compare_results(workspace, [pa_run.run_id, "run-does-not-exist"])


def test_apply_cli(workspace, dpd_run, capsys):
    capsys.readouterr()
    rc = studio_main(["apply", dpd_run.run_id, "--workspace", str(workspace.root), "--json"])
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert rc == 0 and payload["run"]["status"] == "succeeded"
    assert payload["result"]["evidence_type"] == "dpd_surrogate"
    assert any(a["kind"] == "dpd_output" for a in payload["artifacts"]["artifacts"])
    rc = studio_main(["apply", dpd_run.run_id, "--workspace", str(workspace.root), "--pa", "run-does-not-exist"])
    assert rc == 2 and "pa_reference.run_id" in capsys.readouterr().err


def test_failed_run_records_error_not_ghost_state(workspace, pa_run):
    """Deleting the PA checkpoint after binding must fail the DPD run explicitly."""
    cfg = instantiate("dpd-gru-smoke-v1", "dpa-200mhz", pa_run_id=pa_run.run_id)
    record = create_run(workspace, cfg)
    ckpt = load_artifacts(workspace, pa_run.run_id).by_kind(ArtifactKind.checkpoint)[0]
    path = workspace.run_dir(pa_run.run_id) / ckpt.file.path
    backup = path.read_bytes()
    path.unlink()
    try:
        record = execute_run(workspace, record.run_id)
    finally:
        path.write_bytes(backup)
    assert record.status == RunStatus.failed
    assert record.error.code == "input_missing" and record.finished_at is not None
    assert load_run(workspace, record.run_id).status == RunStatus.failed


def test_cli_run_and_validate(workspace, tmp_path, capsys):
    cfg = instantiate("pa-gru-smoke-v1", "dpa-200mhz")
    cfg_path = tmp_path / "exp.json"
    cfg_path.write_text(cfg.model_dump_json())
    assert studio_main(["validate", "--config", str(cfg_path)]) == 0
    assert "ok: resolved config sha256" in capsys.readouterr().out
    code = studio_main(["run", "--config", str(cfg_path), "--workspace", str(workspace.root),
                        "--idempotency-key", "cli-pa-smoke"])
    out = capsys.readouterr().out
    assert code == 0 and "succeeded" in out and "NMSE" in out and "smoke" in out
    # unknown model through the CLI: structured error, exit 2, nothing executed
    bad = json.loads(cfg_path.read_text()); bad["model"]["key"] = "transformer"
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    assert studio_main(["run", "--config", str(tmp_path / "bad.json"), "--workspace", str(workspace.root)]) == 2
    err = capsys.readouterr().err
    assert "model.key" in err and "unknown model" in err


@pytest.mark.parametrize("stage", ["opendpd.services.experiments.build_namespace", "opendpd.services.live.LiveMonitor.stage",
                                   "opendpd.services.experiments.collect_artifacts", "opendpd.services.evaluation.predict_test_split",
                                   "opendpd.services.evaluation.write_plots"])
def test_ctrl_c_ends_the_run_at_every_stage(workspace, pa_run, tmp_path, monkeypatch, capsys, stage):
    """Ctrl+C during start-up or evaluation used to leave a run that looked queued or running forever."""
    def interrupted(*_, **__):
        raise KeyboardInterrupt

    config = rescoring_config(pa_run)
    path = tmp_path / "exp.json"
    path.write_text(config.model_dump_json())
    before = set(workspace.list_run_ids())
    monkeypatch.setattr(stage, interrupted)
    try:
        assert studio_main(["run", "--config", str(path), "--workspace", str(workspace.root), "--json"]) == 130
    except KeyboardInterrupt:                              # would stop pytest itself
        left = (set(workspace.list_run_ids()) - before).pop()
        pytest.fail(f"the run was left {load_run(workspace, left).status.value}")
    run = json.loads(capsys.readouterr().out)["run"]
    assert set(workspace.list_run_ids()) - before == {run["run_id"]}
    record = load_run(workspace, run["run_id"])
    assert record.status == RunStatus.cancelled and record.finished_at and "interrupted by the user" in record.status_reason


def test_an_interrupted_stream_command_exits_like_the_other_run_commands(workspace, pa_run, monkeypatch, capsys):
    def interrupted(*_, **__):
        raise KeyboardInterrupt

    monkeypatch.setattr("opendpd.services.evaluation.predict_test_split", interrupted)
    assert studio_main(["stream", pa_run.run_id, "--workspace", str(workspace.root), "--json"]) == 130
    assert json.loads(capsys.readouterr().out)["run"]["status"] == "cancelled"


def test_ctrl_c_reports_both_transitions_and_never_changes_a_finished_run(workspace, pa_run, monkeypatch):
    config = rescoring_config(pa_run)
    seen = []

    def emit(kind, payload, stop_at="succeeded"):
        if kind.value == "status":
            seen.append((payload["from"], payload["to"]))
            if payload["to"] == stop_at:
                raise KeyboardInterrupt

    first = create_run(workspace, config)
    with pytest.raises(KeyboardInterrupt):                 # the record was already final: the interrupt is the caller's
        execute_run(workspace, first.run_id, emit=emit)
    assert load_run(workspace, first.run_id).status == RunStatus.succeeded
    seen.clear()
    second = create_run(workspace, config)
    try:
        record = execute_run(workspace, second.run_id, emit=lambda kind, payload: emit(kind, payload, "running"))
    except KeyboardInterrupt:
        pytest.fail("the interrupt left the run running")
    assert record.status == RunStatus.cancelled
    assert seen == [("queued", "running"), ("running", "cancel_requested"), ("cancel_requested", "cancelled")]


@pytest.mark.parametrize("flags", [["--device", "cpu"], ["--seed", "3"], ["--dataset", "other"], ["--recipe", "pa-gru-smoke-v1"],
                                   ["--pa-run", "run-x", "--seed", "0"]])
def test_options_a_config_file_would_override_are_refused(workspace, tmp_path, capsys, flags):
    path = tmp_path / "exp.json"
    path.write_text(instantiate("pa-gru-smoke-v1", "dpa-200mhz").model_dump_json())
    before = workspace.list_run_ids()
    for command in ("validate", "run"):
        assert studio_main([command, "--config", str(path), "--workspace", str(workspace.root), *flags]) == 2
        err = capsys.readouterr().err
        assert "cannot be combined with --config" in err and all(f in err for f in flags if f.startswith("--"))
    assert workspace.list_run_ids() == before
    assert studio_main(["validate", "--config", str(path), "--name", "label", "--workspace", str(workspace.root)]) == 0


def test_a_recipe_still_runs_on_the_cpu_by_default(workspace, capsys):
    assert studio_main(["validate", "--recipe", "pa-gru-smoke-v1", "--dataset", "dpa-200mhz", "--workspace", str(workspace.root), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["resolved"]["execution"]["device"] == "cpu"


def test_auto_takes_the_device_recommended_for_every_model_of_the_run(workspace, pa_run, monkeypatch, capsys):
    from opendpd.services import capabilities

    asked = []
    monkeypatch.setattr(capabilities, "recommended_device", lambda models: asked.append(list(models)) or "cpu")
    dataset = ["--dataset", "dpa-200mhz", "--device", "auto"]
    pa = ["validate", "--recipe", "pa-gru-smoke-v1", *dataset]
    dpd = ["validate", "--recipe", "dpd-gru-smoke-v1", "--pa-run", pa_run.run_id, *dataset]
    assert studio_main([*pa, "--json"]) == 0
    assert studio_main([*dpd, "--workspace", str(workspace.root), "--json"]) == 0
    assert asked == [["gru"], ["gru", "gru"]]
    assert studio_main(dpd) == 2 and "--workspace" in capsys.readouterr().err


def test_qat_binds_float_weights_runs_reconstructs_and_packages(workspace, pa_run, tmp_path):
    import torch
    from opendpd.schemas import ModelSpec
    from opendpd.schemas.experiment import QuantizationConfig
    from opendpd.services.evaluation import evaluate_run
    from opendpd.services.packages import export_run, import_package
    from opendpd.services.workspace import sha256_file

    config = instantiate("dpd-gru-smoke-v1", "dpa-200mhz", pa_run_id=pa_run.run_id)
    config.model = ModelSpec(key="qgru", parameters={"hidden_size": 7, "num_layers": 1})
    config.training.epochs = 1
    config.training.train_samples = 512
    floating = execute_run(workspace, create_run(workspace, config).run_id)
    assert floating.status == RunStatus.succeeded, floating.error
    source = load_artifacts(workspace, floating.run_id).by_kind(ArtifactKind.checkpoint)[0]
    config.quantization = QuantizationConfig(enabled=True, n_bits_w=8, n_bits_a=12, pretrained_run_id=floating.run_id)
    quantized = execute_run(workspace, create_run(workspace, config).run_id)
    assert quantized.status == RunStatus.succeeded, quantized.error
    resolved = load_resolved(workspace, quantized.run_id)
    assert resolved.quantization.pretrained_checkpoint_sha256 == source.file.sha256
    assert sha256_file(workspace.run_dir(quantized.run_id) / "pretrained" / "weights.pt") == source.file.sha256
    weights = load_artifacts(workspace, quantized.run_id).by_kind(ArtifactKind.checkpoint)[0]
    state = torch.load(workspace.run_dir(quantized.run_id) / weights.file.path, weights_only=True)
    assert any("rnn_cell_list" in key for key in state), "QAT must execute the converted GRU, not fall back to nn.GRU"
    assert any("quantizer" in key for key in state)
    result = load_result(workspace, quantized.run_id)
    assert any("FP32 feature extraction" in note for note in result.limitations)
    expected = {value.name: value.value for value in result.metrics}
    replayed = evaluate_run(workspace, quantized.run_id, result.metric_profile_id)
    assert {value.name: value.value for value in replayed.metrics} == pytest.approx(expected)
    assert any(parent.run_id == floating.run_id and parent.checkpoint_sha256 == source.file.sha256 for parent in lineage(workspace, quantized.run_id).parents)
    package = tmp_path / "qat.zip"
    exported = export_run(workspace, quantized.run_id, package, kind="full")
    assert any(ref.run_id == floating.run_id and ref.role == "qat_float_pretraining" for ref in exported.references)
    fresh = Workspace.create(tmp_path / "qat-imported")
    imported = import_package(fresh, package)
    assert floating.run_id in imported.imported_runs
    restored = evaluate_run(fresh, quantized.run_id, result.metric_profile_id)
    assert {value.name: value.value for value in restored.metrics} == pytest.approx(expected)


def test_cli_lists_models_datasets_and_recipes(workspace, capsys):
    assert studio_main(["models"]) == 0
    assert "tres_deltagru" in capsys.readouterr().out
    assert studio_main(["recipes"]) == 0
    assert "pa-gru-smoke-v1" in capsys.readouterr().out
    assert studio_main(["datasets", "list", "--workspace", str(workspace.root)]) == 0
    assert "dpa-200mhz" in capsys.readouterr().out


def test_cli_import_doctor_preprocess_and_train_on_a_version(tmp_path, capsys):
    """J2 headless: import my CSV -> doctor -> preprocess -> train on the new version -> result."""
    from tests.fixtures.synthetic import Impairments, write_dataset

    write_dataset(tmp_path / "src", 20000, 9, 800e6, 200e6, Impairments(delay_samples=6), fmt="csv")
    ws = ["--workspace", str(tmp_path / "ws")]
    assert studio_main(["datasets", "import", str(tmp_path / "src" / "data.csv"), "--id", "mine", "--fs", "800e6",
                        "--bandwidth", "200e6", "--n-sub-ch", "10", "--nperseg", "2560", "--units", "normalized",
                        "--origin", "synthetic", *ws]) == 0
    capsys.readouterr()
    assert studio_main(["datasets", "doctor", "mine", "--json", *ws]) == 0
    report = json.loads(capsys.readouterr().out)
    delay = next(i for i in report["items"] if i["code"] == "time_misalignment")["evidence"]["delay_samples"]
    assert abs(delay - 6) < 0.1
    assert studio_main(["datasets", "preprocess", "mine", "--version", "aligned-v1", "--delay", str(round(delay)), *ws]) == 0
    capsys.readouterr()
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"task": "train_pa", "recipe_id": "pa-gru-smoke-v1",
                               "dataset": {"id": "mine", "preprocessing_version": "aligned-v1"},
                               "model": {"key": "gru", "parameters": {"hidden_size": 8, "num_layers": 1}},
                               "training": {"epochs": 1, "frame_length": 50, "frame_stride": 16, "batch_size_eval": 256}}))
    assert studio_main(["run", "--config", str(cfg), "--json", *ws]) == 0
    out = capsys.readouterr().out
    payload = json.loads(out[out.index("{"):])
    assert payload["run"]["status"] == "succeeded"
    assert payload["result"]["dataset"]["preprocessing_version"] == "aligned-v1"
    assert payload["result"]["reference"]["description"].startswith("synthetic PA output")
    assert payload["result"]["metrics"][0]["value"] is not None


# --- S16: measured DPD evidence ------------------------------------------------------------

def _synthetic_capture(signal, *, gain=3.0, phase=0.4, cubic=0.15, delay=123, seed=0, periods=2):
    """A stand-in PA output for a played signal: compression, delay, gain, a little noise, looped twice."""
    import numpy as np

    rng = np.random.default_rng(seed)
    y = gain * np.exp(1j * phase) * (signal - cubic * np.abs(signal) ** 2 * signal)
    y = np.roll(np.tile(y, periods), delay)
    return y + 2e-4 * (rng.normal(size=y.size) + 1j * rng.normal(size=y.size))


def _conditions(**overrides):
    from datetime import datetime, timezone

    from opendpd.schemas import MeasurementConditions

    base = dict(pa="synthetic cubic PA (test)", capture_chain="synthetic: cubic + delay 123 + gain 3 at 0.4 rad",
                sample_rate_hz=800e6, drive="digital full scale", calibration="none",
                measured_at=datetime(2026, 9, 6, 12, 0, tzinfo=timezone.utc), operator="pytest")
    base.update(overrides)
    return MeasurementConditions(**base)


def _played(workspace, apply_run):
    from opendpd.services.measurements import read_played

    out = load_artifacts(workspace, apply_run.run_id).by_kind(ArtifactKind.dpd_output)[0]
    return read_played(workspace.run_dir(apply_run.run_id) / out.file.path), out.file.sha256


def _write_capture(workspace, name, z):
    import numpy as np

    from opendpd.core.measurement import to_iq

    cap = workspace.imports_dir / "captures"
    cap.mkdir(parents=True, exist_ok=True)
    path = cap / name
    if name.endswith(".csv"):
        import pandas as pd
        pd.DataFrame({"I": z.real, "Q": z.imag}).to_csv(path, index=False)
    else:
        np.save(path, to_iq(z))
    return f"captures/{name}"


def _measured(workspace, apply_run, *, with_name, without_name=None, powers=(30.0, 30.0), conditions=None, **kwargs):
    from opendpd.schemas import CaptureRef
    from opendpd.services.measurements import measurement_config

    cfg = measurement_config(workspace, apply_run.run_id,
                             with_dpd=CaptureRef(path=with_name, declared_output_power_dbm=powers[0]),
                             without_dpd=CaptureRef(path=without_name, declared_output_power_dbm=powers[1]) if without_name else None,
                             conditions=conditions or _conditions(), **kwargs)
    return execute_run(workspace, create_run(workspace, cfg).run_id)


@pytest.fixture(scope="module")
def measured_run(workspace, apply_run):
    """An evaluate_measured run over synthetic captures of the apply run's export (with and without DPD)."""
    (x, u), _ = _played(workspace, apply_run)
    with_path = _write_capture(workspace, "with.npy", _synthetic_capture(u))
    without_path = _write_capture(workspace, "without.csv", _synthetic_capture(x, seed=1))
    record = _measured(workspace, apply_run, with_name=with_path, without_name=without_path)
    assert record.status == RunStatus.succeeded, record.error
    return record


def test_measured_run_carries_dpd_measured_evidence_traceable_to_files_and_conditions(workspace, dpd_run, apply_run, measured_run):
    import numpy as np

    from opendpd.schemas import ATTESTATION
    from opendpd.services.workspace import sha256_file

    result = load_result(workspace, measured_run.run_id)
    assert result.evidence_type.value == "dpd_measured" and result.source == "opendpd-studio" and not result.is_mock
    m = result.measurement
    _, played_sha = _played(workspace, apply_run)
    assert m.attestation == ATTESTATION and m.apply_run_id == apply_run.run_id and m.played_sha256 == played_sha
    assert [c.role for c in m.captures] == ["with_dpd", "without_dpd"]
    for cap in m.captures:
        name = "with.npy" if cap.role == "with_dpd" else "without.csv"
        assert cap.raw_sha256 == sha256_file(workspace.imports_dir / "captures" / name)
        assert cap.delay_samples == 123 and not cap.wrapped and cap.correlation > 0.99
        assert cap.gain_phase_deg == pytest.approx(np.degrees(0.4), abs=3)
        assert cap.declared_output_power_dbm == 30.0 and cap.resample_ratio is None
    assert 2.0 < m.captures[1].gain_abs < 3.0            # compression pulls the least-squares gain below the small-signal 3.0
    assert m.conditions.pa == "synthetic cubic PA (test)" and m.conditions.operator == "pytest"
    # the chain: nothing simulated, u links the played export, y links the capture
    stages = {s.symbol: s for s in result.signal_chain}
    assert list(stages) == ["x", "u", "y"] and not any(s.simulated for s in result.signal_chain)
    assert stages["u"].artifact_id == "played-signal" and stages["y"].artifact_id == "capture-with-dpd"
    assert "not independently verified" in stages["y"].source
    # models: only the DPD, with the exact weights the apply run used; no surrogate anywhere
    resolved = load_resolved(workspace, measured_run.run_id)
    apply_resolved = load_resolved(workspace, apply_run.run_id)
    assert [mdl.role for mdl in result.models] == ["dpd"]
    assert result.models[0].weights_sha256 == apply_resolved.dpd_reference.checkpoint_sha256 == resolved.dpd_reference.checkpoint_sha256
    assert resolved.dataset == apply_resolved.dataset and resolved.pa_reference is None
    assert result.reference.kind == "linear_gain_target" and result.reference.gain_value == pytest.approx(m.captures[0].gain_abs)
    assert any("not independently verified" in lim for lim in result.limitations)
    assert any("no physical calibration" in lim and "30 dBm" in lim for lim in result.limitations)
    assert [b.kind for b in result.baselines] == ["measured_without_dpd"]
    assert m.level_difference_db is not None and m.declared_power_difference_db == 0.0
    # self-contained run: copies of the played export and the captures with verified hashes
    manifest = load_artifacts(workspace, measured_run.run_id)
    ids = {a.artifact_id: a for a in manifest.artifacts}
    assert manifest.complete and {"played-signal", "capture-with-dpd", "capture-without-dpd", "measurement"} <= set(ids)
    assert ids["played-signal"].file.sha256 == played_sha and ids["capture-with-dpd"].file.sha256 == m.captures[0].raw_sha256
    parents = {(link.run_id, link.relation.value) for link in lineage(workspace, measured_run.run_id).parents}
    assert (apply_run.run_id, "measured_playback") in parents and (dpd_run.run_id, "dpd_model") in parents
    assert measured_run.progress_total_epochs is None and measured_run.task.value == "evaluate_measured"


def test_measured_result_reevaluates_from_the_stored_captures_and_renders_in_reports(workspace, measured_run):
    from opendpd.services.evaluation import available_profiles, evaluate_run
    from opendpd.services.reports import report_html, report_markdown

    assert available_profiles(workspace, measured_run.run_id) == ["opendpd-spectral-v2", "general-spectral-v1", "legacy-opendpd-v1", "ofdm-lte20-evm-auto-v2", "ofdm-lte20-evm-v1", "ofdm-lte20-evm-v2"]
    stored = load_result(workspace, measured_run.run_id, "general-spectral-v1")
    again = evaluate_run(workspace, measured_run.run_id, "general-spectral-v1")
    assert [m.value for m in again.metrics] == [m.value for m in stored.metrics]
    md = report_markdown(workspace, measured_run.run_id)
    assert "not independently verified" in md and "Capture (with dpd)" in md and "raw sha256" in md
    assert "Output level with DPD relative to without" in md
    assert "not independently verified" in report_html(workspace, measured_run.run_id)


def test_a_level_difference_between_the_captures_is_reported_never_normalised(workspace, apply_run, measured_run):
    import numpy as np

    (x, u), _ = _played(workspace, apply_run)
    with_path = _write_capture(workspace, "with-level.npy", _synthetic_capture(u))
    low_path = _write_capture(workspace, "without-low.npy", _synthetic_capture(x, gain=3.0 * 0.7, seed=2))
    record = _measured(workspace, apply_run, with_name=with_path, without_name=low_path, powers=(30.0, 33.0))
    assert record.status == RunStatus.succeeded, record.error
    result = load_result(workspace, record.run_id)
    m = result.measurement
    assert m.declared_power_difference_db == -3.0
    # the same captures at equal gain gave the fixture's level difference; the 0.7 backs the without capture off by 3.1 dB
    equal_gain = load_result(workspace, measured_run.run_id).measurement.level_difference_db
    assert m.level_difference_db == pytest.approx(equal_gain + 20 * np.log10(1 / 0.7), abs=0.02)
    assert abs(m.level_difference_db) > 0.5
    assert any("differs from the capture without DPD by" in lim and "not attributable to the DPD alone" in lim
               for lim in result.limitations)
    # the baseline was scored as captured: its rms is the low capture's rms, not rescaled to the with-DPD level
    assert m.captures[1].rms == pytest.approx(m.captures[0].rms / 10 ** (m.level_difference_db / 20), rel=1e-6)


def test_unrelated_short_or_misreferenced_captures_are_refused_with_the_reason(workspace, dpd_run, apply_run):
    import numpy as np

    from opendpd.schemas import CaptureRef
    from opendpd.services.measurements import measurement_config

    (x, u), _ = _played(workspace, apply_run)
    rng = np.random.default_rng(3)
    noise = _write_capture(workspace, "noise.npy", rng.normal(size=2 * u.size) + 1j * rng.normal(size=2 * u.size))
    record = _measured(workspace, apply_run, with_name=noise)
    assert record.status == RunStatus.failed and record.error.code == "capture_rejected"
    assert "does not correlate" in record.error.message and load_result(workspace, record.run_id) is None
    short = _write_capture(workspace, "short.npy", _synthetic_capture(u)[: u.size // 2])
    record = _measured(workspace, apply_run, with_name=short)
    assert record.status == RunStatus.failed and "at least one full period" in record.error.message
    # refused before any run exists: not a run_dpd run, a missing file, an unconvertible rate
    with pytest.raises(ConfigError, match="train_dpd run"):
        create_run(workspace, measurement_config(workspace, dpd_run.run_id, with_dpd=CaptureRef(path=noise), without_dpd=None,
                                                 conditions=_conditions()))
    with pytest.raises(ConfigError, match="no file at imports/captures/missing.npy"):
        create_run(workspace, measurement_config(workspace, apply_run.run_id, with_dpd=CaptureRef(path="captures/missing.npy"),
                                                 without_dpd=None, conditions=_conditions()))
    with pytest.raises(ConfigError, match="rational ratio"):
        create_run(workspace, measurement_config(workspace, apply_run.run_id, with_dpd=CaptureRef(path=noise), without_dpd=None,
                                                 conditions=_conditions(sample_rate_hz=800e6 * np.pi)))
    with pytest.raises(ConfigError, match="escapes"):
        create_run(workspace, measurement_config(workspace, apply_run.run_id, with_dpd=CaptureRef(path="../datasets/x.npy"),
                                                 without_dpd=None, conditions=_conditions()))


def test_measured_and_simulated_results_are_never_ranked_and_operating_points_must_agree(workspace, apply_run, measured_run):
    from opendpd.services.evaluation import compare_results

    report = compare_results(workspace, [apply_run.run_id, measured_run.run_id])
    assert not report.comparable
    reasons = report.pairs[0].incompatibilities
    assert "evidence type: dpd_surrogate vs dpd_measured" in reasons and any(r.startswith("operating point:") for r in reasons)
    same_point = _measured(workspace, apply_run, with_name="captures/with.npy", without_name="captures/without.csv")
    assert same_point.status == RunStatus.succeeded, same_point.error
    assert compare_results(workspace, [measured_run.run_id, same_point.run_id]).comparable
    lower_drive = _measured(workspace, apply_run, with_name="captures/with.npy", without_name="captures/without.csv",
                            conditions=_conditions(drive="digital full scale minus 3 dB"))
    report = compare_results(workspace, [measured_run.run_id, lower_drive.run_id])
    assert not report.comparable and any(r.startswith("operating point:") and "minus 3 dB" in r for r in report.pairs[0].incompatibilities)


def test_cli_dry_run_refuses_unarmed_then_captures_through_the_mock_and_imports_it(workspace, apply_run, tmp_path, capsys):
    import numpy as np
    from opendpd.instruments.mock import MOCK_DELAY_SAMPLES

    out = tmp_path / "dry"
    assert studio_main(["instruments", "list"]) == 0
    assert "mock" in capsys.readouterr().out
    rc = studio_main(["instruments", "dry-run", "--apply-run", apply_run.run_id, "--out", str(out), "--workspace", str(workspace.root)])
    assert rc == 2 and not out.exists() and "RF output stays off" in capsys.readouterr().err
    rc = studio_main(["instruments", "dry-run", "--apply-run", apply_run.run_id, "--out", str(out), "--workspace", str(workspace.root),
                      "--arm", "pytest operator", "--json"])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    session = json.loads((out / "with_dpd.npy.session.json").read_text())
    assert session["mock"] is True and session["interlock"]["final_state"] == "disarmed" and session["operator"] == "pytest operator"
    assert "--mock" in info["next_command"]
    rc = studio_main(["measurements", "import", "--apply-run", apply_run.run_id, "--with-dpd", str(out / "with_dpd.npy"),
                      "--without-dpd", str(out / "without_dpd.npy"), "--conditions", str(out / "conditions.json"), "--mock",
                      "--workspace", str(workspace.root), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["run"]["status"] == "succeeded" and payload["result"]["is_mock"] is True and payload["result"]["source"] == "mock"
    caps = payload["result"]["measurement"]["captures"]
    assert [c["delay_samples"] for c in caps] == [MOCK_DELAY_SAMPLES] * 2 and all(c["correlation"] > 0.999 for c in caps)
    assert "mock instrument adapter" in payload["result"]["measurement"]["attestation"]

    # the session record marks the capture even when --mock is forgotten, for either file of the pair
    def imported(with_dpd, without_dpd):
        rc = studio_main(["measurements", "import", "--apply-run", apply_run.run_id, "--with-dpd", str(with_dpd), "--without-dpd",
                          str(without_dpd), "--conditions", str(out / "conditions.json"), "--workspace", str(workspace.root), "--json"])
        captured = capsys.readouterr()
        return rc, json.loads(captured.out)["result"] if rc == 0 else None, captured.err

    rc, result, err = imported(out / "with_dpd.npy", out / "without_dpd.npy")
    assert rc == 0 and result["is_mock"] is True and result["source"] == "mock" and "marked mock" in err
    plain = tmp_path / "operator.npy"
    plain.write_bytes((out / "with_dpd.npy").read_bytes())
    rc, result, _ = imported(plain, out / "without_dpd.npy")
    assert rc == 0 and result["is_mock"] is True
    # a CSV copy without the record, the only form Studio takes, is recognised by the record kept in the workspace
    copies = {name: tmp_path / f"{name}.csv" for name in ("with_dpd", "without_dpd")}
    for name, path in copies.items():
        np.savetxt(path, np.load(out / f"{name}.npy"), delimiter=",", fmt="%.9g", header="I_out,Q_out", comments="")
    rc, result, err = imported(*copies.values())
    assert rc == 0 and result["is_mock"] is True and "marked mock" in err
    # a real capture saved over an old dry run keeps its own origin
    samples = np.load(out / "with_dpd.npy")
    for name in ("with_dpd.npy", "without_dpd.npy"):
        np.save(out / name, samples * np.float32(1.01))
    rc, result, err = imported(out / "with_dpd.npy", out / "without_dpd.npy")
    assert rc == 0 and result["is_mock"] is False and "marked mock" not in err
    (out / "with_dpd.npy.session.json").write_text("{}")
    rc, _, err = imported(out / "with_dpd.npy", out / "without_dpd.npy")
    assert rc == 2 and "not a readable session record" in err
    # the captures were staged under the workspace imports directory by hash, never referenced by an absolute path
    resolved = load_resolved(workspace, payload["run"]["run_id"])
    assert resolved.measurement.with_dpd.path.startswith("captures/") and not Path(resolved.measurement.with_dpd.path).is_absolute()
    assert (workspace.imports_dir / resolved.measurement.with_dpd.path).exists()


def test_measurement_session_groups_mock_acquisitions_through_the_real_import_pipeline(workspace, apply_run):
    """Two independently generated MOCK captures exercise storage/statistics, not physical repeatability."""
    from datetime import timedelta
    from opendpd.schemas.measurement_session import MeasurementSessionSpec, SessionCapture
    from opendpd.services.measurement_sessions import create_session, load_session

    (x, u), _ = _played(workspace, apply_run)
    refs = []
    for i in range(2):
        capture_path = _write_capture(workspace, f"session-mock-{i}.npy", _synthetic_capture(u, seed=80 + i))
        record = _measured(workspace, apply_run, with_name=capture_path, source="mock_adapter")
        assert record.status == RunStatus.succeeded, record.error
        refs.append(SessionCapture(capture_id=f"capture-{i}", acquisition_id=f"mock-acquisition-{i}",
                                   run_id=record.run_id, role="with_dpd",
                                   acquired_at=_conditions().measured_at + timedelta(minutes=i)))
    spec = MeasurementSessionSpec(title="MOCK repeat import test", dut=_conditions().pa, source="mock",
                                  profile_id="general-spectral-v1", power_tolerance_db=.1, captures=refs)
    session = create_session(workspace, spec)
    assert session.spec.source == "mock" and len(session.captures) == 2
    assert session.captures[0].raw_sha256 != session.captures[1].raw_sha256
    assert all(r.n_independent_captures == 2 and r.n_seeds == 1 and r.mean is not None for r in session.repeats)
    assert all(c.played_sha256 and c.processing["version"] == "measurement-integer-v1" for c in session.captures)
    assert load_session(workspace, session.session_id).repeats == session.repeats


@pytest.mark.parametrize("playback", ["loop", "single"])
def test_versioned_fractional_measurement_roundtrip_preserves_legacy_result(workspace, apply_run, playback):
    import numpy as np
    from opendpd.services.evaluation import evaluate_run, compare_results
    from opendpd.services.measurements import MeasurementError

    (x, u), _ = _played(workspace, apply_run)
    delayed = np.fft.ifft(np.fft.fft(u) * np.exp(-2j * np.pi * np.fft.fftfreq(u.size) * 123.37))
    path = _write_capture(workspace, f"fractional-{playback}.npy", 3 * np.exp(.4j) * np.tile(delayed, 2))
    legacy = _measured(workspace, apply_run, with_name=path, source="mock_adapter", playback=playback)
    assert legacy.status == RunStatus.succeeded, legacy.error
    legacy_path = workspace.run_dir(legacy.run_id) / "result.json"
    before = legacy_path.read_bytes()
    fractional = _measured(workspace, apply_run, with_name=path, source="mock_adapter", playback=playback,
                           processing_version="measurement-fractional-v2")
    assert fractional.status == RunStatus.succeeded, fractional.error
    result = load_result(workspace, fractional.run_id, "general-spectral-v1")
    cap = result.measurement.captures[0]
    assert result.is_mock and cap.processing_version == "measurement-fractional-v2"
    assert cap.delay_samples + cap.fractional_delay_samples == pytest.approx(123.37, abs=2e-4)
    assert cap.delay_ns == pytest.approx(123.37 * 1e9 / 800e6, abs=.001)
    assert cap.valid_sample_range == result.valid_sample_range == ((0, u.size) if playback == "loop" else (64, u.size - 64))
    assert result.dataset.n_samples == u.size - (0 if playback == "loop" else 128)
    assert [d.stage for d in cap.diagnostics] == ["raw_start", "integer_aligned", "fractional_aligned"]
    assert legacy_path.read_bytes() == before
    comparison = compare_results(workspace, [legacy.run_id, fractional.run_id])
    assert not comparison.comparable
    assert any("measurement processing" in reason for reason in comparison.pairs[0].incompatibilities)
    again = evaluate_run(workspace, fractional.run_id, "general-spectral-v1")
    assert again.measurement == result.measurement and again.metrics == result.metrics
    artifact = next(a for a in load_artifacts(workspace, fractional.run_id).artifacts if a.artifact_id == cap.artifact_id)
    raw = workspace.run_dir(fractional.run_id) / artifact.file.path
    raw.write_bytes(raw.read_bytes() + b"tampered")
    with pytest.raises(MeasurementError, match="raw capture hash mismatch"):
        evaluate_run(workspace, fractional.run_id, "general-spectral-v1")


def test_a_recipe_can_use_a_preprocessed_version(workspace, tmp_path, capsys):
    """The advice for a capture with NaN samples ends with this option."""
    argv = ["validate", "--recipe", "pa-gru-smoke-v1", "--dataset", "dpa-200mhz", "--dataset-version", "clean", "--json"]
    assert studio_main(argv) == 0
    assert json.loads(capsys.readouterr().out)["resolved"]["dataset"]["preprocessing_version"] == "clean"
    assert studio_main([*argv, "--workspace", str(workspace.root)]) == 2
    assert "clean" in capsys.readouterr().out                     # an unknown version is refused, not ignored
    (tmp_path / "config.json").write_text(pa_config().model_dump_json(), encoding="utf-8")
    assert studio_main(["validate", "--config", str(tmp_path / "config.json"), "--dataset-version", "clean"]) == 2
    assert "--dataset-version cannot be combined with --config" in capsys.readouterr().err
