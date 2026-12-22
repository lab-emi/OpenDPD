"""The adapter must reproduce exactly what the legacy CLI would parse."""

import os
from types import SimpleNamespace

import pytest

from opendpd.schemas import ModelSpec, PAReference
from opendpd.schemas.examples import SHA_A, experiment_train_dpd_smoke, experiment_train_pa_smoke
from opendpd.services.config import resolve
from opendpd.services.legacy_adapter import (
    CancellableLoader,
    RunCancelled,
    attach_epoch_hooks,
    build_namespace,
    legacy_cli_tokens,
    legacy_command_line,
    run_in_directory,
)


def test_namespace_round_trips_through_the_legacy_parser(tmp_path):
    from arguments import build_parser

    resolved = resolve(experiment_train_pa_smoke())
    ns = build_namespace(resolved, dataset_dir=tmp_path, dataset_name="dpa-200mhz")
    tokens = legacy_cli_tokens(ns)
    reparsed = build_parser().parse_args(tokens)
    assert vars(reparsed) == vars(ns)
    assert ns.step == "train_pa" and ns.n_epochs == 3 and ns.frame_length == 50 and ns.frame_stride == 16
    assert ns.PA_backbone == "gru" and ns.PA_hidden_size == 23 and ns.accelerator == "cpu"
    assert ns.dataset_path == str(tmp_path) and ns.plot is False
    assert legacy_command_line(ns).startswith("python main.py --dataset_name dpa-200mhz")


def test_dpd_namespace_binds_pa_and_dpd_models(tmp_path):
    cfg = experiment_train_dpd_smoke().model_copy(update={"pa_reference": PAReference(
        run_id="run-pa-0001", checkpoint_sha256=SHA_A,
        model=ModelSpec(key="tres_gru", parameters={"hidden_size": 27, "num_layers": 1}))})
    resolved = resolve(cfg)
    ns = build_namespace(resolved, dataset_dir=tmp_path, dataset_name="ds")
    assert ns.step == "train_dpd"
    assert (ns.PA_backbone, ns.PA_hidden_size) == ("tres_gru", 27)
    assert (ns.DPD_backbone, ns.DPD_hidden_size) == ("gru", 15)


@pytest.mark.parametrize("profile", ["opendpd-spectral-v2", "legacy-opendpd-v1", "general-spectral-v1", "ofdm-lte20-evm-v1"])
def test_report_profiles_round_trip_with_their_supported_training_protocol(tmp_path, profile):
    from arguments import build_parser
    cfg = experiment_train_pa_smoke()
    cfg.evaluation.profile_id = profile
    ns = build_namespace(resolve(cfg), dataset_dir=tmp_path, dataset_name="ds")
    assert ns.metric_profile == (profile if profile == "opendpd-spectral-v2" else "legacy-opendpd-v1")
    assert vars(build_parser().parse_args(legacy_cli_tokens(ns))) == vars(ns)


def test_run_in_directory_restores_cwd(tmp_path):
    before = os.getcwd()
    with run_in_directory(tmp_path / "run") as run_dir:
        assert os.getcwd() == str(run_dir.resolve())
    assert os.getcwd() == before
    with pytest.raises(RuntimeError):
        with run_in_directory(tmp_path / "run2"):
            raise RuntimeError("boom")
    assert os.getcwd() == before


class _FakeLogger:
    def __init__(self):
        self.rows = []

    def write_log(self, log_stat):
        self.rows.append(dict(log_stat))


def _fake_project(epochs=2, batches=3):
    """The order of the legacy loop: train, validate, test, log the epoch, save the best model."""
    project = SimpleNamespace(done=[], saved=[])

    def build_logger(model_id):
        project.logger = _FakeLogger()

    def train(train_loader, val_loader, test_loader):
        for epoch in range(epochs):
            for phase, loader in (("train", train_loader), ("val", val_loader), ("test", test_loader)):
                for batch in loader:
                    project.done.append((epoch, phase, batch))
            project.logger.write_log({"EPOCH": epoch})
            project.saved.append(epoch)

    project.build_logger, project.train = build_logger, train
    project.loaders = {f"{phase}_loader": list(range(batches)) for phase in ("train", "val", "test")}
    return project


def test_epoch_hooks_observe_without_changing_logs():
    project = _fake_project()
    seen = []
    attach_epoch_hooks(project, seen.append)
    project.build_logger("m")
    project.logger.write_log({"EPOCH": 0, "VAL_NMSE": -1.0})
    assert seen == [{"EPOCH": 0, "VAL_NMSE": -1.0}]
    assert project.logger.rows == seen


@pytest.mark.parametrize("after,saved,message", [
    ((0, "train", 1), [], "training batch 3 of 3"),
    ((0, "val", 0), [], "validation batch 2 of 3"),
    ((1, "test", 1), [0], "test batch 3 of 3"),
    ((0, "test", 2), [0], "training batch 1 of 3"),          # nothing left to compute: the epoch is saved first
    ((1, "test", 2), [0, 1], "after the last epoch"),
])
def test_cancel_stops_between_batches_and_never_drops_a_finished_epoch(after, saved, message):
    project = _fake_project()
    seen = []
    attach_epoch_hooks(project, seen.append, should_cancel=lambda: after in project.done)
    project.build_logger("m")
    with pytest.raises(RunCancelled, match=message):
        project.train(**project.loaders)
    assert project.done[-1] == after                          # not one batch more
    assert project.saved == saved and [row["EPOCH"] for row in seen] == saved


def test_uncancelled_training_sees_the_same_batches():
    plain, hooked = _fake_project(), _fake_project()
    attach_epoch_hooks(hooked, lambda row: None, should_cancel=lambda: False)
    for project in (plain, hooked):
        project.build_logger("m")
        project.train(**project.loaders)
    assert hooked.done == plain.done and hooked.saved == [0, 1]


def test_cancellable_loader_keeps_the_interface_of_the_loader():
    loader = SimpleNamespace(batch_size=4, dataset="d")
    wrapped = CancellableLoader(loader, lambda: False, "training")
    assert wrapped.batch_size == 4 and wrapped.dataset == "d"
    assert len(CancellableLoader([1, 2], lambda: False, "training")) == 2
    assert list(CancellableLoader([], lambda: False, "training")) == []
    with pytest.raises(RunCancelled, match="stopped before training batch 1 of 2"):
        next(iter(CancellableLoader([1, 2], lambda: True, "training")))
