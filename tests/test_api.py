"""Tests for the public opendpd Python API (opendpd/api.py)."""

import inspect
import runpy
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import opendpd
from conftest import REPO_ROOT, SMOKE_DATASET


@pytest.fixture
def preserved_argv():
    """Isolate tests that explicitly exercise the command-line parser."""
    argv = sys.argv[:]
    yield
    sys.argv = argv


class TestPublicSurface:
    def test_documented_functions_exposed(self):
        for name in (
            "train_pa",
            "train_dpd",
            "run_dpd",
            "plot_dpd",
            "load_dataset",
            "create_dataset",
            "OpenDPDTrainer",
        ):
            assert callable(getattr(opendpd, name)), f"opendpd.{name} missing"

    def test_version_defined(self):
        assert isinstance(opendpd.__version__, str) and opendpd.__version__


class TestLoadDataset:
    def test_loads_builtin_split_dataset(self):
        data = opendpd.load_dataset(str(REPO_ROOT / "datasets" / SMOKE_DATASET))
        assert set(data) == {"X_train", "y_train", "X_val", "y_val", "X_test", "y_test"}
        for key, array in data.items():
            assert array.shape[-1] == 2, f"{key} must be I/Q pairs"
            assert len(array) > 0
        assert len(data["X_train"]) == len(data["y_train"])


class TestCreateDataset:
    @pytest.fixture
    def measurement_csv(self, tmp_path):
        n = 100
        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            rng.normal(size=(n, 4)), columns=["I_in", "Q_in", "I_out", "Q_out"]
        )
        csv_path = tmp_path / "measurements.csv"
        df.to_csv(csv_path, index=False)
        return csv_path

    @pytest.mark.parametrize("dataset_format", ["single_csv", "split_csv"])
    def test_create_and_load_roundtrip(self, tmp_path, measurement_csv, dataset_format):
        dataset_dir = opendpd.create_dataset(
            csv_path=str(measurement_csv),
            output_dir=str(tmp_path / "datasets"),
            dataset_name="TestPA",
            dataset_format=dataset_format,
            input_signal_fs=800e6,
            bw_main_ch=200e6,
        )
        data = opendpd.load_dataset(dataset_dir)
        assert len(data["X_train"]) == 60  # 0.6 * 100
        assert len(data["X_val"]) == 20
        assert len(data["X_test"]) == 20

    def test_rejects_wrong_columns(self, tmp_path):
        bad_csv = tmp_path / "bad.csv"
        pd.DataFrame({"a": [1.0], "b": [2.0]}).to_csv(bad_csv, index=False)
        with pytest.raises(ValueError, match="must contain columns"):
            opendpd.create_dataset(
                csv_path=str(bad_csv),
                output_dir=str(tmp_path),
                dataset_name="Bad",
            )


class TestDocumentedUsage:
    def test_example_script_runs(self, tmp_path, monkeypatch):
        """examples/api_usage_example.py as shipped, with fewer and shorter training frames."""
        from opendpd import api

        budgets = {"train_pa": dict(frame_length=50, frame_stride=128), "run_dpd": dict(frame_length=50)}
        budgets["train_dpd"] = budgets["train_pa"]
        for name, budget in budgets.items():
            monkeypatch.setattr(api, name, partial(getattr(api, name), **budget))
        monkeypatch.chdir(tmp_path)

        def built_in_data():
            return {path: path.stat().st_mtime_ns for path in (REPO_ROOT / "datasets").glob("*/*.csv")}

        shipped = built_in_data()

        runpy.run_path(str(REPO_ROOT / "examples" / "api_usage_example.py"), run_name="__main__")

        assert list((tmp_path / "dpd_out").rglob("*.csv"))
        assert (tmp_path / "custom_datasets" / "MyPA" / "spec.json").is_file()
        assert (tmp_path / "save" / "MyPA" / "train_pa").is_dir()
        assert built_in_data() == shipped

    def test_trainer_passes_folder_and_name_like_the_functions(self, monkeypatch):
        """It once dropped the folder when a name was given, and trained on the built-in dataset of that name."""
        from opendpd import api

        received = []
        for name in ("train_pa", "train_dpd", "run_dpd"):
            monkeypatch.setattr(api, name, lambda **options: received.append(options))
        trainer = api.OpenDPDTrainer(dataset_name="DPA_200MHz", dataset_path="mine", seed=3)
        trainer.train_pa()
        trainer.train_dpd()
        trainer.run(seed=4)
        source = dict(dataset_name="DPA_200MHz", dataset_path="mine")
        assert received == [dict(source, seed=3), dict(source, seed=3), dict(source, seed=4)]

        api.OpenDPDTrainer().train_pa(dataset_name="DPA_160MHz")
        assert received[-1]["dataset_name"] == "DPA_160MHz"

    def test_later_steps_default_to_the_models_that_were_trained(self):
        def defaults(function):
            return {name: p.default for name, p in inspect.signature(function).parameters.items()
                    if name.startswith(("PA_", "DPD_"))}

        trained = defaults(opendpd.train_dpd)
        assert defaults(opendpd.train_pa).items() <= trained.items()
        assert defaults(opendpd.run_dpd) == defaults(opendpd.plot_dpd) == trained


class TestApiTraining:
    @pytest.mark.parametrize("function_name", ["train_pa", "train_dpd"])
    def test_benchmark_recipe_defaults_are_public_api_defaults(self, function_name):
        signature = inspect.signature(getattr(opendpd, function_name))

        assert signature.parameters["n_epochs"].default == 150
        assert signature.parameters["batch_size"].default == 64
        assert signature.parameters["lr"].default == 5e-3

    def test_adamw_and_scheduler_recipe_is_explicit(self, monkeypatch):
        import project as project_module

        calls = {}
        optimizer_sentinel = object()
        scheduler_sentinel = object()

        def capture_adamw(params, **kwargs):
            calls["optimizer_params"] = tuple(params)
            calls["optimizer_kwargs"] = kwargs
            return optimizer_sentinel

        def capture_scheduler(**kwargs):
            calls["scheduler_kwargs"] = kwargs
            return scheduler_sentinel

        monkeypatch.setattr(project_module.optim, "AdamW", capture_adamw)
        monkeypatch.setattr(
            project_module.optim.lr_scheduler,
            "ReduceLROnPlateau",
            capture_scheduler,
        )

        project = project_module.Project.__new__(project_module.Project)
        project.opt_type = "adamw"
        project.lr = 5e-3
        project.decay_factor = 0.5
        project.patience = 5
        project.lr_end = 5e-5
        net = torch.nn.Linear(2, 2)

        optimizer, scheduler = project.build_optimizer(net)

        assert optimizer is optimizer_sentinel
        assert scheduler is scheduler_sentinel
        assert calls["optimizer_params"] == tuple(net.parameters())
        assert calls["optimizer_kwargs"] == {
            "lr": 5e-3,
            "weight_decay": 0.01,
            "betas": (0.9, 0.999),
            "eps": 1e-8,
        }
        assert calls["scheduler_kwargs"] == {
            "optimizer": optimizer_sentinel,
            "mode": "min",
            "factor": 0.5,
            "patience": 5,
            "threshold": 1e-4,
            "threshold_mode": "rel",
            "cooldown": 0,
            "min_lr": 5e-5,
            "eps": 1e-8,
        }

    def test_cuda_graph_training_flag_is_explicit_opt_in(self, preserved_argv):
        from arguments import get_arguments

        sys.argv = ['opendpd']
        assert get_arguments().cuda_graph_training is False
        sys.argv = ['opendpd', '--cuda_graph_training']
        assert get_arguments().cuda_graph_training is True

    def test_options_leave_process_arguments_unchanged(self):
        from opendpd.services.legacy_adapter import namespace_from_kwargs
        original = sys.argv[:]
        ns = namespace_from_kwargs('train_pa', {'dataset_name': 'test',
            'collect_delta_stats': True, 'cuda_graph_training': True, 'plot': False, 'frame_stride': 16})
        assert ns.collect_delta_stats and ns.cuda_graph_training and not ns.plot
        assert ns.frame_stride == 16 and sys.argv == original
        with pytest.raises(ValueError, match='Unknown training option'):
            namespace_from_kwargs('train_pa', {'dataset_name': 'test', 'typo': 1})
        assert sys.argv == original

    def test_unusable_options_are_refused_before_training(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        budget = dict(n_epochs=1, frame_stride=512)
        with pytest.raises(ValueError, match="validation metric"):
            opendpd.train_pa(SMOKE_DATASET, eval_val=0, **budget)
        with pytest.raises(ValueError, match="fixed at degree 5"):
            opendpd.train_pa(SMOKE_DATASET, PA_backbone="gmp", K=7, **budget)

    def test_project_refuses_to_train_without_validation(self, tmp_path, monkeypatch):
        """Callers that build the namespace themselves (Studio) bypass the option checks."""
        import project as project_module
        from opendpd.services.legacy_adapter import namespace_from_kwargs
        from steps import train_pa

        monkeypatch.chdir(tmp_path)
        args = namespace_from_kwargs("train_pa", dict(dataset_name=SMOKE_DATASET, accelerator="cpu", PA_backbone="gru",
                                                      PA_hidden_size=4, frame_stride=128, n_epochs=1))
        args.eval_val = 0
        monkeypatch.setattr(project_module, "net_train", lambda **kwargs: pytest.fail("an epoch was trained"))
        with pytest.raises(ValueError, match="validation metric"):
            train_pa.main(project_module.Project(args=args))

    def test_dataset_path_alone_names_the_results_after_the_folder(self, tmp_path, monkeypatch):
        from utils import plotting

        rng = np.random.default_rng(0)
        x = rng.normal(size=(3000, 2)) / 5
        pd.DataFrame(np.hstack([x, x - 0.1 * x ** 3]), columns=["I_in", "Q_in", "I_out", "Q_out"]).to_csv(
            tmp_path / "capture.csv", index=False)
        folder = opendpd.create_dataset(tmp_path / "capture.csv", tmp_path / "mine", "Bench.v2", nperseg=256,
                                        input_signal_fs=800e6, bw_main_ch=200e6)
        monkeypatch.chdir(tmp_path)
        models = dict(PA_backbone="gru", PA_hidden_size=4, frame_length=50)
        budget = dict(n_epochs=1, frame_stride=32)
        pa = opendpd.train_pa(dataset_path=folder, **models, **budget)
        assert "Bench.v2" in Path(pa["model_path"]).parts

        # Plots describe the folder's own signals, never a built-in dataset of that name
        drawn = []
        for name in ("rerender_epochs_fixed_axes", "generate_epoch_gifs", "generate_dashboard_html", "plot_training_curves"):
            monkeypatch.setattr(plotting, name, lambda *args, **kwargs: None)
        monkeypatch.setattr(plotting, "generate_epoch_plots_train_dpd",
                            lambda *args, **kwargs: drawn.append((args[2], kwargs)))
        models.update(DPD_backbone="gru", DPD_hidden_size=4)
        opendpd.train_dpd(dataset_path=folder, **models, **budget, plot=True)
        prediction, kwargs = drawn[0]
        np.testing.assert_allclose(kwargs["full_const_data"]["input_c"], x[:, 0] + 1j * x[:, 1])
        assert kwargs["pa_only_prediction"].shape == prediction.shape     # 600 samples, segments of 256

        opendpd.run_dpd(dataset_path=folder, **models)
        result = opendpd.plot_dpd(dataset_path=folder, **models)
        assert Path(result["plot_dir"]).is_dir() and "Bench.v2" in Path(result["plot_dir"]).parts

    def test_missing_signal_description_is_reported_before_an_epoch(self, tmp_path, monkeypatch):
        rng = np.random.default_rng(0)
        pd.DataFrame(rng.normal(size=(2000, 4)), columns=["I_in", "Q_in", "I_out", "Q_out"]).to_csv(
            tmp_path / "capture.csv", index=False)
        folder = opendpd.create_dataset(tmp_path / "capture.csv", tmp_path, "NoRate", nperseg=256)
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match="'NoRate' lacks input_signal_fs, bw_main_ch"):
            opendpd.train_pa(dataset_path=folder, PA_hidden_size=4, frame_stride=32, n_epochs=1)

    def test_train_pa_smoke(self, tmp_path, monkeypatch, preserved_argv):
        monkeypatch.chdir(tmp_path)
        result = opendpd.train_pa(
            dataset_name=SMOKE_DATASET,
            n_epochs=1,
            frame_length=50,
            PA_hidden_size=8,
            batch_size=64,
            accelerator="cpu",
            frame_stride=16,
        )
        assert result["status"] == "completed"
        assert Path(result["model_path"]).is_file()
        assert Path(result["log_path"]).is_file()
