"""Tests for the command-line interfaces (python main.py and opendpd-cli)."""

import os
import subprocess
import sys

import pytest

from arguments import GMP_FIXED, get_arguments
from conftest import MAIN_PY, REPO_ROOT, SMOKE_DATASET


def run(cmd, **kwargs):
    env = dict(os.environ, MPLBACKEND="Agg")
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=120, env=env, **kwargs
    )


def test_main_py_help():
    result = run([sys.executable, str(MAIN_PY), "--help"])
    assert result.returncode == 0
    assert "--step" in result.stdout
    assert "--accelerator" in result.stdout


def test_cli_module_help():
    """python -m opendpd.cli mirrors the opendpd-cli console script."""
    result = run([sys.executable, "-m", "opendpd.cli", "--help"], cwd=REPO_ROOT)
    assert result.returncode == 0
    assert "--step" in result.stdout


@pytest.mark.parametrize("module, name", [("opendpd.commands", "opendpd"), ("opendpd.cli", "OpenDPD")])
def test_version_is_the_package_version(module, name):
    import opendpd

    result = run([sys.executable, "-m", module, "--version"], cwd=REPO_ROOT)
    assert (result.returncode, result.stdout.strip()) == (0, f"{name} {opendpd.__version__}")


def test_main_py_rejects_unknown_step():
    result = run([sys.executable, str(MAIN_PY), "--step", "not_a_step"])
    assert result.returncode != 0


def test_main_py_rejects_unknown_backbone():
    result = run(
        [sys.executable, str(MAIN_PY), "--step", "train_pa", "--PA_backbone", "bogus"]
    )
    assert result.returncode != 0


def test_training_defaults_match_opendpdv2_recipe(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py"])

    args = get_arguments()

    assert args.batch_size == 16
    assert args.batch_size_eval == 16
    assert args.PA_backbone == args.DPD_backbone == 'tres_gru'
    assert args.PA_hidden_size == 27 and args.DPD_hidden_size == 15
    assert args.metric_profile == 'legacy-opendpd-v1'
    assert args.n_epochs == 150
    assert args.frame_length == 200
    assert args.frame_stride == 1
    assert args.opt_type == "adamw"
    assert args.loss_type == "l2"
    assert args.seed == 0
    assert args.lr_schedule == 1
    assert args.lr == 5e-3
    assert args.lr_end == 5e-5
    assert args.decay_factor == 0.5
    assert args.patience == 5


# A tiny budget, so that an option which is wrongly accepted fails the test quickly
TRAIN = ["--step", "train_pa", "--accelerator", "cpu", "--n_epochs", "1", "--frame_stride", "512"]
TRAIN_SMOKE = [*TRAIN, "--dataset_name", SMOKE_DATASET]


@pytest.mark.parametrize("argv, message", [
    (TRAIN, "pass --dataset_name or --dataset_path"),
    ([*TRAIN, "--dataset_name", "NoSuchDataset"], "spec.json not found for dataset: NoSuchDataset"),
    ([*TRAIN, "--dataset_path", "bare.csv"], "opendpd.create_dataset"),
    ([*TRAIN, "--dataset_path", "missing"], "not a dataset folder"),
    ([*TRAIN_SMOKE, "--accelerator", "cuda"], "--accelerator cuda is not available on this machine; available: cpu"),
    ([*TRAIN_SMOKE, "--eval_val", "0"], "validation metric"),
    ([*TRAIN_SMOKE, "--opt_type", "adabound"], 'pip install "opendpd[adabound]"'),
    ([*TRAIN_SMOKE, "--PA_backbone", "gmp", "--K", "7"], "fixed at degree 5 and memory length 11"),
    ([*TRAIN_SMOKE, "--PA_backbone", "gmp", "--gmp_memory_length", "4"], "fixed at degree 5 and memory length 11"),
    (["--step", "train_dpd", *TRAIN_SMOKE[2:], "--DPD_backbone", "gmp", "--K", "7"], "fixed at degree 5"),
    ([*TRAIN_SMOKE, "--plot", "--plot_every", "0"], "--plot_every must be at least 1"),
    ([*TRAIN_SMOKE, "--dataset_path", "good", "--dataset_name", "a/b"], "cannot name a results folder"),
    (["--step", "train_dpd", *TRAIN_SMOKE[2:]], "no checkpoint at save"),
    ([*TRAIN_SMOKE, "--frame_length", "0"], "--frame_length must be at least 1; got 0"),
    ([*TRAIN_SMOKE, "--batch_size", "-3"], "--batch_size must be at least 1; got -3"),
    ([*TRAIN_SMOKE, "--PA_hidden_size", "0"], "--PA_hidden_size must be at least 1; got 0"),
    ([*TRAIN_SMOKE, "--n_epochs", "0"], "--n_epochs must be at least 1; got 0"),
    ([*TRAIN_SMOKE, "--seed", "-1"], "--seed takes a whole number from 0 to 4294967295; got -1"),
    ([*TRAIN_SMOKE, "--lr", "nan"], "--lr must be a finite number from 0; got nan"),
])
def test_user_errors_are_one_line_and_leave_no_results(tmp_path, monkeypatch, capsys, argv, message):
    import arguments
    import main
    import torch

    monkeypatch.chdir(tmp_path)
    (tmp_path / "bare.csv").write_text("I_in,Q_in,I_out,Q_out\n0,0,0,0\n")
    if "good" in argv:
        argv = [str(REPO_ROOT / "datasets" / SMOKE_DATASET) if a == "good" else a for a in argv]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(arguments, "find_spec", lambda name: None)      # adabound may be installed here
    monkeypatch.setattr(sys, "argv", ["main.py", *argv])
    with pytest.raises(SystemExit) as stop:
        main.main()
    assert stop.value.code == 2
    error = capsys.readouterr().err.strip()
    assert error.startswith("error: ") and "\n" not in error and message in error
    assert not [p for p in tmp_path.rglob("*") if p.is_file() and p.name != "bare.csv"]
    if "no checkpoint" not in message:
        assert [p.name for p in tmp_path.iterdir()] == ["bare.csv"]     # no empty save/ or log/ either


HEADER = "I_in,Q_in,I_out,Q_out\n"


@pytest.mark.parametrize("spec, csv, message", [
    ('{"input_signal_fs":', HEADER, "not valid JSON in "),
    ('{"note": "x", "nperseg": 0}', HEADER, "nperseg: Input should be greater than 0 (got 0); note: Extra inputs are not permitted"),
    ("{}", None, "data.csv does not exist"),
    ("{}", "I_in,Q_in,I,Q\n0,0,0,0\n", "data.csv must contain the columns I_in, Q_in, I_out, Q_out; found: I_in, Q_in, I, Q"),
    ("{}", HEADER + "0,0,volt,0\n" * 500, "a value that is not a number"),
    ("{}", HEADER, "--frame_length 200 is longer than the training data (0 samples)"),
    ("{}", HEADER + "0,1,0,1\n" * 100, "--frame_length 200 is longer than the training data (60 samples)"),
    ('{"split_ratios": {"train": 1, "val": 0, "test": 0}}', HEADER + "0,1,0,1\n" * 500, "the validation split of dataset 'mine' is empty"),
])
def test_unusable_datasets_are_one_line(tmp_path, monkeypatch, capsys, spec, csv, message):
    import json
    import main

    folder = tmp_path / "mine"
    folder.mkdir()
    description = dict(dataset_format="single_csv", input_signal_fs=800e6, bw_main_ch=200e6, n_sub_ch=1, nperseg=64)
    complete = spec.endswith("}")
    (folder / "spec.json").write_text(json.dumps({**description, **json.loads(spec)}) if complete else spec)
    if csv is not None:
        (folder / "data.csv").write_text(csv)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["main.py", *TRAIN, "--dataset_path", str(folder)])
    with pytest.raises(SystemExit) as stop:
        main.main()
    assert stop.value.code == 2
    error = capsys.readouterr().err.strip()
    assert error.startswith("error: ") and "\n" not in error and message in error


def test_a_results_folder_that_cannot_be_made_stops_before_training(tmp_path, monkeypatch, capsys):
    import main

    monkeypatch.chdir(tmp_path)
    (tmp_path / "save").write_text("a file")
    monkeypatch.setattr(main.train_pa, "main", lambda project: pytest.fail("trained without a place for the result"))
    monkeypatch.setattr(sys, "argv", ["main.py", *TRAIN_SMOKE])
    with pytest.raises(SystemExit) as stop:
        main.main()
    error = capsys.readouterr().err.strip()
    assert stop.value.code == 2 and error.startswith("error: ") and "\n" not in error and "save" in error


def test_a_defect_of_the_trainer_keeps_its_traceback(monkeypatch):
    import main

    monkeypatch.setattr(main, "Project", lambda: {}["lost"])
    with pytest.raises(KeyError):
        main.main()


def test_gmp_accepts_only_what_the_backbone_builds(monkeypatch):
    """Recipes that spell out the defaults keep working, and other backbones ignore the two options."""
    from backbones.gmp import GMP

    network = GMP()
    assert GMP_FIXED == {"K": network.degree, "gmp_memory_length": network.memory_length}
    for argv in (["--PA_backbone", "gmp", "--K", "5", "--gmp_memory_length", "11"], ["--PA_backbone", "gru", "--K", "7"]):
        monkeypatch.setattr(sys, "argv", ["main.py", *TRAIN_SMOKE, *argv])
        get_arguments()


@pytest.mark.parametrize("option", [["--filename", "x"], ["--use_segments"], ["--q_pretrain"], ["--window_size", "8"]])
def test_unused_options_are_accepted_with_a_deprecation_note(monkeypatch, option):
    monkeypatch.setattr(sys, "argv", ["main.py", *TRAIN_SMOKE, *option])
    with pytest.warns(FutureWarning, match=f"{option[0]} has no effect"):
        get_arguments()
