"""The training steps on every device: the same result, through the replacements in opendpd/runtime/device_adapters.py."""

import glob

import numpy as np
import pandas as pd
import pytest
import torch

import opendpd
from conftest import SMOKE_DATASET
from tests.fixtures.devices import mps_usable

needs_mps = pytest.mark.skipif(not mps_usable(), reason="needs an Apple GPU")
RUN = dict(frame_length=50, frame_stride=64, batch_size=16, batch_size_eval=256, n_epochs=1)
PA = dict(PA_backbone="tres_gru", PA_hidden_size=8)


def _score(kind):
    """The validation NMSE of the only epoch in the history that ``kind`` wrote."""
    (path,) = glob.glob(f"log/{SMOKE_DATASET}/{kind}/**/history/*.csv", recursive=True)
    return float(pd.read_csv(path)["VAL_NMSE"].iloc[-1])


@needs_mps
@pytest.mark.parametrize("dpd", [None, dict(DPD_backbone="tres_gru"), dict(DPD_backbone="tres_deltagru", thx=0.01, thh=0.05)],
                         ids=["pa", "dpd-gru", "dpd-deltagru"])
def test_an_epoch_on_the_apple_gpu_scores_like_the_cpu(tmp_path, monkeypatch, dpd):
    from backbones import metal_deltagru, metal_gru

    kernels = {}
    for module, name in ((metal_gru, "metal_gru_forward"), (metal_deltagru, "metal_layer_forward")):
        original = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *args, _name=name, _original=original, **kwargs: (
            kernels.update({_name: kernels.get(_name, 0) + 1}), _original(*args, **kwargs))[1])
    scores = {}
    for device in ("cpu", "mps"):
        folder = tmp_path / device
        folder.mkdir()
        monkeypatch.chdir(folder)
        opendpd.train_pa(SMOKE_DATASET, **PA, **RUN, accelerator=device)
        if dpd:
            opendpd.train_dpd(SMOKE_DATASET, **PA, **dpd, DPD_hidden_size=8, **RUN, accelerator=device)
        scores[device] = _score("train_dpd" if dpd else "train_pa")
        assert bool(kernels) == (device == "mps")
    assert ("metal_layer_forward" in kernels) == bool(dpd and "delta" in dpd["DPD_backbone"])
    assert scores["mps"] == pytest.approx(scores["cpu"], abs=1e-3)


@needs_mps
@pytest.mark.parametrize("backbone", ["gmp", "lstm", "tcn", "pgjanet"])
def test_a_dpd_trained_on_the_apple_gpu_is_applied_there_and_on_the_cpu(tmp_path, monkeypatch, backbone):
    monkeypatch.chdir(tmp_path)
    dpd = dict(DPD_backbone=backbone, DPD_hidden_size=8, frame_length=50)
    opendpd.train_pa(SMOKE_DATASET, **PA, **RUN, accelerator="mps")
    opendpd.train_dpd(SMOKE_DATASET, **PA, **dict(RUN, **dpd), accelerator="mps")
    exported = {}
    for device in ("mps", "cpu"):
        opendpd.run_dpd(SMOKE_DATASET, **PA, **dpd, accelerator=device)
        (path,) = (tmp_path / "dpd_out").rglob("*.csv")                 # the same file, written again
        exported[device] = pd.read_csv(path)[["I_dpd", "Q_dpd"]].to_numpy()
    np.testing.assert_allclose(exported["mps"], exported["cpu"], atol=2e-5)


@pytest.mark.parametrize("backbone", ["lstm", "vdlstm"])
def test_an_lstm_is_validated_on_a_single_segment_on_the_cpu(tmp_path, monkeypatch, backbone):
    """The validation split of the APA datasets is one segment; PyTorch 2.16.0 cannot evaluate it on a Mac's CPU."""
    monkeypatch.chdir(tmp_path)
    opendpd.train_pa(SMOKE_DATASET, PA_backbone=backbone, PA_hidden_size=8, **dict(RUN, batch_size_eval=1), accelerator="cpu")
    assert np.isfinite(_score("train_pa"))


def test_auto_is_settled_before_anything_is_named(tmp_path, monkeypatch):
    from opendpd.services import capabilities

    monkeypatch.chdir(tmp_path)
    asked = {}

    def recommend(models, *, quantized=False):
        asked.update(models=list(models), quantized=quantized)
        return "cpu"
    monkeypatch.setattr(capabilities, "recommended_device", recommend)
    opendpd.train_pa(SMOKE_DATASET, **PA, **RUN, accelerator="auto")
    assert asked == {"models": ["tres_gru"], "quantized": False}
    opendpd.train_dpd(SMOKE_DATASET, **PA, DPD_backbone="gmp", **RUN, accelerator="auto")
    assert asked == {"models": ["tres_gru", "gmp"], "quantized": False}


def test_the_command_line_does_not_ask_for_an_accelerator_that_is_missing(monkeypatch):
    import sys
    from arguments import get_arguments

    monkeypatch.setattr(sys, "argv", ["main.py", "--dataset_name", SMOKE_DATASET])
    assert get_arguments().accelerator == "auto"


def test_plots_do_not_change_the_training(tmp_path, monkeypatch):
    """Reading the plot inputs used to draw from the generator that orders the training frames."""
    losses = []
    for plot in ({}, dict(plot=True, plot_every=100)):
        folder = tmp_path / str(len(losses))
        folder.mkdir()
        monkeypatch.chdir(folder)
        opendpd.train_pa(SMOKE_DATASET, **PA, **RUN, **plot, accelerator="cpu")
        (path,) = glob.glob(f"log/{SMOKE_DATASET}/train_pa/**/history/*.csv", recursive=True)
        losses.append(pd.read_csv(path)["TRAIN_LOSS"].iloc[-1])
    assert losses[0] == losses[1]
