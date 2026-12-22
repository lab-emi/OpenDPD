"""The four pipeline steps (steps/*.py) must agree on the networks they build and the files they write."""

import inspect
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import models
import opendpd
from conftest import REPO_ROOT, SMOKE_DATASET

PA = dict(PA_backbone="gru", PA_hidden_size=4)
FRAMES = dict(frame_length=50)
BUDGET = dict(n_epochs=1, frame_stride=128, batch_size=64, batch_size_eval=256)


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """The steps write save/, log/, dpd_out/ and plots/ to the current directory."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _exports(workdir):
    return sorted((workdir / "dpd_out").rglob("*.csv"))


@pytest.mark.parametrize("dpd", [
    dict(DPD_backbone="deltagru", thx=0.1, thh=0.2),
    dict(DPD_backbone="dvrjanet", num_dvr_units=2),
])
def test_plot_scores_the_network_that_was_trained(workdir, monkeypatch, dpd):
    """`--step plot` once dropped the delta thresholds and DVR units, and scored another model."""
    from steps import plot as plot_step

    dpd = dict(dpd, DPD_hidden_size=4, **PA, **FRAMES)
    pa = opendpd.train_pa(SMOKE_DATASET, **PA, **FRAMES, **BUDGET)
    opendpd.train_dpd(SMOKE_DATASET, **dpd, **BUDGET)
    opendpd.run_dpd(SMOKE_DATASET, **dpd)

    plotted = {}
    monkeypatch.setattr(plot_step, "generate_plots_compare",
                        lambda plot_dir, x, without, with_dpd, spec, **kwargs: plotted.update(y=with_dpd))
    opendpd.plot_dpd(SMOKE_DATASET, **dpd)

    net_pa = models.CoreModel(input_size=2, hidden_size=4, num_layers=1, backbone_type="gru")
    net_pa.load_state_dict(torch.load(pa["model_path"], weights_only=True))
    u = pd.read_csv(_exports(workdir)[0])[["I_dpd", "Q_dpd"]].to_numpy()
    with torch.no_grad():
        expected = net_pa(torch.Tensor(u).unsqueeze(0))[0].numpy()
    np.testing.assert_allclose(plotted["y"], expected, atol=1e-5)


@pytest.mark.parametrize("role", ["PA", "DPD"])
def test_networks_receive_every_model_parameter(monkeypatch, role):
    from steps import networks

    names = [p for p in inspect.signature(models.CoreModel.__init__).parameters if p != "self"]
    received = {}
    monkeypatch.setattr(networks.model, "CoreModel", lambda **kwargs: received.update(kwargs))
    proj = SimpleNamespace(window_size=4, num_dvr_units=3, thx=0.1, thh=0.2, **{
        f"{r}_{name}": (r, name) for r in ("PA", "DPD")
        for name in ("hidden_size", "num_layers", "backbone", "user_definition")})
    networks.build_network(proj, role)
    assert sorted(received) == sorted(names)
    assert received["hidden_size"] == (role, "hidden_size") and received["thx"] == 0.1


def test_steps_build_networks_in_one_place():
    for path in sorted((REPO_ROOT / "steps").glob("*.py")):
        if path.name != "networks.py":
            assert "CoreModel(" not in path.read_text(encoding="utf-8"), path.name
