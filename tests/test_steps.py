"""The four pipeline steps (steps/*.py) must agree on the networks they build and the files they write."""

import inspect
from pathlib import Path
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


@pytest.mark.parametrize("step", ["train_pa", "train_dpd"])
def test_redrawn_epoch_plots_show_their_own_epoch(workdir, monkeypatch, step):
    """The fixed-axis pass once drew every epoch with the final model, and best/ with the last epoch."""
    import project
    from utils import plotting

    opendpd.train_pa(SMOKE_DATASET, **PA, **FRAMES, **BUDGET)       # the surrogate that train_dpd needs
    best, metric = 1, {"train_pa": "NMSE", "train_dpd": "ACLR_AVG"}[step]
    scores = iter([-1.0, -9.0, -5.0, -3.0])         # epoch 1 is the best one and is not a plotted epoch
    calculate = project.calculate_metrics
    monkeypatch.setattr(project, "calculate_metrics", lambda *args, **kwargs: {
        **calculate(*args, **kwargs), metric: next(scores)})
    for name in ("generate_epoch_gifs", "generate_dashboard_html", "plot_training_curves"):
        monkeypatch.setattr(plotting, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(plotting, "needs_full_seq_constellation", lambda name: True)

    model = {"train_pa": "pred_c", "train_dpd": "cascaded_c"}[step]
    drawn = {False: {}, True: {}}

    def record(plot_dir, epoch, prediction, *args, subfolder=None, full_const_data=None, rerender=False, **kwargs):
        drawn[rerender][subfolder or epoch] = (prediction.copy(), full_const_data[model].copy())

    monkeypatch.setattr(plotting, f"generate_epoch_plots_{step}", record)

    options = dict(**PA, **FRAMES, **dict(BUDGET, n_epochs=4), eval_test=0, plot=True, plot_every=2)
    if step == "train_dpd":
        options.update(DPD_backbone="gru", DPD_hidden_size=4)
    getattr(opendpd, step)(SMOKE_DATASET, **options)

    first, redrawn = drawn[False], drawn[True]
    assert set(first) == {0, 2, 3, "best"} and set(redrawn) == {0, best, 2, 3, "best"}
    for key in first:
        for expected, actual in zip(first[key], redrawn[key]):
            np.testing.assert_array_equal(actual, expected, err_msg=f"epoch {key}")
    np.testing.assert_array_equal(redrawn["best"][1], redrawn[best][1])
    assert not np.array_equal(redrawn[0][1], redrawn[3][1])


def test_animations_leave_out_epochs_of_an_earlier_run(workdir, monkeypatch):
    """A shorter run of the same model leaves the later epoch folders of the longer one in place."""
    from PIL import Image
    from utils import plotting

    def draw(plot_dir, epoch, *args, subfolder=None, **kwargs):
        folder = Path(plot_dir, "history", "epochs", f"epoch_{epoch:04d}")
        folder.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (40 * epoch, 0, 0)).save(folder / "psd_val.png")

    monkeypatch.setattr(plotting, "generate_epoch_plots_train_pa", draw)
    monkeypatch.setattr(plotting, "plot_training_curves", lambda *args, **kwargs: None)
    options = dict(**PA, **FRAMES, **BUDGET, eval_test=0, plot=True)
    for epochs in (5, 2):
        opendpd.train_pa(SMOKE_DATASET, **dict(options, n_epochs=epochs))
        (history,) = Path("plots").rglob("history")
        assert Image.open(history / "psd_val.gif").n_frames == epochs
        assert (f"epoch_{4:04d}" in (history / "dashboard.html").read_text(encoding="utf-8")) == (epochs == 5)
    assert (history / "epochs" / "epoch_0004").is_dir()


def test_exports_of_other_datasets_pas_and_labels_are_kept(workdir, capsys):
    """The export goes to a real PA, so another dataset, PA or quantization label must never replace it."""
    dpd = dict(DPD_backbone="qgru", DPD_hidden_size=4, **FRAMES)
    quantized = dict(quant=True, quant_dir_label="w16a16")

    def export(dataset, **options):
        opendpd.train_dpd(**dataset, **options, **BUDGET)
        path = Path(opendpd.run_dpd(**dataset, **options)["output_path"])
        assert path.is_file()
        return path

    built_in, custom = dict(dataset_name=SMOKE_DATASET), dict(dataset_path=str(REPO_ROOT / "datasets" / SMOKE_DATASET),
                                                              dataset_name="Mine")
    other_pa = dict(PA_backbone="dgru", PA_hidden_size=4)
    opendpd.train_pa(**built_in, **PA, **FRAMES, **BUDGET)
    opendpd.train_pa(**built_in, **other_pa, **FRAMES, **BUDGET)
    opendpd.train_pa(**custom, **PA, **FRAMES, **BUDGET)

    first = export(built_in, **dpd, **PA)
    signal = first.read_bytes()
    exports = [first, export(built_in, **dpd, **other_pa), export(custom, **dpd, **PA),
               export(built_in, **dpd, **PA, **quantized)]
    assert first.read_bytes() == signal
    assert sorted(p.resolve() for p in exports) == [p.resolve() for p in _exports(workdir)]
    folder = Path("dpd_out", SMOKE_DATASET, "PA_S_0_M_GRU_H_4_F_50")
    assert first.parent == folder and exports[3].parent == folder / "w16a16"

    capsys.readouterr()
    figures = []                       # they used to replace each other as the signals did
    for dataset, options in ((built_in, {**dpd, **PA}), (built_in, {**dpd, **other_pa}), (custom, {**dpd, **PA}),
                             (built_in, {**dpd, **PA, **quantized})):
        opendpd.run_dpd(**dataset, **options, plot=True)
        figures.append(Path(opendpd.plot_dpd(**dataset, **options)["plot_dir"]))
    assert all((folder / "psd_comparison.png").is_file() for folder in figures) and len(set(figures)) == 4
    assert sorted(p.parent for p in Path("plots").glob("*/run_dpd/**/psd.png")) == sorted(
        Path(str(folder).replace("compare", "run_dpd")) for folder in figures)

    capsys.readouterr()
    old_layout = Path("dpd_out", first.name)
    old_layout.write_text("a signal from an earlier version")
    opendpd.run_dpd(**built_in, **dpd, **PA)
    assert f"{old_layout} comes from an earlier version" in capsys.readouterr().out
