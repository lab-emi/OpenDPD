"""Unit tests for expanded torch.optim optimizer support and LBFGS closure stepping."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from arguments import build_parser
from models import CascadedModel, CoreModel
from modules.train_funcs import net_train
from project import Project

NEW_OPTIMIZERS = [
    ("adadelta", torch.optim.Adadelta),
    ("adafactor", torch.optim.Adafactor),
    ("adagrad", torch.optim.Adagrad),
    ("adamax", torch.optim.Adamax),
    ("asgd", torch.optim.ASGD),
    ("lbfgs", torch.optim.LBFGS),
    ("nadam", torch.optim.NAdam),
    ("radam", torch.optim.RAdam),
    ("rprop", torch.optim.Rprop),
]


def _make_project(opt_type: str, lr: float = 1e-2) -> Project:
    proj = object.__new__(Project)
    proj.opt_type = opt_type
    proj.lr = lr
    proj.decay_factor = 0.5
    proj.patience = 2
    proj.lr_end = 1e-5
    return proj


def _make_cascaded_dpd(device: torch.device) -> CascadedModel:
    torch.manual_seed(0)
    dpd = CoreModel(input_size=2, hidden_size=4, num_layers=1, backbone_type="gru")
    pa = CoreModel(input_size=2, hidden_size=4, num_layers=1, backbone_type="gru")
    cascaded = CascadedModel(dpd_model=dpd, pa_model=pa)
    cascaded.freeze_pa_model()
    return cascaded.to(device)


@pytest.mark.parametrize("opt_name,opt_cls", NEW_OPTIMIZERS)
def test_parser_and_build_optimizer_only_tracks_trainable_params(opt_name, opt_cls):
    args = build_parser().parse_args(["--opt_type", opt_name])
    assert args.opt_type == opt_name

    cascaded = _make_cascaded_dpd(torch.device("cpu"))
    proj = _make_project(opt_name)
    optimizer, scheduler = proj.build_optimizer(cascaded)

    assert isinstance(optimizer, opt_cls)
    tracked_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    expected_ids = {id(p) for p in cascaded.dpd_model.parameters()}
    frozen_ids = {id(p) for p in cascaded.pa_model.parameters()}
    assert tracked_ids == expected_ids
    assert tracked_ids.isdisjoint(frozen_ids)

    scheduler.step(1.0)


@pytest.mark.parametrize("opt_name,_opt_cls", NEW_OPTIMIZERS)
def test_net_train_step_updates_dpd_and_keeps_pa_frozen(opt_name, _opt_cls):
    device = torch.device("cpu")
    cascaded = _make_cascaded_dpd(device)
    dpd_before = [p.detach().clone() for p in cascaded.dpd_model.parameters()]
    pa_before = [p.detach().clone() for p in cascaded.pa_model.parameters()]

    torch.manual_seed(1)
    x = torch.randn(8, 12, 2)
    y = torch.randn(8, 12, 2)
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)

    proj = _make_project(opt_name, lr=1e-2)
    optimizer, _ = proj.build_optimizer(cascaded)
    log: dict = {}

    net_train(
        log=log,
        net=cascaded,
        dataloader=loader,
        optimizer=optimizer,
        criterion=nn.MSELoss(),
        grad_clip_val=5.0,
        device=device,
    )

    assert math.isfinite(float(log["loss"]))
    assert any(
        not torch.equal(before, after)
        for before, after in zip(dpd_before, cascaded.dpd_model.parameters())
    )
    for before, after in zip(pa_before, cascaded.pa_model.parameters()):
        assert torch.equal(before, after)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cuda_graph_training", [False, True])
def test_lbfgs_bypasses_cuda_graph_and_fast_step(cuda_graph_training):
    device = torch.device("cuda")
    cascaded = _make_cascaded_dpd(device)
    torch.manual_seed(2)
    x = torch.randn(8, 12, 2)
    y = torch.randn(8, 12, 2)
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)

    proj = _make_project("lbfgs", lr=1e-2)
    optimizer, _ = proj.build_optimizer(cascaded)
    log: dict = {}

    net_train(
        log=log,
        net=cascaded,
        dataloader=loader,
        optimizer=optimizer,
        criterion=nn.MSELoss(),
        grad_clip_val=5.0,
        device=device,
        cuda_graph_training=cuda_graph_training,
    )

    assert math.isfinite(float(log["loss"]))
    assert not hasattr(optimizer, "_opendpd_fast_step")
