"""Replacements that let the hash-frozen model files run on every device (opendpd/runtime/device_adapters.py)."""

import copy
import os
import subprocess
import sys

import pytest
import torch

from backbones.gmp import GMP
from models import CascadedModel, CoreModel
from opendpd.core.polynomial import PolynomialModel, coefficient_count
from opendpd.runtime import device_adapters
from opendpd.runtime.device_adapters import adapt
from tests.fixtures.devices import mps_usable

needs_mps = pytest.mark.skipif(not mps_usable(), reason="needs an Apple GPU")


@pytest.fixture(autouse=True)
def seeded():
    torch.manual_seed(0)


@pytest.mark.parametrize("backbone", ["lstm", "vdlstm"])
def test_lstm_models_evaluate_a_single_segment_on_the_cpu(backbone):
    """PyTorch 2.16 raises "could not create a primitive"; the APA validation split is one segment."""
    net = adapt(CoreModel(2, 8, 1, backbone), "cpu").eval()
    x = torch.randn(1, 50, 2)
    with torch.no_grad():
        alone = net(x)
        together = net(x.repeat(2, 1, 1))
    assert torch.allclose(alone[0], together[0], atol=1e-6)


@pytest.mark.parametrize("hidden", [8, 16])
def test_tcn_predicts_a_whole_test_split_as_one_sequence_on_the_cpu(hidden):
    """PyTorch 2.16 raises "illegal immediate parameter" from 32,770 samples on."""
    net = adapt(CoreModel(2, hidden, 1, "tcn"), "cpu").eval()
    x = torch.randn(1, 40000, 2)
    with torch.no_grad():
        assert torch.allclose(net(x)[:, :1000], net(x[:, :2000])[:, :1000], atol=1e-6)


def test_onednn_is_only_off_during_the_affected_call():
    seen, state = [], torch.backends.mkldnn.enabled
    run = device_adapters._without_onednn(lambda x: seen.append(torch.backends.mkldnn.enabled), lambda x: x)
    run(None, True), run(None, False)
    assert seen == [False, state] and torch.backends.mkldnn.enabled == state


def test_gmp_replacement_is_the_same_function():
    reference = GMP(memory_length=5, degree=4)
    reference.reset_parameters()
    replaced = copy.deepcopy(reference)
    x = torch.randn(3, 40, 2)
    results = []
    for net, forward in ((reference, GMP.forward), (replaced, device_adapters._gmp_forward)):
        leaf = x.clone().requires_grad_()
        out = forward(net, leaf, None)
        (out * torch.arange(80.).view(40, 2)).sum().backward()
        results.append((out, leaf.grad, net.Weight.grad))
    for a, b in zip(*results):
        assert a.shape == b.shape and (a - b).norm() <= 1e-6 * a.norm()


def test_adapting_keeps_parameters_and_does_not_nest():
    net = CoreModel(2, 8, 1, "vdlstm")
    before = {k: v.clone() for k, v in net.state_dict().items()}
    assert adapt(net, "cpu") is net
    forwards = [m.forward for m in net.modules()]
    adapt(net, "cpu")
    assert [m.forward for m in net.modules()] == forwards
    assert net.state_dict().keys() == before.keys() and all(torch.equal(v, before[k]) for k, v in net.state_dict().items())
    copied = copy.deepcopy(net)
    lstm = next(m for m in copied.modules() if isinstance(m, torch.nn.LSTM))
    assert lstm.forward.__self__ is lstm


def test_a_matrix_backend_chosen_by_the_user_is_kept(monkeypatch):
    monkeypatch.setenv("PYTORCH_MPS_PREFER_METAL", "0")
    device_adapters.prepare_mps()
    assert os.environ["PYTORCH_MPS_PREFER_METAL"] == "0"
    monkeypatch.delenv("PYTORCH_MPS_PREFER_METAL")
    device_adapters.prepare_mps()
    assert os.environ["PYTORCH_MPS_PREFER_METAL"] == "1"


@needs_mps
@pytest.mark.parametrize("key, params", [("mp_ls", {"K": 3, "Q": 2, "rcond": 0.0}),
                                         ("gmp_ls", {"Ka": 2, "La": 2, "Kb": 1, "Lb": 1, "Mb": 1, "Kc": 1, "Lc": 1, "Mc": 1, "rcond": 0.0})])
def test_least_squares_models_follow_a_cascade_to_mps(key, params):
    weights = torch.randn(coefficient_count(key, params), dtype=torch.complex128).numpy() * 0.1
    x = 0.3 * torch.randn(2, 50, 2)
    cascade = CascadedModel(PolynomialModel(key, params, weights), CoreModel(2, 8, 1, "gru"))
    with torch.no_grad():
        expected = cascade(x)
        actual = adapt(cascade.to("mps"), "mps")(x.to("mps"))
    assert actual.device.type == "mps" and torch.allclose(actual.cpu(), expected, atol=1e-5)


@needs_mps
def test_gmp_trains_on_mps_like_on_the_cpu():
    reference = CoreModel(2, 8, 1, "gmp")
    moved = adapt(copy.deepcopy(reference).to("mps"), "mps")
    x = 0.3 * torch.randn(4, 60, 2)
    reference(x).square().sum().backward()
    moved(x.to("mps")).square().sum().backward()
    assert torch.allclose(moved.backbone.Weight.grad.cpu(), reference.backbone.Weight.grad, rtol=1e-4, atol=1e-5)


@needs_mps
def test_width_four_trains_on_the_default_batch_without_hanging():
    """16 frames of 200 samples and a width-4 output layer never returned from Apple's matrix product."""
    code = ("import torch; from models import CoreModel; from opendpd.runtime.device_adapters import adapt\n"
            "net = adapt(CoreModel(2, 4, 1, 'tres_gru').to('mps'), 'mps')\n"
            "net(torch.randn(16, 200, 2, device='mps')).square().sum().backward()\n"
            "print(all(bool(p.grad.isfinite().all()) for p in net.parameters()))")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    env.pop("PYTORCH_MPS_PREFER_METAL", None)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60)
    assert done.stdout.split()[-1:] == ["True"], done.stderr[-2000:]
