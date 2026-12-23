"""Replacements that let the hash-frozen model files run on every device (opendpd/runtime/device_adapters.py)."""

import copy
import io
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from backbones.deltagru import DeltaGRULayer
from backbones.gmp import GMP
from models import CascadedModel, CoreModel
from opendpd.core.polynomial import PolynomialModel, coefficient_count
from opendpd.core.registry import list_models
from opendpd.services.capabilities import covered_on_mps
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


@pytest.mark.parametrize("backbone, steps", [("lstm", 50), ("vdlstm", 50), ("tcn", 40000), ("gmp", 50), ("tres_gru", 50),
                                             ("deltagru", 50), ("tres_deltagru", 50)])
def test_a_net_adapted_for_mps_still_works_after_a_plain_cpu(monkeypatch, backbone, steps):
    """The evaluation of a streaming DPD on MPS moves the PA model back with ``.cpu()`` and scores a single segment."""
    monkeypatch.setenv("PYTORCH_MPS_PREFER_METAL", "1")
    reference = CoreModel(2, 8, 1, backbone).eval()
    returned = adapt(copy.deepcopy(reference), "mps")
    x = 0.3 * torch.randn(1, steps, 2)
    if mps_usable():
        returned = returned.to("mps").cpu()
    with torch.no_grad():
        # Only LSTMs need the batch-one oneDNN workaround. Changing batch geometry
        # on DeltaGRU also changes CPU rounding over the recurrent steps.
        expected = (reference(x.repeat(2, 1, 1))[:1] if backbone in {"lstm", "vdlstm"}
                    else adapt(reference, "cpu")(x))
        assert torch.allclose(returned(x), expected, atol=1e-6)


def test_onednn_is_only_off_during_the_affected_call():
    seen, state = [], torch.backends.mkldnn.enabled

    class Probe(torch.nn.Module):
        def forward(self, x):
            seen.append(torch.backends.mkldnn.enabled)
            if x is not None and len(seen) == 1:
                raise RuntimeError("could not create a primitive")
    device_adapters._without_onednn(lambda x: True, Probe(), "fails with oneDNN")
    assert seen == [state, False] and torch.backends.mkldnn.enabled == state
    seen.clear()
    for affected in (True, False):                              # where the call works, nothing changes
        device_adapters._without_onednn(lambda x: affected, Probe(), None)
    assert seen == [state, state]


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


def test_gmp_replacement_does_not_expand_its_windows():
    """A window of lags for every tap took 121 numbers per sample and power, over a gigabyte for 64 frames of 500."""
    net, sizes = GMP(), []
    net.reset_parameters()

    class Allocations(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor) and not func.is_view:
                sizes.append(result.numel())
            return result
    with Allocations():
        device_adapters._gmp_forward(net, torch.randn(2, 300, 2)).sum().backward()
    assert net.Weight.grad is not None and max(sizes) < 1.5 * net.memory_length * 600


def test_adapting_keeps_parameters_and_does_not_nest():
    net = CoreModel(2, 8, 1, "vdlstm")
    before = {k: v.clone() for k, v in net.state_dict().items()}
    assert adapt(net, "cpu") is net
    forwards = [m.forward for m in net.modules()]
    adapt(net, "cpu")
    assert [m.forward for m in net.modules()] == forwards
    assert net.state_dict().keys() == before.keys() and all(torch.equal(v, before[k]) for k, v in net.state_dict().items())


def first(out):
    return out[0] if isinstance(out, tuple) else out


def build_replaced(kind):
    """A module whose replacement ends in the original forward, its input shape and the device it is replaced on."""
    if kind == "polynomial":
        return PolynomialModel("mp_ls", {"K": 3, "Q": 2, "rcond": 0.0}, np.ones(6, dtype=np.complex128)), (2, 30, 2), "mps"
    if kind == "deltagru":
        layer = DeltaGRULayer(6, 8, 2, 0.05, 0.02)                              # the kernel takes one layer
        layer.debug = 0
        return layer, (2, 30, 6), "mps"
    return {"lstm": lambda: (torch.nn.LSTM(3, 8, batch_first=True), (1, 30, 3), "cpu"),
            "conv": lambda: (torch.nn.Conv1d(8, 8, 3, groups=8), (2, 8, 30), "cpu"),
            "gru": lambda: (torch.nn.GRU(3, 8, batch_first=True, bidirectional=True), (2, 30, 3), "mps")}[kind]()


REPLACED = ["lstm", "conv"] + [pytest.param(k, marks=needs_mps) for k in ("gru", "deltagru", "polynomial")]


@pytest.mark.parametrize("kind", REPLACED)
def test_a_copy_of_an_adapted_net_computes_with_its_own_weights(kind):
    """The live preview copies the net it trains. The copy used to run the weights of the original."""
    module, shape, device = build_replaced(kind)
    fresh = copy.deepcopy(module).to(device)
    copied = copy.deepcopy(adapt(module.to(device), device))
    changed = {k: 0.5 * v + 0.1 for k, v in module.state_dict().items()}
    copied.load_state_dict(changed), adapt(fresh, device).load_state_dict(changed)
    x = 0.3 * torch.randn(shape, device=device)
    with torch.no_grad():
        assert torch.equal(first(copied(x)), first(fresh(x))) and not torch.equal(first(copied(x)), first(module(x)))
    assert copied.state_dict().keys() == module.state_dict().keys() and type(copied) is type(module)


@pytest.mark.parametrize("kind", REPLACED[:-1])            # the polynomial class is local to a function
def test_an_adapted_net_can_be_pickled(kind):
    module, shape, device = build_replaced(kind)
    adapt(module.to(device), device)
    buffer = io.BytesIO()
    torch.save(module, buffer)
    buffer.seek(0)
    loaded, x = torch.load(buffer, weights_only=False), torch.randn(shape, device=device)
    with torch.no_grad():
        assert torch.equal(first(loaded(x)), first(module(x)))
        for p in module.parameters():
            p.zero_()
        assert not torch.equal(first(loaded(x)), first(module(x)))


@needs_mps
def test_an_adapted_gru_takes_its_arguments_by_name():
    net = adapt(torch.nn.GRU(3, 8, batch_first=True).to("mps"), "mps")
    x, state = torch.randn(2, 10, 3, device="mps"), torch.randn(1, 2, 8, device="mps")
    assert torch.equal(net(input=x, hx=state)[0], net(x, state)[0])


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("shape", [(5, 4), (3, 7, 4)])
def test_linear_layers_get_their_gradient_from_a_plain_product_where_pytorch_needs_it(monkeypatch, bias, shape):
    """PyTorch 2.13, the lowest supported version, never returned from the gradient of a width-4 output layer on MPS."""
    reference = torch.nn.Linear(4, 2, bias=bias)
    monkeypatch.setattr(device_adapters, "LINEAR_IGNORES_METAL", False)
    assert ("forward" in vars(adapt(copy.deepcopy(reference), "mps"))) == bias
    monkeypatch.setattr(device_adapters, "LINEAR_IGNORES_METAL", True)
    moved = adapt(copy.deepcopy(reference), "mps")
    assert "forward" in vars(moved) and moved.state_dict().keys() == reference.state_dict().keys()
    x = torch.randn(shape)
    for net in (reference, moved):
        net(x).square().sum().backward()
    assert torch.allclose(moved(x), reference(x))
    for p, q in zip(moved.parameters(), reference.parameters()):
        assert torch.allclose(p.grad, q.grad, rtol=1e-5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=needs_mps)])
def test_mps_adapter_preserves_a_nonzero_linear_bias_and_its_gradient(device, monkeypatch):
    # A recurrent projection can acquire a bias during training even if it starts at zero.
    monkeypatch.setattr(device_adapters, "LINEAR_IGNORES_METAL", False)
    layer = torch.nn.Linear(8, 2).to(device)
    with torch.no_grad():
        layer.bias.copy_(torch.tensor([0.125, -0.25], device=device))
    moved = adapt(layer, "mps")
    assert "forward" in vars(moved)
    out = moved(torch.zeros(4, 60, 8, device=device))
    torch.testing.assert_close(out.cpu(), torch.tensor([0.125, -0.25]).expand_as(out), rtol=0, atol=0)
    out.sum().backward()
    torch.testing.assert_close(moved.bias.grad.cpu(), torch.tensor([240., 240.]), rtol=0, atol=0)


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
@pytest.mark.parametrize("key", [m.key for m in list_models() if covered_on_mps(m)])
def test_every_trainable_model_computes_the_same_on_mps(key):
    """Outputs and gradients. Least-squares models are above; streaming variants are computed on the CPU only."""
    reference = CoreModel(2, 8, 1, key, num_dvr_units=4).train()
    moved = adapt(copy.deepcopy(reference).to("mps"), "mps")
    x, target = 0.3 * torch.randn(4, 60, 2), 0.3 * torch.randn(4, 60, 2)
    outputs = [net(x.to(device)) for net, device in ((reference, "cpu"), (moved, "mps"))]
    for out in outputs:
        torch.nn.functional.mse_loss(out, target.to(out.device)).backward()
    assert torch.allclose(outputs[1].cpu(), outputs[0], atol=1e-5)
    scale = max(float(p.grad.abs().max()) for p in reference.parameters())
    for (name, p), q in zip(reference.named_parameters(), moved.parameters()):
        assert torch.allclose(q.grad.cpu(), p.grad, atol=2e-4 * scale), name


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
