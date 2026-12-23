"""Fused Metal GRU, DeltaGRU and LSTM against PyTorch or the eager cells in float64 on the CPU (needs an Apple GPU)."""

import copy

import pytest
import torch
from torch.autograd import forward_ad
from torch.func import functional_call
from torch.utils._python_dispatch import TorchDispatchMode

from backbones import deltagru, metal_deltagru, metal_gru, metal_lstm, tres_deltagru
from opendpd.runtime.device_adapters import adapt
from tests.fixtures.devices import mps_usable

pytestmark = pytest.mark.skipif(not mps_usable(), reason="needs an Apple GPU")
STATISTICS = ("num_dx_zeros", "num_dx_numel", "num_dh_zeros", "num_dh_numel")


@pytest.fixture(autouse=True)
def seeded():
    torch.manual_seed(0)


def run(net, inputs, cotangents, dtype, device):
    """Outputs, then the gradients of the inputs, then those of the parameters."""
    leaves = [t.to(dtype).to(device).detach().clone().requires_grad_() for t in inputs]
    out = net(*leaves)
    outs = list(out) if isinstance(out, tuple) else [out]
    sum((o * c.to(dtype).to(device)).sum() for o, c in zip(outs, cotangents)).backward()
    return outs + [t.grad for t in leaves] + [p.grad for p in net.parameters()]


def assert_close(actual, expected, tolerance=2e-6):
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert (a is None) == (e is None)
        if e is not None:
            a, e = a.detach().cpu().double(), e.detach().double()
            assert a.shape == e.shape
            assert (a - e).norm() <= tolerance * e.norm().clamp_min(1e-12)


def operations(fn):
    """How many PyTorch operations ``fn`` issues."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        fn()
    return sum(e.count for e in profile.key_averages() if e.key.startswith("aten::"))


def fused_calls(monkeypatch):
    """The (first step, end, all steps) of every dispatch."""
    calls, original = [], metal_gru.dispatch
    span = lambda args: next(a for a in args[4:] if isinstance(a, tuple) and len(a) == 3)      # noqa: E731
    record = lambda *args: (calls.append(span(args)), original(*args))[1]                      # noqa: E731
    monkeypatch.setattr(metal_gru, "dispatch", record)
    monkeypatch.setattr(metal_deltagru, "dispatch", record)
    monkeypatch.setattr(metal_lstm, "dispatch", record)
    return calls


@pytest.mark.parametrize("batch, steps, inputs, hidden, layers, bias", [
    (16, 200, 6, 16, 1, False), (5, 37, 6, 3, 1, True), (4, 50, 6, 4, 2, True), (3, 64, 2, 1, 1, True),
    (1, 3000, 4, 23, 1, True), (2, 40, 6, 128, 1, True)])
def test_gru_outputs_and_gradients(monkeypatch, batch, steps, inputs, hidden, layers, bias):
    reference = torch.nn.GRU(inputs, hidden, layers, batch_first=True, bias=bias).double()
    fused = adapt(copy.deepcopy(reference).float().to("mps"), "mps")
    calls = fused_calls(monkeypatch)
    state = torch.randn(layers, batch, hidden)
    data = [torch.randn(batch, steps, inputs), state], [torch.randn(batch, steps, hidden), torch.randn_like(state)]
    assert_close(run(fused, *data, torch.float32, "mps"), run(reference, *data, torch.float64, "cpu"))
    assert len(calls) == 2 * layers                       # one dispatch forward and one back for every layer


def delta_layer(kind, inputs, hidden, thresholds):
    layer = {"tres": tres_deltagru, "delta": deltagru}[kind].DeltaGRULayer(inputs, hidden, 1, *thresholds)
    if kind == "delta":
        layer.reset_parameters()
        for name, p in layer.named_parameters():
            if "bias" in name:
                torch.nn.init.normal_(p, 0, 0.3)
    layer.debug, layer.statistics = 1, dict.fromkeys(STATISTICS, 0)
    return layer


@pytest.mark.parametrize("with_states", [False, True])
@pytest.mark.parametrize("hidden, thresholds", [(16, (0, 0)), (3, (0.05, 0.02)), (15, (0.1, 0.05)), (40, (0.05, 0.02))])
@pytest.mark.parametrize("kind", ["tres", "delta"])
def test_deltagru_outputs_gradients_and_sparsity(monkeypatch, kind, hidden, thresholds, with_states):
    reference = delta_layer(kind, 6, hidden, thresholds).double()
    fused = adapt(copy.deepcopy(reference).float().to("mps"), "mps")
    calls = fused_calls(monkeypatch)
    inputs = [torch.cumsum(0.05 * torch.randn(4, 120, 6), 1)]
    if with_states:
        inputs += [0.3 * torch.randn(1, 4, width) for width in (max(6, hidden), hidden, hidden, hidden, 3 * hidden)]
    cotangent = [torch.randn(4, 120, hidden)]
    assert_close(run(fused, inputs, cotangent, torch.float32, "mps"), run(reference, inputs, cotangent, torch.float64, "cpu"))
    assert {k: int(v) for k, v in fused.statistics.items()} == {k: int(v) for k, v in reference.statistics.items()}
    assert len(calls) == 2


def layer_of(kind, hidden=8, thresholds=(0.05, 0.02)):
    return torch.nn.GRU(6, hidden, batch_first=True) if kind == "gru" else delta_layer(kind, 6, hidden, thresholds)


def first(out):
    return out[0] if isinstance(out, tuple) else out


@pytest.mark.parametrize("batch, hidden", [(1, 8), (30, 8), (3, 40), (60, 40)])      # the wider layer stores its cotangents
@pytest.mark.parametrize("kind", ["gru", "tres", "delta"])
def test_split_dispatches_give_the_result_of_a_single_one(monkeypatch, kind, batch, hidden):
    fused = adapt(layer_of(kind, hidden).to("mps"), "mps")
    data = [torch.cumsum(0.05 * torch.randn(batch, 250, 6), 1)], [torch.randn(batch, 250, hidden)]
    calls = fused_calls(monkeypatch)
    whole = run(fused, *data, torch.float32, "mps")
    assert calls == [(0, 250, 250)] * 2
    fused.zero_grad(), calls.clear()
    monkeypatch.setattr(metal_gru, "MAX_DISPATCH_US", 80 * metal_gru.step_us(20, 6, hidden, backward=True))
    if hidden > metal_gru.REGISTER_HIDDEN:
        monkeypatch.setattr(metal_gru, "MAX_GRADIENT_FLOATS", 60 * 30 * (5 * hidden + 6))
    split = run(fused, *data, torch.float32, "mps")
    assert torch.equal(split[0], whole[0])
    # Both sides are single precision and add the parameter gradients in another order.
    assert_close(split, [None if t is None else t.cpu() for t in whole], 5e-6)
    expected = []
    for backward in (False, True):
        size = metal_gru.span_steps(batch, 6, hidden, backward)
        spans = [(start, min(start + size, 250), 250) for start in range(0, 250, size)]
        expected += reversed(spans) if backward else spans
    assert calls == expected and len(calls) > 3
    calls.clear()
    with torch.no_grad():
        assert torch.equal(first(fused(data[0][0].to("mps"))), whole[0])
    assert calls == [span for span in expected if span in calls] and calls[-1][1] == 250


@pytest.mark.parametrize("kind", ["gru", "tres", "delta"])
def test_a_long_inference_allocates_its_output_once(monkeypatch, kind):
    """The parts of a long sequence used to be collected and then copied together."""
    fused = adapt(layer_of(kind).to("mps"), "mps")
    x = torch.randn(1, 50_000, 6, device="mps")
    monkeypatch.setattr(metal_gru, "MAX_DISPATCH_US", 5000 * metal_gru.step_us(1, 6, 8, backward=True))
    calls = fused_calls(monkeypatch)
    sizes = []

    class Allocations(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor) and not func.is_view:
                sizes.append(result.numel())
            return result
    with torch.no_grad(), Allocations():
        out = first(fused(x))
    assert len(calls) > 2 and out.shape[1] == 50_000 and sum(sizes) < 1.01 * out.numel()


@pytest.mark.parametrize("kind", ["gru", "tres", "delta"])
def test_nan_reaches_every_later_output(kind):
    fused = adapt(layer_of(kind).to("mps"), "mps")
    x = torch.randn(1, 20, 6)
    x[0, 5, 2] = float("nan")
    out = first(fused(x.to("mps")))
    assert torch.isfinite(out[0, :5]).all() and torch.isnan(out[0, 5:]).all()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("kind", ["gru", "tres", "delta"])
def test_a_corrupt_sample_shows_where_it_shows_on_the_cpu(kind, value):
    """An infinite input saturates the gates of a GRU for one step, but stays in the accumulators of a DeltaGRU."""
    reference = layer_of(kind)
    fused = adapt(copy.deepcopy(reference).to("mps"), "mps")
    x = torch.randn(2, 12, 6)
    x[0, 5, 2] = value
    data = [x], [torch.randn(2, 12, 8)]
    for a, e in zip(run(fused, *data, torch.float32, "mps"), run(reference, *data, torch.float32, "cpu")):
        assert torch.equal(a.isfinite().cpu(), e.isfinite())


def test_frozen_weights_and_plain_inputs_get_no_gradient():
    net = adapt(torch.nn.GRU(6, 8, batch_first=True).to("mps"), "mps")
    x = torch.randn(2, 30, 6, device="mps")
    net(x)[0].sum().backward()
    assert x.grad is None and all(p.grad is not None for p in net.parameters())
    frozen = adapt(copy.deepcopy(net), "mps").requires_grad_(False)
    frozen.zero_grad()
    leaf = x.clone().requires_grad_()
    frozen(leaf)[0].sum().backward()
    assert leaf.grad is not None and all(p.grad is None for p in frozen.parameters())


def test_operation_count_does_not_grow_with_the_sequence():
    """The eager cells issue thousands of operations per batch; that is what made them slower than the CPU."""
    for layer in (torch.nn.GRU(6, 8, batch_first=True), delta_layer("tres", 6, 8, (0, 0)), delta_layer("delta", 6, 8, (0, 0))):
        fused = adapt(layer.to("mps"), "mps")

        def step(steps):
            first(fused(torch.zeros(2, steps, 6, device="mps", requires_grad=True))).sum().backward()
        step(20)
        assert operations(lambda: step(20)) == operations(lambda: step(400)) < 250


@pytest.mark.parametrize("change", ["switch", "bidirectional", "dropout", "width", "unbatched", "double"])
def test_unsupported_calls_stay_with_pytorch(monkeypatch, change):
    if change == "switch":
        monkeypatch.setenv("OPENDPD_DISABLE_METAL_RNN", "1")
    options = {"bidirectional": {"bidirectional": True}, "dropout": {"num_layers": 2, "dropout": 0.5}}.get(change, {})
    net = adapt(torch.nn.GRU(3, 257 if change == "width" else 4, batch_first=True, **options).to("mps"), "mps")
    calls = fused_calls(monkeypatch)
    x = torch.randn((10, 3) if change == "unbatched" else (2, 10, 3), device="mps")
    if change == "double":
        assert not metal_gru.can_use_metal_rnn(x.cpu().double(), 4)
    else:
        assert torch.isfinite(net(x)[0]).all()
    assert not calls


def test_a_batch_too_large_for_one_step_of_a_deeper_layer_stays_with_pytorch(monkeypatch):
    """The input of a second layer is as wide as the layer, so one step of it can cost more than one of the first."""
    net = adapt(torch.nn.GRU(1, 40, 2, batch_first=True).to("mps"), "mps")
    monkeypatch.setattr(metal_gru, "MAX_DISPATCH_US", 1.01 * metal_gru.step_us(3, 1, 40, backward=True))
    calls = fused_calls(monkeypatch)
    out = net(torch.randn(3, 5, 1, device="mps"))[0]
    out.sum().backward()
    assert torch.isfinite(out).all() and not calls


def test_second_order_gradients_are_refused_instead_of_wrong():
    net = adapt(torch.nn.GRU(3, 4, batch_first=True).to("mps"), "mps")
    x = torch.randn(1, 5, 3, device="mps", requires_grad=True)
    grad, = torch.autograd.grad(net(x)[0].square().sum(), x, create_graph=True)
    with pytest.raises(RuntimeError, match="once_differentiable"):
        grad.sum().backward()


@pytest.mark.parametrize("backbone", ["gru", "dgru", "qgru", "qgru_amp1", "tres_gru", "tres_deltagru", "deltagru"])
def test_backbones_train_through_the_fused_kernels(monkeypatch, backbone):
    from models import CoreModel

    reference = CoreModel(2, 8, 1, backbone, thx=0.01, thh=0.01)
    fused = adapt(copy.deepcopy(reference).to("mps"), "mps")
    calls = fused_calls(monkeypatch)
    x, cotangent = [0.3 * torch.randn(3, 60, 2)], [torch.randn(3, 60, 2)]
    assert_close(run(fused, x, cotangent, torch.float32, "mps"), run(reference, x, cotangent, torch.float32, "cpu"), 2e-5)
    assert len(calls) == 2


@pytest.mark.parametrize("backbone", ["gru", "tres_gru", "tres_deltagru", "deltagru", "lstm", "tcn", "gmp"])
def test_training_steps_repeat_bit_for_bit_under_strict_determinism(backbone):
    """``--re_level hard``: since PyTorch 2.15 a nondeterministic MPS operation raises in this mode."""
    from models import CoreModel

    x = 0.3 * torch.randn(4, 50, 2, device="mps")
    initial = CoreModel(2, 8, 1, backbone).to("mps")
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        results = []
        for _ in range(2):
            net = adapt(copy.deepcopy(initial), "mps")
            optimizer = torch.optim.AdamW(net.parameters(), 1e-3)
            for _ in range(3):
                optimizer.zero_grad()
                net(x).square().mean().backward()
                optimizer.step()
            results.append([p.detach().cpu() for p in net.parameters()])
    finally:
        torch.use_deterministic_algorithms(before)
    assert all(torch.equal(a, b) for a, b in zip(*results))


def lstm_pair(*size, **options):
    """A double-precision LSTM on the CPU and its fused copy."""
    reference = torch.nn.LSTM(*size, **{"batch_first": True, **options}).double()
    return reference, adapt(copy.deepcopy(reference).float().to("mps"), "mps")


def lstm_outputs(net, x, states, dtype, device):
    with torch.no_grad():
        out, (h, c) = net(x.to(device, dtype), states and tuple(s.to(device, dtype) for s in states))
    return [out, h, c]


@pytest.mark.parametrize("with_states", [False, True])
@pytest.mark.parametrize("batch, steps, inputs, hidden, layers, bias", [
    (16, 200, 6, 16, 1, False), (5, 37, 6, 3, 1, True), (4, 50, 6, 4, 2, True), (3, 64, 2, 1, 1, True),
    (1, 3000, 4, 23, 1, True), (15, 2560, 2, 15, 1, True), (2, 300, 6, 128, 3, True), (3, 1, 8, 5, 1, True)])
def test_lstm_inference(monkeypatch, batch, steps, inputs, hidden, layers, bias, with_states):
    reference, fused = lstm_pair(inputs, hidden, layers, bias=bias)
    calls = fused_calls(monkeypatch)
    x = torch.randn(batch, steps, inputs)
    states = tuple(torch.randn(layers, batch, hidden) for _ in range(2)) if with_states else None
    before = states and [s.clone() for s in states]
    assert_close(lstm_outputs(fused, x, states, torch.float32, "mps"), lstm_outputs(reference, x, states, torch.float64, "cpu"))
    assert calls == [(0, steps, steps)] * layers
    if with_states:                                       # the cell state handed in is not the buffer that is written
        on_gpu = tuple(s.to("mps") for s in states)
        with torch.no_grad():
            fused(x.to("mps"), on_gpu)
        assert all(torch.equal(a.cpu(), b) for a, b in zip(on_gpu, before))


@pytest.mark.parametrize("batch, layers", [(1, 1), (30, 2)])
def test_split_lstm_dispatches_give_the_result_of_a_single_one(monkeypatch, batch, layers):
    _, fused = lstm_pair(6, 8, layers)
    x = torch.randn(batch, 250, 6)
    calls = fused_calls(monkeypatch)
    whole = lstm_outputs(fused, x, None, torch.float32, "mps")
    calls.clear()
    monkeypatch.setattr(metal_gru, "MAX_DISPATCH_US", 80 * metal_gru.step_us(batch, 8, 8, backward=False))
    split = lstm_outputs(fused, x, None, torch.float32, "mps")
    assert all(torch.equal(a, b) for a, b in zip(split, whole))
    expected = []
    for inputs in (6, 8)[:layers]:
        size = metal_gru.span_steps(batch, inputs, 8, backward=False, cost=metal_lstm.COST)
        assert size < 100
        expected += [(start, min(start + size, 250), 250) for start in range(0, 250, size)]
    assert calls == expected


def test_an_lstm_cell_may_grow_without_bound():
    """Unlike a GRU state the cell is a running sum: with open gates it passes any argument exp can take."""
    reference, _ = lstm_pair(1, 2)
    with torch.no_grad():
        for name, p in reference.named_parameters():
            p.fill_(0 if "weight" in name else 20)
    fused = adapt(copy.deepcopy(reference).float().to("mps"), "mps")
    results = [lstm_outputs(net, torch.zeros(1, 1000, 1), None, dtype, device)
               for net, dtype, device in ((fused, torch.float32, "mps"), (reference, torch.float64, "cpu"))]
    assert_close(*results)
    assert results[0][2].min() > 990


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_corrupt_sample_shows_in_an_lstm_where_it_shows_on_the_cpu(value):
    reference, fused = lstm_pair(6, 8)
    x = torch.randn(2, 12, 6)
    x[0, 5, 2] = value
    for a, e in zip(lstm_outputs(fused, x, None, torch.float32, "mps"), lstm_outputs(reference, x, None, torch.float64, "cpu")):
        assert torch.equal(a.isfinite().cpu(), e.isfinite())


@pytest.mark.parametrize("leaf", ["weights", "input", "state"])
def test_an_lstm_that_needs_a_gradient_stays_with_pytorch(monkeypatch, leaf):
    reference, fused = lstm_pair(6, 8)
    calls, grads = fused_calls(monkeypatch), []
    x, h, c = torch.randn(3, 20, 6), torch.randn(1, 3, 8), torch.randn(1, 3, 8)
    for net, dtype, device in ((fused, torch.float32, "mps"), (reference, torch.float64, "cpu")):
        net.requires_grad_(leaf == "weights")
        data = [t.to(dtype).to(device).detach().clone() for t in (x, h, c)]
        wanted = net.weight_hh_l0 if leaf == "weights" else data[0 if leaf == "input" else 2].requires_grad_()
        net(data[0], (data[1], data[2]))[0].square().sum().backward()
        grads.append([wanted.grad])
    assert_close(*grads, 5e-6)
    assert not calls
    fused.requires_grad_(False)(x.to("mps"))               # nothing to differentiate, although gradients are enabled
    assert len(calls) == 1


@pytest.mark.parametrize("change", ["switch", "bidirectional", "projection", "dropout", "width", "unbatched", "time first"])
def test_unsupported_lstm_calls_stay_with_pytorch(monkeypatch, change):
    if change == "switch":
        monkeypatch.setenv("OPENDPD_DISABLE_METAL_RNN", "1")
    options = {"bidirectional": {"bidirectional": True}, "projection": {"proj_size": 2}, "time first": {"batch_first": False},
               "dropout": {"num_layers": 2, "dropout": 0.5}}.get(change, {})
    net = adapt(torch.nn.LSTM(3, 257 if change == "width" else 4, **{"batch_first": True, **options}).to("mps"), "mps")
    calls = fused_calls(monkeypatch)
    try:
        with torch.no_grad():
            out = net(torch.randn((10, 3) if change == "unbatched" else (2, 10, 3), device="mps"))[0]
        assert torch.isfinite(out).all()
    except (RuntimeError, NotImplementedError) as error:   # PyTorch's own limit, not an answer of the kernel
        assert change == "projection", error
    assert not calls


@pytest.mark.parametrize("backbone", ["lstm", "vdlstm"])
def test_lstm_models_are_applied_with_the_fused_kernel(monkeypatch, backbone):
    from models import CoreModel

    net = CoreModel(2, 15, 1, backbone).eval()
    fused, native = (adapt(copy.deepcopy(net).to("mps"), "mps") for _ in range(2))
    calls, x = fused_calls(monkeypatch), 0.3 * torch.randn(15, 400, 2)
    with torch.no_grad():
        out = fused(x.to("mps"))
        assert calls == [(0, 400, 400)]
        monkeypatch.setenv("OPENDPD_DISABLE_METAL_RNN", "1")
        assert_close([out], [native(x.to("mps")).cpu()], 5e-6)   # both sides are single precision
        assert_close([out], [net(x)], 5e-6)
    assert len(calls) == 1


def recurrent(kind):
    if kind == "lstm":
        return lstm_pair(6, 8)
    reference = layer_of(kind).double()
    return reference, adapt(copy.deepcopy(reference).float().to("mps"), "mps")


def negated(t):
    """``t`` as a view that only carries the minus sign, like the imaginary part of a conjugate."""
    view = torch.complex(torch.zeros_like(t), -t).conj().imag
    assert view.is_neg() and torch.equal(view, t)
    return view


@pytest.mark.parametrize("kind", ["gru", "tres", "delta", "lstm"])
def test_a_view_that_carries_a_minus_sign_keeps_it(monkeypatch, kind):
    reference, fused = recurrent(kind)
    calls = fused_calls(monkeypatch)
    x, g = torch.randn(3, 20, 6), torch.randn(3, 20, 8)
    if kind == "lstm":
        states = tuple(torch.randn(1, 3, 8) for _ in range(2))
        with torch.no_grad():
            out, (h, c) = fused(negated(x.to("mps")), tuple(negated(s.to("mps")) for s in states))
        assert_close([out, h, c], lstm_outputs(reference, x, states, torch.float64, "cpu"))
        assert len(calls) == 1
        return
    results = []
    for net, dtype, device, view in ((fused, torch.float32, "mps", negated), (reference, torch.float64, "cpu", lambda t: t)):
        leaf = x.to(device, dtype).requires_grad_()
        out = first(net(view(leaf)))
        results.append([out, *torch.autograd.grad(out, leaf, view(g.to(device, dtype)))])
    assert_close(*results)
    assert len(calls) == 2


@pytest.mark.parametrize("kind", ["gru", "lstm"])
def test_weights_swapped_for_one_call_are_used(monkeypatch, kind):
    """``functional_call`` and ``parametrize`` replace the parameters without telling the list that PyTorch keeps."""
    reference, fused = recurrent(kind)
    calls, x = fused_calls(monkeypatch), torch.randn(3, 20, 6)
    other = {name: torch.randn_like(p) for name, p in reference.named_parameters()}
    with torch.no_grad():
        for _ in range(2):                                # with the new weights, then with its own again
            swapped = functional_call(fused, {k: v.to("mps", torch.float32) for k, v in other.items()}, (x.to("mps"),))[0]
            assert_close([swapped, fused(x.to("mps"))[0]], [functional_call(reference, other, (x.double(),))[0],
                                                            reference(x.double())[0]])
    assert len(calls) == 4


def test_an_lstm_reads_transposed_inputs_and_states():
    reference, fused = lstm_pair(6, 8, 2)
    x, states = torch.randn(6, 20, 3), tuple(torch.randn(8, 3, 2) for _ in range(2))
    turned = x.transpose(0, 2), tuple(s.permute(2, 1, 0) for s in states)
    with torch.no_grad():
        out, (h, c) = fused(x.to("mps").transpose(0, 2), [s.to("mps").permute(2, 1, 0) for s in states])
    assert_close([out, h, c], lstm_outputs(reference, *turned, torch.float64, "cpu"))


@pytest.mark.parametrize("wrong", ["input", "state", "states in one tensor"])
def test_an_lstm_refuses_what_pytorch_refuses(wrong):
    _, fused = lstm_pair(6, 8)
    x, h = torch.randn(3, 20, 5 if wrong == "input" else 6, device="mps"), torch.randn(1, 3, 8, device="mps")
    states = {"input": (h, h), "state": (h, h[:, :2]), "states in one tensor": torch.stack((h, h))}[wrong]
    with torch.no_grad(), pytest.raises((RuntimeError, TypeError)):
        fused(x, states)


def test_an_lstm_does_not_drop_a_forward_mode_tangent():
    """PyTorch cannot compute it on MPS and says so."""
    _, fused = lstm_pair(6, 8)
    x = torch.randn(1, 5, 6, device="mps")
    fused.requires_grad_(False)
    with forward_ad.dual_level():
        try:
            out = fused(forward_ad.make_dual(x, torch.ones_like(x)))[0]
        except (NotImplementedError, RuntimeError):
            return
        assert forward_ad.unpack_dual(out).tangent is not None
