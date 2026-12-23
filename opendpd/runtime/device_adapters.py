"""Make a built network run, and run fast, on the device it was moved to.

The backbone files are part of the Arena protocol: their bytes are hashed (``opendpd/core/arena.py``) and published
results stop loading when one changes. Device fixes therefore live here and replace ``forward`` on the built modules.
Parameters, state dicts and results are those of the original module, up to float32 rounding.

``adapt(net, device)`` follows every ``net.to(device)``. It covers

* CPU, PyTorch 2.16: oneDNN refuses an LSTM with batch size 1 outside autograd (pytorch#210121) and generates invalid
  code for a depthwise convolution over more than 32,768 samples. Such a call is repeated without oneDNN; the gradient of such a
  long convolution still fails, but no training frame is that long. An MPS net gets these replacements too, because
  parts of it return to the CPU with a plain ``.cpu()``. Remove them once the lowest supported PyTorch carries the fixes.
* MPS: least-squares models need float64, ``gmp`` concatenates float with complex, and the GRU family has no native
  kernel (``backbones/metal_gru.py``, ``backbones/metal_deltagru.py``). An LSTM has one, but without gradients
  ``backbones/metal_lstm.py`` is several times faster. PyTorch 2.13 also needs another product for the gradient of a
  linear layer. Some PyTorch 2.16 MPS runners omit the bias of a fused linear operator, so biased layers
  add it explicitly. See ``prepare_mps``.
"""

from __future__ import annotations

import functools
import os

import torch
from torch import nn

ONEDNN_CONV_STEPS = 32768
# Before 2.14 the backward pass of a linear layer ignores the variable that prepare_mps sets.
LINEAR_IGNORES_METAL = tuple(int(part) for part in torch.__version__.split(".")[:2]) < (2, 14)


def prepare_mps() -> None:
    """Have PyTorch multiply matrices with its own Metal kernels instead of Apple's MPSNDArray, which never returns
    from ``2 x N @ N x 4`` with N = 3200: the output layer of a width-4 model and the default batch. PyTorch reads the
    variable at the first product on the device, so this must run before it; a value the user set is kept."""
    os.environ.setdefault("PYTORCH_MPS_PREFER_METAL", "1")


# A replacement calls the class's forward with the module it is given. It must not capture ``module.forward``: a copy of
# the net would then compute with the original's weights.
def _without_onednn(applies, module, input, *args, **kwargs):
    if applies(input):
        try:                                             # only some platforms and versions fail; the others stay as they are
            return type(module).forward(module, input, *args, **kwargs)
        except RuntimeError:
            pass
        with torch.backends.mkldnn.flags(enabled=False, deterministic=None, allow_tf32=None, fp32_precision=None):
            return type(module).forward(module, input, *args, **kwargs)
    return type(module).forward(module, input, *args, **kwargs)


def _lstm_fails(input) -> bool:
    return (isinstance(input, torch.Tensor) and input.device.type == "cpu" and input.ndim == 3
            and input.shape[0] == 1 and not torch.is_grad_enabled())


def _convolution_fails(input) -> bool:
    return input.device.type == "cpu" and input.shape[-1] >= ONEDNN_CONV_STEPS


def _lstm_forward(module, input, hx=None):
    from backbones.metal_lstm import metal_lstm_forward
    return metal_lstm_forward(module, input, hx, fallback=functools.partial(_without_onednn, _lstm_fails, module))


def _convolution_forward(module, input, *args, **kwargs):
    return _without_onednn(_convolution_fails, module, input, *args, **kwargs)


def _on_cpu(module, x, h_0=None):
    return type(module).forward(module, x.cpu()).to(x.device)


def _linear_forward(module, input):
    output = input @ module.weight.t()
    return output if module.bias is None else output + module.bias


def _gru_forward(module, input, hx=None):
    from backbones.metal_gru import metal_gru_forward
    return metal_gru_forward(module, input, hx, fallback=functools.partial(type(module).forward, module))


def _deltagru_forward(module, input, *states, **named):
    from backbones.metal_deltagru import metal_layer_forward
    fallback = functools.partial(type(module).forward, module)
    return fallback(input, *states, **named) if named else metal_layer_forward(module, input, *states, fallback=fallback)


def _gmp_forward(self, x, h_0=None):
    """``backbones/gmp.py`` without its loop over time: every output sample is the same weighted sum of window terms. The
    sums over the lags of the envelope are convolutions, because their windows would take ``taps ** 2`` numbers a sample."""
    taps, batch = self.memory_length, x.shape[0]
    signal = torch.complex(x[..., 0], x[..., 1])
    signal = torch.cat((signal.new_zeros((batch, taps - 1)), signal), dim=1)
    envelope = torch.abs(torch.cat((signal.new_zeros((batch, taps - 1)), signal), dim=1))
    weight = self.Weight.view(1 + (self.degree - 1) * taps, taps)
    gain = weight[0]                                                     # one coefficient per tap, then the envelope terms
    if self.degree > 1:
        powers = torch.stack([torch.pow(envelope, power) for power in range(1, self.degree)], dim=1)
        rows = weight[1:].t().reshape(taps, self.degree - 1, taps)                              # tap, power, lag
        # Tap i sees the envelope i samples later.
        kernels = torch.stack([nn.functional.pad(row, (i, taps - 1 - i)) for i, row in enumerate(rows)])
        gain = gain + nn.functional.conv1d(powers, kernels).transpose(1, 2)
    windows = signal.unfold(1, taps, 1)
    return torch.stack(((windows.real * gain).sum(-1), (windows.imag * gain).sum(-1)), dim=-1)


class _Replacement:
    """``forward`` of one module. Unlike a bound method it is copied and pickled together with the module."""

    def __init__(self, function, module: nn.Module):
        self.function, self.module = function, module

    def __call__(self, *args, **kwargs):
        return self.function(self.module, *args, **kwargs)


def _replace(module: nn.Module, function) -> None:
    if "forward" not in vars(module):        # adapting twice must not nest the replacements
        module.forward = _Replacement(function, module)


def adapt(net: nn.Module, device) -> nn.Module:
    """Install the replacements ``device`` needs on the modules of ``net`` (in place) and return ``net``."""
    kind = torch.device(device).type
    if kind not in ("cpu", "mps"):
        return net
    if kind == "mps":
        prepare_mps()
    for module in net.modules():
        name = (type(module).__module__, type(module).__name__)
        if type(module) is nn.LSTM:
            _replace(module, _lstm_forward)
        elif type(module) is nn.Conv1d and module.groups > 1:
            _replace(module, _convolution_forward)
        elif kind == "cpu":
            continue
        elif name == ("opendpd.core.polynomial", "_Polynomial"):
            _replace(module, _on_cpu)
        elif name == ("backbones.gmp", "GMP"):
            _replace(module, _gmp_forward)
        elif type(module) is nn.Linear and (LINEAR_IGNORES_METAL or module.bias is not None):
            _replace(module, _linear_forward)
        elif type(module) is nn.GRU:
            _replace(module, _gru_forward)
        elif name in (("backbones.tres_deltagru", "DeltaGRULayer"), ("backbones.deltagru", "DeltaGRULayer")):
            _replace(module, _deltagru_forward)
    return net
