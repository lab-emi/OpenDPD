"""Make a built network run, and run fast, on the device it was moved to.

The backbone files are part of the Arena protocol: their bytes are hashed (``opendpd/core/arena.py``) and published
results stop loading when one changes. Device fixes therefore live here and replace ``forward`` on the built modules.
Parameters, state dicts and results are those of the original module, up to float32 rounding.

``adapt(net, device)`` follows every ``net.to(device)``. It covers

* CPU, PyTorch 2.16: oneDNN refuses an LSTM with batch size 1 outside autograd (pytorch#210121) and generates invalid
  code for a depthwise convolution over more than 32,769 samples. Both calls run without oneDNN; the gradient of such a
  long convolution still fails, but no training frame is that long. Remove this once the lowest supported PyTorch
  carries the fixes.
* MPS: least-squares models need float64, ``gmp`` concatenates float with complex, and the GRU family has no native
  kernel (``backbones/metal_gru.py``, ``backbones/metal_deltagru.py``).
"""

from __future__ import annotations

import functools
import os
import types

import torch
from torch import nn

ONEDNN_CONV_STEPS = 32768


def prepare_mps() -> None:
    """Have PyTorch multiply matrices with its own Metal kernels instead of Apple's MPSNDArray, which never returns
    from ``2 x N @ N x 4`` with N = 3200: the output layer of a width-4 model and the default batch. PyTorch reads the
    variable at the first product on the device, so this must run before it; a value the user set is kept."""
    os.environ.setdefault("PYTORCH_MPS_PREFER_METAL", "1")


def _without_onednn(forward, applies):
    def run(self, input, *args, **kwargs):
        if applies(input):
            with torch.backends.mkldnn.flags(enabled=False, deterministic=None, allow_tf32=None, fp32_precision=None):
                return forward(input, *args, **kwargs)
        return forward(input, *args, **kwargs)
    return run


def _lstm_fails(input) -> bool:
    return (isinstance(input, torch.Tensor) and input.device.type == "cpu" and input.ndim == 3
            and input.shape[0] == 1 and not torch.is_grad_enabled())


def _convolution_fails(input) -> bool:
    return input.device.type == "cpu" and input.shape[-1] >= ONEDNN_CONV_STEPS


def _on_cpu(forward):
    def run(self, x, h_0=None):
        return forward(x.cpu()).to(x.device)
    return run


def _gmp_forward(self, x, h_0=None):
    """``backbones/gmp.py`` without its loop over time: every output sample is the same weighted sum of window terms."""
    taps, batch = self.memory_length, x.shape[0]
    signal = torch.complex(x[..., 0], x[..., 1])
    signal = torch.cat((signal.new_zeros((batch, taps - 1)), signal), dim=1)
    envelope = torch.abs(torch.cat((signal.new_zeros((batch, taps - 1)), signal), dim=1))
    weight = self.Weight.view(1 + (self.degree - 1) * taps, taps)
    gain = weight[0]                                                     # one coefficient per tap, then the envelope terms
    for power in range(1, self.degree):
        windows = torch.pow(envelope, power).unfold(1, taps, 1).unfold(1, taps, 1)          # batch, time, tap, lag
        gain = gain + (windows * weight[1 + (power - 1) * taps:1 + power * taps].t()).sum(-1)
    windows = signal.unfold(1, taps, 1)
    return torch.stack(((windows.real * gain).sum(-1), (windows.imag * gain).sum(-1)), dim=-1)


def _replace(module: nn.Module, forward) -> None:
    if "forward" not in vars(module):        # adapting twice must not nest the replacements
        module.forward = types.MethodType(forward, module)


def adapt(net: nn.Module, device) -> nn.Module:
    """Install the replacements ``device`` needs on the modules of ``net`` (in place) and return ``net``."""
    kind = torch.device(device).type
    if kind == "mps":
        prepare_mps()
    for module in net.modules():
        name = (type(module).__module__, type(module).__name__)
        if kind == "cpu" and type(module) is nn.LSTM:
            _replace(module, _without_onednn(module.forward, _lstm_fails))
        elif kind == "cpu" and type(module) is nn.Conv1d and module.groups > 1:
            _replace(module, _without_onednn(module.forward, _convolution_fails))
        elif kind != "mps":
            continue
        elif name == ("opendpd.core.polynomial", "_Polynomial"):
            _replace(module, _on_cpu(module.forward))
        elif name == ("backbones.gmp", "GMP"):
            _replace(module, _gmp_forward)
        elif type(module) is nn.GRU:
            from backbones.metal_gru import metal_gru_forward
            _replace(module, functools.partial(_call, metal_gru_forward, module.forward))
        elif name in (("backbones.tres_deltagru", "DeltaGRULayer"), ("backbones.deltagru", "DeltaGRULayer")):
            from backbones.metal_deltagru import metal_layer_forward
            _replace(module, functools.partial(_call, metal_layer_forward, module.forward))
    return net


def _call(kernel, fallback, module, *args):
    return kernel(module, *args, fallback=fallback)
