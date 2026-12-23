"""Utility entry points for quantization helpers."""
from __future__ import annotations

import warnings
from typing import Any

from arguments import UsageError

from .modules import Add, Mul, Pow, Sqrt
from .qmodules.quantizers import INT_Quantizer
from .quant_envs import AttrDict, Base_GRUQuantEnv

__all__ = ["get_quant_model", "AttrDict", "Base_GRUQuantEnv", "QuantizationError", "Add", "Mul", "Pow", "Sqrt"]


class QuantizationError(UsageError, RuntimeError):
    """The requested quantized model could not be built."""


def _build_quant_args(proj: Any) -> AttrDict:
    return AttrDict({
        "n_bits_w": getattr(proj, "n_bits_w", 8),
        "n_bits_a": getattr(proj, "n_bits_a", 8),
        "pretrained_model": getattr(proj, "pretrained_model", ""),
        "quant_dir_label": getattr(proj, "quant_dir_label", ""),
    })


def get_quant_model(proj: Any, model) -> Any:
    """Return ``model``, or its quantized version when ``proj.quant`` is set.

    The quantized model comes from the environment in ``quant.quant_envs``. A
    model that cannot be quantized is an error: continuing with the float one
    would store its results under the quantized label.
    """
    if not getattr(proj, "quant", False):
        return model

    try:
        quant_args = _build_quant_args(proj)
        env = Base_GRUQuantEnv(model, args=quant_args)
        if not any(isinstance(module, INT_Quantizer) for module in env.q_model.modules()):
            raise ValueError(f"backbone '{getattr(model, 'backbone_type', type(model).__name__)}' "
                             "has no layer that can be quantized")
    except Exception as exc:
        raise QuantizationError(f"requested quantization setup failed: {exc}; "
                                "OpenDPD will not substitute a float model") from exc
    left = [m for m in env.q_model.modules()
            if type(m).__module__.startswith("torch.nn") and any(True for _ in m.parameters(recurse=False))]
    if left:
        count = sum(p.numel() for m in left for p in m.parameters(recurse=False))
        warnings.warn(f"{count} of {sum(p.numel() for p in env.q_model.parameters())} DPD parameters stay in floating "
                      f"point: --quant does not convert {', '.join(sorted({type(m).__name__ for m in left}))}",
                      stacklevel=2)
    setattr(proj, "quant_env", env)
    return env.q_model
