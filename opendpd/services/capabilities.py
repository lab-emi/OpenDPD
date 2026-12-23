"""What this machine can run: detected accelerators, and the devices each model has been tested on."""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, Optional

_device_cache: Dict[str, Any] = {}

# Apple GPUs pay for every operation, so a cell PyTorch steps through sample by sample is slower there than on the CPU.
# LSTM has a native Metal kernel and the GRU family a fused one (backbones/metal_gru.py, metal_deltagru.py).
STEPWISE_MODELS = frozenset({"apnrru", "bojanet", "deltajanet", "dvrjanet", "pgjanet"})
FUSED_MODELS = frozenset({"gru", "dgru", "qgru", "qgru_amp1", "tres_gru", "tres_deltagru", "deltagru"})


MPS_EVIDENCE = "tests/unit/test_device_adapters.py (MPS)"


def covered_on_mps(model) -> bool:
    """The models whose outputs and gradients ``MPS_EVIDENCE`` compares with the CPU. The registry cannot say so: its
    text is part of the DPD Arena fingerprint, and a change there would invalidate every official score."""
    return model.training_method == "gradient" and not model.weights_from


def model_info(model) -> Dict[str, Any]:
    """A registry entry for the command line, the API and Studio, completed with the MPS tests."""
    info = model.to_dict()
    if covered_on_mps(model) and "mps" not in info["devices_tested"]:
        info["devices_tested"] = [*info["devices_tested"], "mps"]
        info["evidence"] = "; ".join(filter(None, (info["evidence"], MPS_EVIDENCE)))
    return info


def detect_devices() -> Dict[str, Any]:
    """Detected accelerators, including each visible CUDA device's logical index."""
    if _device_cache:
        return _device_cache
    info: Dict[str, Any] = {"cuda": {"detected": False, "count": 0, "name": None, "instances": []},
                            "mps": {"detected": False}}
    try:
        import torch
        if torch.cuda.is_available():
            instances = [{"index": index, "name": torch.cuda.get_device_name(index)}
                         for index in range(torch.cuda.device_count())]
            info["cuda"] = {"detected": bool(instances), "count": len(instances),
                            "name": instances[0]["name"] if instances else None, "instances": instances}
        mps = getattr(torch.backends, "mps", None)
        info["mps"] = {"detected": bool(mps and mps.is_available())}
    except Exception as err:  # noqa: BLE001 - torch missing or broken driver
        info["error"] = str(err)
    _device_cache.update(info)
    return _device_cache


def device_available(device: str, *, detected: Optional[Dict[str, Any]] = None) -> bool:
    """Check a concrete device against local or hosted discovery without changing it."""
    if device == "cpu":
        return True
    info = detect_devices() if detected is None else detected
    if device == "cuda" or device.startswith("cuda:"):
        index = device.partition(":")[2] if ":" in device else "0"
        cuda = info.get("cuda", {})
        return (index.isascii() and index.isdecimal() and bool(cuda.get("detected"))
                and int(index) < cuda.get("count", 0))
    return device == "mps" and bool(info.get("mps", {}).get("detected"))


def runs_well_on(device: str, model: str, *, quantized: bool = False) -> bool:
    """Whether ``device`` is a sensible default for training ``model``. Every model runs on every device; this only
    says where it is not slower than on the CPU."""
    from opendpd.core.registry import RegistryError, get_model

    if device == "cpu":
        return True
    try:
        descriptor = get_model(model)
        if descriptor.training_method != "gradient" or descriptor.weights_from:     # solved by NumPy; streamed on the CPU
            return False
    except RegistryError:
        return False
    if device != "mps":
        return True
    fused = model in FUSED_MODELS and (quantized or os.environ.get("OPENDPD_DISABLE_METAL_RNN", "0") == "1")
    return not (fused or model in STEPWISE_MODELS or model == "user_template")


def recommended_device(models: Iterable[str], *, detected: Optional[Dict[str, Any]] = None,
                       quantized: bool = False) -> str:
    """The first detected device of cuda, mps, cpu that suits every model of a run (a DPD trains through its PA)."""
    models = list(models)
    return next((d for d in ("cuda", "mps") if device_available(d, detected=detected)
                 and all(runs_well_on(d, m, quantized=quantized) for m in models)), "cpu")


MPS_CHECK = """
import torch
from opendpd.runtime.device_adapters import adapt
layer = adapt(torch.nn.Sequential(torch.nn.GRU(6, 4, batch_first=True)).to("mps"), "mps")[0]
head = adapt(torch.nn.Linear(4, 2).to("mps"), "mps")
head(layer(torch.ones(16, 200, 6, device="mps"))[0]).square().sum().backward()
ok = all(bool(p.grad.isfinite().all()) for m in (layer, head) for p in m.parameters())
raise SystemExit(0 if ok else "a training step produced a non-finite gradient")
"""


def check_mps(timeout: float = 60.0) -> Optional[str]:
    """What is wrong with training on this Apple GPU, or ``None``. One step of the size that hung in Apple's matrix
    product runs in its own process, because a hung GPU command cannot be interrupted from within."""
    import subprocess
    import sys

    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    try:
        done = subprocess.run([sys.executable, "-c", MPS_CHECK], capture_output=True, text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"a small training step on MPS did not finish within {timeout:.0f} s; train on the CPU (--device cpu)"
    if done.returncode == 0:
        return None
    return "a small training step on MPS failed: " + (done.stderr.strip().splitlines() or ["no message"])[-1][:200]
