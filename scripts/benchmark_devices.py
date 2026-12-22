"""Time training steps and inference of the built-in models on the CPU and the accelerator of this machine.

    python scripts/benchmark_devices.py                          # table on stdout
    python scripts/benchmark_devices.py --json result.json       # with machine, load and versions
    python scripts/benchmark_devices.py --models gru tres_deltagru --batch 16 256

Every number is the fastest of repeated steps, so a busy machine makes it too slow, never too fast; the load is
recorded for that reason. The script measures; it does not judge. Automated tests check the number of dispatched
operations and the numerical error instead (``tests/unit/test_metal_rnn.py``), because times differ between machines.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODELS = ("gru", "dgru", "tres_gru", "tres_deltagru", "deltagru", "lstm", "tcn", "gmp")
PA = ("tres_gru", 23)                            # the frozen PA a DPD trains through


def build(name: str, hidden: int, role: str):
    from models import CascadedModel, CoreModel

    options = {"thx": 0.01, "thh": 0.05} if "delta" in name else {}
    with contextlib.redirect_stdout(io.StringIO()):
        net = CoreModel(2, hidden, 1, name, **options)
        if role == "dpd":
            net = CascadedModel(net, CoreModel(2, PA[1], 1, PA[0]))
            net.freeze_pa_model()
    return net


def fastest(fn, budget: float, least: int = 3) -> float:
    best, end, runs = float("inf"), time.perf_counter() + budget, 0
    while runs < least or time.perf_counter() < end:
        start = time.perf_counter()
        fn()
        best, runs = min(best, time.perf_counter() - start), runs + 1
    return 1e3 * best


def measure(name: str, role: str, device: str, batch: int, *, hidden: int, frame: int, steps: int, budget: float):
    import torch
    from opendpd.runtime.device_adapters import adapt

    torch.manual_seed(0)
    net = adapt(build(name, hidden, role).to(device), device)
    trainable = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, 1e-3)
    x, y = (0.3 * torch.randn(batch, frame, 2, device=device) for _ in range(2))

    def train():
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(net(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 200)
        optimizer.step()
        loss.item()                              # waits for the device

    row = {"model": name, "role": role, "device": device, "batch": batch, "train_step_ms": fastest(train, budget)}
    if role == "pa":
        sequence = 0.3 * torch.randn(1, steps, 2, device=device)

        def infer():
            with torch.inference_mode():
                net(sequence)[:, -1].cpu()
        row["inference_ms"] = fastest(infer, budget, least=2)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--roles", nargs="+", default=["pa", "dpd"], choices=["pa", "dpd"])
    parser.add_argument("--devices", nargs="+", default=None, help="default: cpu and the detected accelerator")
    parser.add_argument("--batch", nargs="+", type=int, default=[16, 256])
    parser.add_argument("--hidden", type=int, default=15)
    parser.add_argument("--frame", type=int, default=200, help="samples per training sequence")
    parser.add_argument("--sequence", type=int, default=98304, help="samples of the inference sequence")
    parser.add_argument("--budget", type=float, default=0.5, help="seconds per measurement")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    import torch
    from opendpd import __version__
    from opendpd.services.capabilities import device_available

    devices = args.devices or ["cpu"] + [d for d in ("cuda", "mps") if device_available(d)]
    load = os.getloadavg() if hasattr(os, "getloadavg") else None
    report = {"opendpd": __version__, "torch": torch.__version__, "python": platform.python_version(),
              "platform": platform.platform(), "processor": platform.processor(), "cpu_threads": torch.get_num_threads(),
              "load_before": load, "hidden": args.hidden, "frame": args.frame, "sequence": args.sequence, "rows": []}
    print(f"{'model':<14} {'role':<4} {'batch':>5} " + " ".join(f"{d + ' step':>11}" for d in devices)
          + " " + " ".join(f"{d + ' infer':>11}" for d in devices) + "   (ms)")
    for role in args.roles:
        for name in args.models:
            for batch in args.batch:
                rows = [measure(name, role, d, batch, hidden=args.hidden, frame=args.frame, steps=args.sequence,
                                budget=args.budget) for d in devices]
                report["rows"] += rows
                cells = [f"{r['train_step_ms']:11.2f}" for r in rows]
                cells += [f"{r['inference_ms']:11.2f}" if "inference_ms" in r else f"{'-':>11}" for r in rows]
                print(f"{name:<14} {role:<4} {batch:>5} " + " ".join(cells), flush=True)
    report["load_after"] = os.getloadavg() if hasattr(os, "getloadavg") else None
    print(f"load average before {load} and after {report['load_after']}; {torch.get_num_threads()} CPU threads")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
