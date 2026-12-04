"""Offline access to a pinned selection from the PA Standard Signal Library."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from opendpd.schemas.pa_standard import PAStandardCatalog, PAStandardLoad, PAStandardSignal
from opendpd.schemas.signal_generator import ImportedSignalConfig

ASSETS = Path(__file__).with_name("pa_standard_assets")
LICENSE_PATH = ASSETS / "LICENSE.txt"


@lru_cache(maxsize=1)
def _catalog() -> PAStandardCatalog:
    return PAStandardCatalog.model_validate_json((ASSETS / "catalog.json").read_bytes())


def catalog() -> PAStandardCatalog:
    """List the packaged signals and their publication references."""
    return _catalog().model_copy(deep=True)


def get_signal(signal_id: str) -> PAStandardSignal:
    """Return the catalog entry for a packaged signal ID."""
    for signal in _catalog().signals:
        if signal.signal_id == signal_id:
            return signal.model_copy()
    raise ValueError(f"Unknown PA standard signal: {signal_id}.")


def load_signal(signal_id: str, *, symbol_rate_hz: float | None = None) -> tuple[np.ndarray, ImportedSignalConfig]:
    """Read the published interleaved I/Q as an N × 2 float32 array and resolve its replay metadata."""
    request = PAStandardLoad(signal_id=signal_id, symbol_rate_hz=symbol_rate_hz)
    signal = get_signal(request.signal_id)
    if signal.samples_per_symbol is not None:
        if request.symbol_rate_hz is None:
            raise ValueError("Provide a symbol rate in Hz for single-carrier QAM.")
        rate = request.symbol_rate_hz * signal.samples_per_symbol
        bandwidth = request.symbol_rate_hz * (1 + signal.rolloff)
    else:
        if request.symbol_rate_hz is not None:
            raise ValueError("This waveform has a fixed published sample rate. Omit the symbol rate.")
        rate, bandwidth = signal.sample_rate_hz, signal.bandwidth_hz
    config = ImportedSignalConfig(preset_id=signal.signal_id, n_samples=signal.n_samples,
        sample_rate_hz=rate, bandwidth_hz=bandwidth)
    payload = (ASSETS / Path(signal.source_path).name).read_bytes()
    if len(payload) != signal.n_samples * 8 or sha256(payload).hexdigest() != signal.source_sha256:
        raise ValueError(f"The packaged I/Q failed integrity verification for {signal.signal_id}.")
    iq = np.frombuffer(payload, dtype="<f4").reshape(-1, 2).astype(np.float32, copy=False)
    if not np.isfinite(iq).all():
        raise ValueError(f"The packaged I/Q contains non-finite samples for {signal.signal_id}.")
    return iq, config
