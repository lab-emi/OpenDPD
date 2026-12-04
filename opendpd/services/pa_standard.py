"""Register a published benchmark waveform as a workspace PA input."""
from urllib.parse import quote

from opendpd.core.waveforms import pa_standard
from opendpd.schemas.pa_standard import PAStandardLoad
from opendpd.schemas.virtual_pa import PAInputDataset
from opendpd.services.signal_import import save_input
from opendpd.services.workspace import workspace_lock


def load_input(ws, request: PAStandardLoad) -> PAInputDataset:
    signal = pa_standard.get_signal(request.signal_id)
    source = pa_standard.catalog()
    raw, config = pa_standard.load_signal(request.signal_id, symbol_rate_hz=request.symbol_rate_hz)
    provenance = {
        "importer": "pa-standard-signal-v1",
        "origin": "reference",
        "source_name": signal.label,
        "source_repository": source.repository_url,
        "source_revision": source.source_revision,
        "source_file": signal.source_path,
        "source_url": f"{source.repository_url}/blob/{source.source_revision}/{quote(signal.source_path)}",
        "source_sha256": signal.source_sha256,
        "source_license": "MIT",
        "license_url": f"{source.repository_url}/blob/{source.source_revision}/LICENSE",
        "paper_url": source.paper_url,
        "dataset_url": source.dataset_url,
        "published_papr_db": signal.published_papr_db,
        "symbol_rate_hz": request.symbol_rate_hz,
        "config": config.model_dump(mode="json"),
        "sample_format": "little-endian float32 interleaved I/Q",
        "normalization": "none",
        "resampling": "none",
    }
    notes = [
        "Published by Jeffrey S. Walling and collaborators in the PA Standard Signal Library.",
        "The original I/Q samples are preserved. Studio computes PAPR over the entire file, including any idle samples.",
    ]
    with workspace_lock(ws):
        return save_input(ws, raw, config, provenance, label=signal.label,
            dataset_name=f"usr_pa_in_jeffrey_{signal.signal_id}_n1", notes=notes)
