"""Published PA reference waveform metadata and selection."""

from typing import Annotated, Literal

from pydantic import Field

from .common import Sha256, StrictModel

PAStandardId = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")]


class PAStandardSignal(StrictModel):
    signal_id: PAStandardId
    label: str
    family: Literal["nr", "wifi", "qam"]
    n_samples: int = Field(ge=256, le=1_000_000)
    sample_rate_hz: float | None = Field(description="Fixed replay rate for 5G NR and Wi-Fi, or null for QAM.")
    bandwidth_hz: float | None = Field(description="Nominal channel bandwidth, or null if set by the QAM symbol rate.")
    samples_per_symbol: int | None
    rolloff: float | None
    published_papr_db: float = Field(description="PAPR reported by the upstream signal library.")
    source_path: str
    source_sha256: Sha256


class PAStandardCatalog(StrictModel):
    repository_url: str
    paper_url: str
    dataset_url: str
    source_revision: str
    signals: tuple[PAStandardSignal, ...]


class PAStandardLoad(StrictModel):
    signal_id: PAStandardId
    symbol_rate_hz: float | None = Field(default=None, ge=1, le=500e6, allow_inf_nan=False,
        description="Required for single-carrier QAM. The published 5G NR and Wi-Fi waveforms carry their own sample rates.")
