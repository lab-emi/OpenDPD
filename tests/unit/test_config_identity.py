"""config_sha256 names a configuration in runs, packages, sweeps and leaderboards on every machine.

The values are pinned so that a dependency or schema change cannot rename existing configurations unnoticed. A failure means
that new runs no longer match stored ones: keep unset additions out of the serialisation (``exclude_if``, which pydantic has
applied since 2.12 and ignored before) instead of updating the values.
"""

import pytest

from opendpd.schemas import ExperimentConfig, ModelSpec
from opendpd.schemas.examples import (
    SHA_A,
    SHA_B,
    experiment_evaluate_measured,
    experiment_run_dpd,
    experiment_train_dpd_smoke,
    experiment_train_pa_smoke,
)
from opendpd.schemas.experiment import QuantizationConfig
from opendpd.services.config import config_sha256, resolve


def bound(config: ExperimentConfig, **updates) -> ExperimentConfig:
    """What the experiments service submits: the example with its PA reference bound to a finished run."""
    pa = config.pa_reference.model_copy(update={"checkpoint_artifact_id": "best-checkpoint", "checkpoint_sha256": SHA_A,
                                                "model": ModelSpec(key="gru", parameters={"hidden_size": 23, "num_layers": 1})})
    return config.model_copy(update={"pa_reference": pa, **updates})


def quantized() -> ExperimentConfig:
    return bound(experiment_train_dpd_smoke(), model=ModelSpec(key="qgru", parameters={"hidden_size": 15}),
                 quantization=QuantizationConfig(enabled=True, n_bits_w=12, n_bits_a=12, label="w12a12"))


def applied() -> ExperimentConfig:
    config = experiment_run_dpd()
    return bound(config, dpd_reference=config.dpd_reference.model_copy(
        update={"checkpoint_artifact_id": "best-checkpoint", "checkpoint_sha256": SHA_B, "model": config.model}))


@pytest.mark.parametrize("config,expected", [
    (experiment_train_pa_smoke, "4f1123720ec8f1dd90eeb78c4366f5c8b73c2e833bc85b3ab3ddca945cdc5dca"),
    (lambda: bound(experiment_train_dpd_smoke()), "a0e17f020f030682db4e824178299a9fcbfd6b8aac2443ad5f867a08651190ea"),
    (quantized, "d66c389292784b3a362525bc2bfb8df73a61a411bf68949ed188903e9a7ab09b"),
    (applied, "c36279b9e268993f827a42592056a347ed2e9e46bc7dce1c24fefa4bb35f50c4"),
    (experiment_evaluate_measured, "226859288c6b9c22d3afa7cf8b7389fb32297146a6fe069e1f0c2a172025a6ad"),
], ids=["train_pa", "train_dpd with a pa_reference", "train_dpd with quantization", "run_dpd", "evaluate_measured"])
def test_example_configurations_keep_their_hash(config, expected):
    resolved = resolve(config())
    assert resolved.resolution.config_sha256 == expected
    stored = ExperimentConfig.model_validate_json(resolved.model_dump_json(exclude={"resolution"}))
    assert config_sha256(stored) == expected                  # and it survives a round trip through run files
