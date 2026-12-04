"""Shared validation, per-IP rates and storage admission for public numeric work."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import re

from opendpd.schemas.nr_test_model import NrTestModelConfig
from opendpd.schemas.pa_standard import PAStandardLoad
from opendpd.schemas.signal_generator import GeneratorConfig, GeneratorBatchRequest, ImportSignalRequest
from opendpd.schemas.virtual_pa import VirtualPARequest, VirtualPADatasetRequest
from opendpd.schemas.dataset_catalog import SyntheticSuiteRequest, DatasetPublicationDraft
from opendpd.schemas.user_backbones import BackboneUploadRequest
from opendpd.services.workspace import WorkspaceError
from opendpd.web.policy import reject
from opendpd.web.runtime import directory_bytes


log = logging.getLogger(__name__)
# (model, exception type) pairs already reported: a validator that fails in an unexpected way is a defect to fix, but a client must not be
# able to turn it into one traceback per request in the log.
_REPORTED: set[tuple[str, str]] = set()


def _unexpected_failure(rule: "MutationRule", exc: Exception) -> None:
    """Record, once per model and exception type and without the request body, that a validator raised something other than a validation error."""
    key = (rule.model.__name__ if rule.model else rule.pattern, type(exc).__name__)
    if key in _REPORTED:
        return
    _REPORTED.add(key)
    log.warning("%s validation raised %s instead of a validation error; the request was answered 422 (reported once per type)", *key)


@dataclass(frozen=True)
class MutationRule:
    pattern: str
    model: type | None
    rate_key: str
    per_minute: int
    estimate: str
    # Report the validation messages instead of the generic hint (for forms whose rules the user must be able to read).
    explain: bool = False
    # The body can carry NR test-model recipes, whose validation derives a plan for every recipe it contains (bounded and memoised, but
    # more than a field check): the budget is charged before the body is judged, so an invalid attempt costs what a valid one does, and
    # the pydantic validation runs in a worker thread so that it never occupies the event loop shared by every tenant.
    recipe: bool = False


MUTATIONS = (
    MutationRule(r"/backbones/uploads", BackboneUploadRequest, "backbone-upload", 6, "backbone"),
    MutationRule(r"/backbones/catalog/refresh", None, "backbone-catalog", 2, "none"),

    MutationRule(r"/signal-generator/import", ImportSignalRequest, "signal-import", 12, "signal_import"),
    MutationRule(r"/signal-generator/pa-standard-signals", PAStandardLoad, "signal-import", 12, "pa_standard"),
    MutationRule(r"/signal-generator/batches", GeneratorBatchRequest, "signal-generator", 12, "generator_batch", recipe=True),
    # Stores nothing (policy.STATELESS_POSTS): the rule rate-limits every attempt (valid or not) and refuses an invalid recipe before any
    # waveform or NB-IoT frame is computed.
    MutationRule(r"/signal-generator/nr-test-models/resolve", NrTestModelConfig, "nr-test-model", 120, "none", explain=True, recipe=True),
    MutationRule(r"/pa-library/datasets", VirtualPADatasetRequest, "virtual-pa-dataset", 6, "pa_dataset"),
    MutationRule(r'/signal-analyzer/analyze', None, 'signal-analysis', 36, 'none'),
    MutationRule(r'/signal-generator/signals', GeneratorConfig, 'signal-generator', 24, 'generator', recipe=True),
    MutationRule(r'/signal-generator/signals/sg-[a-f0-9]{64}/dataset', None, 'signal-dataset', 6, 'input_dataset'),
    MutationRule(r'/pa-library/simulations', VirtualPARequest, 'virtual-pa', 24, 'pa'),
    MutationRule(r'/pa-library/simulations/vpa-[a-f0-9]{64}/dataset', None, 'virtual-pa-dataset', 6, 'paired_dataset'),
    MutationRule(r'/datasets/synthetic', SyntheticSuiteRequest, 'synthetic', 3, 'synthetic'),
    MutationRule(r'/dataset-publications/prepare', DatasetPublicationDraft, 'publication-preview', 6, 'publication'),
)


def estimate_storage(rule, payload, path, ws):
    if rule.estimate == 'backbone':
        return 128 * 1024
    from opendpd.services.signal_generator import read_signal
    from opendpd.services.virtual_pa import read_simulation
    if rule.estimate == 'signal_import':
        from opendpd.services.signal_analyzer import upload_directory
        from opendpd.services.workspace import read_json
        target = upload_directory(ws, payload.upload_id)
        if not (target / 'manifest.json').is_file() or (target / 'manifest.json').is_symlink():
            raise WorkspaceError("Upload this signal in the current workspace first.")
        return read_json(target / 'manifest.json')['info']['sample_count'] * 100 + 2_000_000
    if rule.estimate == 'pa_standard':
        from opendpd.core.waveforms.pa_standard import get_signal
        try:
            signal = get_signal(payload.signal_id)
        except ValueError as exc:
            reject(422, 'invalid_signal', str(exc))
        return signal.n_samples * 100 + 2_000_000
    if rule.estimate == 'generator_batch':
        return sum(c.sample_count * 100 + 2_000_000 for c in payload.configs)
    if rule.estimate == 'pa_dataset':
        return sum(read_signal(ws, i).analysis.sample_count * 280 + 2_000_000 for i in payload.input_signal_ids)
    if rule.estimate == 'generator':
        return payload.sample_count * 100 + 2_000_000
    if rule.estimate == 'synthetic':
        return payload.samples_per_capture * payload.repeats * 3 * 160
    if rule.estimate == 'publication':
        return (ws.get_dataset(payload.dataset_id).n_samples or 0) * 100
    if rule.estimate == 'input_dataset':
        return read_signal(ws, path.split('/')[3]).analysis.sample_count * 160
    if rule.estimate == 'pa':
        return read_signal(ws, payload.input_signal_id).analysis.sample_count * 100 + 2_000_000
    if rule.estimate == 'paired_dataset':
        return read_simulation(ws, path.split('/')[3]).analysis.n_samples * 160
    return 0


async def enforce_mutation_budget(manager, tenant, path, body):
    rule = next((item for item in MUTATIONS if re.fullmatch(item.pattern, path)), None)
    if rule is None:
        return
    if rule.recipe:
        manager.rate_limit(rule.rate_key + ':' + tenant.ip_key, rule.per_minute)
    try:
        if rule.model is None:
            payload = body
        elif rule.recipe:
            payload = await asyncio.to_thread(rule.model.model_validate, body)
        else:
            payload = rule.model.model_validate(body)
    except ValueError as exc:
        if rule.explain and hasattr(exc, 'errors'):       # the same shape as the local application's validation error
            reject(422, 'invalid_request', 'request validation failed', [
                {'field': '.'.join(str(p) for p in e['loc']), 'message': e['msg']} for e in exc.errors()])
        reject(422, 'invalid_request', 'Check the signal parameters, sample count and required dataset metadata.')
    except Exception as exc:
        # Whatever a validator raises about a body the client wrote is the client's invalid request (422), never a 500 with a traceback
        # that the client can repeat at will (an OverflowError from a huge number, a RecursionError, ...). The exception text is not
        # returned: it can quote the body.
        _unexpected_failure(rule, exc)
        reject(422, 'invalid_request', 'Check the signal parameters, sample count and required dataset metadata.')
    if not rule.recipe:
        manager.rate_limit(rule.rate_key + ':' + tenant.ip_key, rule.per_minute)
    if rule.estimate == 'none':
        return
    try:
        required = await asyncio.to_thread(estimate_storage, rule, payload, path, tenant.app.state.ws)
    except WorkspaceError:
        reject(404, 'source_not_found', 'The source is unavailable in this temporary workspace. Create or select it first.')
    used = await asyncio.to_thread(directory_bytes, tenant.root)
    if used + required > manager.config.max_workspace_bytes:
        reject(413, 'workspace_limit', 'This operation and its exports would exceed temporary storage. Use fewer samples.')
