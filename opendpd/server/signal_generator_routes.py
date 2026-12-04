"""Authenticated local signal generation; exported data remains private."""
from fastapi import APIRouter, Depends, Request
from fastapi.responses import FileResponse
from pydantic import ValidationError

from opendpd.core.waveforms.generator_presets import presets
from opendpd.schemas.pa_standard import PAStandardCatalog, PAStandardLoad
from opendpd.schemas.signal_generator import (DatasetSampleCounts, GeneratedSignal, GeneratorConfig,
    GeneratorDatasetRequest, GeneratorDatasetResponse, GeneratorPreset, GeneratorBatchRequest, ImportSignalRequest)
from opendpd.server.routes import require_csrf, require_session
from opendpd.server.errors import api_error as _error
from opendpd.services import signal_generator as service
from opendpd.schemas.virtual_pa import PAInputDataset
from opendpd.schemas.nr_test_model import NrTestModelConfig
from opendpd.schemas.nr_test_model_api import NrTmCatalog, NrTmResolution
from opendpd.schemas.signal_dataset import SignalDataset

router = APIRouter(tags=["signal generator"])


def _message(exc: ValueError) -> str:
    """A readable text for a ValueError or a pydantic ValidationError (which is a ValueError)."""
    if isinstance(exc, ValidationError):
        return "; ".join(str(e["msg"]).removeprefix("Value error, ") for e in exc.errors())
    return str(exc)


@router.post("/signal-generator/import", response_model=PAInputDataset, status_code=201, dependencies=[Depends(require_csrf)])
def import_signal(body: ImportSignalRequest, request: Request):
    from opendpd.services.signal_import import import_signal
    return import_signal(request.app.state.ws, body)


@router.get("/signal-generator/datasets/{dataset_id}", response_model=SignalDataset, dependencies=[Depends(require_session)])
def signal_dataset(dataset_id: str, request: Request):
    from opendpd.services.signal_datasets import read_dataset
    return read_dataset(request.app.state.ws, dataset_id)


@router.post("/signal-generator/datasets/{dataset_id}/archive", response_model=SignalDataset, dependencies=[Depends(require_csrf)])
def archive_signal_dataset(dataset_id: str, request: Request):
    from opendpd.services.signal_datasets import archive_dataset
    return archive_dataset(request.app.state.ws, dataset_id)


@router.post("/signal-generator/datasets/{dataset_id}/restore", response_model=SignalDataset, dependencies=[Depends(require_csrf)])
def restore_signal_dataset(dataset_id: str, request: Request):
    from opendpd.services.signal_datasets import archive_dataset
    return archive_dataset(request.app.state.ws, dataset_id, restore=True)


@router.get("/signal-generator/datasets/{dataset_id}/download", dependencies=[Depends(require_session)])
def signal_dataset_download(dataset_id: str, request: Request):
    import shutil
    from starlette.background import BackgroundTask
    from opendpd.services.signal_datasets import export_dataset
    path, temporary = export_dataset(request.app.state.ws, dataset_id)
    return FileResponse(path, filename=path.name, media_type="application/zip",
        background=BackgroundTask(shutil.rmtree, temporary, ignore_errors=True))


@router.get("/signal-generator/signals", response_model=list[PAInputDataset], dependencies=[Depends(require_session)])
def inputs(request: Request):
    return service.list_inputs(request.app.state.ws)


@router.get("/signal-generator/signals/{signal_id}/input.csv", dependencies=[Depends(require_session)])
def input_csv(signal_id: str, request: Request):
    return FileResponse(service.export_input(request.app.state.ws, signal_id, "csv"),
        media_type="text/csv", filename=f"{signal_id[:19]}-pa-input.csv")


@router.get("/signal-generator/signals/{signal_id}/metadata.json", dependencies=[Depends(require_session)])
def metadata(signal_id: str, request: Request):
    return FileResponse(service.export_input(request.app.state.ws, signal_id, "metadata"),
        media_type="application/json", filename=f"{signal_id[:19]}-pa-input-metadata.json")


@router.post("/signal-generator/validate", response_model=GeneratorConfig, dependencies=[Depends(require_csrf)])
def validate(body: GeneratorConfig):
    try:
        service.precheck(body)
    except ValueError as exc:
        raise _error(422, "invalid_signal", _message(exc)) from exc
    return body


@router.get("/signal-generator/presets", response_model=list[GeneratorPreset], dependencies=[Depends(require_session)])
def list_presets():
    return presets()


@router.get("/signal-generator/pa-standard-signals", response_model=PAStandardCatalog, dependencies=[Depends(require_session)])
def list_pa_standard_signals():
    from opendpd.core.waveforms.pa_standard import catalog
    return catalog()


@router.post("/signal-generator/pa-standard-signals", response_model=PAInputDataset, status_code=201, dependencies=[Depends(require_csrf)])
def load_pa_standard_signal(body: PAStandardLoad, request: Request):
    from opendpd.services.pa_standard import load_input
    try:
        return load_input(request.app.state.ws, body)
    except ValueError as exc:
        raise _error(422, "invalid_signal", _message(exc)) from exc


@router.get("/signal-generator/nr-test-models", response_model=NrTmCatalog, dependencies=[Depends(require_session)])
def nr_test_models():
    """The NR FR1 standard test models of 3GPP TS 38.141-1 clause 4.9.2: parameters, ranges, fixed values and defaults."""
    from opendpd.core.waveforms.nr_tm import catalog
    return catalog()


@router.post("/signal-generator/nr-test-models/resolve", response_model=NrTmResolution, dependencies=[Depends(require_csrf)])
def resolve_nr_test_model(body: NrTestModelConfig):
    """Derive everything a recipe implies (resource blocks, FFT, sample rate, RBG sets, users, capture length, the complete
    ``GeneratorConfig``). Nothing is generated or stored."""
    try:
        from opendpd.core.waveforms.nr_tm import resolve
        return resolve(body)
    except ValueError as exc:
        raise _error(422, "invalid_signal", _message(exc)) from exc


@router.post("/signal-generator/signals", response_model=GeneratedSignal, status_code=201, dependencies=[Depends(require_csrf)])
def generate(body: GeneratorConfig, request: Request):
    return service.generate(request.app.state.ws, body)


@router.get("/signal-generator/signals/{signal_id}", response_model=GeneratedSignal, dependencies=[Depends(require_session)])
def get(signal_id: str, request: Request):
    return service.read_signal(request.app.state.ws, signal_id)


@router.get("/signal-generator/signals/{signal_id}/download", dependencies=[Depends(require_session)])
def download(signal_id: str, request: Request):
    return FileResponse(service.export_signal(request.app.state.ws, signal_id), media_type="application/zip", filename=f"{signal_id[:19]}-waveform.zip")


@router.post("/signal-generator/signals/{signal_id}/dataset", response_model=GeneratorDatasetResponse, deprecated=True,
             status_code=201, dependencies=[Depends(require_csrf)])
def dataset(signal_id: str, body: GeneratorDatasetRequest, request: Request):
    return service.create_dataset(request.app.state.ws, signal_id, body)


@router.get("/datasets/{dataset_id}/sample-counts", response_model=DatasetSampleCounts, dependencies=[Depends(require_session)])
def counts(dataset_id: str, request: Request, version: str = "raw-v1"):
    return service.sample_counts(request.app.state.ws, dataset_id, version)


@router.post('/signal-generator/signals/{signal_id}/archive', dependencies=[Depends(require_csrf)])
def archive(signal_id: str, request: Request):
    return service.archive_input(request.app.state.ws, signal_id)


@router.post('/signal-generator/signals/{signal_id}/restore', response_model=PAInputDataset, dependencies=[Depends(require_csrf)])
def restore(signal_id: str, request: Request):
    return service.archive_input(request.app.state.ws, signal_id, restore=True)


@router.post("/signal-generator/batches", response_model=list[PAInputDataset], status_code=201,
             dependencies=[Depends(require_csrf)])
def generate_batch(body: GeneratorBatchRequest, request: Request):
    return service.generate_batch(request.app.state.ws, body)


@router.get("/datasets/{dataset_id}/download", dependencies=[Depends(require_session)])
def dataset_download(dataset_id: str, request: Request, version: str = "raw-v1", collection: bool = True):
    import shutil
    from starlette.background import BackgroundTask
    from opendpd.services.dataset_downloads import export_dataset
    path, temporary = export_dataset(request.app.state.ws, dataset_id, version, collection)
    return FileResponse(path, filename=path.name,
        media_type="application/zip" if path.suffix == ".zip" else "text/csv",
        background=BackgroundTask(shutil.rmtree, temporary, ignore_errors=True))
