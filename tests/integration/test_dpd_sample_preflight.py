"""Reject data that cannot train or be scored before a worker is queued, using the actual samples and splits."""
import json
import shutil

import numpy as np
import pytest

from opendpd.cli import studio_main
from opendpd.schemas import PreprocessingParams
from opendpd.schemas.dataset import SignalSpec
from opendpd.services import datasets as ds
from opendpd.services.datasets import import_arrays
from opendpd.services.experiments import submission_issues, validate_experiment
from opendpd.services.recipes import instantiate
from opendpd.services.workspace import Workspace

pytestmark = pytest.mark.integration


def dataset(tmp_path, count, ratios=None):
    ws = Workspace.create(tmp_path / 'ws')
    x = np.random.default_rng(2).normal(size=(count, 2)).astype(np.float32)
    import_arrays(ws, x, x * .8, dataset_id='short-capture', guard_samples=0,
        ratios=ratios or {'train': 1/3, 'val': 1/3, 'test': 1/3},
        signal=SignalSpec(sample_rate_hz=40e6, bandwidth_hz=5e6, n_sub_ch=1, nperseg=4096))
    return ws


@pytest.mark.parametrize('count,blocked', [(12285, True), (12288, False)])
def test_actual_samples_must_fill_one_psd_segment(tmp_path, count, blocked):
    ws = dataset(tmp_path, count)
    config = instantiate('dpd-tres_gru-research-v1', 'short-capture', pa_run_id='placeholder-pa')
    config.execution.device = 'cpu'
    errors, _ = submission_issues(ws, config)
    assert bool(errors) is blocked
    if blocked:
        assert errors[0].field == 'dataset.id'
        assert '4,096 real samples' in errors[0].message
        assert 'validation: 4,095' in errors[0].message
        assert 'longer capture' in errors[0].hint
    pa = instantiate('pa-tres_gru-research-v1', 'short-capture')
    pa.execution.device = 'cpu'
    assert not submission_issues(ws, pa)[0]


def test_test_split_is_checked_only_when_trainer_evaluates_it(tmp_path):
    ws = dataset(tmp_path, 20000, {'train': .5, 'val': .4, 'test': .1})
    config = instantiate('dpd-tres_gru-research-v1', 'short-capture', pa_run_id='placeholder-pa')
    config.execution.device = 'cpu'
    assert 'test: 2,000' in submission_issues(ws, config)[0][0].message
    config.training.eval_test = False
    assert not submission_issues(ws, config)[0]


def capture(tmp_path, spoil=None, **signal):
    ws = Workspace.open_or_create(tmp_path / 'ws')
    x = np.random.default_rng(3).normal(size=(12288, 2)).astype(np.float32)
    y = x * .8
    if spoil is not None:
        spoil(x, y)
    np.savez(tmp_path / 'capture.npz', input=x, output=y)
    ds.import_dataset(ws, tmp_path / 'capture.npz', dataset_id='mine',
                      signal=SignalSpec(**{**dict(sample_rate_hz=40e6, bandwidth_hz=5e6, n_sub_ch=1, nperseg=1024), **signal}))
    return ws


@pytest.mark.parametrize('spoil,signal,words', [
    (lambda x, y: y.__setitem__((5, 1), np.nan), {}, '1 samples that are NaN or infinite'),
    (lambda x, y: x.__setitem__((slice(3), 0), np.inf), {}, '3 samples that are NaN or infinite'),
    (lambda x, y: x.fill(0), {}, 'the input of dataset'),
    (lambda x, y: y.fill(0), {}, 'the output of dataset'),
    (None, {'nperseg': None}, 'no PSD segment length')])
def test_unusable_data_is_refused_at_submission(tmp_path, capsys, spoil, signal, words):
    ws = capture(tmp_path, spoil, **signal)
    assert studio_main(['run', '--recipe', 'pa-gru-smoke-v1', '--dataset', 'mine', '--workspace', str(ws.root)]) == 2
    err = capsys.readouterr().err
    assert 'dataset.id' in err and words in err and '(' in err
    assert ws.list_run_ids() == [], 'nothing was queued'
    assert not validate_experiment(ws, instantiate('pa-gru-smoke-v1', 'mine')).ok, 'the preview agrees with the submission'


def test_the_advice_for_unusable_data_works(tmp_path):
    ws = capture(tmp_path, lambda x, y: y.__setitem__((5, 1), np.nan), nperseg=None)
    config = instantiate('pa-gru-smoke-v1', 'mine')
    ds.update_manifest(ws, 'mine', signal=ws.get_dataset('mine').signal.model_copy(update={'nperseg': 1024}))
    assert 'NaN' in submission_issues(ws, config)[0][0].message
    ds.create_version(ws, 'mine', 'clean', PreprocessingParams(interpolate_non_finite=True))
    config.dataset.preprocessing_version = 'clean'
    assert not submission_issues(ws, config)[0]


def test_packaged_and_split_folder_data_are_read_too(tmp_path, monkeypatch):
    """Both keep split CSVs only; a folder a user added to datasets/ registers as built-in."""
    monkeypatch.setattr(ds, '_SCANNED', {})
    ws = Workspace.create(tmp_path / 'ws')
    ws.register_builtin_dataset('DPA_200MHz')
    config = instantiate('pa-gru-smoke-v1', 'dpa-200mhz')
    assert not submission_issues(ws, config)[0]
    folder = tmp_path / 'split'
    shutil.copytree(ws.dataset_raw_dir('dpa-200mhz'), folder)
    spec = json.loads((folder / 'spec.json').read_text())
    (folder / 'spec.json').write_text(json.dumps({k: v for k, v in spec.items() if k != 'nperseg'}))
    ds.import_dataset(ws, folder, dataset_id='split', signal=SignalSpec(nperseg=2560))
    issue = submission_issues(ws, instantiate('pa-gru-smoke-v1', 'split'))[0][0]
    assert 'nperseg' in issue.message and 'spec.json' in issue.hint, 'the trainer reads spec.json, not the manifest'

    path = ws.dataset_raw_dir('dpa-200mhz') / 'val_output.csv'
    path.write_text('\n'.join(['I,Q', 'nan,0', *path.read_text().splitlines()[2:]]) + '\n')
    monkeypatch.setattr(ds, '_SCANNED', {})
    assert '1 samples' in submission_issues(ws, config)[0][0].message


def test_samples_are_read_once_per_data_version(tmp_path, monkeypatch):
    ws = capture(tmp_path)
    reads = []
    load = ds.load_version_arrays
    monkeypatch.setattr(ds, '_SCANNED', {})
    monkeypatch.setattr(ds, 'load_version_arrays', lambda *a, **k: reads.append(a) or load(*a, **k))
    for seed in range(3):
        assert not submission_issues(ws, instantiate('pa-gru-smoke-v1', 'mine', seed=seed))[0]
    assert len(reads) == 1
