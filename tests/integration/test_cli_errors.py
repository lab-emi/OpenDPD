"""What a wrong request prints: one line with the next step and exit code 2; a defect of the program keeps its traceback."""

import errno
import io
import json
import os
import shutil
import sys
import zipfile

import numpy as np
import pytest

from opendpd.cli import studio_main
from opendpd.schemas import ArtifactKind
from opendpd.services.experiments import create_run, execute_run, load_artifacts
from opendpd.services.recipes import instantiate
from opendpd.services.workspace import Workspace, WorkspaceError


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A workspace with one finished PA run; tests that damage it work on a copy."""
    ws = Workspace.create(tmp_path_factory.mktemp("errors") / "ws")
    ws.register_builtin_dataset("DPA_200MHz")
    record = execute_run(ws, create_run(ws, instantiate("pa-gru-smoke-v1", "dpa-200mhz")).run_id)
    assert record.status.value == "succeeded"
    return ws, record.run_id


@pytest.fixture
def damaged(trained, tmp_path):
    shutil.copytree(trained[0].root, tmp_path / "copy")
    return Workspace.open(tmp_path / "copy"), trained[1]


@pytest.fixture
def files(tmp_path, monkeypatch):
    """The wrong files a user can name, in the current directory."""
    monkeypatch.chdir(tmp_path)
    x = np.random.default_rng(0).normal(size=(6000, 4)) * 0.2
    capture = "I_in,Q_in,I_out,Q_out\n" + "\n".join(",".join(f"{v:.4f}" for v in row) for row in x) + "\n"
    for name in ("good.csv", "测量数据.csv"):
        (tmp_path / name).write_text(capture, encoding="utf-8")
    (tmp_path / "binary.csv").write_bytes(bytes(range(256)) * 40)
    (tmp_path / "bad.npy").write_bytes(b"nope")
    (tmp_path / "text.zip").write_text("not a zip")
    with zipfile.ZipFile(tmp_path / "other.zip", "w") as other:
        other.writestr("notes.txt", "x")
    (tmp_path / "header.csv").write_text("I_in,Q_in,I_out,Q_out\n")
    (tmp_path / "text.txt").write_text("a file")
    (tmp_path / "broken.json").write_text("{nope")
    (tmp_path / "list.json").write_text("[1, 2]")
    (tmp_path / "folder").mkdir()
    config = instantiate("pa-gru-smoke-v1", "dpa-200mhz").model_dump(mode="json")
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "epochs.json").write_text(json.dumps({**config, "training": {**config["training"], "epochs": -1}}))
    return tmp_path


def refusal(capsys, *argv, workspace=None) -> str:
    """The one line on stderr of a refused command."""
    argv = [str(a) for a in argv] + (["--workspace", str(workspace)] if workspace else [])
    try:
        code = studio_main(argv)
    except SystemExit as stop:               # argparse, which prints the usage first
        code = stop.code
        err = capsys.readouterr().err.strip().splitlines()[-1]
        assert ": error: " in err
    else:
        err = capsys.readouterr().err.strip()
        assert err.startswith("error: ") and "\n" not in err, err
    assert code == 2
    return err


@pytest.mark.parametrize("argv, said", [
    (["run", "--config", "missing.json"], "missing.json: No such file or directory (check the path)"),
    (["run", "--config", "broken.json"], "not valid JSON in broken.json: "),
    (["run", "--config", "list.json"], "ExperimentConfig in list.json: "),
    (["run", "--config", "epochs.json"], "ExperimentConfig in epochs.json: training.epochs: Input should be greater than or equal to 1 (got -1)"),
    (["run", "--recipe", "nonsense", "--dataset", "dpa-200mhz"], "unknown recipe 'nonsense'; known: "),
    (["run", "--recipe", "pa-gru-smoke-v1", "--dataset", "nope"], "dataset 'nope' is not registered in "),
    (["run", "--recipe", "dpd-gru-smoke-v1", "--dataset", "dpa-200mhz", "--pa-run", "run-nope", "--device", "auto"],
     "run 'run-nope' does not exist"),
    (["run", "--config", "config.json", "--idempotency-key", "k" * 300], "--idempotency-key: String should have at most 256"),
    (["evaluate", "run-nope"], "`opendpd runs list --workspace "),
    (["import", "text.zip"], "text.zip is not an OpenDPD experiment package"),
    (["import", "missing.zip"], "missing.zip does not exist"),
    (["datasets", "import", "测量数据.csv"], "(command line: --id my-capture)"),
    (["datasets", "import", "测量数据.csv", "--csv-format", "auto"], "(command line: --id my-capture)"),
    (["datasets", "import", "good.csv", "--id", "Bad Id"], "dataset id 'Bad Id' is not an identifier"),
    (["datasets", "import", "good.csv", "--fs", "-1"], "--fs: Input should be greater than 0 (got -1.0)"),
    (["datasets", "import", "good.csv", "--fs", "1e6", "--bandwidth", "2e6"], "bandwidth_hz cannot exceed sample_rate_hz"),
    (["datasets", "import", "good.csv", "--ratios", "1", "1", "1"], "--ratios: ratios must sum to 1"),
    (["datasets", "import", "good.csv", "--guard", "-4"], "--guard: Input should be greater than or equal to 0"),
    (["datasets", "import", "binary.csv"], "binary.csv is not a text file"),
    (["datasets", "import", "bad.npy"], "bad.npy cannot be read"),
    (["datasets", "import", "header.csv"], "header.csv holds no samples"),
    (["datasets", "import", "good.csv", "--fs", "inf"], "argument --fs: invalid finite number value: 'inf'"),
    (["datasets", "import", "good.csv", "--ratios", "0.5", "nan", "0.5"], "argument --ratios: invalid finite number value: 'nan'"),
    (["datasets", "import", "good.csv", "--map", "I_inn=I_in"], "--map does not know I_inn"),
    (["datasets", "doctor", "nope"], "`opendpd datasets list --workspace "),
    (["datasets", "preprocess", "dpa-200mhz"], "--version"),
    (["datasets", "preprocess", "dpa-200mhz", "--version", "v2", "--delay", "nan"], "argument --delay: invalid finite number value: 'nan'"),
    (["datasets", "preprocess", "dpa-200mhz", "--preview", "--delay", "38398"], "a delay of 38398 samples leaves nothing of the 38400 samples"),
    (["datasets", "preprocess", "dpa-200mhz", "--version", "v2", "--gain-db", "1e5"], "give a value from -200 to 200 dB"),
    (["datasets", "add-root", "lab", "nowhere"], "nowhere is not a directory"),
    (["import", "other.zip"], "not an OpenDPD experiment package: the zip file has no package.json"),
    (["run", "--recipe", "pa-gru-smoke-v1", "--dataset", "dpa-200mhz", "--seed", "4294967296"], "a whole number from 0 to 4294967295"),
    (["benchmark", "run", "list.json"], "BenchmarkPlan in list.json: "),
    (["adaptation", "run", "broken.json"], "not valid JSON in broken.json: "),
    (["instruments", "dry-run", "--apply-run", "run-nope", "--out", "captures"], "run 'run-nope' does not exist"),
    (["gui", "--no-browser", "--port", "99999"], "argument --port: takes a number from 1 to 65535"),
])
def test_wrong_requests_are_one_line_with_exit_code_2(trained, files, capsys, argv, said):
    assert said in refusal(capsys, *argv, workspace=trained[0].root)


@pytest.mark.parametrize("argv, said", [
    (["validate", "--config", "folder"], "folder"),              # a directory: EISDIR, or EACCES on Windows
    (["leaderboard", "check", "list.json"], "SubmissionCard in list.json: "),
    (["figures", "replay", "text.zip", "--out", "figure"], "text.zip is not a figure bundle"),
    (["figures", "replay", "other.zip", "--out", "figure"], "other.zip is not a figure bundle: it has no manifest.json"),
    (["waveforms", "generate", "--subframes", "0", "--out", "wf"], "--subframes: Input should be greater than or equal to 1"),
    (["waveforms", "generate", "--out", "text.txt"], "text.txt is a file; name a directory"),
    (["benchmark", "plan", "--dataset", "x", "--seeds", "a,b", "--out", "p.json"], "whole numbers separated by commas"),
    (["benchmark", "plan", "--dataset", "x", "--seeds", "1", "--out", "p.json"], "--seeds: List should have at least 3 items"),
    (["benchmark", "plan", "--dataset", "x", "--seeds", "1,2,-3", "--out", "p.json"], "a whole number from 0 to 4294967295; got '-3'"),
    (["benchmark", "plan", "--dataset", "x", "--out", "folder"], "folder is a directory; name a file"),
    (["benchmark", "plan", "--dataset", "x", "--out", "text.txt/new/p.json"], "is below text.txt, which is a file"),
    (["adaptation", "plan", "c", "--workspace", "x", "--pa-recipe", "r", "--target-metric", "NMSE", "--target-threshold", "nan", "--out", "p.json"],
     "argument --target-threshold: invalid finite number value: 'nan'"),
])
def test_wrong_requests_without_a_workspace(files, capsys, argv, said):
    assert said in refusal(capsys, *argv)


@pytest.mark.parametrize("argv", [["datasets", "list"], ["datasets", "doctor", "x"], ["run", "--config", "config.json"],
                                  ["evaluate", "run-x"], ["report", "run-x"]])
def test_a_workspace_that_does_not_exist_is_not_created(files, capsys, argv):
    line = refusal(capsys, *argv, workspace="nowhere")
    assert "not a workspace" in line and "`opendpd datasets import-builtin DPA_200MHz --workspace nowhere` starts a new one" in line
    assert not (files / "nowhere").exists()
    assert "--workspace takes a directory" in refusal(capsys, *argv, workspace="text.txt")


@pytest.mark.parametrize("capture, message", [
    ("bad.npy", "cannot be read as a capture"),
    ("text.zip.npz", "cannot be read as a capture: File is not a zip file"),
    ("good.csv --columns a,b", "no I/Q columns ('a', 'b')"),
])
def test_a_capture_that_cannot_be_read_makes_no_failed_run(trained, files, capsys, capture, message):
    ws, run_id = trained
    (files / "text.zip").rename(files / "text.zip.npz")
    (files / "conditions.json").write_text('{"pa": "x", "capture_chain": "y", "sample_rate_hz": 800000000.0, "drive": "d", "calibration": "none", "measured_at": "2026-12-01T00:00:00+00:00", "operator": "me"}')
    line = refusal(capsys, "measurements", "import", "--apply-run", run_id, "--with-dpd", *capture.split(), "--conditions", "conditions.json",
                   workspace=ws.root)
    assert message in line and ws.list_run_ids() == [run_id]


def test_a_configuration_nested_too_deeply_is_no_defect(files, capsys):
    (files / "deep.json").write_text("[" * 200_000)
    assert "JSON nested deeper than 512 levels is not accepted in deep.json" in refusal(capsys, "validate", "--config", "deep.json")


def test_a_target_threshold_needs_its_metric(trained, files, capsys):
    line = refusal(capsys, "adaptation", "plan", "apa-200mhz-batches-v1", "--pa-recipe", "pa-gru-smoke-v1", "--target-threshold", "-30",
                   "--out", "p.json", workspace=trained[0].root)
    assert "--target-metric is required with --target-threshold" in line


@pytest.mark.parametrize("argv", [["import", "missing.zip"], ["import", "text.zip", "--inspect"], ["datasets", "import", "missing.csv"],
                                  ["datasets", "add-root", "lab", "missing"], ["datasets", "import-builtin", "NOPE"]])
def test_a_refused_import_starts_no_workspace(files, capsys, argv):
    refusal(capsys, *argv, workspace="nowhere")
    assert not (files / "nowhere").exists()


@pytest.mark.skipif(sys.platform == "win32" or not hasattr(os, "getuid") or os.getuid() == 0, reason="needs folder permissions")
def test_an_output_in_a_folder_that_cannot_be_searched(files, capsys):
    (files / "folder").chmod(0)
    try:
        assert refusal(capsys, "benchmark", "plan", "--dataset", "x", "--out", "folder/p.json").startswith("error: folder/p.json: Permission denied")
    finally:
        (files / "folder").chmod(0o700)


def test_two_runs_of_one_seed_are_no_submission(trained, files, capsys):
    ws, run_id = trained
    line = refusal(capsys, "leaderboard", "prepare", run_id, run_id, "--out", "board", "--id", "mine", "--submitter", "me", workspace=ws.root)
    assert "have the same seed 0; name one run per seed" in line


def test_a_damaged_run_index_is_refused_before_studio_starts(damaged, capsys):
    ws, _ = damaged
    (ws.root / "metadata.sqlite").write_bytes(b"not a database" * 100)
    assert f"{ws.root / 'metadata.sqlite'} is damaged" in refusal(capsys, "gui", "--no-browser", workspace=ws.root)


def test_output_for_a_reader_that_left_or_a_code_page_without_the_character(trained, monkeypatch, capsys):
    class Closed(io.StringIO):
        def flush(self):
            raise BrokenPipeError

        def fileno(self):
            return os.open(os.devnull, os.O_WRONLY)

    monkeypatch.setattr(sys, "stdout", Closed())
    assert studio_main(["profiles"]) == 1                # a small answer is only written by the flush
    western = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", western)
    monkeypatch.setattr("opendpd.commands.cmd_models", lambda args: print("测量") or 0)
    assert studio_main(["models"]) == 0
    assert western.buffer.getvalue().strip() == b"\\u6d4b\\u91cf"


def test_a_default_workspace_that_is_a_file_is_refused(files, monkeypatch, capsys):
    monkeypatch.setenv("OPENDPD_WORKSPACE", "text.txt")
    assert "not a workspace" in refusal(capsys, "gui", "--no-browser")


@pytest.mark.parametrize("argv", [["evaluate"], ["deploy"], ["export-model"], ["stream"],
                                  ["run", "--recipe", "dpd-gru-smoke-v1", "--dataset", "dpa-200mhz", "--pa-run"]])
def test_a_missing_checkpoint_is_named_before_anything_runs(damaged, capsys, argv):
    ws, run_id = damaged
    checkpoint = load_artifacts(ws, run_id).by_kind(ArtifactKind.checkpoint)[0].file.path
    (ws.run_dir(run_id) / checkpoint).unlink()
    line = refusal(capsys, *argv, run_id, workspace=ws.root)
    assert run_id in line and "is missing" in line and "restore the file or train the model again" in line
    assert ws.list_run_ids() == [run_id]                 # no failed run is left behind


@pytest.mark.parametrize("damage, argv", [("runs/{run}/run.json", ["evaluate", "{run}"]), ("workspace.json", ["datasets", "list"]),
                                          ("workspace.json", ["gui", "--no-browser"]),
                                          ("datasets/dpa-200mhz/manifest.json", ["datasets", "list"])])
def test_a_damaged_workspace_file_is_named(damaged, capsys, damage, argv):
    ws, run_id = damaged
    path = ws.root / damage.format(run=run_id)
    path.write_text("{half")
    assert f"not valid JSON in {path}: " in refusal(capsys, *(a.format(run=run_id) for a in argv), workspace=ws.root)


@pytest.mark.parametrize("code, step", [(errno.ENOSPC, "free some space on the disk"), (errno.EROFS, "the disk is read-only"),
                                        (errno.EACCES, "check its permissions or choose another path")])
def test_a_disk_that_cannot_be_written_is_one_line(trained, files, monkeypatch, capsys, code, step):
    def full(source, target):
        raise OSError(code, "the system's words", str(source))

    monkeypatch.setattr("opendpd.services.workspace.os.replace", full)
    line = refusal(capsys, "benchmark", "plan", "--dataset", "x", "--out", "plan.json")
    assert line.startswith("error: plan.json: the system's words") and step in line      # not the temporary file's name


def defect(kind):
    from pydantic import TypeAdapter

    from opendpd.schemas import RunLineage

    return {"key": lambda: {}["lost"], "value": lambda: int("x"), "type": lambda: None + 1, "stop": lambda: next(iter(())),
            "library": lambda: np.zeros(3).reshape(2, 2), "schema": lambda: RunLineage(run_id="run-1", parents=3),
            "adapter": lambda: TypeAdapter(int).validate_python("x")}[kind]


@pytest.mark.parametrize("kind", ["key", "value", "type", "stop", "library", "schema", "adapter"])
def test_a_defect_keeps_its_traceback(monkeypatch, capsys, kind):
    monkeypatch.setattr("opendpd.commands.cmd_models", lambda args: defect(kind)())
    with pytest.raises(Exception) as raised:
        studio_main(["models"])
    assert not isinstance(raised.value, SystemExit) and "error:" not in capsys.readouterr().err


def test_ctrl_c_and_a_refusal_of_several_lines(monkeypatch, capsys):
    def interrupted(args):
        raise KeyboardInterrupt

    def refused(args):
        raise WorkspaceError("first\n  second")

    monkeypatch.setattr("opendpd.commands.cmd_models", interrupted)
    assert studio_main(["models"]) == 130
    assert capsys.readouterr().err == "stopped by Ctrl+C\n"
    monkeypatch.setattr("opendpd.commands.cmd_models", refused)
    assert refusal(capsys, "models") == "error: first second"
