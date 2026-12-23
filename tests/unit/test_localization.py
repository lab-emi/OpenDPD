"""Presentation-only localization must retain scientific values and command text."""
import ast
import json
import re
from pathlib import Path

import pytest

import opendpd
from opendpd.core.metrics.registry import list_profiles
from opendpd.schemas import UI_LANGUAGES, WorkspaceSettings
from opendpd.schemas.measurement import ATTESTATION, MOCK_ATTESTATION
from opendpd.services.config import validate
from opendpd.studio.localization import catalogue, language_tag, localize
from opendpd.studio.strings import shell_strings


@pytest.mark.parametrize("language", UI_LANGUAGES)
def test_catalogue_and_native_language_are_complete(language):
    en, translated = catalogue("en"), catalogue(language)
    assert translated.keys() == en.keys()
    for key, value in translated.items():
        assert value.strip(), key
        assert sorted(re.findall(r"\{(\w+)\}", value)) == sorted(re.findall(r"\{(\w+)\}", en[key])), key
    assert WorkspaceSettings(language=language).language == language
    assert "{count}" in shell_strings(language).quit_body
    assert language_tag(language) == ("zh-CN" if language == "zh" else language)


@pytest.mark.parametrize("language", UI_LANGUAGES)
def test_the_back_off_note_is_translated_with_its_value(language):
    from opendpd.services.experiments import back_off_note

    assert back_off_note(None) is back_off_note(0.8) is back_off_note(-0.5) is None
    note = back_off_note(-5.7)
    text = localize(note, language)
    assert "-5.70 dB" in text and "{" not in text and (text == note) is (language == "en")


@pytest.mark.parametrize("language", UI_LANGUAGES)
def test_diagnostic_values_and_commands_are_preserved(language):
    text = localize("cross-correlation peaks at +1.25 samples (correlation 0.98)", language)
    assert "+1.25" in text and "0.98" in text
    assert "{" not in text
    if language != "en":
        assert localize("Input and output are time aligned", language) != "Input and output are time aligned"
    command = "opendpd run --config train.json --workspace <workspace>"
    assert localize(command, language) == command
    assert localize("my-capture-01", language) == "my-capture-01"


def _texts(node):
    """The texts an expression can produce, with 7 for each inserted value; nothing for a text made elsewhere."""
    if isinstance(node, ast.Constant):
        return [node.value] if isinstance(node.value, str) else []
    if isinstance(node, ast.IfExp):
        return _texts(node.body) + _texts(node.orelse)
    if isinstance(node, ast.BinOp):
        return [a + b for a in _texts(node.left) for b in _texts(node.right) or ["7"]]
    if isinstance(node, ast.JoinedStr):
        texts = [""]
        for part in node.values:
            texts = [a + b for a in texts for b in _texts(part if isinstance(part, ast.Constant) else part.value) or ["7"]]
        return texts
    return []


def test_configuration_problems_are_translated():
    """The experiment form lists these under the fields, in the language of the user."""
    root, untranslated, found = Path(opendpd.__file__).parent, [], 0
    for path in (root / "services" / "config.py", root / "services" / "experiments.py", root / "core" / "registry.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call) or getattr(node.func, "id", None) not in ("ConfigIssue", "RegistryError"):
                continue
            for argument in node.args[1:] + [k.value for k in node.keywords if k.arg in ("message", "hint")]:
                for text in _texts(argument):
                    found += 1
                    if localize(text, "zh") == text:
                        untranslated.append(f"{path.name}:{node.lineno}: {text}")
    assert found > 50 and untranslated == []


def test_errors_of_forms_uploads_and_captures_are_translated():
    """Studio shows these for a refused configuration, a refused file and a failed scoring of a measurement."""
    root, found = Path(opendpd.__file__).parent, []
    for name in ("schemas/experiment.py", "services/csv_upload.py", "services/measurements.py", "core/measurement.py", "services/numpy_input.py"):
        for node in ast.walk(ast.parse((root / name).read_text(encoding="utf-8"))):
            values = []
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                values = node.exc.args
            elif isinstance(node, ast.Call) and getattr(node.func, "id", None) == "ConfigIssue":
                values = node.args[1:]
            found += [f"{name}: {text}" for value in values for text in _texts(value)]
    found = [text.replace("7 capture: 7", f"{role} capture: 7") for text in found for role in ("with_dpd", "without_dpd")]
    untranslated = [text for text in found if localize(text.split(": ", 1)[1], "zh") == text.split(": ", 1)[1]]
    assert len(found) > 120 and untranslated == []


def test_the_reasons_of_an_ended_run_are_translated():
    """The supervisor and the executor end a run with these; a reason can hold another one and the note on the checkpoint."""
    root, found = Path(opendpd.__file__).parent, []
    for name in ("runtime/supervisor.py", "services/experiments.py"):
        for node in ast.walk(ast.parse((root / name).read_text(encoding="utf-8"))):
            values = []
            if isinstance(node, ast.Assign):
                names = {getattr(target, "id", None) for target in ast.walk(node.targets[0])}
                values = (node.value.elts if isinstance(node.value, ast.Tuple) else [node.value]) if names & {"reason", "hint", "after_grace"} else []
            elif isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) in ("transition", "RunError", "RunCancelled"):
                values = node.args[:1] + [k.value for k in node.keywords if k.arg in ("reason", "message", "hint")]
            found += [text for value in values for text in _texts(value)]
    notes = ["", "; the best checkpoint so far is kept as artifact checkpoint-best", "; no usable checkpoint had been saved yet"]
    found = [re.sub(r"(?<=[a-z])7$", note, text).replace(": 7", ": stopped before training batch 7 of 9" + note) for text in found for note in notes]
    # an exception from elsewhere keeps its class and its text
    found = [text for text in found if not re.match(r"7: ", text)]
    english = [text for text in found if re.search("[a-z]{3,} [a-z]{3,}", localize(text, "zh").replace("artifact checkpoint-best", ""))]
    assert len(found) > 60 and english == []
    assert localize("service shut down while the run was in progress: stopped before training batch 7 of 9" + notes[1], "zh") == \
        "服务在实验运行期间关闭：在第 7 / 9 个训练批次之前停止；目前最佳的检查点保存为 artifact checkpoint-best"


def test_notes_of_signals_and_metrics_are_translated():
    """Studio shows these under a generated or uploaded signal and next to a metric."""
    root = Path(opendpd.__file__).parent
    found = [m.notes for p in list_profiles() for m in p.metrics if m.notes]
    found += [spec["description"] for spec in (json.loads(p.read_text(encoding="utf-8")) for p in root.parent.glob("dataset/synthetic/*/*/dataset.json"))]
    for name in ("core/waveforms/generator.py", "core/waveforms/nr_tm/plan.py", "services/signal_import.py"):
        for node in ast.walk(ast.parse((root / name).read_text(encoding="utf-8"))):
            values = []
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "append":
                values = node.args if getattr(node.func.value, "id", None) in ("notes", "warnings") else []
            elif isinstance(node, (ast.Assign, ast.AugAssign, ast.keyword)) and isinstance(node.value, ast.List):
                target = node.arg if isinstance(node, ast.keyword) else getattr(node.targets[0] if isinstance(node, ast.Assign) else node.target, "id", None)
                values = node.value.elts if target == "notes" else []
            found += [text for value in values for text in _texts(value)]
    # the NB-IoT power balance is a paragraph of TS 38.141-1 and stays in the language of the standard
    untranslated = [text for text in found if localize(text, "zh") == text and not text.startswith("NR-N-TM")]
    assert len(found) > 35 and untranslated == []


def test_result_texts_and_trace_names_are_translated():
    """The result page shows the signal chain, the baselines, the scaling and the plotted traces."""
    services, found = Path(opendpd.__file__).parent / "services", []
    for name in ("evaluation.py", "measurements.py", "experiments.py"):
        for node in ast.walk(ast.parse((services / name).read_text(encoding="utf-8"))):
            values = []
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("SignalStage", "BaselineScore", "ScalingInfo", "SignalReference"):
                values = [k.value for k in node.keywords if k.arg in ("role", "source", "description", "input_scaling", "gain_rule")]
            elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "roles" and isinstance(node.value, ast.Dict):
                values = node.value.keys
            elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Subscript):
                target = node.targets[0]
                key = getattr(target.slice, "value", None)
                values = [node.value] if key == "source" else [target.slice] if getattr(target.value, "id", None) == "roles" else []
            found += [text for value in values for text in _texts(value)]
    found = [text.replace("correlation 7; 7", f"correlation 7; {end}") for text in found for end in (ATTESTATION, MOCK_ATTESTATION)]
    # formulas and the name of a legacy function are the same in every language
    untranslated = [text for text in found if localize(text, "zh") == text and text != "u = DPD(x)" and not text.startswith("max|y_train|")]
    assert len(found) > 80 and untranslated == []


@pytest.mark.parametrize("reason", [
    "stopped before training batch 517 of 1428", "stopped before validation batch 2 of 9", "stopped after the last epoch", "stopped while the test split was being scored",
])
def test_the_reason_of_a_cancelled_training_is_translated(reason):
    text = reason + "; the best checkpoint so far is kept as artifact checkpoint-best"
    assert "停止" in localize(text, "zh") and "stopped" not in localize(text, "zh")


def test_the_progress_of_an_arena_evaluation_is_translated():
    root, found = Path(opendpd.__file__).parent, []
    for node in ast.walk(ast.parse((root / "core" / "arena_runner.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "emit":
            found += _texts(node.args[2])
    found = [text.replace("7 · epoch", "a · ≤250 parameters · seed 0 · epoch").replace("7 · det", "a · ≤250 parameters · seed 0 · det").replace("test: 7", "test: a · ≤250 parameters · seed 0")
             for text in found]
    assert len(found) == 5
    for text in found:
        assert not re.search("epoch|parameters|seed|fit|test|data|complete", localize(text, "zh")), text


@pytest.mark.parametrize("change", [
    {"training": {"epochs": 0}}, {"training": {"epochs": 1.5}}, {"training": {"epochs": "many"}}, {"training": {"learning_rate": -1}},
    {"training": {"loss": "huber"}}, {"training": {"dropout": 1}}, {"task": "train"}, {"execution": {"device": "tpu"}}, {"dataset": {}},
    {"training": {"lr_end": 1}}, {"task": "train_dpd"},
])
def test_schema_errors_are_translated(change):
    config = {"task": "train_pa", "dataset": {"id": "DPA_200MHz"}, "model": {"key": "gru"}} | change
    issues = validate(config).errors
    assert issues
    for issue in issues:
        assert localize(issue.message, "zh") != localize(issue.message, "en")
        assert not localize(issue.message, "en").startswith("Value error")
