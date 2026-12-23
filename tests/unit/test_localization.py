"""Presentation-only localization must retain scientific values and command text."""
import ast
import json
import re
from pathlib import Path

import pytest

import opendpd
from opendpd.core.metrics.registry import list_profiles
from opendpd.schemas import UI_LANGUAGES, WorkspaceSettings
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


@pytest.mark.parametrize("change", [
    {"training": {"epochs": 0}}, {"training": {"epochs": 1.5}}, {"training": {"epochs": "many"}}, {"training": {"learning_rate": -1}},
    {"training": {"loss": "huber"}}, {"training": {"dropout": 1}}, {"task": "train"}, {"execution": {"device": "tpu"}}, {"dataset": {}},
])
def test_schema_errors_are_translated(change):
    config = {"task": "train_pa", "dataset": {"id": "DPA_200MHz"}, "model": {"key": "gru"}} | change
    issues = validate(config).errors
    assert issues
    for issue in issues:
        assert localize(issue.message, "zh") != issue.message
