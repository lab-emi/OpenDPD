"""Presentation-only localization must retain scientific values and command text."""
import ast
import re
from pathlib import Path

import pytest

import opendpd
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
