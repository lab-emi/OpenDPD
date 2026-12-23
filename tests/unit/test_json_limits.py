"""JSON from outside is refused by its nesting, not by where the running interpreter's parser gives up."""

import json
import random

import pytest

from opendpd.core import json_limits
from opendpd.core.json_limits import MAX_JSON_DEPTH, json_problem, loads_limited


def nested(depth, opening="[", closing="]"):
    return (opening * depth + closing * depth).encode()


def test_the_limit_is_exact_and_everything_within_it_is_parsed():
    assert loads_limited(nested(MAX_JSON_DEPTH)) == json.loads(nested(MAX_JSON_DEPTH))
    for body in (nested(MAX_JSON_DEPTH + 1), nested(30_000), nested(1_000_000), b"[" * 5000, b'{"a":' * 5000, b'[{"a":' * 2500):
        with pytest.raises(ValueError, match=f"nested deeper than {MAX_JSON_DEPTH} levels"):
            loads_limited(body)


def test_wide_documents_and_brackets_in_strings_are_not_nesting():
    for value in ([[i] for i in range(5000)], {"text": "[{" * 5000}, ['"' + "[" * 5000, "\\"], {"[" * 5000: '\\"' + "{" * 5000}):
        assert loads_limited(json.dumps(value).encode()) == value


@pytest.mark.parametrize("start", [b'["a",', b'["\\\\",', b'["\\"",', '["é",'.encode(), b'{"[":1,"b":'])
def test_brackets_after_a_string_are_counted(start):
    assert json_problem(start + nested(MAX_JSON_DEPTH - 1)) is None
    assert json_problem(start + nested(MAX_JSON_DEPTH)) is not None


def test_other_encodings_cannot_hide_brackets_from_the_count():
    """json.loads guesses UTF-16/32; the second byte of U+2200 looks like a quotation mark to a byte count."""
    text = '["\u2200",' + "[" * 600 + "]" * 600 + "]"
    for encoding in ("utf-16-le", "utf-16-be", "utf-16", "utf-32"):
        with pytest.raises(ValueError, match="UTF-8"):
            loads_limited(text.encode(encoding))
    assert loads_limited(b'\xef\xbb\xbf{"a":1}') == {"a": 1}          # a byte order mark is still read


def test_other_syntax_errors_are_left_to_the_parser():
    for body in (b"", b"{", b"]" * 1000 + b"[" * 1000, b'"' + b"[" * 1000):
        assert json_problem(body) is None
        with pytest.raises(json.JSONDecodeError):
            loads_limited(body)


def test_the_count_agrees_with_the_parsed_document(monkeypatch):
    monkeypatch.setattr(json_limits, "MAX_JSON_DEPTH", 5)
    rnd = random.Random(20261223)

    def document(levels):
        if levels == 0 or rnd.random() < 0.2:
            return rnd.choice([1, None, "[", '"', "\\", 'a"[', '\\"{', "é]", "\n"])
        if rnd.random() < 0.5:
            return [document(levels - 1) for _ in range(rnd.randint(0, 3))]
        return {rnd.choice(["[", '"{', "\\", "k"]) + str(i): document(levels - 1) for i in range(rnd.randint(0, 3))}

    def depth(value):
        if not isinstance(value, (list, dict)):
            return 0
        return 1 + max(map(depth, value.values() if isinstance(value, dict) else value), default=0)
    deep = 0
    for _ in range(3000):
        value = document(8)
        refused = json_problem(json.dumps(value, ensure_ascii=rnd.random() < 0.5).encode()) is not None
        assert refused == (depth(value) > 5), value
        deep += refused
    assert 300 < deep < 2700


def test_hostile_text_is_scanned_once():
    """An unterminated string full of escaped quotes would cost a backtracking scanner minutes."""
    body = b"[" * 600 + b'"' + b'\\"' * 1_000_000
    assert json_problem(body) is not None


def test_hardware_report_nested_deeper_than_the_limit_is_refused_like_other_invalid_json(tmp_path):
    from types import SimpleNamespace

    from opendpd.services.hardware_costs import attachment
    from opendpd.services.workspace import WorkspaceError
    ws = SimpleNamespace(root=tmp_path)
    for body in (nested(3000), nested(2_000_000), b"{"):
        with pytest.raises(WorkspaceError, match="valid UTF-8 text or JSON"):
            attachment(ws, "cost.json", body)
    assert attachment(ws, "cost.json", b'{"power_w": 0.5}').size_bytes == 16


@pytest.mark.parametrize("command", [["validate", "--config"], ["benchmark", "run"], ["leaderboard", "check"]], ids=" ".join)
def test_files_named_on_the_command_line_follow_the_same_limit(command, tmp_path, capsys):
    """On Python 3.11 the parser's RecursionError reached the terminal as a traceback."""
    from opendpd.cli import studio_main
    from opendpd.services.workspace import Workspace
    Workspace.create(tmp_path / "ws")
    path = tmp_path / "nested.json"
    path.write_bytes(nested(5000, '{"a":', "}").replace(b":}", b":1}"))
    argv = [*command, str(path)] + (["--workspace", str(tmp_path / "ws")] if command[0] != "leaderboard" else [])
    assert studio_main(argv) == 2
    assert f"nested deeper than {MAX_JSON_DEPTH} levels" in capsys.readouterr().err


def test_stored_json_follows_the_same_limit(tmp_path):
    from opendpd.services.workspace import read_json, write_json_atomic
    path = tmp_path / "stored.json"
    write_json_atomic(path, {"name": "Verstärker 功放", "points": [[i, -i] for i in range(2000)]})
    assert read_json(path)["name"] == "Verstärker 功放"
    for refused in (nested(MAX_JSON_DEPTH + 1), b"\xed\xa0\x80", b'"\xed\xa0\x80"'):         # the last two: a surrogate is not UTF-8
        path.write_bytes(refused)
        with pytest.raises(ValueError):
            read_json(path)
