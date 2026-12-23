"""Repository hygiene invariants migrated from .github/CODEOWNERS and ADR-0000."""

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_codeowners_paths_exist_unique_and_cover_backbone_protected():
    codeowners = ROOT / ".github" / "CODEOWNERS"
    assert codeowners.is_file()
    entries = []
    for raw in codeowners.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        pattern = line.split()[0]
        entries.append(pattern)

    dups = sorted({p for p in entries if entries.count(p) > 1})
    assert not dups, f"duplicate CODEOWNERS entries: {dups}"

    missing = []
    for pattern in entries:
        rel = pattern.lstrip("/").rstrip("/")
        if not (ROOT / rel).exists():
            missing.append(pattern)
    assert not missing, f"CODEOWNERS paths missing from repository: {missing}"

    # Every path protected by check_user_backbone_review.py must be covered by CODEOWNERS.
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_user_backbone_review as review_gate

    normalized = [p.lstrip("/") for p in entries]
    uncovered = []
    for protected in sorted(review_gate.PROTECTED):
        if not any(
            protected == pat or (pat.endswith("/") and protected.startswith(pat))
            for pat in normalized
        ):
            uncovered.append(protected)
    assert not uncovered, f"check_user_backbone_review.PROTECTED not covered by CODEOWNERS: {uncovered}"


def test_adrs_follow_template_and_cite_existing_tests():
    adr_dir = ROOT / "docs" / "architecture" / "adr"
    if not adr_dir.is_dir():
        return
    for adr in sorted(adr_dir.glob("[0-9][0-9][0-9][0-9]-*.md")):
        if adr.name.startswith("0000-"):
            continue
        text = adr.read_text(encoding="utf-8")
        for field in ("**Status:**", "**Date:**", "**Deciders:**"):
            assert field in text, f"{adr.name} missing metadata field {field}"
        for heading in ("## Context", "## Decision", "## Verification"):
            assert heading in text, f"{adr.name} missing section {heading}"
        status = re.search(r"\*\*Status:\*\*\s*(\S+)", text)
        assert status and status.group(1).lower() in {"proposed", "accepted", "superseded"}, adr.name

        verif = text.split("## Verification", 1)[1].split("\n## ", 1)[0]
        for cited in re.findall(r"`((?:tests|frontend)/[^`]+\.(?:py|ts|tsx))`", verif):
            assert (ROOT / cited).is_file(), f"{adr.name} cites missing test file: {cited}"


def test_server_routes_use_structured_error_helper_only():
    """All API routes must raise structured errors via api_error/_error, never raw HTTPException(detail=str)."""
    allowed_statuses = {400, 401, 403, 404, 409, 413, 422, 429, 500, 503}
    server_dir = ROOT / "opendpd" / "server"
    for path in sorted(server_dir.glob("*.py")):
        if path.name == "errors.py":
            continue
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"(?<!def\s)\bHTTPException\s*\(", text), (
            f"{path.name} constructs HTTPException directly instead of using api_error/_error")
        for status_s, code in re.findall(r"(?:_error|api_error)\(\s*(\d+)\s*,\s*[\"']([^\"']+)[\"']", text):
            status = int(status_s)
            assert status in allowed_statuses, f"{path.name}: unexpected HTTP status {status} for {code}"
            assert re.fullmatch(r"[a-z][a-z0-9_]{1,47}", code), f"{path.name}: non-canonical error code {code!r}"


def test_api_routes_reject_traversal_with_structured_error_envelope(tmp_path):
    """Single-parameter GET /api/v1/.../{id} routes must never return 200/500 on traversal/bad identifiers."""
    from fastapi.testclient import TestClient

    from opendpd.server.app import create_app

    app = create_app(tmp_path / "ws", bootstrap_token="inv-tok")
    single_param_gets = []
    for path, ops in app.openapi()["paths"].items():
        if not path.startswith("/api/v1/") or "get" not in ops:
            continue
        params = re.findall(r"\{([^}:]+)(?::[^}]+)?\}", path)
        if len(params) == 1:
            single_param_gets.append(path)
    assert single_param_gets

    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        boot = client.post("/api/v1/session/bootstrap", json={"token": "inv-tok"})
        assert boot.status_code == 200
        for template in single_param_gets:
            for hostile in ("..%2Fescape", "bad key!"):
                url = re.sub(r"\{[^}]+\}", hostile, template)
                resp = client.get(url)
                assert resp.status_code in (400, 403, 404, 409, 422), (template, hostile, resp.status_code, resp.text[:200])
                body = resp.json()
                assert isinstance(body, dict) and isinstance(body.get("error"), dict), (template, hostile, body)
                assert body["error"].get("code") and body["error"].get("message"), (template, hostile, body)


def test_active_docs_have_no_broken_agents_md_links():
    """AGENTS.md is gitignored and untracked; active non-historical docs must not point to it as a rule source."""
    active_paths = [
        ROOT / "CONTRIBUTING.md",
        *sorted((ROOT / "docs" / "community").glob("*.md")),
        *sorted((ROOT / "docs" / "tutorials").glob("*.md")),
        *sorted((ROOT / "docs" / "guides").glob("*.md")),
        *sorted((ROOT / "docs" / "architecture").rglob("*.md")),
    ]
    offenders = []
    for p in active_paths:
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8")
        if re.search(r"AGENTS\.md(?:\s*§\d+|\))", text):
            offenders.append(str(p.relative_to(ROOT)))
    assert not offenders, f"active docs reference deleted AGENTS.md: {offenders}"


def test_non_mkdocs_readmes_have_no_broken_relative_links():
    """Relative Markdown links outside docs/ (not checked by mkdocs --strict) must resolve to existing files."""
    readmes = [
        ROOT / "README.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "backbones" / "user_uploaded" / "README.md",
        ROOT / "datasets" / "README.md",
        ROOT / "examples" / "README.md",
        ROOT / "tests" / "golden" / "README.md",
    ]
    broken = []
    for src in readmes:
        if not src.is_file():
            continue
        text = src.read_text(encoding="utf-8")
        for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", text):
            raw_target = match.group(1).strip()
            if raw_target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_path = raw_target.split("#", 1)[0]
            if not rel_path:
                continue
            target = (src.parent / rel_path).resolve()
            if not target.exists():
                broken.append(f"{src.relative_to(ROOT)} -> {raw_target}")
    assert not broken, f"broken relative Markdown links outside docs/: {broken}"


def test_text_files_are_read_as_utf8_whatever_the_locale():
    """Stored files are UTF-8. Without an encoding, Windows read them in its code page up to Python 3.14 and as UTF-8 from 3.15,
    so a run named in Chinese was retried under a garbled name. Arena's frozen files read bundled ASCII assets only."""
    from opendpd.core import arena
    unnamed = []
    for path in sorted((ROOT / "opendpd").rglob("*.py")):
        name = path.relative_to(ROOT).as_posix()
        if name not in arena.SOURCE_FILES:
            unnamed += [f"{name}:{node.lineno}" for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "read_text"
                        and not node.args and "encoding" not in {k.arg for k in node.keywords}]
    assert not unnamed, f"read_text() without an encoding: {unnamed}"
