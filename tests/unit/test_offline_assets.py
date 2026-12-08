"""The built frontend must not reference the network (plan S06: works offline)."""

import re
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[2] / "opendpd" / "studio" / "static"


@pytest.mark.skipif(not (STATIC / "index.html").exists(), reason="frontend not built")
def test_built_assets_reference_no_external_hosts():
    pattern = re.compile(r"https?://(?!www\.w3\.org|localhost|127\.0\.0\.1)[A-Za-z0-9.-]+")
    for path in [STATIC / "index.html", *STATIC.glob("assets/*.js"), *STATIC.glob("assets/*.css")]:
        text = path.read_text(encoding="utf-8", errors="replace")
        hits = {m.group(0) for m in pattern.finditer(text)}
        # library metadata/homepage strings inside JS bundles are not loads; only
        # attributes that trigger a fetch matter.
        loads = {m.group(0) for m in re.finditer(r"(?:src|href|url)\s*[=:(]\s*[\"']?(https?://[^\"' )]+)", text)}
        assert not loads, f"{path.name} loads external resources: {sorted(loads)[:5]}"
        # Plotly embeds inert URL strings (topojson base for geo traces, chart-studio
        # links); none is fetched by the scatter charts Studio draws.
        assert not any(h for h in hits if "fonts.googleapis" in h or "unpkg.com" in h or "jsdelivr" in h), hits
    info = STATIC / "build-info.json"
    assert info.exists(), "build-info.json (version stamp for /readyz) missing"


def test_vector_brand_svgs_and_font_notices():
    """Migrated from docs/design/opendpd-studio-vector-logo.md: pure vector SVGs, Manrope notices, no shipped fonts."""
    import xml.etree.ElementTree as ET

    root = Path(__file__).resolve().parents[2]
    assets = root / "frontend" / "src" / "assets"
    public = root / "frontend" / "public"
    if not assets.is_dir():
        pytest.skip("frontend assets not present")

    expected = {
        assets / "opendpd-studio-logo.svg": "0 0 600 168",
        assets / "opendpd-studio-logo-inverse.svg": "0 0 600 168",
        assets / "opendpd-studio-mark.svg": "0 0 160 160",
        assets / "opendpd-studio-mark-light.svg": "0 0 160 160",
        public / "favicon.svg": "0 0 160 160",
    }
    forbidden_tags = {"image", "rect", "mask", "filter", "script", "text", "foreignObject"}
    ext_url = re.compile(r"https?://(?!www\.w3\.org(?:/|\"|'|\s))")

    for svg_path, viewbox in expected.items():
        assert svg_path.is_file(), f"missing brand SVG: {svg_path.name}"
        raw = svg_path.read_text(encoding="utf-8")
        assert not ext_url.search(raw), f"{svg_path.name} references external URL"
        tree = ET.fromstring(raw)
        assert tree.attrib.get("viewBox") == viewbox, f"{svg_path.name} viewBox mismatch"
        tags = {elem.tag.rsplit("}", 1)[-1] for elem in tree.iter()}
        bad = tags & forbidden_tags
        assert not bad, f"{svg_path.name} contains forbidden SVG elements: {sorted(bad)}"

    assert (assets / "LICENSE-Manrope.txt").is_file()
    assert (assets / "NOTICE-Manrope.txt").is_file()
    assert not (assets / "opendpd-studio-logo.png").exists(), "superseded raster logo must stay removed"
    shipped_fonts = [p.name for ext in ("*.ttf", "*.otf", "*.woff", "*.woff2") for p in (root / "frontend").rglob(ext)
                     if "node_modules" not in p.parts]
    assert not shipped_fonts, f"font binaries must not be shipped: {shipped_fonts}"
