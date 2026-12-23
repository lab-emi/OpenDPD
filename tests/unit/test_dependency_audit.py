"""The temporary Pillow assessment must expire and fail closed."""
from datetime import timedelta

import pytest

from scripts import check_dependency_audit as audit


def test_pillow_assessment_is_limited_to_the_unused_api(tmp_path):
    source = tmp_path / "opendpd"
    source.mkdir()
    module = source / "plot.py"
    module.write_text("from PIL import Image\n", encoding="utf-8")
    finding = dict(id="CVE-2026-137940", aliases=["GHSA-rr9w-vmjp-9cg9"], fix_versions=[])
    dep = dict(name="pillow", version="13.0.0", vulns=[finding])

    def accepts(*deps, latest="13.0.0", now=audit.EXPIRES - timedelta(seconds=1)):
        return audit.unexposed({"dependencies": list(deps)}, root=tmp_path, now=now, latest=lambda: latest)

    assert accepts(dep)
    assert not accepts(dep, now=audit.EXPIRES)
    assert not accepts(dep, latest="13.1.0")
    assert not accepts()
    assert not accepts(dep, {"skip_reason": "unavailable"})
    assert not accepts(dict(dep, name="another-package"))
    assert not accepts(dict(dep, version="12.3.0"))
    assert not accepts(dict(dep, vulns=[dict(finding, fix_versions=["13.1.0"])]))
    assert not accepts(dict(dep, vulns=[dict(finding, aliases=["GHSA-other"])]))
    assert not accepts(dep, dict(dep, vulns=[dict(finding, id="CVE-other")]))
    for use in ("from PIL import ImageMath as maths", "import PIL.ImageMath", "import_module('PIL._imagingmath')"):
        module.write_text(use, encoding="utf-8")
        assert not accepts(dep)


def test_pypi_failure_cannot_authorize_an_exception(tmp_path):
    def offline():
        raise OSError("offline")

    report = {"dependencies": [dict(name="pillow", version="13.0.0",
                                    vulns=[dict(id="GHSA-rr9w-vmjp-9cg9", fix_versions=[])])]}
    with pytest.raises(OSError):
        audit.unexposed(report, root=tmp_path, now=audit.EXPIRES - timedelta(days=1), latest=offline)
