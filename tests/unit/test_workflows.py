"""Workflow steps that decide whether a failure is retried or seen."""

import re
from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def _read(name):
    return (WORKFLOWS / name).read_text(encoding="utf-8")


def _steps(text):
    return re.split(r"(?m)^      - ", text)[1:]


def test_a_failed_artifact_download_is_tried_again_and_the_last_attempt_decides():
    users = [p.name for p in sorted(WORKFLOWS.glob("*.yml")) if "actions/download-artifact@" in _read(p.name)]
    assert users == ["ci.yml", "publish.yml"]
    for name in users:
        steps = _steps(_read(name))
        first, second = (i for i, s in enumerate(steps) if "actions/download-artifact@" in s)
        assert "id: download\n" in steps[first] and "continue-on-error: true" in steps[first]
        assert "continue-on-error" not in steps[second]
        assert all("if: steps.download.outcome == 'failure'\n" in s for s in steps[first + 1:second + 1])
        assert re.search(r"\bsleep \d+", steps[second - 1])
        inputs = [re.search(r"uses: .*\n +with:\n +name: .*\n +path: .*", steps[i])[0] for i in (first, second)]
        assert inputs[0] == inputs[1], name


def test_the_weekly_browser_journey_can_sign_in_and_its_reports_do_not_collide():
    text = _read("weekly.yml")
    assert "export OPENDPD_LIVE_LOCK=/tmp/live-ws/.studio.lock" in text      # .studio.lock has held no sign-in link since 2.2.18
    assert "name: benchmark-v1-cpu-regression-report-py${{ matrix.python-version }}" in text
