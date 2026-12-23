"""Workflow steps that decide whether a failure is retried or seen: artifact downloads and the report of a failed Weekly run."""

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
TITLE = "Weekly tests are failing"
BOT = {"login": "github-actions[bot]"}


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
        upload = next(s for s in steps if "id: distribution\n" in s)
        assert "actions/upload-artifact@" in upload and "if-no-files-found: error" in upload
        uploaded = "${{ steps.distribution.outputs.artifact-id }}"
        reference = uploaded if name == "ci.yml" else "${{ needs.build.outputs.artifact_id }}"
        if name == "publish.yml":
            assert f"artifact_id: {uploaded}" in _read(name)
        check = steps[first - 1]
        assert f"ARTIFACT_ID: {reference}" in check and '[[ "$ARTIFACT_ID" =~ ^[0-9]+$ ]]' in check
        inputs = [re.search(r"uses: .*\n +with:\n +artifact-ids: .*\n +path: .*", steps[i])[0] for i in (first, second)]
        assert f"artifact-ids: {reference}\n" in inputs[0], name
        assert inputs[0] == inputs[1], name


def test_the_weekly_browser_journey_can_sign_in_and_its_reports_do_not_collide():
    text = _read("weekly.yml")
    assert "export OPENDPD_LIVE_LOCK=/tmp/live-ws/.studio.lock" in text      # .studio.lock has held no sign-in link since 2.2.18
    assert "name: benchmark-v1-cpu-regression-report-py${{ matrix.python-version }}" in text


def _report_job():
    return _read("weekly.yml").partition("\n  report-failure:\n")[2]


def test_only_a_failed_scheduled_run_of_this_repository_is_reported_and_with_issue_rights_only():
    job = _report_job()
    condition = " ".join(re.search(r"(?m)^    if: >-\n((?:      .*\n)+)", job)[1].split())
    assert condition.split(" && ") == ["github.event_name == 'schedule'", "github.repository == 'lab-emi/OpenDPD'", "github.run_attempt == 1",
                                       "!cancelled()", "needs.extended.result != 'success'"]
    assert re.search(r"(?m)^    needs: extended$", job)
    assert re.search(r"(?m)^    permissions:\n((?:      .*\n)+)", job)[1].split() == ["issues:", "write"]
    assert "secrets." not in job and "uses:" not in job


@pytest.mark.skipif(sys.platform == "win32" or not (shutil.which("bash") and shutil.which("jq")), reason="needs bash and jq")
@pytest.mark.parametrize("issues, calls", [
    ([], ["issue create --title " + TITLE]),
    # Somebody else's issue, a pull request or another issue of the bot is not the report.
    ([{"number": 5, "title": TITLE, "user": {"login": "someone"}}, {"number": 4, "title": TITLE, "user": BOT, "pull_request": {}},
      {"number": 3, "title": "Other", "user": BOT}], ["issue create --title " + TITLE]),
    ([{"number": 9, "title": TITLE, "user": BOT}, {"number": 7, "title": TITLE, "user": BOT}], ["issue comment 9"]),
    (None, []),                                                              # The list cannot be read: no second issue on a guess.
])
def test_a_failed_weekly_run_opens_one_issue_and_then_comments_on_it(tmp_path, issues, calls):
    script = textwrap.dedent(re.search(r"(?ms)^        run: \|\n(.*)\Z", _report_job())[1])
    (tmp_path / "issues.json").write_text(json.dumps(issues))
    gh = tmp_path / "gh"
    gh.write_text(textwrap.dedent("""\
        #!/usr/bin/env bash
        if [ "$1" = api ]; then
          [ "$(cat "$STUB/issues.json")" != null ] || exit 1
          exec jq -r "${@: -1}" "$STUB/issues.json"
        fi
        printf '%s\\0' "$*" >> "$STUB/calls"
        """))
    gh.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "STUB": str(tmp_path), "TITLE": TITLE, "GH_REPO": "lab-emi/OpenDPD",
           "GITHUB_SHA": "a" * 40, "GITHUB_SERVER_URL": "https://github.com", "GITHUB_RUN_ID": "123"}
    done = subprocess.run(["bash", "-e", "-c", script], env=env, capture_output=True, text=True, timeout=30)
    assert (done.returncode == 0) == bool(calls), done.stderr
    made = (tmp_path / "calls").read_text().split("\0")[:-1] if (tmp_path / "calls").exists() else []
    assert len(made) == len(calls)
    for call, start in zip(made, calls):
        assert call.startswith(start + " --body ") and "https://github.com/lab-emi/OpenDPD/actions/runs/123" in call and "a" * 40 in call
