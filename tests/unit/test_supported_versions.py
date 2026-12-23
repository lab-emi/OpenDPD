"""One statement of the supported versions: the metadata, CI, the required checks, exported scripts and the docs agree."""

import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import maintain_dependencies as maintenance

PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
OLDEST = PROJECT["requires-python"].removeprefix(">=")
VERSIONS = [c.rpartition(" ")[2] for c in PROJECT["classifiers"] if re.search(r":: 3\.\d+$", c)]


def text(path):
    return (ROOT / path).read_text(encoding="utf-8")


def test_ci_runs_every_supported_python_and_all_of_them_are_required():
    assert VERSIONS[0] == OLDEST
    matrix = re.search(r"name: Tests \(Python \$\{\{ matrix\.python-version \}\}\).*?python-version: (\[.*?\])",
                       text(".github/workflows/ci.yml"), re.S)
    assert json.loads(matrix[1]) == VERSIONS
    required = {name for name in maintenance.WORKFLOWS["ci.yml"] if name.startswith("Tests (Python")}
    assert required == {f"Tests (Python {version})" for version in VERSIONS}


def test_the_lowest_declared_versions_are_installed_with_the_oldest_python():
    name = f"Lowest declared versions (Python {OLDEST})"
    job = text(".github/workflows/ci.yml").partition(f"    name: {name}\n")[2].partition("\n\n")[0]
    assert f"uv venv --python {OLDEST}\n" in job and "--resolution lowest-direct" in job
    assert name in maintenance.WORKFLOWS["ci.yml"]


def test_weekly_runs_the_oldest_and_the_newest_python():
    used = re.findall(r'python-version: \[?"([\d.]+)"', text(".github/workflows/weekly.yml"))
    assert {OLDEST, VERSIONS[-1]} <= set(used) <= set(VERSIONS)


def test_exported_simulator_asks_for_versions_the_package_supports():
    header = text("opendpd/services/dataset_downloads.py").partition("# /// script")[2].partition("# ///")[0]
    assert f'requires-python = "{PROJECT["requires-python"]}"' in header
    for name, bound in re.findall(r'"(\w+)>=([\d.]+)"', header):
        assert any(re.fullmatch(rf"{name}>={re.escape(bound)}(\.0)*", item) for item in PROJECT["dependencies"]), name


def test_install_commands_name_this_release():
    for path in ("README.md", "docs/install.md", "Matlab/toolbox/README.md", "Matlab/toolbox/docs/index.md"):
        assert set(re.findall(r'"opendpd==([\d.]+)"', text(path))) == {PROJECT["version"]}, path


def test_tutorial_and_release_navigation_follow_the_package():
    version = PROJECT["version"]
    cells = json.loads(text("examples/OpenDPD_Tutorial.ipynb"))["cells"]
    code = "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
    assert set(re.findall(r'"opendpd==([\d.]+)"', code)) == {version}
    assert f"OpenDPD/v{version}/examples/single_csv_format_example.csv" in code
    assert f"releases/{version}.md" in text("mkdocs.yml")
    assert (ROOT / "docs" / "releases" / f"{version}.md").is_file()


def test_frontend_states_the_node_version_and_the_lock_file_repeats_it():
    engines = json.loads(text("frontend/package.json"))["engines"]
    assert engines["node"] and json.loads(text("frontend/package-lock.json"))["packages"][""]["engines"] == engines
