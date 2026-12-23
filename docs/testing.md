# Testing and continuous integration

The [CI workflow](https://github.com/lab-emi/OpenDPD/actions/workflows/ci.yml) checks critical Python errors, the Python 3.11–3.15 test matrix, frontend types/lint/tests/build, browser journeys and distribution packaging. The [Weekly workflow](https://github.com/lab-emi/OpenDPD/actions/workflows/weekly.yml) covers broader backbone, dataset and platform checks. When a scheduled Weekly run fails, it opens the issue "Weekly tests are failing", or comments on it while it is open; close it once the cause is fixed. Read individual job results for the verified scope; a browser mock test alone is not computation evidence.

One CI job installs the lowest version of every direct dependency that `pyproject.toml` allows, with Python 3.11, and runs the unit tests, the original pipeline, the command line and the HTTP API. To repeat it:

```bash
uv venv --python 3.11 .venv-lowest
uv pip install --python .venv-lowest --resolution lowest-direct --torch-backend=cpu -e ".[dev]"
uv run --no-project --python .venv-lowest python -m pytest -q -m "not extended" tests/*.py tests/unit tests/integration/test_cli_run.py tests/integration/test_studio_api.py
```

Raise a lower bound when this job shows that it no longer works.

## Run locally

From the root of a source checkout, use the same environment for installation and testing.

```bash
uv venv --python 3.12
uv pip install --python .venv -e ".[dev]" --torch-backend=auto
npm --prefix frontend ci
npm --prefix frontend run build
uv run --no-project --python .venv python -m pytest tests/ -m "not extended"
```

Build the frontend before packaging tests. For frontend-only changes, run the following checks after `npm --prefix frontend ci`.

```bash
npm --prefix frontend run typecheck
npm --prefix frontend run lint
npm --prefix frontend test
```

## Test layers

[Activate the development environment](install.md) before running standalone `python` or `pytest` commands.

| Layer | What | Command | When |
|---|---|---|---|
| L0 static + unit | flake8 critical errors, schema/state-machine/metric unit tests, frontend `tsc`/vitest | `pytest tests -m "not extended and not integration"` | every PR |
| L1 integration | tiny CPU training through worker, dataset doctor, cancel, event replay, GUI/CLI consistency | `pytest tests -m integration` | every relevant PR |
| L2 packaged E2E | build wheel, install in a clean venv without Node.js, start `opendpd gui`, browser journey | `python -m build && pytest tests/packaging` | release candidates and packaging PRs |
| L3 platform / stress | multi-OS, stress datasets, long logs, crash recovery | scheduled `weekly.yml` | scheduled |
| L4 GPU / statistical | CUDA/MPS capability, multi-seed benchmark | manual, bound to an exact commit | after human approval |
| Performance report | performance checks against a real `opendpd gui` server and a real browser | `python scripts/perf_report.py --workspace <scratch>/ws --minutes 30 --stress` (regenerates `docs/releases/performance-report.md`; run on an idle machine, never next to pytest) | release candidates |

Tests must include failure paths. Coverage numbers do not replace correctness.

## Documentation checks

```bash
uv pip install --python .venv -r docs/requirements.txt
uv run --no-project --python .venv python -m mkdocs build --strict
uv run --no-project --python .venv python -m pytest tests/integration/test_docs_commands.py
uv run --no-project --python .venv python scripts/build_matlab_docs.py --check
uv run --no-project --python .venv python scripts/export_openapi.py --check
```

The documentation integration test validates CLI flags and runs real CPU experiments for the tutorial command families it covers. It uses small temporary workspaces; it does not establish GPU or physical RF performance. See [Maintaining documentation](documentation.md) for content ownership, link conventions and local preview.

## Repository layout

```
.
├── backbones/       # Neural backbone implementations
├── bash_scripts/    # Batch experiment scripts (train_all_*.sh, quant_*.sh)
├── datasets/        # Built-in PA datasets (CSV + spec.json)
├── examples/        # API examples and tutorials
├── modules/         # Data pipeline, logging, and training utilities
├── opendpd/         # API, shared services, runtime, server and Studio launcher
├── frontend/        # Studio interface
├── docs/            # Guides, protocols and MkDocs pages
├── quant/           # Quantization-aware training components
├── steps/           # CLI entry points (train_pa, train_dpd, run_dpd)
├── tests/           # Pytest suite (unit + end-to-end smoke tests, run in CI)
├── utils/           # Miscellaneous helper functions
├── Makefile         # Convenience targets (install, clean, etc.)
├── main.py          # Legacy CLI entry mirrored by opendpd-cli
└── project.py       # Core configuration & training orchestration
```

## Default installation checks

CI installs the default package on Linux, macOS and Windows with uv automatic PyTorch backend selection. `scripts/check_install.py` verifies platform bindings and tensor arithmetic on each available CPU/CUDA/MPS backend. A subprocess regression checks that a failed browser opener leaves the service reachable. This does not claim a native window was manually exercised on all three platforms.

## Dependency advisory checks

CI audits the frontend lockfile with `npm audit --audit-level=moderate`. On Linux, `scripts/audit_requirements.py` lists the resolved Python dependencies, normalizes official PyTorch build suffixes and omits the application under review. `scripts/check_dependency_audit.py` checks that list and enforces the [time-limited Pillow assessment](guides/dependency-maintenance.md#temporary-pillow-assessment).

The [deployment audit](https://github.com/lab-emi/OpenDPD/blob/main/.github/workflows/dependency-audit.yml) checks the VM and GPU Python lockfiles separately. Checking operating-system packages in a deployed image requires a separate scan.
