# Contributing to OpenDPD

Local agent instruction files (`AGENTS.md`, `CLAUDE.md`) are `.gitignore`d and must not be committed.

- **Protected scientific paths** (`opendpd/core/metrics/`, `opendpd/core/splits.py`, `tests/golden/`, `benchmark/`, `docs/protocols/`, `.github/CODEOWNERS`, `.github/workflows/protected-paths.yml`): separate PR with `science-review-approved`. Never relax tolerances, change seed sets/selection metrics, or edit expected values to pass a failing test.
- **Honest scientific evidence**: never fabricate unmeasured RF facts, execution metadata, or hardware claims; report unverified hardware/platforms as unverified; never rank incompatible evidence types together.
- **Safety & review**: never self-approve PRs (see [review-policy.md](docs/architecture/review-policy.md)), never set `OPENDPD_ALLOW_RF_OUTPUT`, never publish releases/data or bind non-loopback addresses by default.
- **Checks**: run `pytest`, `python scripts/export_openapi.py --check`, `npm --prefix frontend run types:check`, `typecheck`, `lint`, `test`, and `mkdocs build --strict`.
