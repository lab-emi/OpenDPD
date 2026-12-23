# Platform support

OpenDPD 2.5.0 requires Python 3.11 or newer. The tested range ends at 3.15. Run `opendpd --version` and `opendpd doctor` in the environment you plan to use. Check the device recorded in each run, especially when comparing results across machines.

## Installation and execution

| Environment | Coverage | What the checks establish |
| --- | --- | --- |
| Linux, Python 3.11–3.15 | [Release CI](https://github.com/lab-emi/OpenDPD/actions/runs/51430447834) | Unit, integration and packaging checks on CPU. A separate 3.11 job exercises the lowest declared direct dependencies. |
| Ubuntu, macOS and Windows, Python 3.12 | [Default installation jobs](https://github.com/lab-emi/OpenDPD/actions/runs/51430447834) | Package installation, input handling and the local Studio fallback on all three platforms. The macOS job also exercises SDK and MATLINK service startup. Native desktop integration needs a separate check. |
| MATLAB | [Toolbox checks](https://github.com/lab-emi/OpenDPD/actions/runs/51430447786) | Linux and Windows checks under MATLAB R2026a. See the [toolbox guide](../tutorials/matlab-toolbox.md) for prerequisites and the Python bridge. |
| Hosted Studio | [Public deployment](../architecture/public-studio.md) | The 2.5.0 deployment smoke test exercised CUDA PA training and evaluation, DPD training and application, signal generation and session isolation. See [limits and expiry](../guides/server-load.md) before planning a study. |

## Accelerators

| Path | Evidence and limits |
| --- | --- |
| NVIDIA CUDA, Linux | The public service was checked on an RTX 4090 Laptop GPU with PyTorch 2.16. CUDA jobs depend on the GPU agent being available. The CPU CI matrix provides no evidence for Windows CUDA. |
| Apple silicon, MPS | [Kernel and device tests](https://github.com/lab-emi/OpenDPD/actions/runs/51390335432/job/158809752190) and [M6 measurements](../performance/apple-silicon.md) cover selected hardware. Tests can skip when a runner lacks MPS. PyTorch 2.15 and newer require macOS 15 or newer for MPS. |
| CPU paths | Least-squares models use double precision on CPU when MPS is requested. Streaming variants require CPU. See the [streaming guide](../tutorials/streaming.md) for their semantics. |

## Browser and native window

[Studio CI](https://github.com/lab-emi/OpenDPD/blob/v2.5.0/.github/workflows/ci.yml) runs browser journeys with a mock API on Chromium, Firefox and WebKit on Linux. It also checks accessibility, transport recovery and selected mobile interactions. The [weekly workflow](https://github.com/lab-emi/OpenDPD/blob/v2.5.0/.github/workflows/weekly.yml) exercises the live service. Safari on macOS and iOS, OS default-browser launching and native window behavior need device-specific testing.

| Native backend | Desktop evidence |
| --- | --- |
| macOS Cocoa / WKWebView | [Earlier desktop tests](https://github.com/lab-emi/OpenDPD/blob/64d3e5e76b25d2d9dd59c91bf5c70c1d3ab2c698/docs/baseline/native-window-macos-2026-09-11.md) and [shutdown tests](https://github.com/lab-emi/OpenDPD/blob/64d3e5e76b25d2d9dd59c91bf5c70c1d3ab2c698/docs/baseline/native-window-macos-fix-2026-09-11.md) covered launch, CPU training, configuration downloads, menus and active-run cancellation on Python 3.13.12. These checks predate 2.5.0. |
| Windows WebView2 | Native launch, downloads and console shutdown still need manual verification. |
| Linux GTK / WebKit2GTK or Qt | Native launch depends on distribution packages and still needs manual verification. |

For a local browser session, use `opendpd gui --browser`. See [installation](../install.md) for other launch modes.

## Historical measurements

Earlier Studio reports cover [installation and ILC](../performance/studio-2.2.5.md), [telemetry](../performance/studio-2.2.6.md), [admission](../performance/studio-2.2.7.md), [cleanup](../performance/studio-2.2.8.md) and [signal tools](../performance/studio-2.2.9.md). Use these for historical comparisons only.

## Instrument adapters

| Adapter | Status | Evidence |
|---|---|---|
| `mock` (dry run, no RF) | verified (automated) | `tests/unit/test_instruments.py` (interlock: arming, limits, timeout, lost link, failure, abort, block exit), `tests/integration/test_cli_run.py` and `test_docs_commands.py` (dry-run → import → `dpd_measured` mock result) |
| any real generator/analyser chain | **pending human** | a real adapter needs `OPENDPD_ALLOW_RF_OUTPUT=1` in an approved session and a recorded trial (`docs/protocols/measured-dpd.md` §7) |

## Adaptation protocol

| Condition set | Status | Evidence |
|---|---|---|
| synthetic three-condition cards (`drive`) | verified (automated, rehearsal only) | `tests/integration/test_adaptation.py` (18 cells, refusals kept, hash binding, warm start, budget, transfer), `test_docs_commands.py` (tutorial) |
| `apa-200mhz-batches-v1` (built in, two capture batches) | audited, below the bar | `opendpd adaptation card apa-200mhz-batches-v1`; two conditions |
| a measured card that meets the bar (≥ 3 conditions, independent batches) | **pending human** | no such data in this repository (`docs/protocols/conditions-v1.md` §7) |

## Streaming variants

| Variant | Executes | Status | Evidence |
|---|---|---|---|
| `gru_stream` | `gru` weights, hidden state carried across chunks | verified (automated, CPU), **experimental** | `tests/unit/test_streaming.py`, `tests/integration/test_streaming_eval.py`, `docs/releases/streaming-semantics-report.md` |
| `gmp_stream` | `gmp` weights, 20-sample history carried across chunks | verified (automated, CPU), **experimental** | same |
| look-ahead models (`tres_gru`, `tres_deltagru`, `tcn`) | — | no streaming variant | look-ahead stated in the registry and in every result; buffering cost in the semantics report |

## Deployment export backends

| Backend | Model | Status | Evidence |
|---|---|---|---|
| C99 reference (`fixed-point-v1`) | one-layer `gru` as `gru_stream` | verified bit for bit on every package (Linux, gcc), **rules pending human approval** | `tests/unit/test_fixed_point.py`, `tests/integration/test_deploy.py`, `test_docs_commands.py` |
| ONNX, HLS, RTL | — | not provided | an implementer verifies against the package's golden vectors and state trace (`docs/protocols/fixed-point-v1.md` §7) |

## Leaderboard tooling

| Part | Status | Evidence |
|---|---|---|
| `opendpd leaderboard prepare / check / seed / add / review / amend` | verified on CPU (Linux) with share packages of the built-in data; recomputation imports into a fresh workspace and re-scores from the checkpoint | `tests/integration/test_leaderboard.py`, `test_docs_commands.py` |
| Boards `docs/leaderboard/v2026.09/*` | reference benchmark: the maintainers' `cpu_regression` entries, self-reported; **no external submission, no independent recomputation, no external protocol reviewer yet (pending human)** | `tests/unit/test_leaderboard_schema.py` (intact hashes, copied from the report) |
| Tracks `standard_evaluation`, `robustness`, `deployment` | closed until their stage gates pass | `TRACK_GATES` in `opendpd/schemas/leaderboard.py` |
