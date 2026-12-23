# API reference

Choose the interface that owns the results you need.

| Interface | Use it for | Where results live |
| --- | --- | --- |
| `opendpd.train_pa`, `train_dpd`, `run_dpd` and `plot_dpd` | Run the original Python pipeline in the calling process. | Files under the working directory. |
| `opendpd.sdk` | Start or reconnect to a local service, submit and inspect jobs, apply a fitted model or export results. | A persistent Studio workspace shared with the [CLI](tutorials/headless-cli.md). |
| Studio HTTP API | Integrate a client with the service described in the [OpenAPI contract](contracts/openapi.json). | The selected local workspace or a temporary hosted session. |

## Local workspace SDK

```python
from opendpd.sdk import open_project

project = open_project("example-workspace")
try:
    print(project.runs(limit=5))
finally:
    project.close(stop_service=True)
```

This example starts with a dedicated workspace and stops its service on exit. When sharing a running service with another client, use `project.close()` to disconnect your own client. `project.train_pa` and `project.train_dpd` return job handles. Save each run ID to reconnect with `project.job(run_id)`. See [MATLAB integration](tutorials/matlab-toolbox.md) for the corresponding bridge.

## Original Python pipeline

The [Python examples](examples.md) show how to train a PA, train a DPD against that PA and read `run_dpd()["output_path"]`. Keep model parameters consistent across stages. The original CLI (`opendpd-cli` or `python main.py` in a checkout) has different defaults. Check each function signature and `opendpd-cli --help` before translating commands.

::: opendpd.api
    options:
      members:
        - train_pa
        - train_dpd
        - run_dpd
        - plot_dpd
        - load_dataset
        - create_dataset
        - OpenDPDTrainer
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 2

## Studio signal services

All paths below are relative to `/api/v1`. The [hosted service](architecture/public-studio.md) exposes a restricted set of routes. Local file imports, arbitrary workspace paths and hardware control are unavailable there.

| Route | Purpose |
| --- | --- |
| `GET /signal-generator/nr-test-models` and `POST /signal-generator/nr-test-models/resolve` | Inspect and validate [NR test models](guides/nr-test-models.md). |
| `POST /signal-generator/signals` and `POST /signal-generator/batches` | Generate [input waveforms](guides/signal-generator.md) individually or in batches. |
| `GET /pa-library/models` and `POST /pa-library/simulations` | Choose a [Virtual PA](guides/virtual-pa-library.md) and simulate a response. |
| `POST /pa-library/datasets` | Explicitly create paired datasets from selected inputs and a PA model. |

Spectrum traces identify their `signal_node` as `dpd_input`, `pa_input`, `pa_output` or `unknown`. Studio separates the traces by position when displaying mixed panels. This metadata leaves PSD values and scoring unchanged. See [signal-chain spectra](guides/signal-chain-spectra.md).
