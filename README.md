<!-- --8<-- [start:hero] -->
> **[Try OpenDPD Studio in your browser →](https://opendpd.com/studio/)**
>
> Train and test PA and DPD models on shared CUDA hardware. Each temporary workspace has up to **36 ordinary runs, 4 hours of compute in total and 1 hour per run**. Download results before 2 hours of inactivity or the next 11:55 or 23:55 UTC cleanup, whichever comes first. [How the limits work](https://lab-emi.github.io/OpenDPD/guides/server-load/)

[![OpenDPD Studio: click to try the web app](https://raw.githubusercontent.com/lab-emi/OpenDPD/main/pics/studio-home.png)](https://opendpd.com/studio/)
<!-- --8<-- [end:hero] -->

# OpenDPD

<!-- --8<-- [start:brand] -->
<p>
  <a href="https://opendpd.com/studio/"><picture class="brand-logo"><source
    media="(prefers-color-scheme: dark)" srcset="frontend/src/assets/opendpd-studio-logo-inverse.svg" /><img
    src="frontend/src/assets/opendpd-studio-logo.svg" alt="OpenDPD Studio" width="300" align="middle" /></picture></a>
  &nbsp;
  <a href="https://www.tudemi.com/"><picture class="brand-logo"><source
    media="(prefers-color-scheme: dark)" srcset="frontend/src/assets/emi-logo-inverse.svg" /><img
    src="frontend/src/assets/emi-logo.svg" alt="EMI Lab — Efficient Machine Intelligence, TU Delft" width="150" align="middle" /></picture></a>
</p>
<!-- --8<-- [end:brand] -->

<!-- --8<-- [start:intro] -->
**Model a power amplifier. Train a digital predistorter. Understand the result.**

OpenDPD is a PyTorch framework for power amplifier (PA) modeling and digital predistortion (DPD), developed by the [Efficient Machine Intelligence Lab](https://www.tudemi.com/) at TU Delft. Use **OpenDPD Studio** in the browser or locally for a guided workflow, or automate experiments with the CLI and Python API. All three use the original OpenDPD training core.
<!-- --8<-- [end:intro] -->

<!-- --8<-- [start:badges] -->
[![CI](https://github.com/lab-emi/OpenDPD/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/lab-emi/OpenDPD/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/opendpd)](https://pypi.org/project/opendpd/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](https://github.com/lab-emi/OpenDPD/blob/main/LICENSE)
<!-- --8<-- [end:badges] -->

**[Documentation](https://lab-emi.github.io/OpenDPD/)** · [Studio walkthrough](docs/tutorials/gui-quickstart.md) · [Examples & Colab](examples/README.md) · [Papers & citation](docs/community/citation.md)

## What's new

<!-- --8<-- [start:studio-features] -->
**OpenDPD 2.5.0** supports Python 3.11–3.15. [Release notes and upgrade guidance](https://lab-emi.github.io/OpenDPD/releases/2.5.0/)

- **Compare models across seeds.** The [six-model study guide](https://lab-emi.github.io/OpenDPD/tutorials/multi-seed/) shows how to share one PA per seed. The [five-seed CLI example](https://lab-emi.github.io/OpenDPD/tutorials/headless-cli/#compare-dpd-models-across-seeds) creates a resumable study and reports the individual scores, mean and sample standard deviation.
- **Plan a run in Studio.** Check remaining time and submissions in **Experiments**. During training, follow the estimated time left. When comparing DPD results, check the change in output power alongside linearity.
- **Train on Apple silicon.** Studio selects a device for the models in your experiment. The [Apple silicon guide](https://lab-emi.github.io/OpenDPD/performance/apple-silicon/) explains which recurrent models benefit from Metal and when CPU is preferable.
<!-- --8<-- [end:studio-features] -->

[Release history](docs/whats-new.md) · [Platform support](docs/releases/support-matrix.md)

## Get started with Studio

Use **[Studio on the web](https://opendpd.com/studio/)**, or install locally:

**1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/)** (then open a new terminal).

macOS / Linux:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**2. Create an environment, install, and launch** (same commands on all three platforms):

```sh
mkdir opendpd-lab
cd opendpd-lab
uv venv --python 3.12
uv pip install --python .venv "opendpd==2.5.0" --torch-backend=auto
uv run --no-project --python .venv opendpd gui
```

The wheel includes Studio and installs PyTorch and pywebview. Keep the terminal running. A `127.0.0.1` link opens on the machine running OpenDPD. For remote use, follow the [SSH instructions](docs/install.md#ssh-or-another-computer).

For a first run, choose **Get Started → Use an existing dataset → DPA_200MHz** and select **Quick trial**. For synthetic data, start with **Signal Generator** and create a paired dataset in **PA Library**. See [Installation](docs/install.md) and [Your first experiment](docs/tutorials/gui-quickstart.md).

<details>
<summary>Develop from source (Git and Node.js 22.22.2+, 24.15+ or 26+ required)</summary>

<!-- --8<-- [start:source-install] -->
```sh
git clone https://github.com/lab-emi/OpenDPD.git
cd OpenDPD
uv venv --python 3.12
uv pip install --python .venv -e ".[dev]" --torch-backend=auto
npm --prefix frontend ci
npm --prefix frontend run build
uv run --no-project --python .venv opendpd gui
```
<!-- --8<-- [end:source-install] -->

</details>

## The PA → DPD workflow

| Step | What you do | What you learn |
| --- | --- | --- |
| 1. Make or select data | Generate x → configure a Virtual PA → simulate y → create a paired dataset; or open existing x/y data. | Input/output provenance, signal quality and data splits. |
| 2. Model the PA | Train a behavioral model, then test it on held-out data. | How closely it predicts the dataset response, measured or explicitly synthetic. |
| 3. Train DPD | Place a predistorter before the trained PA model. | Whether the simulated cascade becomes more linear. |
| 4. Test & export | Compare results and export the predistorted I/Q signal. | A PA input signal ready for a separate measurement experiment. |

**A DPD result evaluated through a PA model is a simulation.** Exported `u = DPD(x)` is the PA input; a physical PA measurement is needed to establish measured linearization performance. See the [Studio walkthrough](docs/tutorials/gui-quickstart.md) and [measured DPD guide](docs/tutorials/measured-dpd.md).

For a standardized comparison, [DPD Arena](docs/guides/dpd-arena.md) scores 23 entries on **APA_200MHz_b** through one frozen TRes-GRU PA. Its plots compare complete-symbol EVM, output ACLR and arithmetic cost. A custom seed study uses its own plan and checkpoints.

## Choose your next step

| I want to… | Read |
| --- | --- |
| Check hosted limits and save results | [Compute time and cleanup](docs/guides/server-load.md) |
| Repeat a study across random seeds | [Five-seed example](docs/tutorials/headless-cli.md#compare-dpd-models-across-seeds) |
| Generate a test signal and simulate a PA | [Signal Generator](docs/guides/signal-generator.md) · [NR test models](docs/guides/nr-test-models.md) · [Virtual PA Library](docs/guides/virtual-pa-library.md) |
| Use MATLAB or MATLINK | [MATLAB toolbox](Matlab/toolbox/README.md) |
| Run the same workspace experiments from a terminal | [Headless CLI](docs/tutorials/headless-cli.md) |
| Train from Python or try a notebook | [Examples](examples/README.md) · [API reference](docs/api.md) |
| Understand the original training pipeline and quantization | [Training guide](docs/training.md) |
| Use my own I/Q measurements through Python or the CLI | [Dataset formats](datasets/README.md) · [Import & preprocessing](docs/tutorials/headless-cli.md#use-your-own-data) |
| Configure plots, animations and dashboards | [Visualization guide](docs/visualization.md) |
| Compare models or reproduce a paper | [Benchmark](benchmark/benchmark_report.md) · [Reproduction guide](docs/reproducing.md) |
| Evaluate waveforms, streaming or hardware export | [Advanced guides](docs/advanced.md) |
| Resolve installation or signal-metric questions | [FAQ](docs/faq.md) |

## Contribute & cite

Contributions of models, tests and documentation are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md); see [testing](docs/testing.md) and [how we maintain the docs](docs/documentation.md).

If you use OpenDPD in research, cite the [OpenDPD paper](https://doi.org/10.1109/ISCAS58744.2024.10558162). [BibTeX and related papers](docs/community/citation.md) · [CITATION.cff](CITATION.cff)

**Chang Gao — Project Leader · Yizhuo Wu — Leading Developer.** [Meet the team](docs/about.md) · [EMI Lab](https://www.tudemi.com/)

## Acknowledgments

We thank Jeffrey S. Walling, Giacomo Venturini, and their coauthors and contributors for publishing the reference waveforms used in **Jeffrey’s Test Signals**. When using these signals, please cite the article *Leveling the Peak: Standard Waveforms for Consistent PA Benchmarking* and the archived dataset. [PA Standard Signal Library on GitHub](https://github.com/noyades/PA-standard-sig) · [IEEE article](https://doi.org/10.1109/MSSC.2026.3724620) · [Zenodo dataset](https://doi.org/10.5281/zenodo.24826973)
