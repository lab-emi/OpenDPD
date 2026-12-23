# Headless experiments with `opendpd run`

The `opendpd` command runs the same experiment service the Studio GUI uses,
without a browser. [Install OpenDPD](../install.md) first and activate its
Python environment. Everything lands in a **workspace** directory you choose;
nothing is written into the installed package.

## 1. Create a workspace and register data

```bash
opendpd datasets import-builtin DPA_200MHz --workspace ./my-workspace
opendpd datasets list --workspace ./my-workspace
```

`import-builtin` copies the packaged dataset into
`my-workspace/datasets/dpa-200mhz/raw/` and writes a `manifest.json` with
file hashes, split boundaries and signal metadata. Raw files are never
modified afterwards.

## 2. Run a reference recipe

```bash
opendpd recipes                                   # smoke vs research recipes
opendpd run --recipe pa-gru-smoke-v1 --dataset dpa-200mhz --workspace ./my-workspace
```

The command prints the run id, the evidence type, the metric profile and the
test-split metrics with their limitations (a 10-epoch smoke run says so).
Results live in `my-workspace/runs/<run_id>/`:

| File | Content |
|---|---|
| `config.user.json` | what you submitted |
| `config.resolved.json` | every default filled in, hashed (`resolution.config_sha256`) |
| `provenance.json` | software versions, dataset hash, the equivalent legacy `python main.py` command |
| `run.json` | status, timestamps, worker identity, error (if any) |
| `artifacts.json` | registered files with SHA-256 (checkpoint, logs, outputs) |
| `result.json` | the formal `EvaluationResult` (metrics, evidence, reference, limitations) |
| `save/`, `log/`, `dpd_out/` | the layout of the original pipeline, confined to this run |

Ctrl+C stops the run at any stage. Its status becomes `cancelled`, what it already wrote stays in the run
directory, and the command exits with code 130.

`--idempotency-key KEY` makes a repeated command return the run it already created instead of training again. The
same key with a different configuration is an error (exit code 2; the HTTP API answers 409), so an old result is
never shown for a new configuration.

Train a DPD model through that PA surrogate, then generate the pre-distorted
signal:

```bash
opendpd run --recipe dpd-gru-smoke-v1 --dataset dpa-200mhz --pa-run <pa_run_id> --workspace ./my-workspace
opendpd apply <dpd_run_id> --workspace ./my-workspace
```

Replace `<pa_run_id>` and `<dpd_run_id>` with the successful run IDs printed
by the preceding commands. `apply` exports the PA **input** `u = DPD(x)` and
scores the cascade through the PA surrogate. The exported I/Q file itself is
not a measured linearized PA output.

A DPD result also states the change of the output RMS power against the same PA
surrogate without DPD. A lower output power improves ACLR by itself, so read the
improvement over the no-DPD baseline together with this number. When the output
drops by more than 0.5 dB, the result says that part of the improvement may be
power back-off. The metrics are not corrected for it.

To use a trained model outside OpenDPD, write it as a data-only package that the
[OpenDPD toolbox for MATLAB](matlab-toolbox.md) runs in plain MATLAB, without Python:

```bash
opendpd export-model <dpd_run_id> --workspace ./my-workspace --out apa-dpd.opendpd.zip
```

The package holds the weights, the execution semantics (`offline_segmented`, and `streaming_stateful` where the
model has a registered streaming variant), the signal metadata the run was scored with, and a golden test vector
made of OpenDPD's own outputs. It is supported for `gru`, `tres_gru`, `gmp`, `mp_ls` and `gmp_ls`; other models
are refused with the reason. The same run always gives the same bytes. In MATLAB:
`model = opendpd.load("apa-dpd.opendpd.zip"); opendpd.verify(model); u = opendpd.apply(model, x);` (a `gru` or `gmp` runs as
a stream by default, the other models the way the run was scored; `Execution=` chooses explicitly).

A finished run does not need the accelerator it was trained on. `opendpd evaluate` scores it on the CPU when the
device is absent, and the result names `cpu` as its device and says so in its limitations; `export-model`,
`deploy` and the SDK's `apply_waveform` always load the weights on the CPU.

## 3. Write your own configuration

```bash
opendpd validate --config experiment.json     # errors name the field, exit code 2
opendpd run --config experiment.json --workspace ./my-workspace
```

```json
{
  "task": "train_pa",
  "dataset": {"id": "dpa-200mhz"},
  "model": {"key": "gru", "parameters": {"hidden_size": 23}},
  "training": {"epochs": 3, "frame_length": 50, "frame_stride": 16, "batch_size_eval": 256},
  "evaluation": {"evidence_type": "pa_modeling"},
  "execution": {"device": "cpu"}
}
```

The file is the whole configuration: `--recipe`, `--dataset`, `--pa-run`, `--device` and `--seed` belong to the
recipe form and are refused next to `--config`.

Model keys and their parameters come from the registry (`opendpd models`).
Checkpoint selection is fixed by protocol (validation NMSE for PA models,
validation ACLR for DPD models) and cannot be changed in a config.

`execution.num_threads` is the CPU thread budget torch trains with. Unset, torch
uses its own default (the physical-core count). The budget is applied by the one
executor every path shares, so a configuration trains with the same budget from
the CLI, the Python API and the GUI; on a many-core machine a smaller explicit
budget often trains a small model faster and leaves the Studio service its own
core (see the [performance report](../releases/performance-report.md)).

## Use your own data

Studio imports captures too (**Datasets**, **Upload CSV**). The dataset format is documented in [Datasets](../datasets.md).
This example assumes four columns `I_in`, `Q_in`, `I_out`, `Q_out` and the
signal metadata shown below. Replace those values with your actual capture
metadata before running:

```bash
opendpd datasets import capture.csv --id mine --fs 800e6 --bandwidth 200e6 --n-sub-ch 10 --nperseg 2560 --units normalized --workspace ./my-workspace
opendpd datasets doctor mine --json --workspace ./my-workspace
```

A CSV without a header, or with two complex columns (`0.1+0.2j,0.3-0.4j`), needs `--csv-format auto`; a file
without a header is read in the order `I_in,Q_in,I_out,Q_out` or `input,output`. Columns whose names OpenDPD does
not know are never assigned by position. Name them with `--csv-map I_in=2 --csv-map Q_in=3 ...` (column indices,
counting from 0) or `--map I_in=<column name>`. Add `--inspect-csv` to the `--csv` options to check the whole file without
importing it.

Import records the raw data, hashes, metadata and split boundaries. Inspect the
Doctor findings before training. Runs on data with NaN or infinite samples, an all-zero input or output, or no
`nperseg` are refused when they are submitted; `datasets preprocess --interpolate-non-finite` creates a version
without the NaN samples. If alignment is needed, use its estimate to
preview a new preprocessing version; `6` below is only an example delay:

```bash
opendpd datasets preprocess mine --version aligned-v1 --delay 6 --preview --workspace ./my-workspace
opendpd datasets preprocess mine --version aligned-v1 --delay 6 --workspace ./my-workspace
```

Select it with `opendpd run --recipe … --dataset mine --dataset-version aligned-v1`,
or set `dataset.preprocessing_version` in the experiment configuration. Raw data remain unchanged and preprocessing
versions record their fitted range. See the [Dataset Doctor and split
protocol](../protocols/dataset-doctor.md) for the exact rules.

## Compare DPD models across seeds

Pick the six model keys that match your study. This example uses a different GRU PA for each of five seeds. The six DPD models at a given seed all use that same PA checkpoint. There are 30 DPD fits and five PA fits. A comparison that holds a single PA fixed across **all** seeds answers a different question.

```bash
opendpd datasets import-builtin DPA_200MHz --workspace ./study
opendpd benchmark plan --workspace ./study --dataset dpa-200mhz --tier gpu_full --device cuda --dpd-models gru,tres_gru,lstm,tcn,rvtdcnn,tres_deltagru --seeds 0,1,2,3,4 --out study.json
opendpd benchmark run study.json --workspace ./study
opendpd benchmark report study.json --workspace ./study --out results.json --markdown results.md
```

For a pipeline check, use a separate plan with `--tier cpu_regression --device cpu`. Its short training schedule is unsuitable for a paper. For research, review the sealed plan's models, budgets, data splits, metric profile and sample alignment before running. Report individual seeds and the sample standard deviation. These are predictions through PA models. They do not measure a physical amplifier.

The CLI runs one fit at a time. On a machine with persistent storage, repeat the same `benchmark run` command after an interruption. Completed cells are reused, interrupted cells start a fresh attempt and failures require `--retry-failed`. Check the report for missing seeds and verify that each reported metric has `n = 5` in the JSON aggregate. Only finite values enter the summary. Changing a model or training budget requires a new plan. Never edit a sealed plan in place.

On the public Studio site, use **Experiments** and work one seed at a time. Train a PA, select it for each DPD model, and match the seed and frame length. Use distinct names such as `gru-s3`. Download each result and checkpoint before cleanup. If memory is tight, try a smaller batch in a pilot and hold the chosen batch size constant across the experiment. Check the displayed compute allowance and expiry before starting the next seed. A hosted workspace cannot be resumed after cleanup. The commands above use a separate persistent workspace.

## Look after runs and datasets

```bash
opendpd runs list --workspace ./my-workspace                      # newest first; --status failed, --search gru, --limit 20
opendpd runs show <run_id> --workspace ./my-workspace             # status, metrics, files, the runs it uses and is used by
opendpd runs delete <run_id> --workspace ./my-workspace
opendpd datasets edit mine --name "Bench PA, 30 dBm" --origin measured --fs 983.04e6 --workspace ./my-workspace
opendpd datasets edit mine --unset nperseg --notes "" --workspace ./my-workspace
opendpd datasets delete mine --workspace ./my-workspace
```

`datasets edit` changes the same metadata as the Studio dialog and only the values you give; `--unset` marks a
signal value as unknown again and an empty `--notes` clears the notes. Samples and hashes stay as they are.

A run whose process was killed, for example with its terminal window, is listed as `interrupted`. The next start of
Studio records that and registers the best checkpoint.

A deletion cannot be undone. The command first says which directories go, with their size and content, and which
records and exported packages stay. On a terminal it then asks; in a script add `--yes`, without it nothing is
deleted and the exit code is 2. A run goes with its whole directory and its entry in Studio's run list, a dataset with
all its versions, and the file you imported stays where it is. These are refused:

- a run that is queued or running;
- a run whose model or output another run uses, for example the PA surrogate of a DPD run. Delete those runs first; a
  retry does not depend on the run it repeats;
- a dataset that a run used, or one capture of a set made by the PA library (delete the set).

## Command overview

`opendpd --help` lists the commands, `opendpd <command> --help` their options, `opendpd --version` the version.

| Command | Purpose |
|---|---|
| `gui`, `doctor` | open Studio; check the environment and a workspace |
| `models`, `recipes`, `profiles` | what can be trained, the reference recipes, the metric profiles |
| `datasets` | `import-builtin`, `import`, `list`, `analyze`, `doctor`, `preprocess`, `edit`, `delete`, `add-root` |
| `validate`, `run` | check a configuration; run an experiment |
| `runs` | `list`, `show`, `delete` |
| `evaluate`, `apply`, `stream`, `report` | score a run again, export `u = DPD(x)`, score the streaming variant, write a report |
| `export-model`, `deploy`, `export`, `import`, `figures` | packages of a model, a deployment, an experiment or a figure |
| `waveforms`, `measurements`, `instruments` | reference waveforms and [measured DPD](measured-dpd.md) |
| `benchmark`, `adaptation`, `leaderboard` | sealed plans and reports, [adaptation](adaptation-benchmark.md), [submissions](leaderboard-submission.md) |

Commands with `--json` print one JSON document on standard output and everything else on standard error.

| Exit code | Meaning |
|---|---|
| 0 | done |
| 1 | the run failed, a check found problems, or you declined a question |
| 2 | the request cannot be carried out: wrong option, configuration, file or workspace |
| 130 | stopped with Ctrl+C |

With exit code 2 the reason and the next step are on one line that starts with `error:`, or one line per field of a
refused configuration. For a wrong option it follows the usage text. A Python traceback instead means a defect in OpenDPD; please
[report it](https://github.com/lab-emi/OpenDPD/issues) with the traceback and `opendpd --version`. Commands that work on
existing data do not create a workspace: only `datasets import-builtin`, `datasets import`, `datasets add-root`,
`waveforms pa-standard load`, `import` and `gui` do.

## Compatibility

`python main.py ...` and `opendpd-cli` run the original pipeline; the
[list of changes](../releases/2.5.0.md) names what moved or became
stricter there. The `provenance.json` of every run contains the equivalent legacy command line, and the
integration test `tests/integration/test_cli_run.py` checks that both paths
produce the same numbers for the same resolved configuration.
