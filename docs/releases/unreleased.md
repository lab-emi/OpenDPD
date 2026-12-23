# Changes since 2.4.3 (not released)

This page becomes the release notes when a version number is chosen. It follows the [improvement plan of December 2026](improvement-plan-2026-12-23.md) (in Chinese).

## Read before upgrading

- **Python 3.10 is no longer supported.** PyTorch dropped it in 2.15. OpenDPD is tested on 3.11 to 3.15. The lower bounds of pandas, Matplotlib, SciPy, Pillow and Pydantic rose; see [installation](../install.md).
- **`main.py --accelerator` defaults to `auto`**, not `cuda`. CUDA is still taken where it exists. Elsewhere the old default stopped with an error.
- **Training on an Apple GPU uses new kernels.** Results are within float32 rounding of the CPU, but not bit-identical to earlier MPS runs. `OPENDPD_DISABLE_METAL_RNN=1` restores the old path. A leaderboard submission trained on MPS with 2.4.3 can therefore miss the 1e-6 dB limit of `leaderboard check --recompute`; with this variable it passes.
- **`run_dpd` writes to `dpd_out/<dataset>/<PA>/…`.** The old file name did not contain the dataset or the PA, so a second run replaced the first signal without a word. Scripts that read `dpd_out/*.csv` need the new path. The figures below `plots/<dataset>/run_dpd/` and `plots/<dataset>/compare/`, and those of quantised training, moved for the same reason. `opendpd.run_dpd()` returns the path of the file.
- **`opendpd.run_dpd()` assumes the PA model of `train_pa()` and `train_dpd()`**, a GRU with 23 units. It used to assume the TRes-GRU with 27 units of the command line. After training with the defaults of `main.py`, pass `PA_backbone='tres_gru', PA_hidden_size=27`.
- **`--filename`, `--use_segments`, `--q_pretrain` and `--window_size` are deprecated.** They never had an effect, print a warning now, and will be removed in the next release.
- **Quantisation that cannot be set up is an error.** It used to train a floating-point model and store it in the quantised folder. `--quant` also names the layers it leaves in floating point, for example an LSTM.
- **DPD results cannot be read by 2.4.3.** They carry a new field, the change in output power, and older versions refuse unknown fields. Older results load unchanged.
- **More input is refused** instead of guessed or ignored: CSV files whose columns are not named, a reused idempotency key with another configuration, `--config` together with `--seed`, `--device`, `--dataset`, `--recipe` or `--pa-run`, datasets with NaN or all-zero samples, gradient training without validation, an accelerator for streaming variants, unknown names in benchmark and adaptation plans, and `--K` or `--gmp_memory_length` values that `gmp` never used.
- **Reading commands no longer create a workspace.** `run`, `datasets list` and most others stop with exit code 2 when `--workspace` does not exist. Importing data and `gui` still create one.
- **Leaderboard files edited by hand no longer load.** `leaderboard check` recomputes the aggregate from the seeds, a corrected entry returns to self-reported, and mock measurements are refused.

## Apple silicon

- One fused Metal kernel each for the GRU and the DeltaGRU recurrence, forward and backward, and one for applying an LSTM; the training set stays on the GPU. See [Apple silicon](../performance/apple-silicon.md) for measurements and limits.
- `gmp` runs on MPS. The least-squares models are accepted with `--device mps`, but computed on the CPU in double precision, and the result says so. Models with 3 or 4 hidden units no longer hang, also with PyTorch 2.13; LSTM models can be evaluated on one sequence and `tcn` on long captures on the CPU with PyTorch 2.16.
- Studio and the original CLI preselect a device that suits the model, and `opendpd run --recipe … --device auto` does too. `Job.apply(device=…, execution='offline_segmented')` computes on the GPU; streaming stays on the CPU. `opendpd doctor` checks MPS with a time limit.
- The SDK and MATLINK services start on macOS again.

## Results you can trust

- `OpenDPDTrainer(dataset_name=…, dataset_path=…)` trains on the folder. It used to ignore the folder and train on the built-in dataset of that name.
- `--step plot` builds the same network as training. DeltaGRU models were scored with thresholds of zero, and `dvrjanet` crashed.
- `--plot` no longer changes the trained PA model. It drew one more random number before training, so the same seed gave other weights than without `--plot`.
- Training plots show their own epoch, and `best/` the epoch of the saved checkpoint.
- DPD results show the change in output power next to the linearisation figures. If the power falls by more than 0.5 dB, the result says that part of the improvement may be back-off.
- Captures of the mock instrument are recognised by their samples in the CLI, the HTTP API and Studio, and marked as mock. Synthetic datasets are labelled synthetic.
- Run records name the device and the PyTorch version that produced the numbers.
- Two runs with the same idempotency key, for example an imported one, no longer keep Studio from starting. `opendpd run` no longer executes a run that waits in Studio.
- Infinite or NaN training values are refused when a run is submitted.
- A run trained on a GPU can be evaluated, exported and applied on a machine without one.

## Control and recovery

- Cancelling takes effect between two batches and keeps the best checkpoint. An Arena evaluation can be cancelled, and its page shows the time left.
- Ctrl+C stops Studio while a run page is open, stops every worker, and records the runs as interrupted. A run that finished after Studio was gone keeps its result.
- A run of `opendpd run` that was killed, or whose terminal was closed, is shown as interrupted and appears in Studio. It used to stay at “running” for ever.
- Interrupted cells of a benchmark or adaptation plan are run again; `--retry-failed` repeats failed ones.

## Everyday use

- New commands: `opendpd --version`, `opendpd runs list|show|delete` and `opendpd datasets edit|delete`. The [headless guide](../tutorials/headless-cli.md) lists every command and exit code.
- `opendpd run --recipe … --dataset-version NAME` trains on a preprocessed version. `opendpd doctor` reports a workspace that cannot be created.
- A mistake in a command is one line with a next step and exit code 2. A traceback now means a defect.
- The training page shows the speed and the time left. Without CUDA the quick trial is selected first. A stored configuration opens in the form instead of as JSON. The mouse wheel scrolls the page over a plot; Ctrl or Cmd zooms.
- A DPD run whose seed or frame length does not match its PA run says so at the button and takes the values with one click. Compare shows the names of the runs. A page left open after Studio stopped says that Studio does not answer.
- A queued or running Arena evaluation counts as a running job. The page of a scored measurement shows whether the capture is mock.
- The Chinese interface translates configuration problems, field names, states, notes, and the reasons why a run stopped or a file was refused.

## For contributors

- CI covers Python 3.11 to 3.15, one job with the lowest allowed versions, the SDK and the Metal kernels on macOS, and repeats a failed artifact download. A failed weekly run opens an issue.
- An administrator must replace the required check “Tests (Python 3.10)” when this is merged ([template](https://github.com/lab-emi/OpenDPD/blob/main/deployment/dependency-status-ruleset.json)). GitHub otherwise waits for a job that no longer exists.
