# PA modeling and DPD training

For a first experiment, follow the [Studio walkthrough](tutorials/gui-quickstart.md) or the [workspace CLI guide](tutorials/headless-cli.md). This page explains the learning pipeline and the original research commands, which remain available as `python main.py` and `opendpd-cli`.

## How the pipeline works

![OpenDPDv2 end-to-end learning architecture](../pics/OpenDPDv2.png)

1. **Prepare paired I/Q data.** Each complex input sample has a time-aligned measured PA output. Training, validation and test data have distinct roles; framing happens within their boundaries. Use the dataset's recorded splits rather than assuming one ratio for every dataset. See [dataset formats](datasets.md) and the [split protocol](protocols/dataset-doctor.md#split-protocol-contiguous-v1).
2. **Learn the PA response.** A behavioral model predicts the measured output from the input. Recurrent models learn from sequences using backpropagation through time.
3. **Learn a predistorter.** Put a trainable DPD model before the fitted PA model. Gradients pass through the frozen PA model to optimize the DPD against the linear reference.
4. **Evaluate and export.** Score held-out data and inspect the waveforms and spectra. Exported `u = DPD(x)` is an input for the physical PA; the surrogate's `PA(u)` is a simulated output.

A good surrogate result does not establish measured PA performance. For hardware validation, follow the [measured DPD guide](tutorials/measured-dpd.md). Metric definitions and comparability rules live in [metric profiles](protocols/metric-profiles.md).

## Original CLI: train, apply, plot

After [installation](install.md), activate the Python environment and run these commands from a new working directory. They use the built-in `DPA_200MHz` dataset on CPU and the original CLI defaults.

```bash
opendpd-cli --dataset_name DPA_200MHz --step train_pa --accelerator cpu
opendpd-cli --dataset_name DPA_200MHz --step train_dpd --accelerator cpu
opendpd-cli --dataset_name DPA_200MHz --step run_dpd --accelerator cpu
opendpd-cli --dataset_name DPA_200MHz --step plot --accelerator cpu
```

In a source checkout, `python main.py` accepts the same options as `opendpd-cli`. Without `--accelerator` the pipeline takes CUDA if present, else the Apple GPU for the models it does not slow down, else the CPU, and prints its choice. A device you name but do not have is refused before any folder is created. The defaults are research runs; use the workspace CLI's smoke recipes for a shorter first check.

The original pipeline writes checkpoints under `save/`, logs under `log/` and the predistorted I/Q signal to `dpd_out/<dataset>/<PA model>/[quantization label/]<DPD model>.csv`. When using Python, read `opendpd.run_dpd()["output_path"]`. For scripts that expect an earlier directory layout, see [upgrade notes](releases/2.5.0.md#read-before-upgrading). The workspace service runs this same pipeline inside each run directory and records the resolved configuration and provenance. See the [CLI artifact table](tutorials/headless-cli.md#2-run-a-reference-recipe).

When changing a model, keep the PA checkpoint, dataset, seed and framing settings consistent between stages. Studio and `opendpd run` validate these references. Shared parameters such as `thx`, `thh` and `num_dvr_units` must agree when both models use them. For a comparison, keep the same PA within each seed group and follow the [multi-seed guide](tutorials/multi-seed.md). Query `opendpd models` for the current registry and `opendpd recipes` for preset experiments; the [model guide](tutorials/adding-a-model.md) explains how backbones are registered.

### Your own data and option limits

`--dataset_path FOLDER` trains on a dataset outside the package. The folder needs a `spec.json`; results are stored under the folder name unless you also pass `--dataset_name`. A single CSV has no sample rate or channel plan and is refused: turn it into a folder first with [`opendpd.create_dataset`](api.md), including `input_signal_fs` and `bw_main_ch`.

Options and data are checked before training starts. The command stops with one line and exit code 2 when a number is out of range, `spec.json` or a CSV cannot be used, or a split is too short, and in these cases:

- The `gmp` backbone is fixed at degree 5 and memory length 11. Other values of `--K` and `--gmp_memory_length` are refused. The [least-squares GMP baseline](#classical-baselines) has configurable orders.
- `--eval_val 0` cannot be used for training, because the validation metric selects the checkpoint and drives the learning-rate schedule.
- `--opt_type adabound` needs an extra package: `pip install "opendpd[adabound]"`.

`--filename`, `--use_segments`, `--q_pretrain` and `--window_size` have no effect. They still parse, with a deprecation warning, and will be removed in the next release.

## Classical baselines

The workspace recipes `pa-mp-ls-v1`, `pa-gmp-ls-v1`, `dpd-mp-ila-v1` and
`dpd-gmp-ila-v1` fit memory-polynomial baselines on CPU. PA fits use direct
least squares on the training split; DPD fits use indirect learning (ILA)
and are evaluated through a gradient-trained PA surrogate.

These fits have no training epochs or random seed. Their results record retained
rank, condition number, singular-value cutoff (`rcond`) and train residual in
`fit.json`. The result names its training path so comparisons remain explicit.
A least-squares PA is a modeling reference and cannot be selected as the DPD
simulation surrogate. See the [benchmark protocol](protocols/benchmark-protocol.md)
for comparisons under a shared budget and reference.

## Quantization-aware training

Quantization-aware training fine-tunes a compatible DPD model with fixed-point weight and activation constraints. First train the **float model of the same quantization-capable backbone**:

```bash
opendpd-cli --dataset_name DPA_200MHz --step train_dpd --accelerator cpu --DPD_backbone qgru
```

Then set `FLOAT_CHECKPOINT` to that run's actual `DPD_*_M_QGRU_*.pt` checkpoint under `save/`. The following is a shell template; replace the path before running it:

```bash
FLOAT_CHECKPOINT="/path/to/float-qgru-checkpoint.pt"
opendpd-cli --dataset_name DPA_200MHz --step train_dpd --accelerator cpu --DPD_backbone qgru --quant --n_bits_w 16 --n_bits_a 16 --pretrained_model "$FLOAT_CHECKPOINT" --quant_dir_label w16a16
opendpd-cli --dataset_name DPA_200MHz --step run_dpd --accelerator cpu --DPD_backbone qgru --quant --n_bits_w 16 --n_bits_a 16 --quant_dir_label w16a16
```

If the quantized model cannot be built, for example because the float checkpoint is missing or the backbone has no layer that can be quantized (`gmp`, `tcn`), the command stops; it does not continue with a float model. `--quant` converts linear and GRU layers only; a warning states how many parameters stay in floating point, which is most of `lstm`, `vdlstm` and `mcldnn` and the small input filter of the `tres_` models. `--quant` applies to the DPD only. Keep the backbone, bit widths and label consistent when applying the quantized checkpoint. For paper-specific settings use the [reproduction scripts](reproducing.md); for a checked fixed-point C99 package see [deployment export](tutorials/deployment-export.md).

## Inspect training

Studio shows live task metrics, signal comparisons and worker output; see [visualization](visualization.md). In the original CLI, Rich tables display run information and train/validation/test metrics. Set their precision with `--log_precision`:

```bash
opendpd-cli --dataset_name DPA_200MHz --step train_pa --log_precision 4
```

Python users can call `train_pa`, `train_dpd`, `run_dpd` and `plot_dpd`; see the [examples](examples.md) and [API reference](api.md).

## From a generated input to a paired dataset

A [generated signal](guides/signal-generator.md) is a **PA Input Dataset**, not a training pair. Use the [Virtual PA Library](guides/virtual-pa-library.md) to explicitly synthesize y, or supply measured input/output pairs. The Virtual PA is the mathematical simulation device; PA Model Training subsequently learns a separate surrogate from its dataset. PA and DPD each combine Training and Testing tabs. Live DPD previews include x, u and PA(u) from the same bounded validation forward pass, with [separate PSD panels](guides/signal-chain-spectra.md).

## ILC linearization reference

The `dpd-ilc-ila-v1` recipe (`ilc_dpd`) uses bounded gain-inverse waveform learning through a trained PA surrogate, followed by a training-only ILA memory-polynomial fit. PA and DPD pages expose this workflow, including conservative default hyperparameters and a separate Ideal test-waveform reference. See [ILC and ILA DPD](guides/ilc-dpd.md) for equations, convergence, artifacts and evidence limits.
