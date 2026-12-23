# Apple silicon

OpenDPD trains and applies its models on the Apple GPU through PyTorch's MPS backend. PyTorch 2.15 and later need macOS 15 or newer for it. Check a machine with `opendpd doctor`: it runs one training step on the GPU in a separate process with a time limit and names the problem if there is one.

## Which device to use

`--accelerator auto`, the default of the original CLI, `opendpd run --recipe … --device auto` and the preselected device in Studio follow the same rule: CUDA if present, else the Apple GPU if it is not slower than the CPU for every model of the run, else the CPU. `GET /api/v1/system/capabilities` lists the models each device is recommended for.

| Models | Recommended on a Mac | Why |
| --- | --- | --- |
| `gru`, `dgru`, `tres_gru`, `qgru`, `qgru_amp1`, `tres_deltagru`, `deltagru` | Apple GPU | Their recurrence runs as one fused Metal kernel |
| `lstm`, `vdlstm`, `tcn`, `gmp` and the other feed-forward models | Apple GPU | PyTorch computes a whole sequence in few operations |
| `pgjanet`, `dvrjanet`, `deltajanet`, `bojanet`, `apnrru` | CPU | They loop over time steps in Python; each step is several GPU operations |
| Quantisation-aware training of a GRU or DeltaGRU model | CPU | The fused kernels do not cover quantised layers |
| Least-squares models (`mp_ls`, `gmp_ls`, `ilc_dpd`) | CPU | They are solved and applied in double precision, which MPS does not have |

Every model runs on every device; the table is about speed only.

## Fused kernels

PyTorch has a native Metal LSTM but no GRU. On MPS an `nn.GRU` therefore runs as several operations per time step, and the time of a training step hardly depends on the batch size. `backbones/metal_gru.py` and `backbones/metal_deltagru.py` compute the forward pass over a whole batch of sequences in one dispatch and the backward pass in another, with [`torch.mps.compile_shader`](https://docs.pytorch.org/docs/main/mps.html).

They replace `forward` on a built network (`opendpd/runtime/device_adapters.py`). Parameters, checkpoints and model identities do not change, so a model trained on the GPU loads anywhere. Bidirectional networks, DeltaGRU networks with several layers, autocast, quantised layers, more than 256 hidden units or 64 input features go to PyTorch's own implementation. Long sequences are split into dispatches of at most about 30 ms on an M6, so the screen stays responsive on slower GPUs too. `OPENDPD_DISABLE_METAL_RNN=1` turns the kernels off.

**Accuracy.** Outputs and all gradients agree with a double-precision CPU reference to a relative error of at most 2e-6 for the shapes in `tests/unit/test_metal_rnn.py`; the single-precision CPU implementation reaches 2e-7 to 5e-6 on the same cases. One training epoch on the GPU and on the CPU, from the same seed, gives the same validation NMSE to 0.001 dB (`tests/test_device_pipeline.py`). The results are not bit-identical, and over many epochs the training trajectories drift apart, as they do between any two devices. Published benchmarks and the DPD Arena keep the device that their protocol names.

**Repeatability.** Two runs with the same seed on the same Mac are bit-identical, also under `--re_level hard`.

## Measurements

The figures of this section are added with the final measurement.

Run the comparison on your own machine:

```bash
python scripts/benchmark_devices.py --json result.json
```

## Known limits

- The kernels were developed and measured on one machine with an M6. Other Apple GPUs are untested; the automated tests cover correctness wherever they run.
- `PYTORCH_MPS_PREFER_METAL=1` is set before the first matrix product unless you set it yourself. Without it, a model with 3 or 4 hidden units and the default batch never returns from Apple's matrix product. PyTorch 2.13 ignores the variable in the backward pass of a linear layer; OpenDPD avoids that operation there, except in quantised layers.
- PyTorch 2.16.0 on a Mac's CPU cannot evaluate an LSTM on a single sequence, nor a depthwise convolution over more than 32,769 samples. OpenDPD avoids both until PyTorch releases the upstream fixes.
- Do not add `non_blocking=True` to transfers between the CPU and MPS: the copy may read memory that has already been overwritten.
- The DPD Arena trains on the CPU on a Mac.
