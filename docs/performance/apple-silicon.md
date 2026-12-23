# Apple silicon

OpenDPD trains and applies its models on the Apple GPU through PyTorch's MPS backend. PyTorch 2.15 and later need macOS 15 or newer for it. Check a machine with `opendpd doctor`: it runs one training step on the GPU in a separate process with a time limit and names the problem if there is one.

## Which device to use

`--accelerator auto`, the default of the original CLI, `opendpd run --recipe … --device auto` and the preselected device in Studio follow the same rule: CUDA if present, else the Apple GPU if it is not slower than the CPU for every model of the run, else the CPU. `GET /api/v1/system/capabilities` lists the models each device is recommended for.

| Models | Recommended on a Mac | Why |
| --- | --- | --- |
| `gru`, `dgru`, `tres_gru`, `qgru`, `qgru_amp1`, `tres_deltagru`, `deltagru` | Apple GPU | Their recurrence runs as one fused Metal kernel |
| `lstm`, `vdlstm` | Apple GPU | PyTorch's Metal LSTM trains them; a fused kernel applies them |
| `tcn`, `gmp` and the other feed-forward models | Apple GPU | PyTorch computes a whole sequence in few operations |
| `pgjanet`, `dvrjanet`, `deltajanet`, `bojanet`, `apnrru` | CPU | They loop over time steps in Python; each step is several GPU operations |
| Quantisation-aware training of a GRU or DeltaGRU model | CPU | The fused kernels do not cover quantised layers |
| Least-squares models (`mp_ls`, `gmp_ls`, `ilc_dpd`) | CPU | They are solved and applied in double precision, which MPS does not have |

The table gives recommendations for offline runs. Least-squares models use the CPU even when MPS is selected. [Streaming variants](../tutorials/streaming.md) require the CPU.

## Fused kernels

PyTorch has a native Metal LSTM but no GRU. On MPS an `nn.GRU` therefore runs as several operations per time step, and the time of a training step hardly depends on the batch size. `backbones/metal_gru.py` and `backbones/metal_deltagru.py` compute the forward pass over a whole batch of sequences in one dispatch and the backward pass in another, with [`torch.mps.compile_shader`](https://docs.pytorch.org/docs/main/mps.html). `backbones/metal_lstm.py` does the same for an LSTM that needs no gradient, in validation and inference; training an LSTM stays with PyTorch's kernel.

They replace `forward` on a built network (`opendpd/runtime/device_adapters.py`). Parameters, checkpoints and model identities do not change, so a model trained on the GPU loads anywhere. Bidirectional networks, DeltaGRU networks with several layers, autocast, quantised layers, more than 256 hidden units or 64 input features go to PyTorch's own implementation. Long sequences are split into dispatches of at most about 30 ms on an M6, so the screen stays responsive on slower GPUs too. `OPENDPD_DISABLE_METAL_RNN=1` turns the kernels off.

**Accuracy.** Outputs and all gradients agree with a double-precision CPU reference to a relative error of at most 2e-6 for the shapes in `tests/unit/test_metal_rnn.py`; the single-precision CPU implementation reaches 2e-7 to 5e-6 on the same cases. One training epoch on the GPU and on the CPU, from the same seed, gives the same validation NMSE to 0.001 dB for models without thresholds (`tests/test_device_pipeline.py`). The results are not bit-identical, and over many epochs the training trajectories drift apart, as they do between any two devices. Published benchmarks and the DPD Arena keep the device that their protocol names.

A DeltaGRU with thresholds can differ more, because a rounding error may decide whether a change exceeds the threshold. On 256 random sequences of 2,560 samples, a `deltagru` on the CPU differed from the double-precision reference by up to 4e-3 in four sequences. The Metal kernel stayed within 2e-7 in all of them. With a `tres_deltagru` the errors of both devices reached 2e-2 in a few sequences. One training epoch of it at `thx=0.01, thh=0.05` and stride 4 ended 0.015 dB apart; a change of 1e-7 in the initial weights moved the CPU result by up to 0.007 dB.

**Repeatability.** Two runs with the same seed on the same Mac are bit-identical, also under `--re_level hard`.

## Measurements

Measured on 2026-12-23 on an M6 (12 CPU cores, 32 GB) with macOS 27.3, Python 3.12 and PyTorch 2.16.0. Every number is the fastest of several runs; other programs kept the load average between 3.5 and 8. The CPU used two threads. One to twelve threads changed its times by about 15 % at most.

**Training half of one epoch**: `DPA_200MHz`, frames of 200 samples with stride 16, batch size 16, through the normal training pipeline.

| Model | OpenDPD 2.4.3 on MPS | CPU | MPS now | Against 2.4.3 on MPS | Against the CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| PA `tres_gru`, 27 units | 3.24 s | 0.61 s | 0.076 s | 43× | 8× |
| DPD `tres_gru`, 15 units | 5.62 s | 1.26 s | 0.104 s | 54× | 12× |
| DPD `tres_deltagru`, 15 units | 6.40 s | 2.14 s | 0.108 s | 59× | 20× |

**Inference on segments of 2,560 samples**, 15 units, with the transfer in both directions.

| Model | 15 segments: CPU | MPS | Ratio | 64 segments: CPU | MPS | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gru` | 13.4 ms | 1.3 ms | 11× | 32.9 ms | 1.6 ms | 21× |
| `tres_gru` | 13.8 ms | 1.5 ms | 9× | 29.3 ms | 2.1 ms | 14× |
| `tres_deltagru` | 64.3 ms | 1.6 ms | 40× | 89.9 ms | 2.3 ms | 40× |
| `deltagru` | 65.4 ms | 1.6 ms | 42× | 90.6 ms | 2.1 ms | 43× |
| `tcn` | 3.5 ms | 0.6 ms | 6× | 14.0 ms | 1.8 ms | 8× |
| `lstm` | 20.3 ms | 1.7 ms | 12× | 43.8 ms | 2.0 ms | 22× |

PyTorch's own Metal LSTM needs 8.4 ms and 11.2 ms for the last row.

**One sequence of 98,304 samples** leaves nothing to compute in parallel, yet the GPU is still faster: 37 ms against 240 ms for `gru`, 46 ms against 1.97 s for `tres_deltagru`, 48 ms against 221 ms for `lstm`.

Run the comparison on your own machine:

```bash
python scripts/benchmark_devices.py --json result.json
```

## Known limits

- The kernels were developed and measured on one machine with an M6. Other Apple GPUs are untested; the automated tests cover correctness wherever they run.
- `PYTORCH_MPS_PREFER_METAL=1` is set before the first matrix product unless you set it yourself. Without it, a model with 3 or 4 hidden units and the default batch never returns from Apple's matrix product. PyTorch 2.13 ignores the variable in the backward pass of a linear layer; OpenDPD avoids that operation there, except in quantised layers.
- On a hosted Mac running PyTorch 2.16, some linear layers returned the product without their trained bias. OpenDPD computes the product and adds each bias explicitly on MPS.
- PyTorch 2.16.0 on a Mac's CPU cannot evaluate an LSTM on a single sequence, nor a depthwise convolution over more than 32,769 samples. OpenDPD avoids both until PyTorch releases the upstream fixes.
- Do not add `non_blocking=True` to transfers between the CPU and MPS: the copy may read memory that has already been overwritten.
- The DPD Arena trains on the CPU on a Mac.
