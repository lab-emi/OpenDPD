# Python examples and Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lab-emi/OpenDPD/blob/main/examples/OpenDPD_Tutorial.ipynb)

[OpenDPD_Tutorial.ipynb](https://github.com/lab-emi/OpenDPD/blob/main/examples/OpenDPD_Tutorial.ipynb) installs **OpenDPD 2.5.0** from PyPI. Start with a fresh runtime. The notebook inspects the measured `DPA_200MHz` dataset, trains a PA and DPD, compares spectra, exports the predistorted signal and demonstrates W16A16 training, TRes-DeltaGRU and custom CSV input. Download the results before the runtime expires.

## Train and export from Python

Follow the [installation guide](https://lab-emi.github.io/OpenDPD/install/) and run the code in the same environment. Use a new working directory to keep the example's files separate from earlier experiments.

```python
from pathlib import Path
import opendpd

pa = opendpd.train_pa(dataset_name="DPA_200MHz", n_epochs=2)
dpd = opendpd.train_dpd(dataset_name="DPA_200MHz", n_epochs=2)
result = opendpd.run_dpd(dataset_name="DPA_200MHz")
print(pa["model_path"], dpd["model_path"])
print(Path(result["output_path"]).resolve())
```

Two epochs are enough to check the workflow. Choose an appropriate training budget before comparing models. The Python defaults pair a 23-unit GRU PA with a 15-unit TRes-DeltaGRU DPD on CPU. When changing the PA, pass the same PA configuration at all three steps. Match the DPD options at training and export.

The original pipeline writes checkpoints under `save/`, logs under `log/` and waveforms under `dpd_out/`. The exported CSV contains the test input (`I`, `Q`) and predistorted input (`I_dpd`, `Q_dpd`). Measuring the actual PA output requires a separate capture.

## Train on your own data

Use synchronized input and output samples with these headers. The [example CSV](https://github.com/lab-emi/OpenDPD/blob/v2.5.0/examples/single_csv_format_example.csv) shows the required structure.

```csv
I_in,Q_in,I_out,Q_out
0.0123,-0.0456,0.0145,-0.0523
-0.0234,0.0567,-0.0267,0.0623
0.0345,-0.0678,0.0389,-0.0745
```

Use a complete capture for training. Replace the sample rate and bandwidth below with the values for your recording. Set the subchannel configuration and analysis length to match the waveform.

```python
import opendpd

folder = opendpd.create_dataset(
    csv_path="my_measurements.csv", output_dir="custom_datasets", dataset_name="MyPA",
    input_signal_fs=800e6, bw_main_ch=200e6, n_sub_ch=10, bw_sub_ch=20e6, nperseg=2560,
)
opendpd.train_pa(dataset_path=folder, n_epochs=2)
```

For an existing split dataset, pass the folder containing `spec.json` and the train, validation and test CSV pairs as `dataset_path`. See the [dataset guide](https://lab-emi.github.io/OpenDPD/datasets/) for layouts and metadata.

## Next steps

- From the root of a source checkout, run `python examples/api_usage_example.py` in the development environment for longer examples including `OpenDPDTrainer`.
- For persistent Studio runs, see the [SDK and API reference](https://lab-emi.github.io/OpenDPD/api/).
- For a reproducible comparison, follow the [multi-seed tutorial](https://lab-emi.github.io/OpenDPD/tutorials/multi-seed/). Match the [metric profile](https://lab-emi.github.io/OpenDPD/protocols/metric-profiles/) before comparing original-pipeline and Studio results.
