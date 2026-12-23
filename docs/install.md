# Installation

[Use the hosted Studio](https://opendpd.com/studio/) without installation, or run OpenDPD **2.5.0** locally. Use Python 3.11–3.15. The examples below use 3.12. See the [support matrix](releases/support-matrix.md) for what was tested on your platform.

## Install uv

macOS / Linux:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Open a new terminal so uv is on PATH. See the [official uv installer](https://docs.astral.sh/uv/getting-started/installation/) for package-manager alternatives.

## Create your project environment

These commands work on macOS, Linux and Windows; activation is unnecessary because the environment is named explicitly.

```sh
mkdir opendpd-lab
cd opendpd-lab
uv venv --python 3.12
uv pip install --python .venv "opendpd==2.5.0" --torch-backend=auto
uv run --no-project --python .venv opendpd --version
uv run --no-project --python .venv opendpd doctor
uv run --no-project --python .venv opendpd gui
```

The package installs PyTorch, the API server, the prebuilt Studio frontend, and pywebview. No GUI extra or Node.js build is required for the wheel. Local datasets and runs persist in `~/opendpd-workspace`; change this with `opendpd gui --workspace PATH`.

## Upgrade an existing environment

Stop local Studio and any SDK or MATLINK services before replacing packages. Keep a copy of the workspace if you need to open it again with an older release. New DPD results include an output-power field that older readers reject. See [upgrade notes](releases/2.5.0.md#read-before-upgrading) for changed export paths, accelerator selection and model defaults.

For a supported Python environment, run these commands from its project folder.

```sh
uv pip install --python .venv --upgrade "opendpd==2.5.0" --torch-backend=auto
uv run --no-project --python .venv opendpd --version
uv run --no-project --python .venv opendpd doctor
```

Expect `opendpd 2.5.0`. If your environment uses an earlier Python, create a separate environment using the [fresh installation steps](#create-your-project-environment). MATLAB users should install the [matching toolbox](tutorials/matlab-toolbox.md) and point it at this interpreter.

The remaining guides use `opendpd` directly. Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in PowerShell. You can also keep using the `uv run --no-project --python .venv` prefix.

## Platform and accelerator selection

| Platform | Native window | Compute |
| --- | --- | --- |
| Apple Silicon macOS | pywebview installs PyObjC and uses WKWebView | PyTorch's macOS wheel includes MPS; OpenDPD uses it for the [models it speeds up](performance/apple-silicon.md). The wheels need macOS 14, and MPS needs macOS 15 since PyTorch 2.15; an older system computes on the CPU |
| Intel macOS | WKWebView on a supported macOS/Python combination | CPU; availability of current PyTorch wheels depends on architecture/version |
| Linux | pywebview installs Qt, PyQt6 and Qt WebEngine | uv selects a compatible detected GPU backend; Studio supports CUDA/ROCm through `cuda`, otherwise CPU |
| Windows | pywebview installs pythonnet and uses WebView2 | uv selects CUDA with a compatible NVIDIA driver, otherwise CPU |

`--torch-backend=auto` is uv's hardware-aware installation option; it is not a pip feature. See [uv's PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/) and the [PyTorch installation selector](https://pytorch.org/get-started/locally/). Install a compatible GPU driver separately. OpenDPD chooses a device that suits both the PA and DPD model. Streaming inference and least-squares fitting use the CPU. Intel XPU is not an OpenDPD execution target. `opendpd doctor` and Studio's device selector report what is actually available.

If PyTorch was already installed with an unsuitable backend, repair only that environment:

```sh
uv pip install --python .venv --reinstall torch --torch-backend=auto
```

Linux still needs a graphical session and the system libraries Qt uses (typically `libgl1`, `libegl1`, `libxcb-cursor0` and X11/XCB libraries on Debian/Ubuntu). Minimal distributions and containers may lack them. Windows needs the Microsoft WebView2 Runtime. See [pywebview platform prerequisites](https://pywebview.flowrl.com/guide/installation). OpenDPD does not silently install system packages or disable the browser sandbox. On a headless machine, use `--no-browser`; `--browser` bypasses the native window and `--window` reports a missing native backend directly.

## Optional Triton acceleration

DeltaGRU uses fused Triton kernels for supported NVIDIA CUDA configurations. Triton needs a C compiler and development headers for the Python interpreter in use. On Ubuntu with the distribution's default Python, install them with `sudo apt-get install gcc python3-dev`; for another Python version, use matching development headers.

A missing C compiler produces one warning per layer and training continues with PyTorch on the same device. To choose the PyTorch path explicitly, set `OPENDPD_DISABLE_TRITON_DELTAGRU=1` before launching Studio or the CLI. Other compiler, driver and CUDA failures still report their underlying error.

## SSH or another computer

`127.0.0.1` always refers to the computer running the browser. If OpenDPD runs on a Linux server and you browse from a Mac, establish a tunnel **in a terminal on the Mac**:

```sh
ssh -N -L 8765:127.0.0.1:8765 USER@SERVER
```

Replace `USER@SERVER` with your server login. Keep both this tunnel and the terminal running `opendpd gui --no-browser --port 8765` open. Open the **bootstrap URL printed by that running server** in the Mac browser. If Studio chose a different port, use that port on both sides of `-L`. You may choose another local port if 8765 is occupied; then change only the browser URL's port to match it. Do not publish the bootstrap token.

A browser-open failure is nonfatal: Studio continues serving its URL. The launcher prints forwarding guidance when it detects SSH. Its loopback health checks bypass system HTTP proxies. The service stays bound to loopback; opening it on a LAN is unnecessary.

## Troubleshooting connection refused

1. Keep the launcher running. Closing its native window, pressing Ctrl+C, closing the terminal, or disconnecting SSH stops it.
2. Use the current printed port and URL. Another machine requires the tunnel above.
3. On the server, check `curl http://127.0.0.1:8765/healthz` (PowerShell: `Invoke-RestMethod http://127.0.0.1:8765/healthz`). If this fails, inspect the launcher's terminal for a startup error and run `opendpd doctor` in the same environment.
4. If the health check works locally but the browser cannot connect, check your SSH forward or browser proxy's localhost bypass. A session-expired response is different from connection refused; reopen the current bootstrap URL to renew the session.

## pip and source installations

Standard pip installs all Python dependencies too:

```sh
python -m pip install "opendpd==2.5.0"
opendpd gui
```

pip cannot detect your GPU driver to choose a custom PyTorch index. For acceleration, prefer the uv command above, or follow the official PyTorch selector before installing OpenDPD. Running from a source checkout also needs Git and Node.js 22.22.2+ (or 24.15+, or 26+):

--8<-- "README.md:source-install"

For Windows source upgrades, a fresh clone applies the versioned LF rules for Python files, keeping Arena's source integrity checks consistent. The published wheel also preserves these source bytes.

After source changes, rerun the editable install and frontend build. See [Contributing](https://github.com/lab-emi/OpenDPD/blob/main/CONTRIBUTING.md) and the [platform support matrix](releases/support-matrix.md).
