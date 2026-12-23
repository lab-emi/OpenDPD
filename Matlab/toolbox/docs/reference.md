# Function reference

All functions live in the `opendpd` namespace. MATLAB's `help opendpd.function`
also shows each function's short reference. Numeric sample rate and bandwidth
arguments use **Hz**; MATLINK displays **MHz**.

## Environment and MATLINK

| Call | Purpose and options |
| --- | --- |
| `info = opendpd.setup(...)` | Select Python. `PythonExecutable=""`, `SourceDirectory=""`, `ExecutionMode="OutOfProcess"`. SourceDirectory is an optional development checkout. Does not install packages or terminate Python. |
| `info = opendpd.doctor()` | Dependency checks, Python/OpenDPD versions, SDK protocol and supported inference models. |
| `p = opendpd.openProject(workspace, ...)` | Open or attach a local workspace. `StartService=true`, `Timeout=30` seconds. `p.Workspace` is the resolved path. |
| `opendpd.closeProject(p, ...)` | Disconnect a Project. `StopService=false`; true explicitly stops an SDK-started service and its jobs. Use `disconnect` to detach MATLINK. |
| `link = opendpd.studio(...)` | Connect MATLAB and open Studio at MATLINK. Uses remembered workspace, Python and source settings when omitted. Options: `PythonExecutable=""`, `SourceDirectory=""`, `OpenBrowser=true`, `Label` defaulting to the MATLAB release. |
| `link = opendpd.studio(workspace, ...)` | Connect a specified workspace; reuse its active bridge in this MATLAB process. |
| `link = opendpd.studio(p, ...)` | Connect MATLINK through an existing Project. That Project remains caller-owned and usable after MATLINK disconnects. |
| `opendpd.disconnect()` | Disconnect every MATLINK bridge in the current MATLAB process; leave services and jobs running. |
| `opendpd.disconnect(link)` | Disconnect one returned MATLABBridge. |
| `opendpd.disconnect(workspace)` | Disconnect the bridge for one workspace. |
| `opendpd.openStudio(p, ...)` | Open a Studio page in the system browser. `Page="home"`, `RunID=""`, `OpenBrowser=true`. This alone does not create a MATLAB bridge. |
| `opendpd.help(topic)` | Open a bundled guide. Topics: `index` (default), `gui`, `workflow`, `reference`, `architecture`, `troubleshooting`. `OpenBrowser=false` returns the local filename without opening it. |

`studio` returns an `opendpd.MATLABBridge` and retains it for the MATLAB session,
so calling without an output keeps MATLINK active. Use `disconnect` for lifecycle
control. Internal request messages and timer state are implementation details,
not a stable public automation API. When MATLAB is blocked, requests and the
heartbeat wait until callbacks can run again.

```matlab
link = opendpd.studio("my-pa-workspace", Label="PA capture session");
opendpd.help("gui");
opendpd.disconnect(link);
```

`OpenBrowser=false` connects the bridge without launching a browser. Studio pages
supported by `openStudio` are `home`, `matlink`, `datasets`, `experiments`,
`new-experiment`, `results`, `run` and `result`. The last two require `RunID`,
which is useful in scripts; the MATLINK GUI uses named experiment selection.
Only supported local routes are accepted. A returned URL from `openStudio` is a
**private bootstrap link**; keep it local. Normal use prints no token in the
Command Window.

```matlab
opendpd.openStudio(p, Page="datasets");
opendpd.openStudio(p, Page="result", RunID=job.ID);
```

## Import

```matlab
ds = opendpd.importIQ(p, x, y, SampleRate=80e6, Bandwidth=20e6, SegmentSamples=2048);
ds = opendpd.importMAT(p, "capture.mat", SampleRate=80e6, Bandwidth=20e6, SegmentSamples=2048);
```

`ds` is a dataset struct including `dataset_id`, sample count and provenance.
`importIQ` accepts dense MATLAB single/double vectors; rows and columns are
equivalent. `importMAT` reads a MAT file of any version in MATLAB and additionally accepts
real N×2 I/Q matrices.

| Option | Default / requirement |
| --- | --- |
| `SampleRate`, `Bandwidth` | Required, finite and positive, in Hz; backend validates the signal specification. |
| `SegmentSamples` | Required, integer at least 2, no default. PSD segment length of every spectral metric and the interval at which evaluation restarts a model's state. Studio's generated signals use 512-4096. |
| `Name` | `""` for an automatic ID; otherwise a unique dataset slug such as `capture-001`. |
| `GuardSamples` | `256`, nonnegative integer. Must cover the training frame context. |
| `Subchannels` | `1`, positive integer. |
| `Origin` | `"unknown"`; also `"measured"`, `"synthetic"`. |
| `AmplitudeUnits` | `"unknown"`; also `"normalized"`, `"volts"`. Describes input units, does not transform amplitudes. |
| `InputVariable`, `OutputVariable` | MAT adapter only; defaults `"x"`, `"y"`. |
| `Source` | `importIQ` only; a struct recorded as the dataset's provenance (`importMAT` fills it). |

## Jobs

| Call | Returns / behavior |
| --- | --- |
| `job = opendpd.trainPA(p, ds, ...)` | Queue PA training. `ds` may be a dataset struct or ID. |
| `job = opendpd.trainDPD(p, ds, PA=pa, ...)` | Queue DPD training using a succeeded PA Job from the same workspace. |
| `job = opendpd.submit(p, config)` | Submit a complete ExperimentConfig struct; server validates it. |
| `job = opendpd.getRun(p, runID)` | Create a handle for a saved run. |
| `record = opendpd.status(job)` | Read status and error information as a struct. |
| `job = opendpd.wait(job, ...)` | Wait for success; `Timeout=600`, `PollInterval=0.5`, in seconds. Errors on failure or timeout; timeout does not cancel. |
| `record = opendpd.cancel(job)` | Request cancellation through the shared service. |
| `report = opendpd.result(job)` | Read the stored result struct. Requires a saved result. |

Training options shared by `trainPA` and `trainDPD`:

| Option | Default |
| --- | --- |
| `Model` | `"gru"` |
| `ModelParameters`, `Training` | Empty structs; use existing OpenDPD schema fields. |
| `Device` | `"auto"`: Studio's default (first detected of `cuda`, `mps`, `cpu` that suits every model of the run; `cpu` for least-squares models). Or `"cpu"`, `"cuda"`, `"mps"`, which require locally supported hardware and model. |
| `DeviceIndex` | `0`; the logical CUDA device when `Device` resolves to `"cuda"`. |
| `NumThreads` | `0`: the service decides. A positive integer sets the CPU thread count. |
| `Profile` | `"opendpd-spectral-v2"` |

`job.ID` and `job.Project.Workspace` identify a run for reconnection. Complete
settings, artifacts and logs remain in the workspace and Studio.

## One call: fit

`opendpd.fit` does what the project API does in order - import the capture, train a PA model, train a DPD through it,
export both - in one call, and returns the two models as `opendpd.Model` objects that run in plain MATLAB.

| Call | Returns / behavior |
| --- | --- |
| `[dpd, pa, report] = opendpd.fit(x, y, Workspace=w, SampleRate=fs, Bandwidth=bw, SegmentSamples=n, ...)` | `x` is the PA input and `y` the PA output (complex vectors of one length; nothing is normalised). `dpd` and `pa` are loaded model packages (`opendpd.apply(dpd, xNew)`, streaming for `gru` and `gmp`). `report` has `Workspace`, `Dataset`, `PA` and `DPD` (`RunID`, `Result`, `Package` file, `Verify`), `Seconds`, `Python` and `Job`. |

| Option | Default / requirement |
| --- | --- |
| `Workspace` | Required. The folder for datasets, runs and packages; created if missing. No default, so results never land somewhere you did not choose. Every step is an ordinary run you can open in Studio. |
| `SampleRate`, `Bandwidth`, `SegmentSamples` | Required, as for `importIQ`. |
| `DPDModel`, `PAModel` | `"gru"` for both. Both must be exportable (`gru`, `tres_gru`, `gmp`, `mp_ls`, `gmp_ls`), and `PAModel` must be gradient-trained (`gru`, `tres_gru`, `gmp`) because the DPD is trained through it. Checked before anything trains. |
| `DPDParameters`, `PAParameters`, `Training` | Empty structs: OpenDPD defaults. `Training` is shared by both runs (a DPD must use its surrogate's seed and frame length). |
| `Device`, `DeviceIndex`, `NumThreads`, `Profile` | As for `trainPA`. |
| `Name`, `Subchannels`, `GuardSamples`, `Origin`, `AmplitudeUnits` | As for `importIQ`. |
| `OutputFolder` | `<Workspace>/exports`; packages are `<run id>.opendpd.zip`. |
| `Timeout` | Seconds; none by default. When it passes the running job is cancelled and the call fails with `opendpd:Timeout`. |
| `PythonExecutable`, `SourceDirectory` | See below. `SourceDirectory` is a development checkout put on `PYTHONPATH`. |
| `Verbose` | `true`: print the import, the epochs (about ten lines per model) and the exports. |

**Python is a separate process.** `fit` starts `python -m opendpd.sdk._fit` as a child of MATLAB and exchanges files with
it; MATLAB's Python integration (`pyenv`, the `py.` namespace) is not used or loaded. The Python version therefore need
not be one your MATLAB release supports, and a crash in Python cannot take MATLAB down. The interpreter is the first
that exists of: `PythonExecutable`, the `OPENDPD_PYTHON` environment variable, the one `opendpd.studio` or
`opendpd.setup` remembered, MATLAB's configured `pyenv` (reading the setting does not load Python). MATLAB's own library
folders are removed from the child's library path (`LD_LIBRARY_PATH`, `DYLD_*`, and `PATH` on Windows) so that system
libraries are not replaced by MATLAB's; other entries stay. Ctrl+C asks the running job to cancel and returns once it has
stopped (up to a minute, then the process is ended). Verified on R2026a with Python 3.13 on Linux, in a fresh session
that left `pyenv` unloaded; Windows and macOS are not verified.

**The workspace service.** `fit` works through the workspace's Studio service. If none is running it starts one and stops it
when the call ends. A service that was already running - a Studio you have open on that workspace, or another session's -
is used and left running, and so is one that still has other runs; `fit` only stops what it started. If the service it
started does not stop promptly, `fit` still returns its result and warns (`opendpd:fit:ServiceNotStopped`).

The exported models are verified against their golden vectors on this MATLAB release before `fit` returns; if one does
not reproduce OpenDPD's outputs, `fit` fails with `opendpd:Verification` and names the package. Errors from Python come
back with its message: `opendpd:FitFailed`, `opendpd:Cancelled`, `opendpd:Timeout`.

## Metrics without a run

These need no project, workspace or server: they call the code that Studio and the run service use, so a number
computed here equals the one in a Studio result for the same signal and settings. Metadata that changes a number
has no default (`SegmentSamples`, `SampleRate`); a metric that cannot be computed is returned with a `Status` and a
`Reason`, never a guess.

| Call | Returns / behavior |
| --- | --- |
| `w = opendpd.waveform(Seed=1, Subframes=10)` | The `ofdm-lte20-v1` test waveform with known symbols, regenerated from its seed: `w.x` (complex column, 30.72 MS/s, unit power), `w.Symbols` (symbols × 1200), `w.SampleRate`, `w.Seed`, `w.Subframes`, `w.SHA256`. A test signal, not a conformance signal. |
| `m = opendpd.metrics.evm(y, w, SampleRate=fs)` | Data-aided EVM of a capture of `w`: `m.EVM_RMS` (percent), `m.EVM_dB`, `m.Status`, `m.Reason`. `fs` must convert to 30.72 MS/s with a small exact ratio. `m.Status` is `"missing_reference"` when `y` does not correlate with `w` (wrong seed or length, or a carrier offset above about 75 Hz for 10 subframes). |
| `m = opendpd.metrics.aclr(y, SampleRate=fs, SegmentSamples=n, Waveform=w)` | Adjacent-channel leakage in negative dBc: `m.ACLR_L`, `m.ACLR_R`, `m.Status`, `m.Reason`. `Profile="ofdm-lte20-evm-v1"` (default; needs `Waveform` and `fs` of at least 58 MS/s) or `"opendpd-spectral-v2"` (needs `Bandwidth`, `Subchannels`). `SegmentSamples` is the Welch segment length and moves the ratio. |
| `t = opendpd.metrics.evaluate(y, SampleRate=fs, SegmentSamples=n, Waveform=w, ...)` | Every metric of a profile as a table (`Name`, `Value`, `Unit`, `Status`, `Reason`). Also `Profile="general-spectral-v1"`, `Reference=` (target signal for reference-based metrics), `Bandwidth`, `Subchannels`. |

How these compare with MathWorks functions is measured, not assumed: EVM agrees with an independent
`lteOFDMDemodulate`/`lteEVM` chain to better than 1e-8 percentage points on the registered signals, and the
profile's ACLR differs from `comm.ACPR` by up to 0.2 dB because `comm.ACPR` integrates the bins that enclose a band
edge while OpenDPD sums the bins whose centre lies inside it. The numbers, budgets and the cases that do not agree
are in `docs/performance/matlab-parity.md` of the OpenDPD repository.

## Inference and export

| Call | Returns / behavior |
| --- | --- |
| `[y, info] = opendpd.apply(job, x, ...)` | Complex single column vector plus metadata. `Execution="auto"` (default: a stream for `gru` and `gmp`, the scored form for the others), `"offline_segmented"` (how the run was scored) or `"streaming_stateful"` / `"streaming"` (one state across chunks; `gru` and `gmp` only), `ChunkSamples=0` (the default chunk), `Timeout=120` seconds. CPU, unquantized `gru`, `tres_gru`, `gmp`, `mp_ls`, `gmp_ls`. `info.execution`, `info.execution_requested`, `info.execution_reason` (for `auto`), `info.limitations` and `info.streaming` state what produced `y`. |
| `exported = opendpd.runDPD(dpd)` | Job handle for standard test-split waveform export and surrogate evaluation. Wait for completion before reading its report/artifacts. |

See [execution semantics](workflow.html#apply-the-dpd) before comparing exported
and applied waveforms. `apply` uses stored sample-rate metadata and assumes the
supplied samples have the corresponding physical rate; vectors do not carry
their own time base.

## Model packages: run a trained model without Python

`opendpd.export` writes a trained PA or DPD as an `opendpd-model-v1` package: a zip of data (`manifest.json`,
`weights.mat` and `weights.npz` with the same arrays, `golden/` with a test input and the outputs OpenDPD produced for it,
a README). It holds no code. `opendpd.load` reads it back as an `opendpd.Model` that runs in plain MATLAB: no Python,
no project, no server, no other toolbox. A run trained in Studio can be exported from a terminal with
`opendpd export-model RUN_ID --workspace WORKSPACE --out file.opendpd.zip`; it writes the same bytes.

| Call | Returns / behavior |
| --- | --- |
| `s = opendpd.export(job, file, ...)` | Write a succeeded PA or DPD run to `file` (`*.opendpd.zip`). Needs the Python SDK. `Timeout=300` seconds. Models: `gru`, `tres_gru`, `gmp`, `mp_ls`, `gmp_ls` (those `apply` supports), unquantized. The same run always gives the same bytes. `s` has `path`, `sha256`, `model`, `role`, `run_id`, `files`, `golden_samples`, `execution`. |
| `model = opendpd.load(file)` | Read a package as data and return an `opendpd.Model`. Properties: `Manifest` (model, signal, scaling, execution semantics, evidence, provenance), `Source`, `SHA256` of the file. A `fixed-point-v1` deployment package is recognised by its entry names and returned as an `opendpd.FixedModel` ([below](#fixed-point-deployment-packages-check-an-implementation-bit-for-bit)). |
| `report = opendpd.verify(model)` | Run the package's golden test vector on this MATLAB release. `report.passed`, `report.offline_max_abs_error`, `report.streaming_max_abs_error` (`NaN` for a model without a streaming variant), `report.tolerance_abs` (at most `1e-5`; a package can ask for a stricter test, never a looser one). A non-finite output never passes. |
| `[y, info] = opendpd.apply(model, x, ...)` | Same options and result as for a job (`Execution`, `ChunkSamples`), computed by `opendpd.runtime` in MATLAB. `Timeout` does not apply. Input is rounded to single first, as the Python evaluator does. |
| `y = model(chunk)`, `reset(model)` | The model as a System object for streaming (`gru`, `gmp`): one state across calls, any chunk size. `reset` returns to the start of a stream. |
| `[C, info] = model.commCoefficients()` | `mp_ls` only: `C = reshape(w, Q, K)`, the `Coefficients` of `comm.DPD('PolynomialType', 'Memory polynomial')` and the `CoefficientMatrix` of `rf.PAmemory`. `info.rf_pamemory` says how to use it there. Other models: error `opendpd:NoMathWorksEquivalent`. |

```matlab
opendpd.export(dpd, "apa-dpd.opendpd.zip");           % where the model was trained (Python SDK)
model = opendpd.load("apa-dpd.opendpd.zip");          % anywhere: plain MATLAB
assert(opendpd.verify(model).passed)                  % this release computes the model as OpenDPD did
u = opendpd.apply(model, xTest);                      % the predistorted PA input, like opendpd.apply(dpd, xTest)
```

**`mp_ls` in an `rf.PAmemory` (RF Toolbox).** The matrix from `commCoefficients()` is the `CoefficientMatrix` of
`rf.PAmemory(Model='Memory polynomial', CoefficientMatrix=C)`. The only difference from `comm.DPD` is the initial delay line:
`rf.PAmemory` fills it with the first input sample, not with zeros. To reproduce an OpenDPD segment (zero history) apply it to
`[zeros(Q-1,1); x]` and drop the first `Q-1` outputs; the delay line then carries across calls, so a stream can be fed in chunks.
Checked on R2026a (RF Toolbox 26.1) against `comm.DPD` on 36 coefficient/signal cases (largest relative difference
4·10⁻¹⁶) and against `opendpd.apply` on 3 (4.5·10⁻⁸, the single-precision interface); registered and recorded in
`docs/performance/matlab-parity-dpd.md` (amendment 2). Not checked: the RF Blockset amplifier block, the other nonlinearity
models of `rf.PAmemory`, other releases.

What `verify` shows and what it does not: a pass means this MATLAB release computes the package's model on the
golden input to within `1e-5` of what OpenDPD's `apply` produced. It does not show that the model is good for your
amplifier, and it does not make a package from an unknown source trustworthy: the golden vector comes from the
same file. Compare `model.SHA256` with the value published by whoever gave you the package.

Reading a package is deliberately narrow. Only the six known file names are accepted (nothing else is extracted, no
path from the archive is used), every file must match the SHA-256 in the manifest, entries are copied out with a hard
size limit, and the arrays are read from the `.npz` files by a strict parser that only ever interprets bytes as float32,
float64, complex64 or complex128 numbers. The `.mat` files are for your own code and are never opened by the toolbox:
`load` and `whos -file` both call `loadobj` for classes on the MATLAB path, so opening a MAT file from an untrusted
source can itself run code. `manifest.json` is measured before it is parsed, because MATLAB's `jsondecode` recurses once
per level of nesting and ends the MATLAB process with a segmentation fault on a text nested tens of thousands of levels deep,
holds several hundred bytes of memory per array element, and needs time quadratic in the digits after the decimal point of one
number (a million digits take half a minute): a manifest that nests more than 8 levels, holds more than 20,000 array elements
and object members, or has a number of more than 64 characters is refused with `opendpd:Package`, and the control characters
in its text (escape sequences, bells, carriage returns) are replaced by `?` before anyone can display it. A manifest that
declares fewer GRU layers than the weights hold is refused. The golden test input is synthetic noise with the training input's amplitude
statistics, never a slice of your data, so a package can be shared without sharing a measurement.

Execution and numerics: `opendpd.apply(model, x)` uses the same semantics as for a job (`auto`, the default, is a stream for
`gru` and `gmp` and `offline_segmented` for the others; `offline_segmented` restarts state every
`Manifest.signal.nperseg` samples and zero pads the last segment; `tres_gru` reads 16 future samples inside a segment). MATLAB computes in double precision; PyTorch uses float32, so outputs agree to
about `1e-7`, which is what the golden test measures. Speed on a development machine (R2026a, Linux, no GPU, one MATLAB
process) is roughly 0.3 us per sample for `mp_ls`, 1 us for `gmp_ls`, 2-5 us for a two-layer `gru` or `tres_gru` of
hidden size 6-64, and 13 us for a `gmp` of 495 terms; it is for evaluating waveforms, not a real-time implementation.
`opendpd.Model` loads its weights from a file, so it is not the class to put in a Simulink MATLAB System block or to
build with MATLAB Coder: use [`opendpd.generateCode`](#standalone-classes-for-matlab-coder-and-simulink) for that.
Not verified: other MATLAB releases or operating systems.

## Standalone classes for MATLAB Coder and Simulink

`opendpd.generateCode` writes a loaded package as a **standalone MATLAB class**: the weights are constants in the source,
the arithmetic is the text of the `opendpd.runtime` kernels, and nothing is read at run time. The class needs no OpenDPD
toolbox, no Python and no file, so it can be used as a Simulink MATLAB System block, built with MATLAB Coder, or given to
a colleague who does not have this toolbox.

| Call | Returns / behavior |
| --- | --- |
| `r = opendpd.generateCode(model, folder, ...)` | Write four text files into `folder` (created if needed) and return `r.Name`, `r.Folder`, `r.Files`, `r.Execution`, `r.Model` and `r.PackageSHA256`. `Name="..."` is the class name (default `OpenDPD<Role><Model>`, for example `OpenDPDDpdGru`); a name that is already a function, class or file on the path is refused so that a generated file cannot shadow another. `Execution="offline_segmented"` (default) or `"streaming_stateful"` / `"streaming"` (`gru` and `gmp`; error `opendpd:NoStreamingVariant` otherwise). `Overwrite=true` replaces files this function wrote earlier and never any other file. The same package, name and execution always give the same bytes. |

The files, for `Name="ApaDpd"`: `ApaDpd.m`, the `matlab.System` class; `ApaDpdStep.m`, the entry point for MATLAB Coder;
`ApaDpdCheck.m`, which runs the class on the package's golden test vector and returns `passed`, `max_abs_error` and
`tolerance_abs` (at most `1e-5`); and `README_ApaDpd.md` with the provenance (package SHA-256, run, evidence type) and the
limits. Every file says in a comment which package it came from.

```matlab
model = opendpd.load("apa-dpd.opendpd.zip");
r = opendpd.generateCode(model, "apa-dpd-class", Name="ApaDpd", Execution="streaming");
addpath(r.Folder)
ApaDpdCheck()                                      % passed = true: the class computes the model as OpenDPD did
dpd = ApaDpd;  u = dpd(chunk);                     % complex single column; the state is kept between calls, reset(dpd) clears it
codegen ApaDpdStep -args {coder.typeof(complex(single(0)), [Inf 1])}      % MATLAB Coder: a MEX function (or a library)
```

In Simulink add a *MATLAB System* block and set its **System object name** to the class name. The block takes a vector
(a frame) or one sample per time step and returns a complex single column; both *Interpreted execution* and *Code
generation* work. `examples/opendpdSimulink.m` builds a DPD-then-PA transmit chain this way and compares it with
`opendpd.apply`.

**Choose the execution to match how the block is fed.** The default of `opendpd.generateCode` stays `offline_segmented`
(`opendpd.apply`'s `auto` does not apply to it: a generated class is fed in whatever frames you choose). `offline_segmented` cuts every call into segments of
`nperseg` samples with a zero state at the start of each, because that is how OpenDPD scored the run: a frame of exactly
`nperseg` samples is one segment, but feeding it *one sample per time step* makes every sample its own segment with a zero
state, which is not the model. For sample-by-sample or frame-by-frame processing of a `gru` or `gmp` use
`Execution="streaming"`; `tres_gru`, `mp_ls` and `gmp_ls` have no streaming variant and need whole frames. A class is
generated for one execution; generate both if you need both.

What was checked, and on what (MATLAB R2026a, Linux, one machine): for the six small packages in `tests/data`, each class
equals `opendpd.apply` to within `1e-12` on waveforms of 1 to hundreds of samples and on any chunking (observed: identical),
passes its own golden check, builds with MATLAB Coder as a MEX function (variable-size input for every class; fixed-size
frames, single samples and double input for the streaming `gru`), reproduces the golden vector from the MEX function, and
runs in a MATLAB System block in both simulation modes on a frame (a DPD then PA chain of streaming `gru` classes, one
sample per time step, equals the MATLAB chain). Not checked: other MATLAB releases and operating
systems, C/C++ libraries and embedded targets, GPU Coder, HDL Coder, fixed-point conversion, and packages larger than the
fixtures. The arithmetic is double precision on single-rounded inputs, like the MATLAB runtime: this is not a fixed-point
or HDL-ready design, and it is not a statement about real-time speed.

**Safety.** The generated files are code that you will run. The generator puts only numbers it formatted and short,
character-restricted provenance text from the package into them, never anything else from the manifest, and refuses
a package with a weight that is not finite or with more than 250 000 numbers (use `opendpd.apply` for those). A package
from an unknown source is still a download from an unknown source: compare `model.SHA256` with the value you were given
before you generate code from it.

## Fixed-point deployment packages: check an implementation bit for bit

`opendpd deploy RUN_ID --workspace WORKSPACE --out deploy.zip` (or the Studio's Deployment panel) writes a `fixed-point-v1`
package for a one-layer `gru` run: quantised integer weights, six golden vectors (inputs, outputs and the state after every
sample) and a C99 reference that was replayed against them. `opendpd.load` reads it as an `opendpd.FixedModel`, which executes
the specification's GRU (`docs/protocols/fixed-point-v1.md`) in plain MATLAB. The integers are held exactly in double
precision, so there is no Python, no compiler and no Fixed-Point Designer in the loop. Its purpose is to be a second,
independent implementation to check against, and a source of expected values for your own implementation (HLS, RTL, firmware).

| Call | Returns / behavior |
| --- | --- |
| `model = opendpd.load(file)` | An `opendpd.FixedModel`. Properties: `Manifest` (specification, run, golden index, the package's own verification and report), `Source`, `SHA256`. |
| `report = opendpd.verify(model)` | Replay the six golden vectors and compare every output sample and every state step. `report.status` is `"bit_exact"` or `"mismatch"`; `passed`, `cases_checked`, `samples_checked`; for a mismatch `mismatch_case`, `mismatch_sample` (1-based) and `mismatch_signal` (`"h"`, the state, is compared before `"y"` at the same sample, because the output is computed from it); `package_c99_status` is the verdict the package recorded for its own C99 reference. |
| `[yq, state, trace] = model.runInteger(xq, ...)` | Integers in, integers out. `xq` is N-by-2 in the input format (larger values saturate, as in the Python reference; the C99 reference expects inputs already in range); `yq` is an integer class wide enough for the output format (`int16` for 16 bits); `state` is the final state and `trace` the state after every sample. `State=` starts from a given state, `ResetAt=` lists 1-based samples before which the state is zeroed. |
| `[y, info] = opendpd.apply(model, x)` | A waveform through the integer model: the input is rounded to single, multiplied by `2^frac` of the input format, rounded half away from zero and saturated; the output integers are divided by `2^frac` of the output format. The state starts at zero. The streaming reference is the only execution a fixed-point model has (`Execution="offline_segmented"` is refused, `ChunkSamples` does not change the result). |

```matlab
model = opendpd.load("deploy.zip");
report = opendpd.verify(model)                      % status "bit_exact": this MATLAB release computes the package's integers
[yq, state, trace] = model.runInteger(xq);          % expected outputs and states for your own implementation
y = opendpd.apply(model, xTest);                    % float in, float out: what the quantised model does to a waveform
```

What a pass shows and what it does not: this MATLAB release reproduces, bit for bit, every output and state of the six golden
vectors that the package carries and that Python computed, and `package_c99_status` says that the C99 reference did too. It
does not show that the specification is right, that the quantised model is good for your amplifier (the package's report
lists the quality loss on the test split), or that a hardware implementation is correct. The golden vectors are part of the
package, so a package that carries a few trivial ones passes trivially: `report.samples_checked` says how much was replayed, and
`runInteger` gives you the expected values for stimulus of your own. A package from an unknown source is
read like a model package: only the known file names (`manifest.json`, `spec.json`, `weights.json`, `README.md`, three C
sources under `c/` and five files for each of the six golden cases the specification names), every file hashed against the
manifest, the manifest listing exactly the files that are in the archive and the hashes it gives the golden vectors being the
hashes of their files, a hard size limit per entry that depends on what the file is, no path from the archive used, and the C
sources checked against their hashes but never compiled or run by the toolbox. The JSON files are measured before they are
parsed, because `jsondecode` ends the MATLAB process with a segmentation fault on a text nested tens of thousands of levels deep,
needs several hundred bytes of memory per array element and takes quadratic time on a long number: a file that nests more than
8 levels, holds more array elements and object members than the hidden size and the table limit allow, or has a number of more
than 64 characters, is refused with `opendpd:Package` before it is parsed. The
manifest is checked member by member (only the members the format defines, each of the type the format defines, so a logical,
a one-character string or an array of character codes cannot stand in for a number or a name) and the control characters in
its text (escape sequences, bells, carriage returns) are replaced by `?` before anyone can display it. The same measuring and
text cleaning protect `opendpd.load` of a model package.

What the toolbox accepts in a `fixed-point-v1` package (the limits are far above what OpenDPD writes: 6 to 24 hidden units,
tables of 4096 and 2048 entries, about 72 thousand golden samples):

| Limit | Value |
| --- | --- |
| Hidden units | 512 (the JSON of the recurrent matrix alone then needs 0.3 GB to parse) |
| Entries of one lookup table | 65,536 |
| Golden samples in all six cases | 2,097,152 (replaying the largest package the limits allow takes 20 to 40 s, 12 to 150 microseconds per sample depending on the hidden size) |
| Size of `manifest.json`, `spec.json`, `weights.json`, a `meta.json` | 4 MB, 1 MB, 32 MB, 1 MB |
| Size of one `h_trace.i16` (2 bytes per hidden unit and sample), of one C source | 160 MB, 32 MB |
| Nesting of any JSON file | 8 levels |
| Length of a number or word (`true`, `null`) in any JSON file | 64 characters (OpenDPD writes at most 21) |

Every format is taken from the package, never assumed, and the toolbox refuses what it cannot compute exactly: words wider
than 16 bits (inputs, state, outputs, weights, table values), a pre-activation wider than 32 bits, an accumulator wider than
53 bits (what double precision holds), weights that are not whole numbers in their word, tables of the wrong length, a rule
text that differs from the specification's, and any package for which a sum, product or shift could leave the range below
2^53. It also refuses formats that need a shift of more than 62 places or a value of 2^63 or more: the Python and C99
references hold integers in 64 bits (numpy raises for a right shift of 63 places or more, C leaves it undefined, and a left
shift that reaches 2^63 wraps in numpy and is undefined in C), so for such a format there is no reference to agree with. An
accumulator that reaches its declared width raises `opendpd:FixedOverflow`, as the Python reference does.

`opendpd.generateCode` does not accept a `FixedModel` (error `opendpd:CodegenFixedPoint`): the package already carries a
generated C99 reference, and a MATLAB fixed-point or HDL design is not provided.

What was checked (MATLAB R2026a, Linux, one machine): two real packages written by `opendpd deploy`'s code path, one with the
default specification and one in which every format differs (14-bit input, 14-bit state with 13 fractional bits, 14-bit output with 11, 12-bit weights, a 28-bit
pre-activation, a 40-bit accumulator, coarser tables), both with a C99 verdict of `bit_exact`, reproduce all six golden vectors
(5,582 samples per package, outputs and states); a production-size package (24 hidden units, 72,448 golden samples) verifies in
1.3 s (about 18 us per sample); the kernel equals an independent scalar `int64` implementation of the specification on 24
random sets of formats and weights; the kernel builds with MATLAB Coder and the MEX function reproduces the golden vectors of both packages.
Seeded faults in the arithmetic, the reader and the entry points were each caught by at least one test (see the 2.4.0 release
notes for the count). Not checked: other MATLAB releases and operating systems, a `fi` or HDL Coder implementation (none is provided),
packages whose weights come from a run that was trained longer than the fixtures' one epoch, and any hardware.

## Measured captures: `opendpd.lab`

`opendpd.lab.Session` supervises a measurement made by **your** instrument code. RF stays off until a named person arms
the session, every limit is checked before anything is sent, and every abnormal path - an error in your functions, a
timeout, a lost link, a capture that is empty or not finite, Ctrl+C, a failed RF-off - switches RF off and leaves the
session *tripped*, which cannot be armed again. It follows OpenDPD's Python interlock (`opendpd/instruments/safety.py`,
`docs/architecture/instruments.md`); the instrument adapter is a pair of function handles, so the code your laboratory
already has (VISA, a vendor driver, a remote laboratory) is used as it is. No driver ships with the toolbox.

| Call | Returns / behavior |
| --- | --- |
| `lab = opendpd.lab.Session(MeasureFcn=@f, RFOffFcn=@g, Operator="Name", ...)` | A disarmed session. `f(u, fs)` plays the complex baseband signal `u` (digital full scale 1.0) at sample rate `fs` and returns the captured complex vector or an N-by-2 `[I Q]`; it is called as `f(u)` when `measure` gets no `SampleRate`. `g()` switches the output off: required, idempotent, no default. Optional: `HeartbeatFcn` (returns when the link is alive, errors otherwise), `PowerCalibration(u)` (the dBm that playing `u` produces, one finite number; for a safety ceiling give peak power), `MaxPeak=1`, `MaxOutputPower_dBm` (none), `Timeout=30` seconds, `RFOffAfterMeasure=true`, `Name`, `Description`. |
| `lab = opendpd.lab.Session(Instrument=opendpd.lab.MockInstrument())` | A dry-run session around a fixed synthetic PA. It emits nothing, arms with a name alone, and records `mock: true` everywhere. For learning the procedure and testing your scripts; what it returns is never evidence about an amplifier. The class is sealed, so a subclass that drives hardware cannot pass as the mock. |
| `arm(lab)`, `arm(lab, "Name")` | A named person arms the session (an empty name is refused). A session built from functions also needs the environment variable `OPENDPD_ALLOW_RF_OUTPUT=1`, which only an approved laboratory session sets: this toolbox, its tests and automated tooling never set it, and its tests do not run when it is set. |
| `y = measure(lab, u, SampleRate=fs, RequestedPower_dBm=p)` | Refuses unless armed, and before anything is sent refuses a signal that is empty, not finite, not a vector or real N-by-2, whose peak exceeds `MaxPeak`, or whose power exceeds `MaxOutputPower_dBm` (the larger of the calibration and `RequestedPower_dBm`). Then calls your `MeasureFcn` and returns the capture as a complex column. Stricter than the Python interlock: with a power ceiling set and no way to know the power, it refuses. RF is switched off after the measurement unless `RFOffAfterMeasure=false`. |
| `disarm(lab)`, `abort(lab, reason)` | RF off. `abort` also trips the session; `disarm` does not clear a trip. Deleting a session that is still armed switches RF off. |
| `r = record(lab)`, `record(lab, Compact=true)`, `saveRecord(lab, file)` | The record: operator, limits, the SHA-256 of every played and captured signal (float32 interleaved I/Q, the hash Python session records use), the log of every state change, whether the instrument was a mock. `Compact=true` fits a dataset's 2000-character notes (free text is cut: operator at 100 characters, trip reason at 200) and carries the SHA-256 of the complete record, which `saveRecord` writes as JSON and returns `file` and `sha256` for. |

```matlab
lab = opendpd.lab.Session(MeasureFcn=@myMeasure, RFOffFcn=@myRFOff, Operator="Your Name", ...
    MaxPeak=0.9, MaxOutputPower_dBm=30, PowerCalibration=@myPeakPower_dBm, Timeout=60);
% The next line needs OPENDPD_ALLOW_RF_OUTPUT=1, which you set only in an approved laboratory session.
arm(lab);
y = measure(lab, u, SampleRate=fs);                % limits first, then myMeasure(u, fs); RF off afterwards
disarm(lab);
ds = opendpd.importIQ(p, u, y, SampleRate=fs, Bandwidth=bw, SegmentSamples=2048, Origin="measured", ...
    Source=record(lab, Compact=true));              % the dataset keeps who armed the session and what was played
saveRecord(lab, "session-1.json");                 % the complete record, next to your data
```

**What MATLAB cannot do.** It cannot interrupt a running function, so `Timeout` is checked when `MeasureFcn` returns,
and the heartbeat is checked before and after a measurement, not during it. Give your instrument calls their own time
limits (for example the `Timeout` of a `visadev`) so that a hung instrument returns by itself. Ctrl+C trips the session
through an `onCleanup` guard that MATLAB documents; that path was not automated in tests (`matlab -batch` did not react
to SIGINT, so the cleanup could not be exercised). If `RFOffFcn` itself fails the session warns (`opendpd:lab:RFOffFailed`), is tripped and says that the output may
still be on: switch it off at the instrument.

**What this is not.** A session is a safety wrapper and a record, not a calibration: it does not align delay or gain,
does not know your attenuators, and does not establish the amplifier's real output power unless your `PowerCalibration`
does. It has been exercised only on the mock, with injected faults; no instrument chain has been tested with it, so the
supervised trial that `docs/protocols/measured-dpd.md` requires is still to be done on a real bench.

### Package resource limits

`opendpd.load` refuses model packages with a segment or golden-vector length above
1,048,576 samples. `opendpd export-model` enforces the same limits before producing
a package. The default golden has at most 8192 samples. These limits bound
package-controlled padding and verification work; user-supplied waveform length
is a separate input. NPZ array names contain at most 63 ASCII identifier characters.

When cancelling `opendpd.fit`, the process transport allows 150 seconds for Python
to cancel the run, settle it and stop an SDK-owned service before forcing an exit.
An existing Studio service remains owned by its original launcher.
