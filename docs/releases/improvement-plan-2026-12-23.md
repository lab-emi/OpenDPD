# OpenDPD 下一步改进与修复计划（2026-12-23）

本报告基于对 OpenDPD 2.4.3（提交 `d64dd7e`）的实际试用：Studio 全部页面、`opendpd` 全部子命令、旧版 `opendpd-cli`、Python API、SDK，以及在 Python 3.12 和 3.15 上各跑一遍测试套件（不含 19 个只在每周任务里运行的 `extended` 用例）。每个目标都写明现状证据、验收标准和任务。仓库代码没有改动，文中标“已验证”的修复只在私有副本里试过：复现步骤和相关测试通过，但没有在打补丁后重跑整个测试套件。

测试机：Apple M6（12 核，32 GB），macOS 27.3，PyTorch 2.16.0。测试期间机器上还有别的编译任务，所以性能数字取多次交错测量的最小值，应当作量级参考。

## <a id="status"></a>0. 执行状态（2026-12-23 更新）

本计划中能在这台 Mac 上完成的工作都已完成。改动放在三个分支里，各开一个 PR：

| 分支 | 内容 | 合并前还需要 |
|---|---|---|
| `improvement/2026-12` | PR 1–9、11–16 | GitHub 上的 CI 结果；管理员同步修改必需检查 |
| `improvement/2026-12-protected` | PR 2b，以及 `docs/protocols/simulation-chain.md` 中的新文件路径 | 科学评审批准（`science-review-approved`） |
| `improvement/2026-12-web-image` | PR 10 | 在真实的 CUDA 机器上构建并验证 |

面向用户的变化见[版本说明草稿](unreleased.md)，设备与性能见[Apple 芯片](../performance/apple-silicon.md)。上面两段和第 1 节起的内容是动手之前写的原计划，没有改动，其中的“现状”指改动之前。

### 各目标的完成情况

| 目标 | 状态 | 依据 |
|---|---|---|
| G1 | 完成 | 19 个可训练模型在 CPU 和 MPS 上结果一致，最小二乘和 ILC 模型在 MPS 任务中也能运行；SDK 和 MATLINK 能启动。macOS 完整测试只剩 2 个失败，由 PR 2b 修复 |
| G2 | 完成 | 见下表。测试覆盖的形状上，输出和梯度与双精度参考的误差 ≤ 2e-6（审查时在别的形状上量到个别梯度误差最大 6e-6）；同种子训练一个 epoch，验证 NMSE 与 CPU 相差不到 0.001 dB。带阈值的 Delta 模型例外：某个变化是否超过阈值对舍入很敏感，`tres_deltagru`（`thx=0.01, thh=0.05`，stride 4）相差 0.015 dB |
| G3 | 完成，待 CI 确认 | 本机上 3.12 和 3.15 跑完整测试，3.11 加最低版本组合跑 CI 选定的测试；`tests/golden/` 未改 |
| G4 | 完成 | 4.1–4.15 各有先失败后通过的回归测试；结果页显示输出功率变化，超过 0.5 dB 的下降会提示可能含功率回退。参考增益的定义没有改，留给科学评审 |
| G5 | 完成 | 取消在两个批次之间生效；服务收到 Ctrl+C 后约 1–2 s 退出。因关闭终端或 kill 而中断的运行，在 Studio 下次启动时记为“已中断”，数据库和 `run.json` 一致。计划可以继续 |
| G6 | 完成 | 走查了 358 条命令，没有堆栈；界面各条见版本说明 |
| G7 | 代码完成，标准未达到 | “每周 CI 连续 4 周通过”要等 GitHub 上实际运行；自动开 issue 等只能在 GitHub 上运行的步骤没有实测 |

### 第 4.3 节的指标

| 训练一个 epoch 的训练部分（批大小 16） | 相对 2.4.3 的 MPS（目标 ≥ 10×） | 相对 CPU（目标 ≥ 3×） |
|---|---:|---:|
| PA `tres_gru` | 43× | 8× |
| DPD `tres_gru` | 54× | 12× |
| DPD `tres_deltagru` | 59× | 20× |

15 段的分段推理：`tres_gru` 9×，`gru` 11×，两种 Delta GRU 约 40×，`tcn` 6×，`lstm` 12×（目标 ≥ 5×）。`lstm` 用 PyTorch 自带的核时只有 2×，所以不求梯度时改用新的融合核 `backbones/metal_lstm.py`；训练仍用 PyTorch 的核。

### 与原计划不同的地方

- **PR 17 建议推迟。** 把适配模块的修复移回冻结文件会改变 Arena 的训练指纹，官方的 23 行成绩要全部重新训练（每个组合 240 个 epoch，CUDA），还要科学评审；换来的只是少一个适配模块。建议等下一次修订 Arena 协议时一起做。在那之前，`gmp` 会明确拒绝不起作用的 `--K` 和 `--gmp_memory_length`。
- **2.4 的权重梯度**：隐藏单元不超过 32 时在核内累加；更大时改为存下中间量再做一次矩阵乘，否则反向传播会慢约 6 倍。
- **单次 GPU 派发限制在约 30 ms（M6）**，原计划没有这一条。很长的序列会自动拆分。
- **绘图目录**也按 PA 和量化标签分开，和 4.7 是同一个问题。
- **MPS 的测试证据记在服务层**，不在 `registry.py` 里，因为那个文件被 Arena 冻结。

### 合并后的独立审查

七个代理分别按计划条目、旧数据、功能组合、设备、浏览器走查和文档检查了合并结果。它们发现的问题都已修复，或列在下面。其中几条是原计划没有发现的老问题：

- 两个运行用了同一个幂等键（例如导入同事的实验包）时，Studio 无法启动。
- `opendpd run` 因关闭终端或被 kill 而结束时，会永远显示“运行中”，Studio 里也看不到它。
- `--plot` 会让同一个种子训练出不同的 PA 模型。
- 教程笔记本会覆盖随包提供的 `MyCustomPA` 数据集。

排行榜复算的容差是 1e-6 dB，在 GPU 上训练的提交换一种设备复算时可能超出几个 1e-6 dB。[验收阈值](../protocols/acceptance-thresholds.md)对 CPU 复评允许 1e-5 dB，两处不一致。容差属于科学判据，我没有改，只让提示说明原因。

### 仍需要人来做的事

1. 等 GitHub 上的 CI 结果。先合并 `improvement/2026-12`，再合并另外两个分支。
2. 管理员按[模板](https://github.com/lab-emi/OpenDPD/blob/main/deployment/dependency-status-ruleset.json)修改必需检查，否则合并会一直等待已删除的 “Tests (Python 3.10)”。
3. 批准 PR 2b 的科学评审，并决定排行榜复算的容差是否要对 GPU 训练的提交放宽。
4. 在 CUDA 机器上验证 PR 10。
5. 至少再用一台 M1 或 M2 跑 `python scripts/benchmark_devices.py` 和 `pytest tests/unit/test_metal_rnn.py`。目前只在一台 M6 上测过。

## 1. 结论

1. **Mac 上的默认路径目前走不通。** SDK 和 MATLINK 无法启动服务；在 Studio 里用预选的 MPS 设备运行 ILC 或最小二乘模型必定失败。两处都是几行代码的修复，已验证。
2. **MPS 训练现在比 CPU 还慢，原因已找到，可以提速一个数量级。** PyTorch 2.16 没有 GRU 的 Metal 实现，默认模型每个时间步都要单独派发一批小算子。我写了融合 Metal 核的原型：默认 PA 训练一个 epoch 从 51.8 s 降到 1.9 s（CPU 为 10.8 s），损失和 NMSE 与现有实现一致。
3. **升级到最新版可行，但不能只改版本号。** PyTorch 2.16.0 在 macOS CPU 上有两个上游回归，Python 3.14 起 `pathlib` 的行为变化会让一处错误处理失效。建议支持 Python 3.11–3.15，放弃 3.10。
4. **有几处会让人得出错误结论，应与 P0 同批处理。** 例如 `--step plot` 漏传 Delta 阈值，在一次实测中把 2.07 dB 的 ACLR 劣化显示成了 2.01 dB 的改善。
5. **CI 已经在报警。** 每周任务从 9 月 14 日起连续失败 15 周，日志里早就有上面的 macOS 启动故障。PyTorch 2.16.0 发布后，常规 PR 检查在 Python 3.11–3.13 上也开始失败。
6. **改代码有一条硬约束。** Arena 协议冻结了 47 个源文件，包括大部分骨干模型；改动任何一个，官方成绩就无法载入。所以本计划把设备修复和加速放进一个独立的[适配模块](#frozen)，这个做法已验证。

## 2. 目标一览

| 目标 | 现状（实测） | 完成标准 | 优先级 |
|---|---|---|---|
| [G1 Mac 默认路径可用](#g1) | SDK 启动 100% 失败；4 个模型在 MPS 上失败；LSTM 在 CPU 上失败 | 默认设置下全部 24 个注册模型能训练、评估、应用；macOS 上完整测试 0 失败 | P0 |
| [G2 MPS 训练与推理提速](#g2) | 默认 PA 训练：MPS 用时是 CPU 的 4.8 倍 | 默认 PA、DPD 训练比现有 MPS 快 ≥ 10 倍，比同机 CPU 快 ≥ 3 倍，精度不变 | P0 设备选择，P1 融合核 |
| [G3 支持最新 Python、PyTorch 和依赖](#g3) | 能装能跑；3.15 多 8 个失败，根因 2 个；3.10 已停止维护 | CI 覆盖 3.11–3.15 和最低版本组合，全部通过 | P1 |
| [G4 结果可信](#g4) | 阈值漏传、图与模型不对应、排行榜可被篡改等 | 每一项都有先失败后通过的回归测试 | P0/P1 |
| [G5 运行可控、可恢复](#g5) | 取消要等到 epoch 结束，Ctrl+C 可能停不下来 | 取消 ≤ 5 s 生效且保留最佳权重；服务 ≤ 10 s 退出 | P1 |
| [G6 界面、命令行和 API 好用](#g6) | 参数被忽略、原始堆栈、没有预计耗时 | 用户输入错误一律给出一行可操作的提示 | P2 |
| [G7 CI 能发现这些问题](#g7) | 每周任务连续失败 15 周；PR 检查受 2.16.0 影响变红；没有 MPS 测试 | 每周 CI 连续 4 周绿；macOS 任务包含 SDK 和 MPS | P0 修红，P1 扩展 |

### <a id="frozen"></a>改代码前要知道的约束：Arena 冻结了一批源文件

`opendpd/core/arena.py:27-52` 把 47 个源文件的内容哈希写进 Arena 协议。改动其中任何一个，哪怕只加一行注释，23 行官方成绩都会全部无法载入（`Bundled Arena results belong to a different protocol`），排行榜接口返回 500。我和另一个代理抽查了其中 14 个，都是如此。名单里包括本计划最想改的几个：`models.py`、`backbones/` 下的 GMP、GRU、LSTM、TCN 和 Delta GRU、`opendpd/core/polynomial.py`、`opendpd/core/registry.py`、`opendpd/core/backbone_builders.py`、`datasets/demodulator.py`。

因此本计划这样安排：

- **修复和加速都放在名单之外。** 新增一个设备适配模块（例如 `opendpd/runtime/device_adapters.py`），在模型建好并移到设备后，按“模型 × 设备”替换前向函数。`steps/` 下的 `train_pa.py`、`train_dpd.py`、`run_dpd.py`、`plot.py` 和 `opendpd/services/evaluation.py` 各改一行来调用它。已验证：1.2–1.5 和融合核都能这样接入，CPU 与 MPS 的指标一致，官方成绩正常载入，Arena 测试全部通过。`opendpd/services/inference.py`（应用 DPD 时使用）也需要接入，这一处还没有测试。
- **必须改名单内文件的事项集中到一次协议修订**（见 PR 17），先证明数值不变，再重新绑定官方成绩，并经过科学评审。`benchmark/focus_arena_reference.py` 是不重新训练就重新绑定的先例，但它需要原始实验目录，仓库里没有。

## <a id="g1"></a>3. G1：Mac 上默认路径可用（P0）

**验收标准**

- 在 Apple 芯片 Mac 上，`open_project()`、`fit()` 和 MATLINK 能自行启动服务。
- 24 个注册模型在 `cpu` 和 `mps` 上各完成一次“训练 → 评估 → 应用”；不支持的组合在提交前就被拒绝，并说明原因。
- `pytest` 在 macOS 上 0 失败、0 错误。基线：4008 通过、20 失败、73 错误（Python 3.12）。

| # | 问题 | 位置 | 修复 | 状态 |
|---|---|---|---|---|
| 1.1 | SDK 和 MATLINK 无法启动服务；MATLAB 工具箱走同一段代码，应当同样失败，但我没有在 MATLAB 里实测。macOS 不允许读取 `SO_ACCEPTCONN`，抛出 `OSError 42`。每周 CI 的 macOS 任务共 93 个失败和错误，其中 86 个由它引起 | `opendpd/studio/launcher.py:299` | 捕获 `OSError`，此时信任调用方已监听的套接字 | 已验证：四个受影响的测试文件共 92 个用例全部通过 |
| 1.2 | 最小二乘和 ILC 模型（`mp_ls`、`gmp_ls`、`ilc_dpd`）在 MPS 上报 `Undefined type Double`。Studio 对 DPD 任务预选 MPS，所以默认操作就会失败 | `opendpd/core/polynomial.py:201`（冻结） | 在[适配模块](#frozen)里先把输入移到 CPU 再调用原函数 | 已验证：`mp_ls`、`gmp_ls` 的 PA 指标与 CPU 完全相同，`mp_ls`、`ilc_dpd` 的 DPD 指标相差小于 1e-6 dB |
| 1.3 | 梯度训练的 `gmp` 在 MPS 上失败，因为把 float32 零填充和 complex64 拼接 | `backbones/gmp.py:26-27`（冻结） | 在适配模块里换成零填充带 `dtype=x.dtype` 的前向函数 | 已验证：训练一轮，MPS 与 CPU 的 NMSE 相差小于 1e-7 dB |
| 1.4 | `lstm`、`vdlstm` 和用户上传的 LSTM 骨干在 CPU 上、批大小为 1 且不求梯度时失败：`could not create a primitive`。APA 数据集的验证集只有一段，所以必然触发。这是 PyTorch 2.16.0 的回归，2.13–2.15 正常 | 上游 [pytorch#210121](https://github.com/pytorch/pytorch/issues/210121) | 在适配模块里，对 `nn.LSTM` 的 CPU 推理临时关闭 oneDNN，注明上游 issue，修复发布后删除 | 已验证：两个模型都能完成训练和评估，每周任务里因此失败的那个测试也通过 |
| 1.5 | `tcn` 在 CPU 上处理长度 ≥ 32,770 的序列时失败，同样只在 2.16.0 出现，是否失败还取决于隐藏宽度（8、12、16、20、24、32 失败，15、27 正常）。训练和评估的分段最长 19,662，不受影响；但 `run_dpd` 和 `--step plot` 把整个测试集当作一条序列，用 DPA_160MHz（98,304 点）时必定失败 | 上游 oneDNN：卷积核对过长的输出生成了非法的立即数。修复已合入 oneDNN 的 [3.14](https://github.com/uxlfoundation/oneDNN/pull/6883) 和 [3.15](https://github.com/uxlfoundation/oneDNN/pull/6884) 分支，PyTorch 尚未发布 | 与 1.4 用同一个开关，上游发布后删除 | 已验证：`run_dpd` 和 `plot` 都恢复正常 |
| 1.6 | 隐藏宽度为 3 或 4 时，MPS 训练会**永久卡住**，没有报错。`2×N @ N×4` 和 `2×N @ N×3` 在 N = 3200 时卡在苹果的矩阵乘里，N = 2048 正常，宽度 5 也正常；而默认批次恰好是 16×200 = 3200 | 苹果 MPSNDArray，2.13 也有 | 在导入 torch 前设 `PYTORCH_MPS_PREFER_METAL=1`；`opendpd doctor` 增加带超时的 MPS 自检 | 绕过方法已验证 |
| 1.7 | 在 MPS 上训练的模型，换到没有该加速器的机器后，`evaluate`、`export-model`、`deploy`、SDK 的 `apply_waveform` 都失败；命令行的 `apply`、`stream`、`export` 正常。CUDA 走同一段代码，未实测 | `opendpd/services/evaluation.py:186,284`、`project.py:186-203` | 载入已训练模型时固定用 CPU；`evaluate` 缺少设备时改用 CPU，并在结果中写明 | 已验证：NMSE 和输出哈希不变 |

**设备默认值**（与 G2 一起决定）：New Experiment 固定按 `cuda → mps → cpu` 选择（`frontend/src/pages/NewExperimentPage.tsx:191`），批量实验默认 `cpu`，旧版 CLI 默认 `cuda`。应改为由后端按“模型 × 设备”的实测记录给出推荐，三个入口共用；记录放在服务层，不要放进冻结的 `registry.py`。在融合核合入之前，GRU 和 Delta GRU 类模型在 Mac 上应默认使用 CPU；`lstm` 和 `tcn` 在 MPS 上本来就更快。

## <a id="g2"></a>4. G2：Apple 芯片上的训练与推理提速

### 4.1 根因

PyTorch 2.16 为 LSTM 提供了整段序列一次派发的 Metal 核（[RnnOps.mm](https://raw.githubusercontent.com/pytorch/pytorch/v2.16.0/aten/src/ATen/native/mps/operations/RnnOps.mm)），但没有 GRU 版本。同样是 B=16、T=200 的一次前向加反向：

- `nn.LSTM`：4,982 个 aten 事件，核心是一次 `_lstm_mps`。
- `nn.GRU`：19,431 个 aten 事件，逐时间步派发。

时间几乎不随批大小变化（B=16 为 35 ms，B=1024 为 42 ms），说明瓶颈是派发开销，不是计算量。`tres_gru`（默认的 PA 和 DPD 模型）、`gru`、`dgru`、`qgru`、`qgru_amp1` 用的是 `nn.GRU`；`tres_deltagru`（Python API 默认的 DPD 模型）用 Python 循环，有同样的问题。仓库已经为 CUDA 解决过同一个问题（`backbones/triton_deltagru.py`），Mac 上缺的是对应的 Metal 后端。

### 4.2 基线与原型实测

原型用公开接口 [`torch.mps.compile_shader`](https://docs.pytorch.org/docs/main/mps.html) 编写：每条序列一个 threadgroup，每个隐藏单元一个线程，在核内沿时间循环；反向传播也是一次派发。

**训练，每步毫秒数**（T=200，`net_train` 真实路径，越小越好）

| 模型 | 批大小 | CPU | MPS 现状 | MPS 融合核 | 融合核 + 数据常驻 GPU |
|---|---:|---:|---:|---:|---:|
| PA `tres_gru`（默认） | 16 | 9.3 | 35.3 | 1.5 | 0.9 |
| | 256 | 34.7 | 35.5 | 4.7 | 3.8 |
| | 1024 | 105.8 | 41.6 | 14.7 | 14.1 |
| DPD `tres_gru` + 冻结 PA（Studio 和旧版 CLI 默认） | 16 | 24.1 | 87.4 | 2.9 | — |
| | 256 | 84.0 | 87.6 | 6.6 | — |
| DPD `tres_deltagru` + 冻结 PA（Python API 默认） | 16 | 28.9 | 83.6 | 2.2 | — |
| | 256 | 76.2 | 88.3 | 6.3 | — |
| `lstm`（已有原生核） | 16 | 8.1 | 2.3 | — | — |
| `tcn` | 16 | 2.2 | 1.7 | — | — |

**一个真实 epoch**（DPA_200MHz，批大小 16，相同种子和帧顺序）

| | CPU | MPS 现状 | MPS 融合核 | 训练损失 | 验证 NMSE |
|---|---:|---:|---:|---|---|
| PA `tres_gru`，stride 1，1428 步 | 10.8 s | 51.8 s | **1.9 s** | 三者前 8 位有效数字相同 | 均为 −31.1486 dB |
| DPD `tres_deltagru`，stride 4，357 步 | 9.9 s | 27.8 s | **0.6 s** | 三者前 7 位有效数字相同 | 均为 −5.8210 dB |

每项取多次测量的最小值。CPU 的结果对其他任务的占用很敏感：机器较忙时，同一个 PA epoch 测到过 20.1 s。

**完整的默认训练**：用未改动的 `main.py` 加原型核，跑完默认 PA 的 150 个 epoch（含每轮评估）用时 489 s，最佳模型的测试 NMSE 为 −35.46 dB；接着训练 `tres_deltagru` DPD 20 个 epoch 用时 55 s。按上表的单 epoch 时间外推，只算训练部分，CPU 约需 27 分钟，MPS 现状约需 130 分钟。这两个数字是外推，没有完整跑过。

**推理：对 1,048,576 个样本应用 DPD**（分段 2560，每批 64 段，含数据传输）

| 模型 | CPU（现状） | MPS 现状 | MPS 融合核 | 与 CPU 的最大差 |
|---|---:|---:|---:|---:|
| `tres_gru` | 0.296 s | 0.959 s | 0.018 s | 1.8e-7 |
| `tres_deltagru` | 0.886 s | 2.085 s | 0.018 s | 3.1e-6 |
| `gru` | 0.297 s | 1.376 s | 0.016 s | 8.9e-8 |
| `tcn` | 0.087 s | 0.025 s | — | 6.0e-8 |

**数值正确性**：以 CPU float64 为参考，输出和全部梯度的最大相对误差，GRU 融合核 ≤ 5.6e-7，Delta GRU 融合核 ≤ 9.2e-7（含非零阈值）；现有 CPU float32 实现分别为 2.0e-6 和 6.7e-6。Python 3.12 和 3.15 上结果一致。

### 4.3 验收标准

- 默认 PA 训练，以及 `tres_gru` 和 `tres_deltagru` 两种 DPD 训练：每 epoch 比现有 MPS 实现快 ≥ 10 倍，比同机 CPU 快 ≥ 3 倍（批大小 16）。
- 分段推理：15 段以上时比同机 CPU 快 ≥ 5 倍。
- 输出和梯度相对 CPU float64 的误差 ≤ 2e-6；同种子一个 epoch 的验证 NMSE 与 CPU 相差 ≤ 0.001 dB。
- 不满足条件的输入（多层、双向、autocast、量化训练）自动走原路径，结果不变。
- 支持矩阵中的 MPS 从 unverified 改为 verified，并附测试链接。

### 4.4 任务

| # | 任务 | 说明 |
|---|---|---|
| 2.1 | 立即止损 | GRU 和 Delta GRU 类模型在 Mac 上默认用 CPU；工作进程和旧版 CLI 设 `PYTORCH_MPS_PREFER_METAL=1`。在一组单独的测量中，这一项使现有 `tres_gru` 从 32 ms 降到 21 ms，同时避开 1.6 的卡死 |
| 2.2 | 融合 GRU 核 | 新增 `backbones/metal_gru.py`，由[适配模块](#frozen)接入 `tres_gru`、`gru`、`dgru` 以及未量化的 `qgru`、`qgru_amp1`，不改动这些骨干文件。启用条件照搬 `can_use_triton_deltagru`，提供 `OPENDPD_DISABLE_METAL_RNN=1` 开关 |
| 2.3 | 融合 Delta GRU 核 | 新增 `backbones/metal_deltagru.py`，供 `tres_deltagru`、`deltagru` 使用（原型只测过前者），接口与 `triton_deltagru()` 相同，含稀疏统计。推导要点：Delta GRU 等价于“带保持输入的 GRU”，门控使用 `W·x̂ + U·ĥ`，只有超过阈值时才更新 `x̂`、`ĥ` 并传递梯度 |
| 2.4 | 权重梯度在核内累加 | 原型用 MPS 矩阵乘累加，会受 1.6 影响；而打开 `PREFER_METAL` 后，B=256 从 3.5 ms 变慢到 8.5 ms（另一组单独的测量）。核内累加可同时解决这两点 |
| 2.5 | 训练数据常驻 GPU | 上面的真实 PA epoch 从 1.9 s 再降到 1.4 s。必须保持 `DataLoader` 的随机数消耗顺序：先抽一次 base seed，再生成排列。原型漏掉这一步时，帧顺序改变，损失从 0.00716 变成 0.00732 |
| 2.6 | 评估和应用使用所选设备 | `opendpd/services/inference.py` 的 `_offline` 目前只用 CPU。改为接受设备参数，并记录实际使用的设备 |
| 2.7 | 其余循环模型 | `pgjanet`、`dvrjanet`、`deltajanet`、`bojanet`、`apnrru` 在 Mac 上推荐 CPU，按使用量再决定是否写核 |
| 2.8 | 性能回归测试 | 在 `scripts/` 下新增基准脚本（不放进受保护的 `benchmark/`），记录机器、负载和版本。CI 只检查派发次数和数值误差，不检查绝对耗时 |

### 4.5 试过但不建议做的

| 方案 | 实测结果 |
|---|---|
| `fused=True` 的 AdamW | 看不出稳定收益，且损失在第 6 位有效数字上改变 |
| `non_blocking=True` | CPU → MPS 传输后立即改写源数据，30 次全部损坏；MPS → CPU 后立即读取，30 次中 8 次读错。**MPS 上禁止使用** |
| `torch.compile` | 不减少 GRU 的派发次数 |
| 增加 CPU 线程（2 → 6） | 批大小 ≥ 256 时反而更慢 |
| 混合精度 | bf16 的输出误差最大 8.9e-3，比 float32 大几个数量级 |
| 等 PyTorch 升级解决 | 同一组测量中，2.13–2.16 的 GRU 都在 43–80 ms，没有改善；只有 LSTM 在 2.16 快了约 4 倍 |

## <a id="g3"></a>5. G3：支持最新的 Python、PyTorch 和依赖（P1）

### 5.1 现状

- 最新稳定版：Python 3.15.2，PyTorch 2.16.0（2026-12-17），NumPy 2.5.5，SciPy 1.18.1，pandas 3.1.2，Pillow 13.0.0，FastAPI 0.168.4，Starlette 1.11.2，Pydantic 2.14.4。
- Python 3.10–3.15 在 macOS、Linux、Windows 上都能解析出依赖。在 3.15.2 上安装、CLI 全流程、MPS 训练和 `torch.compile` 都可用。
- 完整测试：Python 3.12 为 4008 通过、20 失败、73 错误；3.15 为 4000 通过、28 失败、73 错误。3.15 多出的 8 个失败只有两个根因（见第 5.3 节）。
- 把弃用警告当错误后，导入全部模块、运行选定的测试和旧版流程都没有触发弃用；服务启动的工作进程没有这样检查。

### 5.2 决定

**`requires-python` 改为 `>=3.11`，测试并声明支持 3.11–3.15。**

- 3.10 已在 2026 年 10 月停止维护。PyTorch 自 [2.15](https://github.com/pytorch/pytorch/releases/tag/v2.15.0) 起不再提供 3.10 的安装包，Pillow 13 也要求 ≥ 3.11；留在 3.10 只能用 Pillow 12.3.0，它有 43 个已知漏洞公告，其中 42 个在 13.0.0 修复，余下 1 个（CVE-2026-137940）还没有修复版本。
- 暂不提高到 3.12：MATLAB 工具箱的 CI 使用 3.11，而提高后只多得到 NumPy 2.5 和 SciPy 1.18 的保证。科学 Python 社区的 [SPEC 0](https://scientific-python.org/specs/spec-0000/) 更激进，建议 2026 年第四季度起放弃 3.12，可作为下次评估的参考。

| 依赖 | 现在 | 建议 | 理由 |
|---|---|---|---|
| pydantic | `>=2.5,<3` | `>=2.12,<3` | **低于 2.12 时，部分配置会算出不同的哈希**：带 PA 引用（DPD 任务）或量化设置的配置受影响，普通 PA 训练不受影响。不会报错，但不同环境的配置编号对不上 |
| pandas | `>=1.3.0` | `>=2.2.2` | 更低版本与 NumPy 2 二进制不兼容，无法导入 |
| matplotlib / scipy | `>=3.4.0` / `>=1.10.0` | `>=3.9.0` / `>=1.13.0` | 同上，下限早于 NumPy 2 |
| pillow | `>=12.3.0` | `>=13.0.0` | 安全公告 |
| torch | `>=2.13.0` | 下限不变，主测 2.16.x | 下限组合可用；MPS 需要 macOS 15 以上（2.15 起），应写进安装文档 |
| httpx（开发） | `>=0.27` | 换成 `httpx2` | Starlette 的测试客户端已弃用 httpx |

### 5.3 必须一起改的代码

| # | 变化 | 影响 | 修复 |
|---|---|---|---|
| 3.1 | 自 Python 3.14 起，`Path.is_file()` 等方法遇到系统错误时返回 `False`，不再抛异常（[文档](https://docs.python.org/3.15/library/pathlib.html)；我只在 3.15 上实测） | Arena 记录的目录无法进入时，本应报“已损坏”（409），却变成“不存在”（404），3 个测试失败。单个文件不可读或 JSON 损坏时仍正确返回 409 | `opendpd/services/arena.py:122-127` 改用 `Path.lstat()`，已验证。`opendpd/` 中这类调用有 186 处，先审查捕获 `OSError` 的那些 |
| 3.2 | 3.15 的 JSON 解析器不再对 30,000 层嵌套抛 `RecursionError` | 错误码从 `invalid_json` 变为 `invalid_request`，5 个测试失败 | 在解析前显式限制嵌套深度，不依赖解释器的递归上限 |
| 3.3 | PyTorch 2.16.0 中 `atan2` 对连续和非连续张量的舍入不同 | `tests/test_backbone_zero_iq.py:72` 的逐位比较失败（`pgjanet`、`dvrjanet`），PR 检查因此变红。输出差最大 8.9e-8，不是模型错误 | 让测试里的参考实现也使用连续张量；不放宽容差。已在 macOS 上验证，Linux 上未测 |
| 3.4 | PyTorch 2.16.0 的两个 macOS CPU 回归 | 见 1.4、1.5 | 见 1.4、1.5。两处的 oneDNN 修复都已在 12 月 21 日合入上游（[LSTM](https://github.com/uxlfoundation/oneDNN/pull/6202)、[卷积](https://github.com/uxlfoundation/oneDNN/pull/6884)），等 PyTorch 发布包含它们的版本 |
| 3.5 | 2.15 起，在严格确定性模式下，非确定性的 MPS 算子会报错 | `--re_level hard` 在 18 个模型上实测正常 | 把它加入 MPS 冒烟测试 |

### 5.4 需要修改的文件

- `pyproject.toml`：Python 版本、分类标签、上表的下限；构建依赖中的 `wheel` 可以去掉。
- `.github/workflows/`：`ci.yml:70` 和 `weekly.yml:22,25` 的矩阵，以及各处固定的 3.12。
- `scripts/maintain_dependencies.py:24`、`deployment/dependency-status-ruleset.json:54-66`。**GitHub 上的必需检查规则也要由管理员同步修改**，否则合并会一直等待已删除的 “Tests (Python 3.10)”。
- `deployment/web/`：容器镜像（现为 PyTorch 2.14.0）和两个 lock 文件。应单独一个 PR，并在真实 CUDA 机器上验证。
- `opendpd/runtime/supervisor.py:323` 的 3.10 兼容分支可以删除。
- 文档：`docs/install.md`（第 3、29、85 行还写着 2.4.1）、`docs/testing.md`、`docs/releases/support-matrix.md`、`README.md`、MATLAB 工具箱文档。
- 前端：全部检查在 Node 26 上通过，无已知漏洞，只落后小版本。`package.json` 应声明 `engines`。TypeScript 5 → 7 是唯一的大版本升级，单独评估。

### 5.5 验收标准

- CI 在 Python 3.11–3.15 上全部通过，另有一个任务安装最低版本组合（`--resolution lowest-direct`）。
- 新增测试固定示例配置的 `config_sha256`，在最低和最高依赖版本下都一致。
- `tests/golden/` 的期望值和容差不改动。若 2.15 的 float32 三角函数变化造成差异，走科学评审，不直接改数字。

## <a id="g4"></a>6. G4：结果可信

**验收标准**：下表每一项都先有一个能复现问题的失败测试，修复后通过。

| # | 问题 | 后果 | 位置 | 修复 | 优先级 |
|---|---|---|---|---|---|
| 4.1 | `--step plot` 没有把 `thx`、`thh`、`num_dvr_units` 传给模型 | Delta 模型按阈值 0 评分。15 epoch 的实测中，真实结果是 ACLR 劣化 2.07 dB，却显示为改善 2.01 dB；`dvrjanet` 直接崩溃 | `steps/plot.py:40-45,62-66` | 与 `steps/run_dpd.py` 传同样的参数；四个步骤共用一个建模函数。已验证 | P0 |
| 4.2 | 排行榜不核对汇总值和各种子的值 | 手工把汇总 NMSE 改成 −99 dB，仍能通过 `--recompute`，排名第一并标为“独立复算” | `opendpd/services/leaderboard.py:146-150,171-201`、`opendpd/schemas/leaderboard.py:99-107` | 检查时从各种子的值重算汇总；每个种子都必须有对应的包。已验证 | P0 |
| 4.3 | `leaderboard amend correct` 不重新检查，也不降级 | 未经核实的新数字保留“独立复算”等级 | `opendpd/services/leaderboard.py:334-353`、`opendpd/schemas/leaderboard.py:41` | 更正前先检查；更正后降为自报，重新复算才恢复，为此要允许“已更正”回到“已接受”。已验证 | P1 |
| 4.4 | `leaderboard seed` 直接覆盖已有排行榜 | 条目、评审和历史全部丢失，与帮助文本的承诺相反 | `opendpd/commands.py:911-917` | `seed` 的目标文件存在时拒绝；`write_board` 本身要保留覆盖能力。已验证 | P1 |
| 4.5 | `train_dpd --plot` 每个 epoch 的 PSD、AM/AM、AM/PM 图都来自最终模型；`best/` 里的这些图和波形、误差图来自最后一个 epoch（星座图和总览图正确） | 用图判断收敛过程或最佳模型会得出错误结论 | `project.py:519-532,589-595`，`utils/plotting.py:922-942,1389-1417` | 每个 epoch 缓存自己的数据；`best/` 使用真正的最佳 epoch。已验证 | P1 |
| 4.6 | 量化初始化失败时，改为训练浮点模型并存进量化目录 | 只有一行警告，退出码 0，浮点结果可能被当成量化结果发表 | `quant/__init__.py:36-40` | 默认报错；如需保留旧行为，加显式开关。已验证，需同步修改一个现有测试 | P1 |
| 4.7 | `run_dpd` 的输出文件名不含数据集和 PA | 换数据集或 PA 后静默覆盖上一次的预失真信号，而这个文件可能被送进真实 PA | `steps/run_dpd.py:98-103` | 按“数据集 / PA / 量化标签”分目录。已验证，需同步修改 `tests/test_e2e_pipeline.py:88` | P1 |
| 4.8 | `--csv-format auto` 不认识列名时按列的位置猜测 | 可能把输入输出对调，且没有提示；数据检查还会报告“对齐正常” | `opendpd/services/csv_import.py:88-97` | 要求用 `--csv-map` 指定。已验证 | P1 |
| 4.9 | 数据检查的阻断结论不影响训练 | 含 NaN 的数据训练一轮后才以内部错误失败；全零输入甚至显示成功 | `opendpd/services/experiments.py:166-218` | 提交时拒绝 NaN、全零信号和缺失的 `nperseg`。已验证 | P1 |
| 4.10 | 幂等键相同但配置不同时，返回旧结果 | 用户以为新配置已经运行。命令行和 HTTP 都是如此 | `opendpd/services/experiments.py:380-383`、`opendpd/server/routes.py:415-419` | 比较配置，不同则返回 409。已验证，需同步修改一个现有测试 | P1 |
| 4.11 | `run --config` 忽略同时给出的 `--device`、`--seed`、`--dataset` 等五个参数 | 用错误的种子或设备运行，没有提示 | `opendpd/commands.py:166-177` | 冲突时报错。已验证 | P1 |
| 4.12 | `stream --device mps` 实际在 CPU 上计算，却记录为 mps；CPU 运行的 `provenance.json` 中 torch 版本为空 | 数值正确，但记录有误 | `opendpd/services/evaluation.py:213-226`，`opendpd/services/workspace.py:176-180` | 流式只接受 CPU；版本号改从包元数据读取。已验证 | P2 |
| 4.13 | 模拟仪器的采集文件不加 `--mock` 导入时，被存成“用户提供的真实测量”，尽管旁边的 `.session.json` 写着 `mock: true`；Studio 导入也一样。排行榜的检查还会接受标明是模拟的结果 | 仿真结果可能被当成实测结果发表 | `opendpd/commands.py:351`、`frontend/src/components/MeasurementDialog.tsx:139`、`opendpd/services/leaderboard.py:44` | 导入时读取 `.session.json` 并核对哈希；排行榜拒绝模拟结果。命令行部分已验证，需同步修改 `tests/integration/test_docs_commands.py:164`；Studio 部分未做 | P1 |
| 4.14 | 手工改过的排行榜文件可以继续使用，下次写入时还会得到新的有效哈希 | 文件内唯一能看出被改过的痕迹消失 | `opendpd/services/leaderboard.py:233-234` | 载入时核对哈希，不符则拒绝，已验证。哈希没有密钥，只能发现误改，防不了蓄意伪造 | P1 |
| 4.15 | `adaptation plan` 接受拼错的指标名，运行和报告都不报错，只是悄悄少了“是否达标”；改正后要全部重新训练。`benchmark plan` 接受不存在的配置、设备和数据集，运行时才报错 | 结论缺失而无提示 | `opendpd/services/adaptation.py:119-132`、`opendpd/services/benchmark.py:83-90` | 登记前检查名称，已验证：有效计划的哈希不变 | P2 |

**需要科学评审的一点**：在一次用合成 PA 的试用中，DPD 使 ACLR 从 −27.2 改善到 −32.1 dBc，但参考增益按峰值比取为 0.957，输出 RMS 同时下降了约 5.7 dB。改善里混有功率回退，结果页没有提示。建议在结果页并列显示输出功率变化；是否调整参考增益的定义由评审决定。

## <a id="g5"></a>7. G5：运行可控、可恢复（P1）

**验收标准**：取消在 5 s 内生效并保留已有的最佳权重；`opendpd gui` 收到 Ctrl+C 后 10 s 内退出且不留子进程；任何中断之后，数据库与 `run.json` 状态一致，计划可以继续执行。

| # | 问题 | 位置 | 修复 |
|---|---|---|---|
| 5.1 | 取消只在 epoch 结束时生效。当前 epoch 剩余时间超过 30 s 宽限期时，进程会被强行结束，不生成产物清单；在第一个 epoch 内取消则没有任何检查点，而界面称“已产生的产物会保留”。即使正常取消，刚跑完的那个 epoch 也不会保存，因为检查在保存之前 | `opendpd/services/legacy_adapter.py:162-184`、`project.py:449-454`、`opendpd/runtime/supervisor.py:67,256-261` | 每个批次后检查取消标志；epoch 结束时先保存再检查；界面文案与实际一致。已验证：0.6 s 停止。需同步修改一个断言旧行为的测试 |
| 5.2 | 浏览器打开着运行页面时，Ctrl+C 停不下 `opendpd gui`，再按一次也没用，训练继续占用机器 | `opendpd/studio/launcher.py:411`、`opendpd/server/routes.py:846` | 像窗口模式和 SDK 那样给 uvicorn 设 `timeout_graceful_shutdown`。已验证：约 2 s 退出，训练进程一并结束。必须与 5.3 同时合入，否则退出时会触发 5.3 的错误 |
| 5.3 | 训练中停止服务会抛出 `illegal transition running -> cancelled`，之后数据库记为运行中，`run.json` 记为已取消，下次启动才统一为“已中断”。异常还会打断停止循环：同时有 CPU 和 MPS 两个任务时，后一个在服务退出后仍在运行 | `opendpd/runtime/supervisor.py:110-136,408-411,441` | 服务停止时把结果记为 `interrupted`，已验证：两个进程都在 1 s 内结束，两处记录一致。另外应逐个运行处理错误（未测试） |
| 5.4 | `opendpd run` 在启动或评估阶段被 Ctrl+C 中断后，永远显示“运行中”或“排队中” | `opendpd/services/experiments.py:534-536,590-591,623-641` | 把整个执行过程纳入中断处理。已验证 |
| 5.5 | 基准或适配计划中有一格被中断后，重跑计划永远跳过它，依赖它的格子也一直受阻。对 `benchmark run` 按 Ctrl+C 只取消当前一格，计划会继续往下跑 | `opendpd/services/experiments.py:380-383`、`opendpd/services/benchmark.py:136-140`、`opendpd/services/adaptation.py:225-238` | 为中断的格子新建一次尝试，并保留旧记录。已验证 |
| 5.6 | Arena 提交要训练 240 个 epoch × 12 个组合，不能取消，也没有预计耗时；结束前不能再提交，只能关掉 Studio | `opendpd/services/arena.py:220-222,387-421`、`opendpd/server/arena_routes.py:12-36` | 增加取消接口和按钮，显示预计耗时；取消后记为 `interrupted`，因为在冻结的 `schemas/arena.py` 里加新状态会改变协议。后端已验证，按钮未做。Arena 暂不启用 MPS：现状下 GRU 每个 epoch 需 29.6 s，CPU 只要约 10 s |
| 5.7 | 停止过程中顶栏显示“无运行中的任务”；实验列表没有“已取消”筛选 | 前端 | 停止完成前保持显示；补上筛选项 |

## <a id="g6"></a>8. G6：界面、命令行和 API 好用（P2）

**验收标准**：用户输入错误只输出一行说明和下一步建议，退出码为 2，不出现堆栈；用下面的清单重新走一遍，每条都关闭。

**命令行和 Python API**

| 问题 | 位置 | 建议 |
|---|---|---|
| 文档中的 `opendpd.run_dpd()` 用法、`OpenDPDTrainer.run()` 和示例脚本都报 `FileNotFoundError`，因为 `run_dpd` 默认的 PA 与训练时不同 | `opendpd/api.py:180-219` | 补上 `PA_backbone='gru'`、`PA_hidden_size=23` 的默认值，已验证；CI 用小预算运行示例脚本 |
| `--dataset_path` 单独使用时报 `TypeError`；单个 CSV 无法训练 | `modules/paths.py:95`、`project.py:146-157` | 从路径推出名称；单个 CSV 提前拒绝，并指向 `create_dataset` |
| 旧版 CLI 默认 `cuda`，在 Mac 上直接失败，还留下空文件夹 | `arguments.py`、`project.py:67,203` | 默认改为 `auto`；先检查设备再建目录 |
| 提交不存在的数据集返回 503 `shutting_down`，客户端会误以为可以重试 | `opendpd/server/routes.py:420-423` | 返回 404，已验证 |
| 参数写错、缺少检查点、文件名为中文且未给 `--id` 等情况输出原始堆栈 | `opendpd/commands.py` | 统一捕获，输出一行说明，退出码 2 |
| `gmp` 的 `--K` 和 `--gmp_memory_length` 不起作用；另有三个参数没有任何代码读取；`adabound` 没有声明依赖 | `arguments.py`、`opendpd/core/backbone_builders.py:5`（冻结） | 先在命令行明确报错；真正接通要改 `models.py`，放进 PR 17 |
| `GET /runs` 的 `offset` 或事件流的 `Last-Event-ID` 过大时返回 500；所有未处理异常的响应都缺少安全头 | `opendpd/server/routes.py:399-402,836-843`、`opendpd/server/security.py:243-248` | 限制取值范围，由中间件统一返回 JSON 500，已验证 |
| `--eval_val 0` 从来不能用于训练：跑完第一个 epoch 后以 `KeyError` 崩溃，没有保存任何模型。`opendpd validate` 却认为配置没问题 | `project.py:409,454`、`modules/loggers.py:166` | 训练前就拒绝，已验证 |
| `--inspect-csv` 说文件有效，直接导入却被拒绝：无表头、列名不认识或复数列的 CSV 都会这样，因为两者用不同的解析器；不加 `--csv-format` 时，`--csv-map` 会被静默忽略 | `opendpd/commands.py:83`、`opendpd/services/datasets.py:213` | 给出任一 CSV 选项就统一走新解析器，拒绝时说明该加什么参数，已验证 |
| 没有 `--version`，没有 `runs list/show/delete`，也不能在命令行补录或删除数据集 | `opendpd/commands.py` | 补齐，与界面能力对应 |

**Studio 界面**

| 问题 | 建议 |
|---|---|
| 训练页没有速度和剩余时间。默认完整训练在 Mac 上现状估计需要 2 小时以上，用户无从得知 | 根据前几十个批次估计并显示剩余时间；没有 CUDA 的机器先推荐冒烟配方 |
| Signal Generator 选中 Wi‑Fi 6 等卡片后，下方仍是 5G NR 预设，点 Generate 生成的是 NR 信号 | 切换卡片时同步切换预设，或禁用按钮直到选中 |
| 导入自定义信号时预填 80 MHz / 20 MHz，很容易直接确认成错误的元数据 | 不预填，或从文件推断并标明来源 |
| 分析结果、载入配置的错误、批量实验预览都出现在屏幕外 | 完成后滚动到结果并移动焦点 |
| 缺少元数据的数据集只提示“阻止正式评估”，实际上训练也被禁用 | 写明缺哪几项、影响哪些操作，并给出补录入口 |
| 用已有配置重新运行时只能编辑 JSON | 把配置载回表单 |
| 鼠标滚轮停在图上时会平移图，页面无法滚动 | 默认滚动页面，按住 Ctrl/Cmd 才缩放 |
| 合成数据的曲线标成“measured”；“最佳 epoch”从 0 计数，与进度条不一致 | 标签按数据来源生成（`opendpd/services/experiments.py:865-866`）；统一从 1 计数 |
| 中文界面有未翻译的字段和原始校验错误；surrogate 有“替代模型”和“代理模型”两种译法 | 补齐词条、统一术语，增加检查未翻译键的测试 |
| 本地 Studio 出现“在工作区过期前”之类的托管版文案；数据集显示内部编号；侧边栏没有硬件成本和稳健性页面 | 按部署模式显示文案；显示数据集名称；补上入口 |
| `apa-200mhz` 的分析很慢 | 两个 APA 数据集每次分析要 11–20 s，因为 `datasets/demodulator.py:268-278` 逐样本循环求和，结果也没有缓存。该文件是冻结的，应在 `opendpd/services/dataset_constellation.py` 里换成累积和版本。已验证：约 0.3 s，星座结果完全相同 |

## <a id="g7"></a>9. G7：让 CI 能发现这些问题

**验收标准**：每周任务连续 4 周通过；任意一次每周失败会自动产生通知或 issue；1.1–1.4 这类问题能在 PR 阶段被拦住。

| # | 任务 | 说明 |
|---|---|---|
| 7.1 | 修复 macOS 任务 | 1.1 解决 93 个失败中的 86 个。其余：读取 `/proc`（2 个）、`ru_maxrss` 在 macOS 上单位不同（2 个）、`atan2` 舍入（2 个，见 3.3）、LSTM（1 个，见 1.4）。各项修复都已在副本中让对应的测试通过 |
| 7.2 | 修复基准步骤 | 登记好的计划被误判为“登记后被修改”，因为 `train_samples` 字段是后加的，默认值进入了哈希。让未设置的新字段不参与哈希（`opendpd/schemas/benchmark.py:88-92`），不改动已登记的计划。已验证：计划可载入，20 项检查全部在允许范围内 |
| 7.3 | macOS 的 PR 任务加入 SDK 测试 | 目前只运行安装检查和 3 个测试文件，所以 1.1 没被拦住 |
| 7.4 | 加入 MPS 冒烟测试 | PyTorch 2.16 的[发布说明](https://github.com/pytorch/pytorch/releases/tag/v2.16.0)称 GitHub 托管的 macOS 机器现在可以使用 MPS。先用一个小任务确认；不行再考虑自托管机器 |
| 7.5 | 扩展版本矩阵 | 见 G3。目前没有任何任务使用 Python 3.14/3.15，也没有测试 torch 下限 2.13.0 |
| 7.6 | 处理偶发失败 | 12 月 9 日和 14 日主分支变红，原因是没有分配到 macOS 机器和构件下载过早。给下载步骤加重试 |
| 7.7 | 每周任务失败时自动开 issue | 每周任务连续失败 15 周却没有人处理，说明现在的通知方式不够 |

7.1 中的 `benchmark/run_arena_baselines.py` 属于受保护路径，需要单独的 PR。

## 10. 实施顺序

每一行是一个可独立合并的 PR，先加失败的测试，再改代码。

| 里程碑 | PR | 内容 | 完成标志 |
|---|---|---|---|
| **M0 止血** | 1 | 1.1，加上 macOS PR 任务的 SDK 测试（7.3） | Mac 上 SDK 和 MATLINK 可启动 |
| | 2 | 3.3、7.2、7.6、7.7，以及 7.1 中的测试修正：恢复 CI | 常规 PR 检查变绿；PR 1–3 和 2b 都合入后，每周任务变绿 |
| | 2b | 7.1 中 `benchmark/run_arena_baselines.py` 的 `/proc` 处理 | 单独提交，需科学评审批准 |
| | 3 | [设备适配模块](#frozen)：1.2、1.3、1.4、1.5 | 24 个模型在 CPU 和 MPS 上通过；官方 Arena 成绩仍为 23 行 |
| | 4 | 4.1、4.2 | 对应的回归测试通过 |
| | 5 | 设备默认值、2.1、2.7、1.6、1.7 | Mac 上默认操作不失败、不卡死 |
| **M1 提速** | 6 | 2.2 + 2.4：融合 GRU | 达到第 4.3 节的 PA 和 `tres_gru` DPD 指标 |
| | 7 | 2.3：融合 Delta GRU | 达到第 4.3 节的 `tres_deltagru` DPD 指标 |
| | 8 | 2.5、2.6、2.8、3.5 和 7.4，更新支持矩阵 | MPS 标为 verified |
| **M2 升级** | 9 | G3 的版本、下限、3.1、3.2 和 CI 矩阵 | 3.11–3.15 和最低版本组合通过 |
| | 10 | `deployment/web/` 镜像和 lock 文件 | 在 CUDA 机器上验证后合并 |
| **M3 可控** | 11 | G5 | 取消、退出、恢复测试通过 |
| **M4 可信** | 12–14 | G4 其余各项：排行榜；绘图、量化与导出；导入、提交检查和运行记录（4.12、4.13、4.15），并在结果页显示输出功率变化 | 每项的回归测试通过 |
| **M5 易用** | 15、16 | G6，分命令行和界面两批，过大时再拆 | 重走试用清单 |
| **协议修订**（可选） | 17 | 把适配模块里的修复移回冻结文件，接通 `gmp` 参数，重新绑定官方成绩 | 数值不变的证据齐全，科学评审批准 |

M0 的各个 PR 可以并行开发，但 PR 3 与 PR 4、5 都会改到 `steps/plot.py` 或 `opendpd/services/evaluation.py`，后合并的一方要处理小冲突。M1 依赖 PR 3 和 5；M2 依赖 PR 2 和 3。

## 11. 风险

| 风险 | 应对 |
|---|---|
| 融合核只在一台 M6 上验证过 | 合入前至少再测一台 M1 或 M2；保留关闭开关和自动回退 |
| `compile_shader` 的接口将来可能变化 | 封装在单一模块；接口缺失时回退到现有实现 |
| 换用融合核后，长时间训练的末位数字会与旧结果不同 | 单步误差比现有实现更小，但训练轨迹仍会分叉。发布说明中写明；正式基准仍以规定的设备为准 |
| 误改 Arena 冻结的源文件，官方成绩失效 | 按[上面的约束](#frozen)放在名单之外；现有 Arena 测试会拦住误改 |
| 受保护的科学路径（指标、划分、golden、`benchmark/`、`docs/protocols/`） | 本计划中涉及它们的改动单独提 PR，并取得 `science-review-approved` |

## 12. 试用范围与未覆盖的部分

| 范围 | 实际做了什么 | 结果 |
|---|---|---|
| Studio | 首页、入门、信号生成与分析、PA 库、数据集向导、预处理、PA/DPD 训练、测试、应用、ILC、取消、结果、对比、报告、出版图、批量实验、Arena、自定义骨干、MATLINK、服务器负载、设置、中文、深色、手机宽度 | 主流程可用；问题见 G1、G5、G6 |
| HTTP 接口 | 140 个操作中 133 个得到真实的成功响应 | 响应均符合接口定义；2 种畸形输入会返回 500 |
| `opendpd` | 56 个帮助页和全部子命令，含排行榜、基准、适配、部署、流式、模拟仪器 | 主链可用；`deploy` 生成的 C 代码重放逐位一致，`export-model` 与独立的 NumPy 实现相差不超过 6e-7 |
| 旧版 CLI、Python API、SDK | 19 个骨干 × PA/DPD × CPU/MPS，14 种优化器，量化流程，示例脚本 | MPS 与 CPU 的 1-epoch 验证 NMSE 在记录的 5 位小数内一致（`gmp` 除外） |
| 测试套件 | Python 3.12 和 3.15 各一遍，不含 19 个 `extended` 用例；前端 489 个单元测试 | 见第 5.1 节；前端全部通过 |

**没有覆盖**：CUDA、Windows、Linux 实机；MATLAB；真实仪器；M6 以外的苹果芯片；Playwright 浏览器测试（本机没有对应浏览器）；原生窗口；会向 GitHub 公开提交的功能；完整 Arena 提交。

严重和高优先级的缺陷都由另一个代理或我本人第二次独立复现过。以下内容只有一方的记录：第 4 节的性能数字（由我多次测量）、第 6 节末尾的输出功率观察，以及 G6 界面表中的大部分条目。

## 13. 复现方法

**环境**

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
```

**MPS 卡死（1.6）**：下面的命令在 M6 / macOS 27.3 上不会结束，需要手动中断；前面加上 `PYTORCH_MPS_PREFER_METAL=1` 后立即返回。

```bash
python -c "import torch; print((torch.randn(2,12800,device='mps') @ torch.randn(12800,4,device='mps')).cpu())"
```

**LSTM 回归（1.4）**

```bash
python -c "import torch; m=torch.nn.LSTM(6,27,batch_first=True); torch.set_grad_enabled(False); m(torch.randn(1,50,6))"
```

**性能**：训练数字来自仓库自己的 `modules.train_funcs.net_train` 和 `iq_loader`；各方案在同一进程内交错运行，丢弃第一轮，取其余轮次的最小值，并在计时前后调用 `torch.mps.synchronize()`。整个 epoch 的对照每项重复 2–4 次，取最小值。测量时系统负载约为 7–20。CPU 使用 PyTorch 默认的 2 个线程，改用 6 个线程没有改善。
