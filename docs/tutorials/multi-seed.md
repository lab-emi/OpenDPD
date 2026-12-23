# Compare DPD models across seeds

Use one PA checkpoint per seed to compare several DPD models under the same conditions. For each new seed, train a new PA and reuse it across that seed’s DPD runs. This design captures variation in both PA fitting and DPD training. Holding one PA fixed across **all** seeds answers a different question about DPD variation alone.

## Choose where to run

| | [Hosted Studio](https://opendpd.com/studio/) | [Persistent workspace](../install.md) |
| --- | --- | --- |
| Best for | A pilot or a study that fits the remaining allowance | Long runs, automatic scheduling and recovery across sessions |
| Starting jobs | Set the seed and select the PA in the experiment form | Register a plan, then run all cells sequentially |
| Saving results | Download each result and checkpoint before cleanup | Keep the plan and the workspace together |
| Recovery | Reload the same tab while the session is valid | Repeat the run command to reuse completed cells |

A terminal on a remote GPU machine also counts as a persistent workspace if the files survive disconnection. The CLI runs on that machine. It does not submit work to the public site.

## Estimate the cost

For six DPD models and seeds 0 through 4, use this schedule.

| Per seed | Across five seeds |
| --- | --- |
| 1 PA fit on the training data | 5 PA fits |
| 6 DPD fits using that seed’s frozen PA | 30 DPD fits |
| 7 jobs | **35 jobs** |

Each training job includes evaluation of the selected checkpoint. A separate testing or application job costs another submission. Starting from the [full hosted allowance](../guides/server-load.md#check-your-allowance), the schedule leaves one submission. If one set of seven jobs takes 50 minutes, five such sets would need about 250 minutes and exceed the four-hour budget. Queue time also brings the cleanup deadline closer.

For a pilot, measure time, peak memory and output size. A smaller batch may reduce memory use. Decide on the settings before the study and record any differences between models. A short **Quick trial** checks the workflow. Use a justified training budget for a paper.

## Run one seed in Studio

1. Open a paired dataset. Keep its split, preprocessing version, signal alignment and metric calculation fixed across runs.
2. In **Experiments → PA Model**, train a gradient-based PA with seed 0. Give it a name such as `pa-s0`. Verify its validation and test accuracy before using it as a surrogate.
3. In **DPD Model**, select that PA, match the seed and frame length, and train the first DPD. Name it `gru-s0` or use another model-specific name. Repeat for the other five models with the same PA.
4. Save the configurations, run IDs, checkpoints and results. Compare the six predictions under the same metric profile. Check the change in output power alongside ACLR or EVM.
5. Check the remaining compute, submissions and cleanup time. Repeat with a new PA for each of seeds 1–4. A workspace that has expired cannot be reopened.

## Automate the study

Follow the [copyable CLI example](headless-cli.md#compare-dpd-models-across-seeds). The plan includes the dataset version, models, seeds, device, training settings and metric profile. Select distinct gradient-trained DPD model keys with `--dpd-models`. Omitting the option uses the tier’s default model matrix. DPD Arena has its own [fixed protocol](../guides/dpd-arena.md).

Keep the plan unchanged. A retry of an interrupted fit starts a new attempt for that cell. A failed PA blocks the DPD fits that depend on it. Inspect the error, correct the operating problem and use `--retry-failed` when appropriate. For different models, seeds or budgets, register a new plan.

## Check the report

Read the JSON report before quoting a mean. For each entry, verify the seed list, `missing_seeds`, and the contributing count `n` for each metric. The aggregate uses finite values. A mean over four valid scores is not a five-seed result.

```python
import json
from pathlib import Path

report = json.loads(Path("results.json").read_text(encoding="utf-8"))
expected = set(range(5))
assert set(report["seeds"]) == expected
assert len(report["entries"]) == 7  # one PA and six DPD entries in this example
for entry in report["entries"]:
    assert not entry["missing_seeds"], entry["entry_id"]
    assert {row["seed"] for row in entry["seeds"]} == expected
    nmse = entry["aggregate"]["NMSE"]
    assert nmse["n"] == len(expected), entry["entry_id"]
    print(entry["entry_id"], nmse["mean"], nmse["std"])
```

Report individual seeds, the mean and sample standard deviation, model sizes, training budgets, software versions and device. Keep PA modeling scores separate from DPD cascade scores. These runs estimate variation on the chosen data and hardware. Claims about a physical PA require [measured evidence](measured-dpd.md).
