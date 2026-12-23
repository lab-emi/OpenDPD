"""bash_scripts/*.sh: every command must parse, and find the checkpoints that the script itself trained before."""

import os
import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

SCRIPTS = sorted((REPO_ROOT / "bash_scripts").glob("*.sh"))

# Stands in for main.py: parses the arguments, checks what the step would load and leaves an empty checkpoint.
STAND_IN = """
import sys
from pathlib import Path
from arguments import get_arguments

a = get_arguments()
save, tail = Path("save", a.dataset_name), f"F_{a.frame_length}"
pa = f"PA_S_{a.seed}_M_{a.PA_backbone.upper()}_H_{a.PA_hidden_size}_{tail}"
result = save / "train_pa" / f"{pa}_P_1.pt"
needs = []
if a.step != "train_pa":
    needs.append(result)
    dpd = f"DPD_S_{a.seed}_M_{a.DPD_backbone.upper()}_H_{a.DPD_hidden_size}_{tail}"
    result = save / "train_dpd" / pa / a.quant_dir_label / f"{dpd}_P_1.pt"
    if a.step == "run_dpd":
        needs.append(result)
    elif a.quant:
        needs.append(Path(a.pretrained_model or "the float DPD (no --pretrained_model)"))
for path in needs:
    if not path.is_file():
        sys.exit(f"{a.step} of {result} needs {path}")
result.parent.mkdir(parents=True, exist_ok=True)
result.touch()
print("STEP", a.step)
"""


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.stem)
def test_batch_script_trains_what_it_uses(tmp_path, script):
    (tmp_path / "bash_scripts").mkdir()
    shutil.copy(script, tmp_path / "bash_scripts")
    (tmp_path / "main.py").write_text(STAND_IN)
    for dataset in ("APA_200MHz", "DPA_160MHz", "DPA_200MHz"):
        (tmp_path / "datasets" / dataset).mkdir(parents=True)
    env = {**os.environ, "PYTHON": sys.executable, "PYTHONPATH": str(REPO_ROOT), "SEEDS": "0"}
    env.pop("OPENDPD_CONDA_ENV", None)
    done = subprocess.run(["bash", str(tmp_path / "bash_scripts" / script.name)], env=env, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "STEP train_" in done.stdout
