"""Peak memory of a piece of code, for the guards on memory budgets."""

import os
import subprocess
import sys

import pytest

# Linux hands the peak of the parent on to ru_maxrss of a child, so the size of the new process itself (VmHWM, in kB) is read there.
# ru_maxrss is in bytes on macOS and starts from nothing.
READ_PEAK_MB = {
    "darwin": "import resource\nprint(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2)",
    "linux": "print(int(open('/proc/self/status').read().partition('VmHWM:')[2].split()[0]) / 1024)",
}


def peak_rss_mb(snippet: str) -> float:
    """Peak resident size of a fresh interpreter that runs ``snippet``.

    The peak of the pytest process is the maximum over every earlier test of the session (torch, training, ...), so it cannot
    measure the memory one synthesis needs; a child process starts from nothing.
    """
    if sys.platform not in READ_PEAK_MB:
        pytest.skip("the peak memory is read on Linux and macOS only")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}
    done = subprocess.run([sys.executable, "-c", f"{snippet}\n{READ_PEAK_MB[sys.platform]}"], capture_output=True, text=True, env=env, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    return float(done.stdout.split()[-1])
