"""Peak memory of a piece of code, for the guards on memory budgets."""

import os
import subprocess
import sys


def peak_rss_mb(snippet: str) -> float:
    """Peak resident size of a fresh interpreter that runs ``snippet``.

    ``ru_maxrss`` of the pytest process is the maximum over every earlier test of the session (torch, training, ...), so it cannot
    measure the memory one synthesis needs; a child process starts from nothing.
    """
    code = "import resource\n" + snippet + "\nprint(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    return int(done.stdout.split()[-1]) / (1024 ** 2 if sys.platform == "darwin" else 1024)      # bytes on macOS, kB on Linux
