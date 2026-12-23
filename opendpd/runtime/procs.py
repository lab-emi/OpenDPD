"""Process identity and cleanup helpers (psutil when available)."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from typing import List, Optional, Tuple

try:  # psutil ships in the gui extra; the core install may lack it
    import psutil
except ImportError:  # pragma: no cover - exercised only in minimal installs
    psutil = None


def process_identity(pid: int) -> Optional[Tuple[int, float]]:
    """(pid, create_time) for a live process, else None."""
    if psutil is None:
        try:
            os.kill(pid, 0)
        except OSError:
            return None
        return pid, 0.0
    try:
        return pid, psutil.Process(pid).create_time()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None


def is_same_process(pid: int, create_time: float, tolerance: float = 1.0) -> bool:
    """True when ``pid`` is alive *and* was created when we recorded it.
    A recycled PID with a different start time is not our worker."""
    ident = process_identity(pid)
    if ident is None:
        return False
    if psutil is None:
        return True   # cannot check the start time without psutil
    return abs(ident[1] - create_time) <= tolerance


def kill_tree(pid: int, grace_seconds: float = 3.0, process: Optional[subprocess.Popen] = None) -> List[int]:
    """Terminate ``pid`` and its descendants; returns the PIDs acted on.

    Pass the ``Popen`` of a direct child to keep its exit code: only one waiter learns it, and when psutil
    is that waiter ``Popen`` reports 0.
    """
    acted: List[int] = []
    if psutil is None:
        try:
            os.kill(pid, signal.SIGTERM)
            acted.append(pid)
            time.sleep(grace_seconds)
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
        return acted
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return acted
    procs = parent.children(recursive=True) + [parent]
    for p in procs:
        try:
            p.terminate()
            acted.append(p.pid)
        except psutil.NoSuchProcess:
            pass
    alive = _wait(procs, grace_seconds, process)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    _wait(alive, grace_seconds, process)
    return acted


def _wait(procs, seconds: float, process: Optional[subprocess.Popen]) -> list:
    """The processes still alive after ``seconds``; ``process`` is only ever waited for by its Popen."""
    deadline = time.monotonic() + seconds
    own = [p for p in procs if process is not None and p.pid == process.pid]
    _, alive = psutil.wait_procs([p for p in procs if p not in own], timeout=seconds)
    if own:
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            alive += own
    return alive


def descendants(pid: int) -> List[int]:
    if psutil is None:
        return []
    try:
        return [p.pid for p in psutil.Process(pid).children(recursive=True)]
    except psutil.NoSuchProcess:
        return []


def worker_info(pid=None):
    from opendpd.schemas import WorkerInfo
    import socket
    pid = os.getpid() if pid is None else pid
    identity = process_identity(pid)
    return WorkerInfo(pid=pid, create_time=identity[1] if identity else 0.0, host=socket.gethostname())
