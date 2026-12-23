"""Limits shared by the VM and the host agent, which has no web dependencies."""

import os

DEFAULT_RUN_SECONDS = 30 * 60
FLEX_RUN_SECONDS = 60 * 60
FLEX_RUN_COUNT = 36  # Five PA fits plus six DPD models at five seeds, with one retry.


def flexible_runs_enabled() -> bool:
    return os.environ.get("OPENDPD_WEB_FLEXIBLE_RUNS") == "1"
