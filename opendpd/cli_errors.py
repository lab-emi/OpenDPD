"""What ``opendpd`` says about a request it cannot carry out: one line with the next step, exit code 2.

``explain`` answers None for everything else, and the command ends with its traceback. OpenDPD refuses bad input with
its own exception types or with a plain ValueError or KeyError. Those two also come out of broken code, so they count
as a refusal only where OpenDPD raised them on purpose.
"""

from __future__ import annotations

import dis
import errno
import json
from pathlib import Path
from typing import List, Optional

# (schema, field) -> the option it was given with. A value read from a file is named by its key instead.
OPTIONS = {
    ("SignalSpec", "sample_rate_hz"): "--fs", ("SignalSpec", "bandwidth_hz"): "--bandwidth",
    ("SignalSpec", "sub_channel_bandwidth_hz"): "--bw-sub-ch", ("SignalSpec", "n_sub_ch"): "--n-sub-ch",
    ("SignalSpec", "nperseg"): "--nperseg", ("SignalSpec", ""): "--bandwidth", ("SplitSpec", ""): "--ratios", ("ManifestUpdate", "display_name"): "--name", ("ManifestUpdate", "notes"): "--notes",
    ("DatasetImportDefaults", "guard_samples"): "--guard", ("PreprocessingParams", "phase_deg"): "--phase-deg",
    ("WaveformSpec", "seed"): "--seed", ("WaveformSpec", "n_subframes"): "--subframes",
    ("PAStandardLoad", "symbol_rate_hz"): "--symbol-rate-hz", ("ExecutionConfig", "device"): "--device",
    ("EvaluationConfig", "chunk_samples"): "--chunk", ("TrainingConfig", "seed"): "--seed",
    ("BenchmarkPlan", "seeds"): "--seeds", ("AdaptationPlan", "seeds"): "--seeds", ("AdaptationPlan", "budgets"): "--budgets",
    ("RunRecord", "idempotency_key"): "--idempotency-key",
}
# Built from what the user typed, in fields without an option of their own above.
FROM_OPTIONS = {model for model, _ in OPTIONS} | {
    "AdaptationEntry", "BenchmarkEntry", "CaptureRef", "CsvOptions", "DatasetManifest", "DatasetRef", "DPDReference",
    "ExperimentConfig", "InitReference", "Leaderboard", "MeasurementConfig", "PAReference", "Review", "SubmissionCard",
    "Submitter", "TargetRule"}
FULL_DISK = "free some space on the disk, then run the command again"
OS_ERRORS = {
    errno.ENOENT: "check the path", errno.ENOTDIR: "a part of this path is a file", errno.EISDIR: "name a file, not a directory",
    errno.EEXIST: "choose another path", errno.EROFS: "the disk is read-only; choose a path on another disk",
    errno.EACCES: "check its permissions or choose another path", errno.EPERM: "check its permissions or choose another path",
    errno.ENOSPC: FULL_DISK, getattr(errno, "EDQUOT", errno.ENOSPC): FULL_DISK,
}
SHOWN_PROBLEMS = 3


def explain(err: Exception, args) -> Optional[List[str]]:
    """One line per problem of a request the user can correct; None when ``err`` is a defect of the program."""
    from pydantic import ValidationError

    from arguments import UsageError
    from opendpd.services.config import ConfigError
    from opendpd.services.packages import PackageError
    from opendpd.services.workspace import WorkspaceError

    notes = " ".join(getattr(err, "__notes__", ()))
    if isinstance(err, ConfigError):
        return [_line(f"{issue.field}: {issue.message}", issue.hint) for issue in err.issues]
    if isinstance(err, ValidationError):                 # any other schema was filled in by OpenDPD itself
        return [_line(_validation(err, notes))] if notes or err.title in FROM_OPTIONS else None
    if isinstance(err, PackageError):
        return [_line(f"{err.code}: {err}", err.hint)]
    if isinstance(err, (WorkspaceError, UsageError)):
        return [_line(str(err), _next_step(err, args))]
    if isinstance(err, OSError):
        return [_line(f"{err.filename}: {err.strerror}" if err.filename and err.strerror else str(err) or type(err).__name__,
                      OS_ERRORS.get(err.errno))]
    if isinstance(err, json.JSONDecodeError):
        return [_line(f"not valid JSON{notes and ' ' + notes}: {err}")]
    if isinstance(err, UnicodeDecodeError):
        return [_line(f"not UTF-8 text{notes and ' ' + notes}: {err.reason} at byte {err.start}")]
    if isinstance(err, (ValueError, KeyError)) and _on_purpose(err):
        return [_line((str(err.args[0]) if err.args else type(err).__name__) + (notes and " " + notes), getattr(err, "hint", None))]
    return None


def _line(message: str, hint: Optional[str] = None) -> str:
    return " ".join(part.strip() for part in message.splitlines()) + (f" ({hint})" if hint else "")


def _validation(err, notes: str) -> str:
    problems = err.errors(include_url=False)
    shown = []
    for problem in problems[:SHOWN_PROBLEMS]:
        name = ".".join(str(part) for part in problem["loc"])
        if not notes:
            name = OPTIONS.get((err.title, name), name)
        value = problem["input"]
        given = f" (got {value!r})" if isinstance(value, (str, int, float)) and len(repr(value)) <= 60 else ""
        shown.append((f"{name}: " if name else "") + problem["msg"].removeprefix("Value error, ") + given)
    if len(problems) > SHOWN_PROBLEMS:
        shown.append(f"and {len(problems) - SHOWN_PROBLEMS} more")
    return (f"{err.title} {notes}: " if notes else "") + "; ".join(shown)


def _next_step(err: Exception, args) -> Optional[str]:
    from opendpd.services.workspace import DatasetNotFound, NotAWorkspace, RunNotFound

    given = getattr(args, "workspace", None)
    where = f"--workspace {given}" if given else ""
    if isinstance(err, RunNotFound):
        return f"`opendpd runs list {where}` shows the runs"
    if isinstance(err, DatasetNotFound):
        return f"`opendpd datasets list {where}` shows the datasets"
    if isinstance(err, NotAWorkspace):
        if given and Path(given).is_file():
            return "--workspace takes a directory"
        return f"check --workspace; `opendpd datasets import-builtin DPA_200MHz {where}` starts a new one" if given else None
    return getattr(err, "hint", None)


def _on_purpose(err: Exception) -> bool:
    """Whether a ``raise`` statement of this package raised ``err``, not a library, a built-in or a failed lookup."""
    trace = err.__traceback__
    while trace.tb_next is not None:
        trace = trace.tb_next
    code = trace.tb_frame.f_code
    return Path(code.co_filename).is_relative_to(Path(__file__).parent) \
        and dis.opname[code.co_code[trace.tb_lasti]] == "RAISE_VARARGS"
