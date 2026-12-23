"""Deleting a run or a dataset: what would go, who still needs it, and the deletion.

The one implementation for every entry point. A run that is active or that another run was computed from, and a dataset
that a run used, are refused: the other result could no longer be scored, exported or repeated. Records that only
mention the item (figures, sweeps, reports, publications) and packages exported from it are named and stay.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import stat
import tempfile
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Callable, Dict, List, Literal

from pydantic import Field

from opendpd.runtime.db import RunStore
from opendpd.schemas import TERMINAL_STATUSES, LineageRelation, RunRecord, RunStatus
from opendpd.schemas.common import StrictModel
from opendpd.services.experiments import RESOLVED_CONFIG_FILE, RUN_FILE, is_abandoned, links_of, load_run
from opendpd.services.workspace import Conflict, DatasetNotFound, RunNotFound, Workspace, WorkspaceError, workspace_lock

RECORD_DIRS = ("figures", "measurement-sessions", "sweeps", "hardware-costs", "adaptation", "dataset-publications")


class RemovedDirectory(StrictModel):
    path: str                                                  # relative to the workspace
    files: int
    size_bytes: int
    contents: List[str]


class Removal(StrictModel):
    kind: Literal["run", "dataset"]
    id: str
    directories: List[RemovedDirectory]
    index_events: int = 0                                      # rows of Studio's run index that go with a run
    kept_records: List[str] = Field(default_factory=list)      # files about the item that stay


def run_removal(ws: Workspace, run_id: str) -> Removal:
    """What deleting this run takes away; raises Conflict while the run is active or needed."""
    directory = ws.run_dir(run_id)
    if not _exists(directory):
        raise RunNotFound(f"run '{run_id}' does not exist in {ws.root}")
    own: List[RunRecord] = []
    with suppress(ValueError, WorkspaceError):                 # a damaged record must not make its run undeletable
        own.append(load_run(ws, run_id))
    events = 0
    with _index(ws) as store:
        if store is not None:
            events = store.count_events(run_id)
            with suppress(ValueError):
                own += filter(None, [store.get_run(run_id)])
    for record in own:
        if record.status not in TERMINAL_STATUSES and not is_abandoned(record):
            hint = ("cancel it first; opening Studio on this workspace closes a run that a stopped service left queued"
                    if record.status == RunStatus.queued else "wait until it has finished, or cancel it first")
            raise Conflict(f"run '{run_id}' is {record.status.value}; {hint}")
    users: Dict[str, str] = {}
    for other in _run_ids(ws):
        if other != run_id:
            with _needed_to_decide(other):
                links = links_of(ws, {other: load_run(ws, other)}, other, strict=True)
            users.update({other: link.relation.value for link in links
                          if link.run_id == run_id and link.relation != LineageRelation.retry_of})
    if users:
        raise Conflict(f"run '{run_id}' is needed by {_listed([f'{rid} ({relation})' for rid, relation in users.items()])}; "
                       "delete those runs first")
    exported = [p.relative_to(ws.root).as_posix() for p in sorted(ws.exports_dir.glob(f"{run_id}[.-]*"))]
    return Removal(kind="run", id=run_id, directories=[_directory(ws, directory)], index_events=events,
                   kept_records=_mentions(ws, [run_id]) + exported)


def dataset_removal(ws: Workspace, dataset_id: str) -> Removal:
    """What deleting this dataset takes away; raises Conflict while a run used it. A set of captures goes as a whole."""
    if not _exists(ws.dataset_dir(dataset_id)):
        raise DatasetNotFound(f"dataset '{dataset_id}' is not registered in {ws.root}")
    group = [dataset_id]
    try:
        manifest = ws.get_dataset(dataset_id)
    except ValueError:                                         # damaged, see run_removal
        manifest = None
    if manifest is not None:
        parent = manifest.parent_dataset_id
        if parent and (ws.dataset_dir(parent) / "manifest.json").exists():
            raise Conflict(f"dataset '{dataset_id}' is one capture of '{parent}'; delete '{parent}' to remove the whole set")
        group += [c.dataset_id for c in manifest.captures if c.dataset_id != dataset_id and ws.dataset_dir(c.dataset_id).is_dir()]
    users = []
    for run_id in _run_ids(ws):
        with _needed_to_decide(run_id):
            if load_run(ws, run_id).dataset_id in group:
                users.append(run_id)
    if users:
        raise Conflict(f"dataset '{dataset_id}' is used by {_listed(users)}; delete those runs first")
    return Removal(kind="dataset", id=dataset_id, directories=[_directory(ws, ws.dataset_dir(d)) for d in group],
                   kept_records=_mentions(ws, group))


def delete_run(ws: Workspace, run_id: str) -> Removal:
    def unindex() -> None:
        with _index(ws) as store:
            if store is not None:
                store.delete_run(run_id)

    return _delete(ws, lambda: run_removal(ws, run_id), unindex)


def delete_dataset(ws: Workspace, dataset_id: str) -> Removal:
    return _delete(ws, lambda: dataset_removal(ws, dataset_id), lambda: None)


def _delete(ws: Workspace, plan: Callable[[], Removal], unindex: Callable[[], None]) -> Removal:
    """All or nothing: the directories leave their place by a rename, and return if a later step fails."""
    with workspace_lock(ws):
        removal = plan()
        trash = Path(tempfile.mkdtemp(prefix=".delete-", dir=ws.root))
        moved = []
        try:
            for i, directory in enumerate(removal.directories):
                os.rename(ws.root / directory.path, trash / str(i))
                moved.append((trash / str(i), ws.root / directory.path))
            unindex()
        except BaseException:
            for source, target in reversed(moved):
                os.rename(source, target)
            trash.rmdir()
            raise
    try:
        if os.name == "nt":                                    # rmtree does not delete a read-only file there
            for path in trash.rglob("*"):
                path.chmod(stat.S_IWRITE)
        shutil.rmtree(trash)
    except OSError as err:
        raise WorkspaceError(f"{removal.kind} '{removal.id}' is no longer in the workspace, but its files in {trash} could not be "
                             f"deleted ({err.strerror}); delete that folder yourself") from None
    return removal


@contextmanager
def _index(ws: Workspace):
    """Studio's run index, or None in a workspace that Studio never opened."""
    path = ws.root / "metadata.sqlite"
    if not path.exists():
        yield None
        return
    try:
        store = RunStore(path)
    except (sqlite3.Error, RuntimeError) as err:               # damaged, or of another release
        raise WorkspaceError(f"the run index {path} cannot be used: {err}; nothing was deleted") from None
    try:
        yield store
    except sqlite3.Error as err:
        raise WorkspaceError(f"the run index {path} cannot be changed: {err}; nothing was deleted") from None
    finally:
        store.close()


def is_indexed(ws: Workspace, run_id: str) -> bool:
    """Whether Studio knows the run. It indexes finished runs only, so a queued one in the index is its own."""
    try:
        with _index(ws) as store:
            return store is not None and store.get_run(run_id) is not None
    except WorkspaceError:                                     # damaged: Studio cannot start on it either
        return False


@contextmanager
def _needed_to_decide(run_id: str):
    """An unreadable run may be the one that needs the item: that is a refusal, not a guess."""
    try:
        yield
    except (OSError, ValueError, WorkspaceError):
        raise Conflict(f"the record or configuration of run '{run_id}' cannot be read, so it may need this; "
                       "restore that run or delete it first") from None


def _run_ids(ws: Workspace) -> List[str]:
    """Also a run without its record: one that another process is creating right now, or one that lost it."""
    return sorted(p.name for p in ws.runs_dir.glob("run-*") if (p / RUN_FILE).exists() or (p / RESOLVED_CONFIG_FILE).exists())


def _exists(path: Path) -> bool:
    """By its exact name: on a disk that ignores case, another spelling would miss the runs that use the item."""
    return path.is_dir() and path.name in os.listdir(path.parent)


def _directory(ws: Workspace, path: Path) -> RemovedDirectory:
    sizes = [p.lstat().st_size for p in path.rglob("*") if p.is_symlink() or p.is_file()]
    return RemovedDirectory(path=path.relative_to(ws.root).as_posix(), files=len(sizes), size_bytes=sum(sizes),
                            contents=sorted(p.name + ("/" if p.is_dir() else "") for p in path.iterdir()))


def _mentions(ws: Workspace, ids: List[str]) -> List[str]:
    names = [f'"{i}"'.encode() for i in ids]
    return sorted(path.relative_to(ws.root).as_posix() for folder in RECORD_DIRS for path in (ws.root / folder).rglob("*.json")
                  if any(name in path.read_bytes() for name in names))


def _listed(items: List[str], shown: int = 5) -> str:
    return ", ".join(items[:shown]) + (f" and {len(items) - shown} more" if len(items) > shown else "")
