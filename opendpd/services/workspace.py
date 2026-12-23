"""Workspace: the on-disk home of datasets, runs, caches and exports.

Layout (plan §4.3)::

    workspace/
      workspace.json
      datasets/<dataset_id>/{manifest.json, raw/, processed/<version>/, diagnostics/}
      runs/<run_id>/{config.user.json, config.resolved.json, provenance.json, run.json,
                     logs/, save/, log/, dpd_out/, artifacts.json, result.json}
      cache/  exports/

Writes use temp-file + atomic replace. Raw dataset files are never modified
after registration; their hashes live in the manifest.
"""

from __future__ import annotations

from contextlib import suppress
from functools import lru_cache
import threading
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import sys
import uuid
import weakref
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from pydantic import BaseModel, ValidationError

from opendpd import __version__
from opendpd.core.json_limits import json_problem
from opendpd.schemas import (
    DatasetManifest,
    DatasetOrigin,
    DatasetSource,
    DatasetSourceKind,
    FileRef,
    SignalSpec,
    SoftwareProvenance,
    SplitSpec,
    WorkspaceSettings,
)

WORKSPACE_VERSION = 1
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
BUILTIN_DATASETS_DIR = PACKAGE_ROOT / "datasets"
MIN_FREE_MB = 500


_catalog_lock = threading.Lock()
_workspace_locks = weakref.WeakValueDictionary()
_workspace_locks_guard = threading.Lock()


def workspace_lock(ws):
    """Serialize workspace mutations without blocking unrelated tenants."""
    key = str(ws.root.resolve())
    with _workspace_locks_guard:
        lock = _workspace_locks.get(key)
        if lock is None:
            lock = threading.RLock()
            _workspace_locks[key] = lock
        return lock


def check_workspace_permissions(root):
    if os.name != "nt":
        info = root.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise PermissionError(f"workspace {root} must be owned by the current user and not writable by other users "
                                  f"(chmod go-w {root}), or choose another directory")


def list_builtin_datasets():
    from opendpd.services.dataset_catalog import CATALOG_ROOT
    paths = sorted([*BUILTIN_DATASETS_DIR.glob('*/spec.json'), *BUILTIN_DATASETS_DIR.glob('*/*.csv'),
                    *CATALOG_ROOT.glob('**/dataset.json'), *CATALOG_ROOT.glob('**/*.csv')])
    signature = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_ctime_ns, p.stat().st_size) for p in paths)
    with _catalog_lock:
        return [entry.model_copy(deep=True) for entry in _builtin_catalog(signature)]


@lru_cache(maxsize=1)
def _builtin_catalog(signature):
    """Discover every shipped spec; no frontend-maintained dataset list."""
    from opendpd.schemas.importing import BuiltinDatasetInfo

    result = []
    for path in sorted(BUILTIN_DATASETS_DIR.glob("*/spec.json")):
        if not path.parent.name.isidentifier():
            continue
        spec = read_json(path)
        signal = SignalSpec(
            sample_rate_hz=spec.get("input_signal_fs"), bandwidth_hz=spec.get("bw_main_ch"),
            sub_channel_bandwidth_hz=spec.get("bw_sub_ch"), n_sub_ch=spec.get("n_sub_ch"),
            nperseg=spec.get("nperseg"), modulation=spec.get("modulation"), standard=spec.get("standard"),
            amplitude_units="normalized",
        )
        try:
            count, _ = _count_samples(path.parent, spec)
            problem = None
        except (OSError, ValueError, KeyError) as exc:
            count, problem = None, f"Packaged dataset is incomplete: {exc}"
        result.append(BuiltinDatasetInfo(
            name=path.parent.name, description=spec.get("description", ""),
            dataset_format=spec.get("dataset_format", "split_csv"), signal=signal,
            n_samples=count, problem=problem, has_demodulator=(path.parent / "demod.py").is_file(),
            origin=spec.get("origin", "measured" if path.parent.name.startswith(("DPA", "APA")) else "unknown"),
            raw_sha256=combined_sha256(sha256_file(p) for p in [path, *sorted(path.parent.glob("*.csv"))]),
        ))
    from opendpd.services.dataset_catalog import list_catalog
    return result + list_catalog()


class WorkspaceError(RuntimeError):
    status_code = 409
    code = 'workspace_error'


class NotFound(WorkspaceError):
    status_code = 404
    code = 'not_found'


class DatasetNotFound(NotFound):
    pass


class RunNotFound(WorkspaceError):
    pass


class NotAWorkspace(WorkspaceError):
    pass


class InvalidInput(WorkspaceError):
    status_code = 422
    code = 'invalid_input'


class Conflict(WorkspaceError):
    status_code = 409
    code = 'conflict'



def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def write_json_atomic(path: Path, data: Any) -> None:
    if isinstance(data, BaseModel):
        text = data.model_dump_json(indent=2)
    else:
        text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    write_atomic(path, lambda temporary: temporary.write_text(text + "\n", encoding='utf-8'))


def write_atomic(path: Path, writer) -> None:
    temporary = path.with_name(f'.{path.name}.{secrets.token_hex(8)}.tmp')
    try:
        writer(temporary)
        os.replace(temporary, path)
    except OSError as err:
        if err.filename == str(temporary):       # the caller knows the file by its own name
            err.filename = str(path)
        raise
    finally:
        with suppress(OSError):                  # the first error is the one to report
            temporary.unlink(missing_ok=True)


def read_json(path: Path) -> Any:
    """A stored file, or one the user names (a config, plan or card from elsewhere); everything refused is a ValueError
    with a note that names the file."""
    data = path.read_bytes()
    try:
        problem = json_problem(data)
        if problem:
            raise ValueError(problem)
        return json.loads(data.decode("utf-8"))
    except ValueError as err:
        err.add_note(f"in {path}")
        raise


def read_model(path: Path, model):
    """``path`` as ``model``; a file that is not one raises the pydantic error with a note that names the file."""
    data = read_json(path)
    try:
        return model.model_validate(data)
    except ValidationError as err:
        err.add_note(f"in {path}")
        raise


def software_provenance() -> SoftwareProvenance:
    torch_version = None
    if "torch" in sys.modules:
        torch_version = getattr(sys.modules["torch"], "__version__", None)
    else:                                   # a run is created before torch is loaded: read the version, skip the import
        from importlib import metadata
        try:
            torch_version = metadata.version("torch")
        except metadata.PackageNotFoundError:
            pass
    commit, dirty = _git_state()
    return SoftwareProvenance(
        opendpd_version=__version__,
        python_version=platform.python_version(),
        platform=f"{platform.system()}-{platform.machine()}",
        torch_version=torch_version,
        git_commit=commit,
        git_dirty=dirty,
    )


def _git_state():
    """Best-effort git commit of the *source checkout* (None for wheels)."""
    git_dir = PACKAGE_ROOT / ".git"
    if not git_dir.is_dir():
        return None, None
    try:
        import subprocess
        commit = subprocess.run(["git", "-C", str(PACKAGE_ROOT), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=5)
        status = subprocess.run(["git", "-C", str(PACKAGE_ROOT), "status", "--porcelain"],
                                capture_output=True, text=True, timeout=5)
        if commit.returncode != 0:
            return None, None
        return commit.stdout.strip(), bool(status.stdout.strip())
    except Exception:  # pragma: no cover - git missing or sandboxed
        return None, None


# Mirrors schemas.common.Slug. Identifiers that name a directory are checked
# here, at the one place every caller goes through, so a caller that forgets
# cannot turn an identifier into a path separator or an absolute path.
from opendpd.schemas.common import SLUG_RE

IDENTIFIER = SLUG_RE


def checked_identifier(value: str, field: str = "identifier") -> str:
    """Return ``value`` if it can only ever name one directory entry."""
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise InvalidInput(f"{field} '{value}' is not an identifier; it must match {IDENTIFIER.pattern}")
    return value


def slugify(name: str) -> str:
    out = "".join(c.lower() if c.isalnum() else "-" for c in name).strip("-")
    while "--" in out:
        out = out.replace("--", "-")
    return out or "dataset"


class HashedStore:
    """Workspace-owned content directories with the same link and identifier checks."""
    def __init__(self, root: Path, prefix: str):
        from opendpd.schemas.common import hashed_id
        self.root, self.pattern = root, re.compile(hashed_id(prefix))

    def directory(self, identifier: str) -> Path:
        if not isinstance(identifier, str) or not self.pattern.fullmatch(identifier):
            raise InvalidInput('Unknown stored signal identifier.')
        path = self.root / identifier
        if self.root.is_symlink() or path.is_symlink():
            raise Conflict('Signal storage cannot be a symbolic link.')
        return path

    def manifest(self, identifier, model):
        path = self.directory(identifier) / 'manifest.json'
        if not path.is_file() or path.is_symlink():
            raise NotFound('Signal not found. Generate or upload it first.')
        return model.model_validate(read_json(path))


def require_builtin(name: str) -> None:
    known = sorted(p.parent.name for p in BUILTIN_DATASETS_DIR.glob("*/spec.json") if p.parent.name.isidentifier())
    if name not in known and not name.startswith("catalog-"):
        raise WorkspaceError(f"unknown built-in dataset '{name}'; available: {', '.join(known)}")


class Workspace:
    def __init__(self, root: Path):
        self.root = Path(root).expanduser().resolve()
        self.datasets_dir = self.root / "datasets"
        self.runs_dir = self.root / "runs"
        self.cache_dir = self.root / "cache"
        self.exports_dir = self.root / "exports"
        self.meta_path = self.root / "workspace.json"

    def hashed_store(self, kind: str, prefix: str) -> HashedStore:
        return HashedStore(self.root / checked_identifier(kind), checked_identifier(prefix))

    # -- lifecycle ---------------------------------------------------------
    @classmethod
    def create(cls, root: Path) -> "Workspace":
        ws = cls(root)
        if ws.meta_path.exists():
            raise WorkspaceError(f"workspace already exists: {ws.root}")
        if ws.root.exists() and not ws.root.is_dir():
            raise NotAWorkspace(f"not a directory: {ws.root}")
        ws.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        check_workspace_permissions(ws.root)
        for d in (ws.datasets_dir, ws.runs_dir, ws.cache_dir, ws.exports_dir):
            d.mkdir(exist_ok=True)
        write_json_atomic(ws.meta_path, {
            "workspace_version": WORKSPACE_VERSION,
            "workspace_id": str(uuid.uuid4()),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "created_by": f"opendpd {__version__}",
        })
        return ws

    @classmethod
    def open(cls, root: Path) -> "Workspace":
        ws = cls(root)
        if not ws.root.exists():
            raise NotAWorkspace(f"not a workspace (missing workspace.json): {ws.root}")
        check_workspace_permissions(ws.root)
        if not ws.meta_path.exists():
            raise NotAWorkspace(f"not a workspace (missing workspace.json): {ws.root}")
        meta = read_json(ws.meta_path)
        version = meta.get("workspace_version")
        if version != WORKSPACE_VERSION:
            raise WorkspaceError(f"workspace version {version} is not supported by this build "
                                 f"(expected {WORKSPACE_VERSION}); migration is not automatic")
        for d in (ws.datasets_dir, ws.runs_dir, ws.cache_dir, ws.exports_dir):
            d.mkdir(exist_ok=True)
        return ws

    @classmethod
    def open_or_create(cls, root: Path) -> "Workspace":
        ws = cls(root)
        return cls.open(root) if ws.meta_path.exists() else cls.create(root)

    @property
    def meta(self) -> Dict[str, Any]:
        return read_json(self.meta_path)

    def preflight(self, min_free_mb: int = MIN_FREE_MB) -> List[str]:
        """Problems that would make a run fail late: report them before starting."""
        problems: List[str] = []
        if not os.access(self.root, os.W_OK):
            problems.append(f"workspace is not writable: {self.root}; check its permissions or choose another one")
        else:
            probe = self.root / f".write-probe-{secrets.token_hex(4)}"
            try:
                probe.write_text("ok")
                probe.unlink()
            except OSError as err:
                problems.append(f"cannot write in workspace ({err})")
        try:
            free_mb = shutil.disk_usage(self.root).free / 1e6
            if free_mb < min_free_mb:
                problems.append(f"only {free_mb:.0f} MB free in workspace; at least {min_free_mb} MB needed")
        except OSError as err:
            problems.append(f"cannot determine free disk space ({err})")
        return problems

    # -- workbench preferences ----------------------------------------------
    @property
    def settings_path(self) -> Path:
        return self.root / "settings.json"

    def settings(self) -> WorkspaceSettings:
        """A missing file means defaults; a broken or unknown one is an error that names the file."""
        if not self.settings_path.exists():
            return WorkspaceSettings()
        try:
            return WorkspaceSettings.model_validate(read_json(self.settings_path))
        except (OSError, ValueError) as err:     # pydantic's ValidationError is a ValueError
            raise WorkspaceError(f"cannot read {self.settings_path}: {err}") from err

    def save_settings(self, settings: WorkspaceSettings) -> WorkspaceSettings:
        write_json_atomic(self.settings_path, settings)
        return settings

    # -- datasets ----------------------------------------------------------
    def dataset_dir(self, dataset_id: str) -> Path:
        return self.datasets_dir / checked_identifier(dataset_id, "dataset id")

    def list_datasets(self) -> List[DatasetManifest]:
        out = []
        for manifest in sorted(self.datasets_dir.glob("*/manifest.json")):
            out.append(read_model(manifest, DatasetManifest))
        return out

    def get_dataset(self, dataset_id: str) -> DatasetManifest:
        path = self.dataset_dir(dataset_id) / "manifest.json"
        if not path.exists():
            raise DatasetNotFound(f"dataset '{dataset_id}' is not registered in {self.root}")
        return read_model(path, DatasetManifest)

    def save_dataset(self, manifest: DatasetManifest) -> None:
        write_json_atomic(self.dataset_dir(manifest.dataset_id) / "manifest.json", manifest)

    def dataset_raw_dir(self, dataset_id: str) -> Path:
        return self.dataset_dir(dataset_id) / "raw"

    def dataset_version_dir(self, dataset_id: str, version: str = "raw-v1") -> Path:
        """Directory in the trainer's split-CSV layout for one data version.
        Built-in datasets keep raw-v1 in ``raw/``; imports materialise every
        version (raw-v1 included) under ``versions/<name>/``."""
        candidate = self.dataset_dir(dataset_id) / "versions" / checked_identifier(version, "version")
        if candidate.is_dir():
            return candidate
        if version == "raw-v1":
            return self.dataset_raw_dir(dataset_id)
        raise NotFound(f"dataset '{dataset_id}' has no version '{version}'")

    # -- authorised import roots ------------------------------------------------
    @property
    def imports_dir(self) -> Path:
        return self.root / "imports"

    def import_roots(self) -> Dict[str, Path]:
        """Directories the service may read user data from: the workspace's own
        ``imports/`` plus any roots recorded in workspace.json. Nothing else."""
        roots = {"imports": self.imports_dir}
        for name, path in (self.meta.get("import_roots") or {}).items():
            roots[slugify(name)] = Path(path).expanduser()
        return roots

    def add_import_root(self, name: str, path: Path) -> None:
        meta = self.meta
        meta.setdefault("import_roots", {})[slugify(name)] = str(Path(path).expanduser().resolve())
        write_json_atomic(self.meta_path, meta)

    def register_builtin_dataset(self, name: str, dataset_id: Optional[str] = None) -> DatasetManifest:
        """Copy a packaged dataset (``datasets/<name>``) into the workspace."""
        if name.startswith("catalog-"):
            from opendpd.services.dataset_catalog import register_catalog
            return register_catalog(self, name, dataset_id)
        require_builtin(name)
        src = BUILTIN_DATASETS_DIR / name
        spec_path = src / "spec.json"
        copied = ["spec.json"] + sorted(p.name for p in src.glob("*.csv"))
        source_hash = combined_sha256(sha256_file(src / filename) for filename in copied)
        explicit_id = dataset_id is not None
        dataset_id = dataset_id or slugify(name)
        target = self.dataset_dir(dataset_id)
        if (target / "manifest.json").exists():
            previous = self.get_dataset(dataset_id)
            if previous.source.name == name and previous.raw_sha256 == source_hash:
                return previous
            if explicit_id:
                raise WorkspaceError(f"dataset id '{dataset_id}' already contains different data; choose another id")
            # Preserve earlier tutorial captures and any user-owned data. A new
            # packaged revision gets a stable, separate workspace identity.
            dataset_id = f"{dataset_id}-{source_hash[:8]}"
            target = self.dataset_dir(dataset_id)
            if (target / "manifest.json").exists():
                previous = self.get_dataset(dataset_id)
                if previous.source.name == name and previous.raw_sha256 == source_hash:
                    return previous
                raise WorkspaceError(f"dataset id '{dataset_id}' already contains different data; choose another id")
        spec = read_json(spec_path)
        raw = target / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        files: List[FileRef] = []
        for filename in copied:
            shutil.copy2(src / filename, raw / filename)
            files.append(FileRef(path=f"raw/{filename}", sha256=sha256_file(raw / filename),
                                 size_bytes=(raw / filename).stat().st_size))
        n_samples, boundaries = _count_samples(raw, spec)
        origin = DatasetOrigin(spec.get("origin", "measured" if name.startswith(("DPA", "APA")) else "unknown"))
        label = "synthetic; dummy dataset for tutorial purpose" if spec.get("tutorial") else origin.value
        manifest = DatasetManifest(
            dataset_id=dataset_id,
            display_name=f"{name} (built-in, {label})",
            origin=origin,
            source=DatasetSource(kind=DatasetSourceKind.builtin, name=name),
            signal=SignalSpec(
                sample_rate_hz=spec.get("input_signal_fs"), bandwidth_hz=spec.get("bw_main_ch"),
                sub_channel_bandwidth_hz=spec.get("bw_sub_ch"), n_sub_ch=spec.get("n_sub_ch"),
                nperseg=spec.get("nperseg"), modulation=spec.get("modulation"), standard=spec.get("standard"),
                amplitude_units="normalized",
            ),
            files=files,
            n_samples=n_samples,
            split=SplitSpec(ratios={k: float(v) for k, v in spec["split_ratios"].items()}, boundaries=boundaries),
            raw_sha256=combined_sha256(f.sha256 for f in files),
            notes=spec.get("description"),
        )
        self.save_dataset(manifest)
        return manifest

    # -- runs --------------------------------------------------------------
    def new_run_id(self) -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        while True:
            run_id = f"run-{stamp}-{secrets.token_hex(3)}"
            if not (self.runs_dir / run_id).exists():
                return run_id

    def run_dir(self, run_id: str) -> Path:
        return self.runs_dir / checked_identifier(run_id, 'run id')

    def list_run_ids(self) -> List[str]:
        return sorted(p.name for p in self.runs_dir.glob("run-*") if (p / "run.json").exists())


def combined_sha256(hashes: Iterable[Optional[str]]) -> str:
    h = hashlib.sha256()
    for item in sorted(x for x in hashes if x):
        h.update(item.encode("ascii"))
    return h.hexdigest()


def _count_samples(raw: Path, spec: Dict[str, Any]):
    """Row counts per split from the raw files (header excluded)."""
    def rows(path: Path) -> int:
        with open(path, "rb") as f:
            return max(sum(1 for _ in f) - 1, 0)

    if spec.get("dataset_format", "split_csv") == "split_csv":
        counts = {s: rows(raw / f"{s}_input.csv") for s in ("train", "val", "test")}
    else:
        total = rows(raw / spec.get("csv_filename", "data.csv"))
        idx = spec.get("split_indices")
        if idx:
            counts = {"train": idx["train_end"], "val": idx["val_end"] - idx["train_end"],
                      "test": total - idx["val_end"]}
        else:
            r = spec["split_ratios"]
            n_train, n_val = int(total * r["train"]), int(total * r["val"])
            counts = {"train": n_train, "val": n_val, "test": total - n_train - n_val}
    boundaries, start = {}, 0
    for split in ("train", "val", "test"):
        boundaries[split] = (start, start + counts[split])
        start += counts[split]
    return start, boundaries
