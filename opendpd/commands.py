"""``opendpd`` sub-commands (Studio entry point).

Heavy imports happen inside each command so ``opendpd --help`` is instant. No command catches the user's errors:
``main`` turns them into one line (``cli_errors``) and lets real defects end with their traceback.
Exit codes: 0 ok, 1 run failed, 2 invalid input / configuration, 130 cancelled.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
from pathlib import Path
from typing import List, Optional

from opendpd import __version__


def _print_json(data) -> None:
    print(json.dumps(data, indent=2, sort_keys=True, default=str))


def cmd_models(args) -> int:
    from opendpd.core.registry import list_models
    from opendpd.services.capabilities import model_info

    models = list_models()
    if args.json:
        _print_json([model_info(m) for m in models])
        return 0
    print(f"{'key':<16} {'status':<13} {'roles':<8} {'tested on':<13} look-ahead  display name")
    for m in models:
        la = "n/a" if m.lookahead_samples is None else str(m.lookahead_samples)
        print(f"{m.key:<16} {m.status:<13} {'/'.join(m.roles):<8} {','.join(model_info(m)['devices_tested']):<13} {la:<11} {m.display_name}")
    return 0


def cmd_recipes(args) -> int:
    from opendpd.services.recipes import list_recipes

    recipes = list_recipes()
    if args.json:
        _print_json([r.to_dict() for r in recipes])
        return 0
    for r in recipes:
        print(f"{r.recipe_id:<32} [{r.purpose}] {r.title}\n    {r.description}\n    limits: {r.limits}\n    expected: {r.expected_duration}")
    return 0


SIGNAL_FIELDS = {"fs": "sample_rate_hz", "bandwidth": "bandwidth_hz", "bw-sub-ch": "sub_channel_bandwidth_hz",
                 "n-sub-ch": "n_sub_ch", "nperseg": "nperseg", "units": "amplitude_units"}


def _signal_options(args) -> dict:
    given = {field: getattr(args, option.replace("-", "_")) for option, field in SIGNAL_FIELDS.items()}
    return {field: value for field, value in given.items() if value is not None}


def _signal_from_args(args):
    from opendpd.schemas import SignalSpec

    return SignalSpec(**_signal_options(args))


def _print_report(report) -> None:
    print(f"{report.doctor_version}  {report.report_id}  blocked={report.evaluation_blocked}")
    for item in report.items:
        conf = f" (confidence {item.confidence:.2f})" if item.confidence is not None else ""
        print(f"  [{item.severity.value:7}] {item.code}: {item.message}{conf}")
        if item.suggestion:
            print(f"            -> {item.suggestion}")


def _ints(text: str) -> List[int]:
    try:
        return [int(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"takes whole numbers separated by commas, such as 0,1,2; got {text!r}") from None


def _seed(text: str) -> int:
    if not text.isdecimal() or int(text) >= 2 ** 32:                       # NumPy takes no other seed
        raise argparse.ArgumentTypeError(f"takes a whole number from 0 to {2 ** 32 - 1}; got {text!r}")
    return int(text)


def _seeds(text: str) -> List[int]:
    return [_seed(str(value)) for value in _ints(text)]


def _count(text: str) -> int:
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"takes a whole number from 1; got {text!r}")
    return int(text)


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError
    return value


_finite.__name__ = "finite number"          # argparse: "invalid finite number value: 'nan'"


def _port(text: str) -> int:
    if not text.isdecimal() or not 1 <= int(text) <= 65535:
        raise argparse.ArgumentTypeError(f"takes a number from 1 to 65535; got {text!r}")
    return int(text)


def _new_file(text: str) -> str:
    if os.path.isdir(text):                      # os.path: pathlib raises for a folder that cannot be searched
        raise argparse.ArgumentTypeError(f"{text} is a directory; name a file")
    return _below_directories(text)


def _new_directory(text: str) -> str:
    if os.path.isfile(text):
        raise argparse.ArgumentTypeError(f"{text} is a file; name a directory")
    return _below_directories(text)


def _below_directories(text: str) -> str:
    blocker = next((str(p) for p in Path(text).parents if os.path.isfile(p)), None)
    if blocker is not None:
        raise argparse.ArgumentTypeError(f"{text} is below {blocker}, which is a file; choose another path")
    return text


def _pairs(flag: str, values, kind=str) -> dict:
    try:
        return {key: kind(value) for key, value in (pair.split("=", 1) for pair in values or [])}
    except ValueError:
        raise ValueError(f"{flag} takes {'ROLE=INDEX' if kind is int else 'LOGICAL=COLUMN'}, got {' '.join(values)}") from None


def cmd_datasets(args) -> int:
    from opendpd.services.workspace import Workspace, require_builtin

    if args.datasets_command == "edit":
        return _edit_dataset(args)
    if args.datasets_command == "delete":
        from opendpd.services.removal import dataset_removal, delete_dataset
        return _delete(args, dataset_removal, delete_dataset)
    if args.datasets_command == "import" and not os.path.exists(os.path.expanduser(args.path)):
        raise ValueError(f"{args.path} does not exist or cannot be read; check the path")
    if args.datasets_command == "add-root" and not os.path.isdir(os.path.expanduser(args.path)):
        raise ValueError(f"{args.path} is not a directory; name the folder that holds the captures")
    if args.datasets_command == "import-builtin":
        require_builtin(args.name)
    creates = args.datasets_command in ("import-builtin", "import", "add-root")
    ws = (Workspace.open_or_create if creates else Workspace.open)(Path(args.workspace))
    if args.datasets_command == "import-builtin":
        manifest = ws.register_builtin_dataset(args.name, dataset_id=args.id)
        print(f"registered '{manifest.dataset_id}' ({manifest.display_name}) in {ws.root}")
        return 0
    if args.datasets_command == "import":
        from opendpd.schemas import DatasetOrigin
        from opendpd.services import datasets as ds

        mapping = _pairs("--map", args.map)
        unknown = sorted(set(mapping) - {"I_in", "Q_in", "I_out", "Q_out", "input", "output"})
        if unknown:
            raise ValueError(f"--map does not know {', '.join(unknown)}; the names before '=' are I_in, Q_in, I_out, Q_out, or input, output for .npz")
        from opendpd.schemas.importing import CsvOptions, DatasetImportDefaults
        csv_options = None
        if args.csv_format or args.inspect_csv or args.csv_map or args.csv_header != "auto":
            if mapping:
                raise ValueError("--map cannot be combined with the --csv options or --inspect-csv; use --csv-map ROLE=INDEX")
            csv_options = CsvOptions(format=args.csv_format or "auto", header=args.csv_header,
                                     mapping=_pairs("--csv-map", args.csv_map, int))
        split = DatasetImportDefaults(guard_samples=args.guard, **({"ratios": dict(zip(("train", "val", "test"), args.ratios))} if args.ratios else {}))
        if args.inspect_csv:
            from opendpd.services.csv_import import inspect_csv
            report = inspect_csv(Path(args.path), csv_options, split)[0]
            _print_json(report.model_dump(mode="json"))
            return 0 if report.valid else 1
        manifest = ds.import_dataset(ws, Path(args.path), dataset_id=args.id, display_name=args.name, mapping=mapping,
                                     signal=_signal_from_args(args), origin=DatasetOrigin(args.origin),
                                     guard_samples=args.guard, ratios=split.ratios, csv_options=csv_options,
                                     waveform=Path(args.waveform) if args.waveform else None)
        if args.json:
            _print_json(manifest.model_dump(mode="json"))
        else:
            print(f"imported '{manifest.dataset_id}' ({manifest.n_samples} samples) from {args.path}")
            if manifest.signal.waveform is not None:
                b = manifest.signal.waveform
                print(f"bound to waveform {b.spec.waveform_id} seed {b.spec.seed}: offset {b.input_offset_samples} "
                      f"samples at the waveform clock, correlation {b.correlation:.3f}")
            missing = manifest.missing_metadata()
            if missing:
                print("metadata still missing for evaluation: " + ", ".join(missing))
        return 0
    if args.datasets_command == "analyze":
        from opendpd.services.dataset_analysis import analyze_dataset

        _print_json(analyze_dataset(ws, args.id, args.version).model_dump(mode="json"))
        return 0
    if args.datasets_command == "doctor":
        from opendpd.services import datasets as ds

        report = ds.run_doctor(ws, args.id, args.version)
        if args.json:
            _print_json(report.model_dump(mode="json"))
        else:
            _print_report(report)
        return 0 if not report.evaluation_blocked else 1
    if args.datasets_command == "preprocess":
        from opendpd.schemas import PreprocessingParams
        from opendpd.services import datasets as ds

        params = PreprocessingParams(delay_samples=args.delay, gain_db=args.gain_db, phase_deg=args.phase_deg,
                                     interpolate_non_finite=args.interpolate_non_finite,
                                     remove_outliers=args.remove_outliers,
                                     normalize="peak_input" if args.normalize else "none")
        if not args.preview and not args.version:
            raise ValueError("give the new version a name with --version, or use --preview, which writes nothing")
        if args.preview:
            preview = ds.preview_preprocess(ws, args.id, params, args.base)
            if args.json:
                _print_json(preview)
            else:
                print(f"{preview['n_samples_before']} -> {preview['n_samples_after']} samples; steps: {preview['record']['steps']}")
                from opendpd.schemas import DiagnosticReport
                _print_report(DiagnosticReport.model_validate(preview["report_after"]))
            return 0
        version = ds.create_version(ws, args.id, args.version, params, args.base)
        if args.json:
            _print_json(version.model_dump(mode="json"))
        else:
            print(f"created version '{version.version}' of '{args.id}': {version.n_samples} samples, "
                  f"fit range {version.fit_range}, code {version.code_version}")
        return 0
    if args.datasets_command == "add-root":
        ws.add_import_root(args.name, Path(args.path))
        print(f"import roots: {', '.join(f'{k}={v}' for k, v in ws.import_roots().items())}")
        return 0
    datasets = ws.list_datasets()
    if args.json:
        _print_json([d.model_dump(mode="json") for d in datasets])
    elif not datasets:
        print("no datasets registered; try: opendpd datasets import-builtin DPA_200MHz --workspace ...")
    else:
        for d in datasets:
            missing = d.missing_metadata()
            print(f"{d.dataset_id:<24} {d.origin.value:<9} {d.n_samples or '?':>8} samples  "
                  f"{'metadata missing: ' + ','.join(missing) if missing else 'evaluable'}")
    return 0


def _load_config(args):
    from opendpd.schemas import ExperimentConfig
    from opendpd.services.recipes import instantiate
    from opendpd.services.workspace import read_model

    if args.config:
        ignored = [flag for flag, value in (("--recipe", args.recipe), ("--dataset", args.dataset),
                                            ("--dataset-version", args.dataset_version), ("--pa-run", args.pa_run),
                                            ("--device", args.device), ("--seed", args.seed)) if value is not None]
        if ignored:
            raise ValueError(f"{', '.join(ignored)} cannot be combined with --config; set the value in {args.config} instead")
        return read_model(Path(args.config), ExperimentConfig)
    if args.recipe:
        if not args.dataset:
            raise ValueError("--dataset is required with --recipe")
        config = instantiate(args.recipe, args.dataset, pa_run_id=args.pa_run,
                             device="cpu" if args.device in (None, "auto") else args.device, seed=args.seed, name=args.name)
        if args.dataset_version is not None:
            config.dataset.preprocessing_version = args.dataset_version
        if args.device == "auto":
            config.execution.device = _recommended_device(args, config)
        return config
    raise ValueError("provide --config PATH or --recipe ID --dataset ID")


def _recommended_device(args, config) -> str:
    from opendpd.services.capabilities import recommended_device
    from opendpd.services.experiments import load_resolved, load_run
    from opendpd.services.workspace import Workspace

    models = [config.model.key]
    if config.pa_reference is not None:                  # a DPD trains through this PA
        if not args.workspace:
            raise ValueError("--device auto needs --workspace to read the model of --pa-run")
        ws = Workspace.open(Path(args.workspace))
        load_run(ws, config.pa_reference.run_id)         # says so when there is no such run
        models.append(load_resolved(ws, config.pa_reference.run_id).model.key)
    return recommended_device(models)


def _edit_dataset(args) -> int:
    """The fields of Studio's metadata dialog. What is not given stays as it is."""
    from opendpd.schemas import SignalSpec
    from opendpd.schemas.api import ManifestUpdate
    from opendpd.services.datasets import update_manifest
    from opendpd.services.workspace import Workspace

    ws = Workspace.open(Path(args.workspace))
    before = ws.get_dataset(args.id)
    signal = _signal_options(args)
    both = [name for name in args.unset or [] if SIGNAL_FIELDS[name] in signal]
    if both:
        raise ValueError(f"--{both[0]} and --unset {both[0]} contradict each other")
    signal.update({SIGNAL_FIELDS[name]: None for name in args.unset or []})
    if args.name is not None and not args.name.strip():
        raise ValueError("--name cannot be empty")
    if not signal and args.name is None and args.origin is None and args.notes is None:
        raise ValueError("nothing to change; give at least one of --name, --origin, --notes, --unset or a signal option such as --fs")
    update = ManifestUpdate(display_name=args.name, origin=args.origin, notes=args.notes,
                            signal=SignalSpec(**{**before.signal.model_dump(), **signal}) if signal else None)
    manifest = update_manifest(ws, args.id, signal=update.signal, display_name=update.display_name, origin=update.origin,
                               notes=update.notes)
    if args.json:
        _print_json(manifest.model_dump(mode="json"))
        return 0
    old, new = ({**m.signal.model_dump(), "name": m.display_name, "origin": m.origin.value, "notes": m.notes} for m in (before, manifest))
    changed = [f"  {key}: {old[key]!r} -> {new[key]!r}" for key in new if old[key] != new[key]]
    print("\n".join([f"changed '{args.id}':", *changed] if changed else [f"'{args.id}' already has these values"]))
    missing = manifest.missing_metadata()
    if missing:
        print("metadata still missing for evaluation: " + ", ".join(missing))
    return 0


def _delete(args, plan, delete) -> int:
    """Say what goes, ask on a terminal (elsewhere --yes is the answer), delete."""
    from opendpd.services.workspace import Workspace

    ws = Workspace.open(Path(args.workspace))
    removal = plan(ws, args.id)
    text = sys.stderr if args.json else sys.stdout
    print(f"{'deleting' if args.yes else 'this deletes'} {removal.kind} '{removal.id}' from {ws.root}:", file=text)
    for d in removal.directories:
        print(f"  {d.path}: {d.files} files, {d.size_bytes / 1e6:.1f} MB ({', '.join(d.contents)})", file=text)
    if removal.index_events:
        print(f"  its entry in Studio's run list with {removal.index_events} events", file=text)
    if removal.kind == "dataset":
        print("the file it was imported from is not touched", file=text)
    for record in removal.kept_records:
        print(f"{record} stays", file=text)
    if not args.yes:
        if not sys.stdin.isatty():
            raise ValueError("nothing was deleted: there is no terminal to ask for confirmation on; add --yes to delete without a question")
        print("this cannot be undone. Delete? [y/N] ", end="", file=text, flush=True)
        if sys.stdin.readline().strip().lower() not in ("y", "yes"):
            print("nothing was deleted", file=text)
            return 1
    removal = delete(ws, args.id)
    if args.json:
        _print_json(removal.model_dump(mode="json"))
    else:
        print(f"deleted {removal.kind} '{removal.id}'")
    return 0


def cmd_runs(args) -> int:
    from opendpd.services.experiments import lineage, load_artifacts, load_result, load_run, settled
    from opendpd.services.workspace import Workspace, WorkspaceError

    if args.runs_command == "delete":
        from opendpd.services.removal import delete_run, run_removal
        return _delete(args, run_removal, delete_run)
    ws = Workspace.open(Path(args.workspace))
    if args.runs_command == "show":
        record, artifacts, result = settled(ws, load_run(ws, args.id)), load_artifacts(ws, args.id), load_result(ws, args.id)
        graph = lineage(ws, args.id)
        if args.json:
            _print_json({"run": record.model_dump(mode="json"), "artifacts": artifacts.model_dump(mode="json") if artifacts else None,
                         "result": result.model_dump(mode="json") if result else None, "lineage": graph.model_dump(mode="json")})
            return 0
        print(f"{record.run_id}  {record.status.value}" + (f"  {record.name}" if record.name else ""))
        print(f"  {record.task.value}  model {record.model_key or '-'}  dataset {record.dataset_id or '-'}  device {record.device or '-'}")
        print(f"  created {_when(record.created_at)}  finished {_when(record.finished_at)}")
        if record.error is not None:
            print(f"  error: {record.error.code}: {record.error.message}")
        elif record.status_reason:
            print(f"  reason: {record.status_reason}")
        if result is not None:
            _print_result(result)
        for artifact in artifacts.artifacts if artifacts else []:
            print(f"  file: {artifact.kind.value:<12} {artifact.file.path}")
        for word, links in (("uses", graph.parents), ("used by", graph.children)):
            for link in links:
                print(f"  {word}: {link.run_id} ({link.relation.value})")
        print(f"  folder: {ws.run_dir(args.id)}")
        return 0
    records = []
    for run_id in ws.list_run_ids():
        try:
            records.append(settled(ws, load_run(ws, run_id)))
        except (OSError, ValueError, WorkspaceError):        # one damaged run does not hide the others
            print(f"warning: {ws.run_dir(run_id) / 'run.json'} cannot be read; the run is left out", file=sys.stderr)
    needle = (args.search or "").lower()
    records = [r for r in records if (args.status is None or r.status.value == args.status)
               and any(needle in (text or "").lower() for text in (r.run_id, r.name, r.dataset_id, r.model_key, r.task.value))]
    records.sort(key=lambda r: (r.created_at, r.run_id), reverse=True)
    records = records[:args.limit]
    if args.json:
        _print_json([r.model_dump(mode="json") for r in records])
    elif not records:
        print("no runs match" if args.status or args.search else "no runs yet; start one with: opendpd run --recipe pa-gru-smoke-v1 --dataset ...")
    else:
        for r in records:
            print(f"{r.run_id:<28} {r.status.value:<11} {r.task.value:<17} {r.model_key or '-':<14} {r.dataset_id or '-':<20} "
                  f"{_when(r.created_at)}  {r.name or ''}".rstrip())
    return 0


def _when(moment) -> str:
    return moment.astimezone().strftime("%Y-%m-%d %H:%M") if moment else "-"


def cmd_validate(args) -> int:
    from opendpd.services.config import validate
    from opendpd.services.experiments import validate_experiment
    from opendpd.services.workspace import Workspace

    config = _load_config(args)
    report = validate_experiment(Workspace.open(Path(args.workspace)), config) if args.workspace else validate(config)
    if args.json:
        _print_json(report.to_dict())
    else:
        for w in report.warnings:
            print(f"warning: {w.field}: {w.message}")
        for e in report.errors:
            print(f"error: {e.field}: {e.message}" + (f" ({e.hint})" if e.hint else ""))
        if report.ok:
            print(f"ok: resolved config sha256 {report.resolved.resolution.config_sha256}")
    return 0 if report.ok else 2


def cmd_run(args) -> int:
    from opendpd.schemas import RunStatus
    from opendpd.services.experiments import create_run, execute_run, load_result
    from opendpd.services.removal import is_indexed
    from opendpd.services.workspace import Workspace

    config = _load_config(args)
    ws = Workspace.open(Path(args.workspace))
    record = create_run(ws, config, name=args.name, idempotency_key=args.idempotency_key)
    text = sys.stderr if args.json else sys.stdout      # with --json, stdout carries the JSON document only
    in_studio = args.idempotency_key and record.status == RunStatus.queued and is_indexed(ws, record.run_id)
    if record.status != RunStatus.queued or in_studio:
        print(f"run {record.run_id} already exists for idempotency key {args.idempotency_key!r} "
              f"(status {record.status.value}{', it waits in Studio' if in_studio else ''})", file=text)
    else:
        print(f"run {record.run_id} created in {ws.run_dir(record.run_id)}", file=text)
        with contextlib.redirect_stdout(text):        # the legacy trainer prints progress to stdout
            record = execute_run(ws, record.run_id)
        print(f"run {record.run_id} {record.status.value}", file=text)
    if record.error:
        print(f"  {record.error.code} [{record.error.stage}]: {record.error.message}", file=sys.stderr)
    result = load_result(ws, record.run_id)
    if result is not None:
        _print_result(result, file=text)
    if args.json:
        _print_json({"run": record.model_dump(mode="json"),
                     "result": result.model_dump(mode="json") if result else None})
    return {RunStatus.succeeded: 0, RunStatus.cancelled: 130}.get(record.status, 1)


def _print_output_power(result, file=None) -> None:
    if result.output_power_change_db is not None:
        print("  output RMS power with DPD relative to the same PA surrogate without DPD: "
              f"{result.output_power_change_db:+.2f} dB", file=file or sys.stdout)


def _print_result(result, file=None) -> None:
    file = file or sys.stdout
    print(f"  evidence: {result.evidence_type.value}  profile: {result.metric_profile_id} v{result.metric_profile_version}",
          file=file)
    for m in result.metrics:
        shown = f"{m.value:.4f} {m.unit}" if m.value is not None else f"{m.status.value}: {m.reason}"
        print(f"  {m.name:<9} {shown}", file=file)
    _print_output_power(result, file)
    for lim in result.limitations:
        print(f"  note: {lim}", file=file)


def cmd_profiles(args) -> int:
    from opendpd.core.metric_profiles import list_profiles

    profiles = list_profiles()
    if args.json:
        _print_json([p.model_dump(mode="json") for p in profiles])
        return 0
    for p in profiles:
        flags = (" (frozen)" if p.frozen else "") + f" [validation: {p.validation.value}]"
        print(f"{p.profile_id} v{p.version}{flags}: {p.description}")
        for m in p.metrics:
            print(f"  {m.name:<9} {m.unit:<4} {m.better.value:<6} {m.formula}")
    return 0


def cmd_waveforms(args) -> int:
    from opendpd.core.waveforms import generate, read_package, write_package
    from opendpd.schemas import WaveformSpec

    if args.waveforms_command == "generate":
        spec = WaveformSpec(seed=args.seed, n_subframes=args.subframes)
        wf = generate(spec)
        path = write_package(wf, Path(args.out))
        if args.json:
            _print_json({"path": str(path), "spec": spec.model_dump(mode="json"), "sha256": wf.sha256(),
                         "n_samples": wf.period})
        else:
            print(f"{spec.waveform_id} seed {spec.seed}, {spec.n_subframes} subframes ({wf.period} samples at "
                  f"{spec.sample_rate_hz / 1e6:.2f} MS/s) written to {path.parent}; package sha256 {wf.sha256()[:12]}")
        return 0
    try:
        spec, digest = read_package(Path(args.path))
    except (OSError, ValueError, KeyError) as err:
        print(f"error: {args.path} is not a readable waveform package: {err}", file=sys.stderr)
        return 2
    regenerated = generate(spec).sha256()
    if args.json:
        _print_json({"spec": spec.model_dump(mode="json"), "sha256": digest, "regenerated_sha256": regenerated,
                     "matches": digest == regenerated, "n_samples": spec.n_samples, "n_symbols": spec.n_symbols})
    else:
        print(f"{spec.waveform_id} v{spec.version}: seed {spec.seed}, {spec.n_subframes} subframes, {spec.n_samples} samples at "
              f"{spec.sample_rate_hz / 1e6:.2f} MS/s, {spec.occupied_subcarriers} subcarriers x {spec.n_symbols} symbols, "
              f"{spec.modulation}, {spec.cyclic_prefix} cyclic prefix")
        print(f"package sha256 {digest[:12]}; regenerated {regenerated[:12]} ({'match' if digest == regenerated else 'MISMATCH'})")
    return 0 if digest == regenerated else 1


def cmd_pa_standard_waveforms(args) -> int:
    from opendpd.core.waveforms.pa_standard import catalog

    if args.pa_standard_command == "list":
        source = catalog()
        if args.json:
            _print_json(source.model_dump(mode="json"))
        else:
            for entry in source.signals:
                print(f"{entry.signal_id:<25} {entry.label}")
            print(f"Source  {source.repository_url}\nPaper  {source.paper_url}\nDataset  {source.dataset_url}")
        return 0

    from opendpd.schemas.pa_standard import PAStandardLoad
    from opendpd.services.pa_standard import load_input
    from opendpd.services.workspace import Workspace

    request = PAStandardLoad(signal_id=args.signal_id, symbol_rate_hz=args.symbol_rate_hz)
    result = load_input(Workspace.open_or_create(Path(args.workspace)), request)
    if args.json:
        _print_json(result.model_dump(mode="json"))
    else:
        print(f"{result.dataset_name} ({result.dataset_id})")
        print(f"{result.n_samples:,} complex samples at {result.sample_rate_hz / 1e6:g} MS/s")
    return 0


def cmd_measurements(args) -> int:
    """Import operator-provided captures of a physical PA driven by a run_dpd export and score them (S16)."""
    import contextlib

    from opendpd.schemas import CaptureRef, MeasurementConditions, RunStatus
    from opendpd.services.experiments import create_run, execute_run, load_result
    from opendpd.services.measurements import is_mock_capture, measurement_config, read_capture, stage_capture
    from opendpd.services.workspace import Workspace, read_model

    ws = Workspace.open(Path(args.workspace))
    conditions = read_model(Path(args.conditions), MeasurementConditions)
    columns = tuple(args.columns.split(",")) if args.columns else None
    with_dpd = CaptureRef(path=stage_capture(ws, Path(args.with_dpd)), columns=columns,
                          declared_output_power_dbm=args.power_with)
    without_dpd = CaptureRef(path=stage_capture(ws, Path(args.without_dpd)), columns=columns,
                             declared_output_power_dbm=args.power_without) if args.without_dpd else None
    for ref in filter(None, (with_dpd, without_dpd)):
        read_capture(ws.imports_dir / ref.path, columns)             # refused here, not by a failed run
    mock = args.mock
    if not mock and any(is_mock_capture(ws, Path(p), columns) for p in (args.with_dpd, args.without_dpd) if p):
        mock = True
        print("note: the samples are those of a dry run with the mock adapter; the result is marked mock", file=sys.stderr)
    config = measurement_config(ws, args.apply_run, with_dpd=with_dpd, without_dpd=without_dpd, conditions=conditions,
                                source="mock_adapter" if mock else "manual", playback=args.playback,
                                profile_id=args.profile, name=args.name)
    record = create_run(ws, config)
    with contextlib.redirect_stdout(sys.stderr):
        record = execute_run(ws, record.run_id)
    result = load_result(ws, record.run_id)
    if args.json:
        _print_json({"run": record.model_dump(mode="json"), "result": result.model_dump(mode="json") if result else None})
    else:
        print(f"run {record.run_id} {record.status.value}")
        if record.error:
            print(f"  {record.error.code} [{record.error.stage}]: {record.error.message}", file=sys.stderr)
        if result is not None:
            m = result.measurement
            print(f"  {m.attestation}")
            for c in m.captures:
                print(f"  {c.role.replace('_', ' ')}: delay {c.delay_samples} samples, correlation {c.correlation:.3f}, "
                      f"gain {c.gain_db:+.2f} dB at {c.gain_phase_deg:+.1f} deg, rms {c.rms:.4g} (capture units)")
            if m.level_difference_db is not None:
                print(f"  output level with DPD relative to without: {m.level_difference_db:+.2f} dB")
            _print_result(result)
            for b in result.baselines:
                print(f"  baseline {b.kind}: " + ", ".join(f"{x.name} {x.value:.4f}" if x.value is not None
                                                            else f"{x.name} {x.status.value}" for x in b.metrics))
    return {RunStatus.succeeded: 0, RunStatus.cancelled: 130}.get(record.status, 1)


def cmd_instruments(args) -> int:
    """Instrument adapters (S16): list them, or run the export → play → capture procedure through one (mock only)."""
    from opendpd.instruments import ADAPTERS, InstrumentError, list_adapters, run_capture_session

    if args.instruments_command == "list":
        infos = list_adapters()
        if args.json:
            _print_json([i.model_dump(mode="json") for i in infos])
        else:
            for i in infos:
                rf = "emits RF (needs OPENDPD_ALLOW_RF_OUTPUT=1 and --arm)" if i.rf_output_capable else "no RF output"
                print(f"{i.adapter_id:<8} {i.kind:<5} {rf}; {i.description}; limits: peak {i.default_limits.max_peak_abs:g}, "
                      f"timeout {i.default_limits.timeout_s:g} s, link {i.default_limits.link_timeout_s:g} s")
        return 0

    from datetime import datetime, timezone

    from opendpd.core.measurement import to_iq
    from opendpd.schemas import ArtifactKind
    from opendpd.services.experiments import load_artifacts, load_resolved, load_run
    from opendpd.services.measurements import keep_session_record, read_played
    from opendpd.services.workspace import Workspace, WorkspaceError

    ws = Workspace.open(Path(args.workspace))
    load_run(ws, args.apply_run)
    manifest = load_artifacts(ws, args.apply_run)
    played = manifest.by_kind(ArtifactKind.dpd_output) if manifest else []
    if not played:
        raise WorkspaceError(f"run '{args.apply_run}' has no dpd-output export (it must be a succeeded run_dpd run)")
    x, u = read_played(ws.run_dir(args.apply_run) / played[0].file.path)
    dataset = ws.get_dataset(load_resolved(ws, args.apply_run).dataset.id)
    fs = dataset.signal.sample_rate_hz or 1.0
    adapter = ADAPTERS[args.adapter]()
    out = Path(args.out)
    if not args.arm:
        print(f"RF output stays off: nothing was played. A person arms the session with --arm <operator name>; "
              f"adapter {adapter.info.adapter_id} ({adapter.info.kind}).", file=sys.stderr)
        return 2
    try:
        with_path = run_capture_session(adapter, to_iq(u), fs, operator=args.arm, out=out / "with_dpd.npy",
                                        requested_power_dbm=args.requested_power)
        without_path = run_capture_session(adapter, to_iq(x), fs, operator=args.arm, out=out / "without_dpd.npy",
                                           requested_power_dbm=args.requested_power)
    except InstrumentError as err:
        print(f"aborted (RF output off): {err}", file=sys.stderr)
        return 1
    for path in (with_path, without_path):
        keep_session_record(ws, path)
    conditions = {"pa": adapter.info.description if adapter.info.kind == "mock" else "fill in: device under test",
                  "capture_chain": f"{adapter.info.adapter_id} adapter: generator -> PA -> analyser"
                                   + (" (dry run, no RF)" if adapter.info.kind == "mock" else ""),
                  "sample_rate_hz": fs, "drive": "digital full scale 1.0 into the adapter", "calibration": "none",
                  "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "operator": args.arm,
                  "notes": "written by opendpd instruments dry-run; edit before importing a real measurement"}
    (out / "conditions.json").write_text(json.dumps(conditions, indent=2))
    mock_flag = " --mock" if adapter.info.kind == "mock" else ""
    next_command = (f"opendpd measurements import --apply-run {args.apply_run} --with-dpd {with_path} --without-dpd "
                    f"{without_path} --conditions {out / 'conditions.json'}{mock_flag} --workspace {args.workspace}")
    if args.json:
        _print_json({"adapter": adapter.info.model_dump(mode="json"), "with_dpd": str(with_path),
                     "without_dpd": str(without_path), "conditions": str(out / "conditions.json"),
                     "next_command": next_command})
    else:
        print(f"captured through {adapter.info.adapter_id} ({adapter.info.kind}; RF output off again): {with_path}, {without_path}")
        print(f"conditions template: {out / 'conditions.json'}")
        print(f"next: {next_command}")
    return 0


def cmd_evaluate(args) -> int:
    from opendpd.services.evaluation import evaluate_run
    from opendpd.services.workspace import Workspace

    import contextlib

    from opendpd.core.metric_profiles import get_profile
    from opendpd.schemas import ProfileValidation

    if get_profile(args.profile).validation == ProfileValidation.pending_cross_validation:
        print(f"note: profile {args.profile} is pending cross-validation; its numbers are not standard-conformance "
              "results (docs/protocols/waveform-profiles.md)", file=sys.stderr)
    ws = Workspace.open(Path(args.workspace))
    with contextlib.redirect_stdout(sys.stderr):      # legacy model/loader chatter never pollutes the result
        result = evaluate_run(ws, args.run_id, args.profile)
    if args.json:
        _print_json(result.model_dump(mode="json"))
    else:
        print(f"run {args.run_id} re-evaluated under {args.profile}")
        _print_result(result)
    return 0


def cmd_apply(args) -> int:
    """Apply a trained DPD to the test split (export u = DPD(x)) and score it through a PA surrogate."""
    import contextlib

    from opendpd.schemas import ArtifactKind, RunStatus
    from opendpd.services.experiments import create_run, execute_run, load_artifacts, load_result, load_run
    from opendpd.services.recipes import run_dpd_config
    from opendpd.services.workspace import Workspace

    ws = Workspace.open(Path(args.workspace))
    dpd = load_run(ws, args.dpd_run_id)
    config = run_dpd_config(dpd.dataset_id, args.dpd_run_id, pa_run_id=args.pa, device=args.device)
    record = create_run(ws, config)
    with contextlib.redirect_stdout(sys.stderr):      # legacy step chatter never pollutes the JSON
        record = execute_run(ws, record.run_id)
    manifest = load_artifacts(ws, record.run_id)
    result = load_result(ws, record.run_id)
    if args.json:
        _print_json({"run": record.model_dump(mode="json"),
                     "artifacts": manifest.model_dump(mode="json") if manifest else None,
                     "result": result.model_dump(mode="json") if result else None})
    else:
        print(f"run {record.run_id} {record.status.value}")
        if record.error:
            print(f"  {record.error.code} [{record.error.stage}]: {record.error.message}", file=sys.stderr)
        for artifact in (manifest.by_kind(ArtifactKind.dpd_output) if manifest else []):
            print(f"  u = DPD(x) exported to {ws.run_dir(record.run_id) / artifact.file.path}")
            print("  (a pre-distorted PA *input*; not a PA output and not proof of linearisation)")
        if result is not None:
            _print_result(result)
    return {RunStatus.succeeded: 0, RunStatus.cancelled: 130}.get(record.status, 1)


def cmd_stream(args) -> int:
    """Score a finished PA or DPD run's weights under streaming semantics (its registered streaming variant)."""
    import contextlib

    from opendpd.schemas import RunStatus
    from opendpd.services.experiments import create_run, execute_run, load_result
    from opendpd.services.streaming import describe, stream_config
    from opendpd.services.workspace import Workspace

    ws = Workspace.open(Path(args.workspace))
    config = stream_config(ws, args.run_id, chunk_samples=args.chunk, device=args.device)
    record = create_run(ws, config)
    with contextlib.redirect_stdout(sys.stderr):
        record = execute_run(ws, record.run_id)
    result = load_result(ws, record.run_id)
    if args.json:
        _print_json({"run": record.model_dump(mode="json"), "result": result.model_dump(mode="json") if result else None})
    else:
        print(f"run {record.run_id} {record.status.value}" + (f": {record.error.message}" if record.error else ""))
        if result is not None:
            print(f"  {config.model.key}: " + describe(result.execution.model_dump(mode="json")))
            for m in result.metrics:
                print(f"  {m.name:<10} {m.value if m.value is None else f'{m.value:.4f}'} {m.unit}")
            _print_output_power(result)
            for lim in result.limitations:
                print(f"  - {lim}")
    return {RunStatus.succeeded: 0, RunStatus.cancelled: 130}.get(record.status, 1)


def cmd_export(args) -> int:
    from opendpd.services.packages import export_run
    from opendpd.services.workspace import Workspace

    ws = Workspace.open(Path(args.workspace))
    out = Path(args.out) if args.out else ws.exports_dir / f"{args.run_id}-{args.kind}.zip"
    manifest = export_run(ws, args.run_id, out, kind=args.kind)
    if args.json:
        _print_json({"path": str(out), "manifest": manifest.model_dump(mode="json")})
        return 0
    print(f"{manifest.kind} package written to {out} ({len(manifest.files)} files)")
    for line in manifest.redaction:
        print(f"  redacted: {line}")
    for line in manifest.missing:
        print(f"  not included: {line}")
    print(f"  import with: {manifest.reproduction['import']}")
    return 0


def cmd_import(args) -> int:
    from opendpd.services.packages import import_package, inspect_package
    from opendpd.services.workspace import Workspace

    if args.inspect or not os.path.isfile(args.path):          # neither starts a workspace
        manifest = inspect_package(Path(args.path))
        if args.json:
            _print_json(manifest.model_dump(mode="json"))
        else:
            print(f"valid {manifest.kind} package: run {manifest.run_id} ({manifest.task.value}), "
                  f"{len(manifest.files)} files verified; dataset {manifest.dataset.dataset_id} "
                  f"{'included' if manifest.dataset.included else 'not included'}")
        return 0
    ws = Workspace.open_or_create(Path(args.workspace))
    report = import_package(ws, Path(args.path))
    if args.json:
        _print_json(report.model_dump(mode="json"))
        return 0
    print(f"imported {', '.join(report.imported_runs)} into {ws.root}; dataset {report.dataset_id}: {report.dataset_status}")
    for line in report.missing:
        print(f"  missing: {line}")
    print(f"  {report.note}")
    print(f"  re-evaluate with: {report.evaluate_command}")
    return 0


def cmd_report(args) -> int:
    from opendpd.services.reports import report_html, report_markdown
    from opendpd.services.workspace import Workspace

    ws = Workspace.open(Path(args.workspace))
    body = report_markdown(ws, args.run_id) if args.format == "md" else report_html(ws, args.run_id)
    if args.out:
        Path(args.out).write_text(body, encoding="utf-8")
        print(f"report written to {args.out}")
    else:
        print(body)
    return 0


def cmd_gui(args) -> int:
    from opendpd.studio.launcher import default_workspace, launch

    workspace = Path(args.workspace) if args.workspace else default_workspace()
    if workspace.is_file() or (workspace / "workspace.json").exists():
        import sqlite3

        from opendpd.runtime.db import RunStore
        from opendpd.services.workspace import Workspace, WorkspaceError
        index = Workspace.open(workspace).root / "metadata.sqlite"      # refused here in one line, not by the server's start-up
        try:
            RunStore(index).close()
        except (sqlite3.OperationalError, RuntimeError) as err:         # locked or not writable; of another release
            raise WorkspaceError(f"the run index {index} cannot be used: {err}") from None
        except sqlite3.DatabaseError as err:
            raise WorkspaceError(f"the run index {index} is damaged: {err}; move the file away and start again, "
                                 "Studio builds a new one from the run folders") from None
    mode = "none" if args.no_browser else "browser" if args.browser else "window" if args.window else "auto"
    return launch(workspace, port=args.port, mode=mode)


def cmd_doctor(args) -> int:
    from opendpd.studio.launcher import doctor

    return doctor(Path(args.workspace) if args.workspace else None)


def _plan_outcome(args, plan, runs, expected: int, stopped: bool, noun: str) -> int:
    """Summary and exit code of ``benchmark run`` and ``adaptation run``."""
    from opendpd.schemas import RunStatus

    unfinished = sorted(k for k, r in runs.items() if r.status != RunStatus.succeeded)
    failed = [k for k in unfinished if runs[k].status == RunStatus.failed]
    missing = expected - len(runs)
    if args.json:
        _print_json({"plan_sha256": plan.plan_sha256, "runs": {k: r.run_id for k, r in runs.items()},
                     "failed": unfinished, "missing": missing, "stopped": stopped})
    else:
        without = "not run" if stopped or noun == "runs" else "refused (see the report)"
        print(f"{len(runs) - len(unfinished)} of {expected} {noun} succeeded" + (f"; failed: {', '.join(failed)}" if failed else "")
              + (f"; {missing} {without}" if missing else ""))
        if active := [k for k in unfinished if runs[k].status in (RunStatus.running, RunStatus.cancel_requested)]:
            print(f"still running in another process: {', '.join(active)}")
        if stopped:
            print("stopped by Ctrl+C; run the same command again to continue the plan")
        if failed:
            print(f"failed {noun} are kept and not repeated; --retry-failed gives them a new attempt")
    return 130 if stopped else 0 if not unfinished and not missing else 1


def cmd_benchmark(args) -> int:

    from opendpd.schemas import RunStatus
    from opendpd.services import benchmark as bm
    from opendpd.services.workspace import Workspace

    text = sys.stderr if getattr(args, "json", False) else sys.stdout
    if args.benchmark_command == "plan":
        entries = None
        if args.dpd_models is not None:
            entries = bm.dpd_entries(args.tier, [key.strip() for key in args.dpd_models.split(",")])
        plan = bm.make_plan(args.dataset, tier=args.tier, seeds=args.seeds or bm.DEFAULT_SEEDS, profile_id=args.profile, device=args.device,
                            preprocessing_version=args.version, entries=entries,
                            ws=Workspace.open(Path(args.workspace)) if args.workspace else None)
        bm.write_plan(plan, Path(args.out))
        print(f"plan {plan.plan_sha256[:12]} written to {args.out}: {len(plan.entries)} entries x "
              f"{len(plan.seeds)} seeds, tier {plan.tier}, dataset {plan.dataset.id}")
        if not args.workspace:
            print("note: the dataset and its version were not looked up; --workspace does it before the plan is sealed", file=sys.stderr)
        return 0
    if args.benchmark_command == "run":
        plan = bm.load_plan(Path(args.plan))
        ws = Workspace.open(Path(args.workspace))

        stopped = False

        def on_run(entry_id: str, seed: int, record) -> None:
            nonlocal stopped
            stopped = record.status == RunStatus.cancelled
            print(f"{entry_id} seed {seed}: {record.run_id} {record.status.value}", file=text)

        try:
            with contextlib.redirect_stdout(text):
                runs = bm.run_plan(ws, plan, retry_failed=args.retry_failed, on_run=on_run)
        except KeyboardInterrupt:                     # between two runs
            runs, stopped = bm.find_runs(ws, plan), True
        return _plan_outcome(args, plan, {f"{e}/s{s}": r for (e, s), r in runs.items()},
                             len(plan.entries) * len(plan.seeds), stopped, "runs")
    if args.benchmark_command == "report":
        plan = bm.load_plan(Path(args.plan))
        report = bm.build_report(Workspace.open(Path(args.workspace)), plan)
        from opendpd.services.workspace import write_json_atomic
        write_json_atomic(Path(args.out), report)
        if args.markdown:
            Path(args.markdown).write_text(bm.report_markdown(report), encoding="utf-8")
        missing = sum(len(e.missing_seeds) for e in report.entries)
        print(f"report {report.report_sha256[:12]} written to {args.out} ({len(report.entries)} entries, "
              f"{len(report.seeds)} seeds" + (f", {missing} missing runs" if missing else "") + ")")
        return 0
    if args.benchmark_command == "check":
        check = bm.check_regression(bm.load_report(Path(args.report)), bm.load_baseline(Path(args.baseline)))
        if args.json:
            _print_json(check.model_dump(mode="json"))
        else:
            for item in check.items:
                shown = f"{item.observed:.3f} vs {item.reference:.3f} ± {item.tolerance:.3f}" \
                    if item.observed is not None else "no value"
                print(f"  {item.status:<9} {item.entry_id}/{item.metric}: {shown}")
            print(check.verdict)
        return 1 if check.blocking else 0
    if args.benchmark_command == "baseline":
        baseline = bm.draft_baseline(bm.load_report(Path(args.report)), tolerance_db=args.tolerance_db)
        from opendpd.services.workspace import write_json_atomic
        write_json_atomic(Path(args.out), baseline)
        print(f"draft baseline written to {args.out}; it blocks nothing until approved_by / approved_on are filled "
              "by a maintainer")
        return 0
    return 2


def cmd_deploy(args) -> int:
    """Write a fixed-point-v1 deployment package for a finished GRU run and verify its C99 reference bit for bit."""
    import contextlib

    from opendpd.schemas.common import utcnow
    from opendpd.services.deploy import export_deployment
    from opendpd.services.workspace import Workspace

    ws = Workspace.open(Path(args.workspace))
    out = Path(args.out) if args.out else ws.exports_dir / f"{args.run_id}-deploy-{utcnow().strftime('%Y%m%d-%H%M%S')}.zip"
    with contextlib.redirect_stdout(sys.stderr):
        manifest = export_deployment(ws, args.run_id, out)
    if args.json:
        _print_json({"path": str(out), "manifest": manifest.model_dump(mode="json")})
    else:
        v, r = manifest.verification, manifest.report
        print(f"package written to {out}")
        print(f"  verification ({v.backend}): {v.status}" + (f" — {v.detail}" if v.detail else ""))
        for d in r.quality_loss:
            if d.delta is not None:
                print(f"  {d.name:<10} float {d.float_value:.3f}  fixed {d.fixed_value:.3f}  delta {d.delta:+.3f} {d.unit}")
        res = r.resources
        print(f"  {res.label}: {res.mac_per_sample} MAC/sample, weights {res.weight_bytes} B, state {res.state_bytes} B, "
              f"tables {res.table_bytes} B")
        if r.measured_execution:
            print(f"  {r.measured_execution.label}: {r.measured_execution.samples_per_second:,.0f} samples/s ({r.measured_execution.what})")
    return 0 if manifest.verification.status != "mismatch" else 1


def cmd_export_model(args) -> int:
    """Write a finished run as an ``opendpd-model-v1`` package: weights, manifest and a golden vector, no code."""
    import contextlib

    from opendpd.services.model_export import export_model
    from opendpd.services.workspace import Workspace

    ws = Workspace.open(Path(args.workspace))
    out = Path(args.out) if args.out else ws.exports_dir / f"{args.run_id}.opendpd.zip"
    with contextlib.redirect_stdout(sys.stderr):      # legacy step chatter never pollutes the JSON
        summary = export_model(ws, args.run_id, out)
    if args.json:
        _print_json(summary)
    else:
        print(f"package written to {summary['path']}")
        print(f"  {summary['model']} ({summary['role']}), run {summary['run_id']}, sha256 {summary['sha256']}")
        print("  execution: " + ", ".join(f"{name} {'available' if ok else 'not available'}"
                                          for name, ok in summary["execution"].items()))
        print("  in MATLAB: model = opendpd.load(file); opendpd.verify(model); y = opendpd.apply(model, x)")
    return 0


def cmd_adaptation(args) -> int:
    """conditions-v1 (S17): sealed condition cards, pre-registered adaptation plans and every-cell reports."""
    import contextlib

    from opendpd.schemas import RunStatus, TargetRule
    from opendpd.services import adaptation as ad
    from opendpd.services.workspace import Workspace, WorkspaceError, write_json_atomic

    text = sys.stderr if getattr(args, "json", False) else sys.stdout

    def card_from(spec: str):
        return ad.builtin_card(spec) if spec in ad.BUILTIN_CARDS and not Path(spec).exists() else ad.load_card(Path(spec))

    if args.adaptation_command == "card":
        card = card_from(args.card)
        audits = ad.audit_card(Workspace.open(Path(args.workspace)), card) if args.workspace else []
        if args.out:
            write_json_atomic(Path(args.out), card)
        if args.json:
            _print_json({"card": card.model_dump(mode="json"), "audit": [a.model_dump(mode="json") for a in audits]})
        else:
            print(f"card {card.set_id} ({card.card_sha256[:12]}): {card.device}; dimension {card.dimension}; "
                  f"{len(card.conditions)} conditions" + (f"; written to {args.out}" if args.out else ""))
            for c in card.conditions:
                print(f"  {c.condition_id:<16} {c.role:<7} dataset {c.dataset_id:<24} batch {c.capture_batch}  {c.values}")
            for a in audits:
                print(f"  {a.condition_id:<16} registered: origin {a.origin}, {a.n_samples} samples, train split "
                      f"{a.train_samples}, raw {(a.raw_sha256 or '')[:12]}")
        return 0
    if args.adaptation_command == "plan":
        ws = Workspace.open(Path(args.workspace))
        target = None
        if args.target_threshold is not None and not args.target_metric:
            raise WorkspaceError("--target-metric is required with --target-threshold")
        if args.target_metric:
            if args.target_threshold is None:
                raise WorkspaceError("--target-threshold is required with --target-metric")
            target = TargetRule(metric=args.target_metric, threshold=args.target_threshold, better=args.target_better)
        plan = ad.make_plan(ws, card_from(args.card), pa_recipe=args.pa_recipe, dpd_recipe=args.dpd_recipe,
                            seeds=args.seeds, budgets=args.budgets,
                            tasks=args.tasks.split(",") if args.tasks else None, profile_id=args.profile,
                            device=args.device, target=target)
        ad.write_plan(plan, Path(args.out))
        print(f"plan {plan.plan_sha256[:12]} written to {args.out}: {len(ad.cells_of(plan))} cells x "
              f"{len(plan.seeds)} seeds over {len(plan.condition_set.conditions)} conditions "
              f"({', '.join(plan.tasks)}; budgets {plan.budgets})")
        return 0
    if args.adaptation_command == "run":
        plan = ad.load_plan(Path(args.plan))
        ws = Workspace.open(Path(args.workspace))

        stopped = False

        def on_cell(key: str, record) -> None:
            nonlocal stopped
            stopped = record.status == RunStatus.cancelled
            print(f"{key}: {record.run_id} {record.status.value}", file=text)

        try:
            with contextlib.redirect_stdout(text):
                runs = ad.run_plan(ws, plan, retry_failed=args.retry_failed, on_cell=on_cell)
        except KeyboardInterrupt:                     # between two cells
            runs, stopped = ad.find_runs(ws, plan), True
        return _plan_outcome(args, plan, runs, len(ad.cells_of(plan)) * len(plan.seeds), stopped, "cells")
    if args.adaptation_command == "report":
        plan = ad.load_plan(Path(args.plan))
        ws = Workspace.open(Path(args.workspace))
        report = ad.build_report(ws, plan)
        path = ad.store_report(ws, report)
        if args.out:
            write_json_atomic(Path(args.out), report)
        if args.markdown:
            Path(args.markdown).write_text(ad.report_markdown(report), encoding="utf-8")
        if args.json:
            _print_json(report.model_dump(mode="json"))
        else:
            bar = report.evidence_bar
            without = sum(c.status != "ok" for c in report.cells)
            print(f"report {report.report_sha256[:12]} stored at {path} ({len(report.cells)} cells, {without} without a number); "
                  f"evidence bar {'met' if bar.met else 'NOT met'}: {bar.n_conditions} conditions (bar {bar.min_conditions}), "
                  f"independent batches {bar.independent_batches}, measured origin {bar.measured_origin}")
            for lim in report.limitations:
                print(f"  - {lim}")
        return 0
    return 2


def cmd_leaderboard(args) -> int:
    """leaderboard-v1 (S20): draft, check, seed, add, review and amend; boards are files, nothing leaves the machine."""

    from opendpd.schemas import BenchmarkReport, Review
    from opendpd.services import leaderboard as lb
    from opendpd.services.workspace import Workspace, WorkspaceError, read_model

    def show(result) -> None:
        for item in result.items:
            print(f"  [{item.status:<4}] {item.name}: {item.detail}")

    def recomputed(card, base, by: str):
        with contextlib.redirect_stdout(sys.stderr):      # model initialisation chatter never pollutes --json output
            return lb.recompute(card, base, by=by, kind=args.kind)

    def checked(card, base, board=None):
        rec = recomputed(card, base, args.by or "unnamed") if args.recompute else None
        return lb.check(card, base, board=board, recomputation=rec)

    if args.leaderboard_command == "prepare":
        ws = Workspace.open(Path(args.workspace))
        card, path = lb.prepare(ws, args.runs, Path(args.out), submission_id=args.id, submitter=args.submitter, kind=args.kind)
        print(f"draft {card.submission_id} written to {path}: track {card.track}, {len(card.packages)} share package(s), "
              f"{len(card.result.seeds)} seed(s); fill in every TODO before `opendpd leaderboard check`")
        return 0
    if args.leaderboard_command == "check":
        card = lb.load_card(Path(args.card))
        board = lb.load_board(Path(args.board)) if args.board else None
        result = checked(card, Path(args.card).parent, board)
        if args.json:
            _print_json(result.model_dump(mode="json"))
        else:
            print(f"submission {card.submission_id} ({card.track}): {'passes' if result.passed else 'does NOT pass'} the checklist")
            show(result)
        return 0 if result.passed else 1
    if args.leaderboard_command == "seed":
        if Path(args.out).suffix.lower() == ".md":
            raise WorkspaceError(f"--out {args.out} names the Markdown rendering; name the board's JSON file")
        for path in (Path(args.out), Path(args.out).with_suffix(".md")):
            if path.exists():
                raise WorkspaceError(f"{path} already exists; a new board version is a new file, never an overwrite")
        report = read_model(Path(args.report), BenchmarkReport)
        board = lb.write_board(lb.seed_board(report, board_id=args.board_id, version=args.version, track=args.track,
                                             supersedes=args.supersedes), Path(args.out))
        print(f"{board.label}: {board.board_id} {board.version} ({board.track}) with {len(board.entries)} reference entries "
              f"written to {args.out} (hash {board.board_sha256[:12]})")
        return 0
    if args.leaderboard_command == "add":
        board = lb.load_board(Path(args.board))
        card = lb.load_card(Path(args.card))
        result = checked(card, Path(args.card).parent, board)
        show(result)
        board = lb.write_board(lb.add_entry(board, card, result, by=args.by or card.submitter.name), Path(args.board))
        print(f"entry {card.submission_id} submitted to {board.board_id} {board.version} ({board.label}); a reviewer decides next")
        return 0
    if args.leaderboard_command == "review":
        board = lb.load_board(Path(args.board))
        entry = board.entry(args.entry)
        rec = None
        if args.recompute:
            rec = recomputed(entry.submission, Path(args.board).parent / (args.packages or "."), args.reviewer)
            print(f"  recomputation: {'within' if rec.within_tolerance else 'OUTSIDE'} tolerance: {rec.note}")
        review = Review(reviewer=args.reviewer, kind=args.kind, decision=args.decision, notes=args.notes, recomputation=rec)
        board = lb.write_board(lb.review_entry(board, args.entry, review), Path(args.board))
        entry = board.entry(args.entry)
        print(f"entry {args.entry}: {entry.status}, evidence grade {entry.evidence_grade}; board is a {board.label} "
              f"({board.external_accepted}/{lb.MIN_EXTERNAL_ACCEPTED} external accepted, "
              f"{board.independent_recomputations}/{lb.MIN_INDEPENDENT_RECOMPUTATIONS} independently recomputed)")
        return 0
    if args.leaderboard_command == "amend":
        board = lb.load_board(Path(args.board))
        corrected = result = None
        if args.action == "correct" and args.card:
            corrected = lb.load_card(Path(args.card))
            others = board.model_copy(update={"entries": [e for e in board.entries if e.entry_id != args.entry]})
            result = lb.check(corrected, Path(args.card).parent, board=others)
            show(result)
        board = lb.write_board(lb.amend_entry(board, args.entry, action=args.action, by=args.by, reason=args.reason,
                                              corrected=corrected, result=result), Path(args.board))
        entry = board.entry(args.entry)
        print(f"entry {args.entry}: {entry.status}, evidence grade {entry.evidence_grade}; the previous numbers stay in the history"
              + ("; `opendpd leaderboard review` raises the grade again" if args.action == "correct" else ""))
        return 0
    return 2


def cmd_figures(args) -> int:
    from opendpd.services.figure_bundle import replay_bundle, reproduce_bundle

    if args.figures_command == "replay":
        replay_bundle(Path(args.bundle), Path(args.out))
    else:
        reproduce_bundle(Path(args.bundle), Path(args.workspace))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="opendpd", description="OpenDPD Studio command line")
    parser.add_argument("--version", action="version", version=f"opendpd {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("figures", help="read figure bundles with installed OpenDPD code")
    fp = p.add_subparsers(dest="figures_command", required=True)
    q = fp.add_parser("replay", help="render stored figure data without executing bundled code")
    q.add_argument("bundle")
    q.add_argument("--out", type=_new_directory, required=True)
    q = fp.add_parser("reproduce", help="re-evaluate using the installed implementation")
    q.add_argument("bundle")
    q.add_argument("--workspace", required=True)
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("models", help="list registered models and their capabilities")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("recipes", help="list reference recipes")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_recipes)

    p = sub.add_parser("profiles", help="list metric profiles (the definition behind every score)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_profiles)

    p = sub.add_parser("evaluate", help="re-score a succeeded run under a metric profile from its best checkpoint")
    p.add_argument("run_id")
    p.add_argument("--workspace", required=True)
    p.add_argument("--profile", default="general-spectral-v1")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("apply", help="apply a trained DPD to the test split: export u = DPD(x) and score it through a PA surrogate")
    p.add_argument("dpd_run_id", help="a succeeded train_dpd run")
    p.add_argument("--workspace", required=True)
    p.add_argument("--pa", default=None, help="PA run to simulate through (default: the DPD's training surrogate)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_apply)

    p = sub.add_parser("stream", help="score a finished PA or DPD run under streaming semantics (its registered streaming variant)")
    p.add_argument("run_id", help="a succeeded train_pa or train_dpd run whose model has a streaming variant (gru, gmp)")
    p.add_argument("--workspace", required=True)
    p.add_argument("--chunk", type=int, default=None, help="samples per chunk (default: the contract's 1024)")
    p.add_argument("--device", default="cpu", help="cpu only: streaming variants are computed on the CPU")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_stream)

    p = sub.add_parser("export-model", help="opendpd-model-v1: write a finished run as data (weights, manifest, golden vector) "
                                            "that the OpenDPD toolbox for MATLAB runs without Python")
    p.add_argument("run_id", help="a succeeded train_pa or train_dpd run of gru, tres_gru, gmp, mp_ls or gmp_ls")
    p.add_argument("--workspace", required=True)
    p.add_argument("--out", type=_new_file, default=None, help="package file (default: <workspace>/exports/<run_id>.opendpd.zip)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_export_model)

    p = sub.add_parser("deploy", help="fixed-point-v1: quantise a finished GRU run, write golden vectors and the bit-exact C99 reference")
    p.add_argument("run_id", help="a succeeded train_pa or train_dpd run of a model with export format fixed-point-v1 (gru)")
    p.add_argument("--workspace", required=True)
    p.add_argument("--out", type=_new_file, default=None, help="package zip (default: <workspace>/exports/<run>-deploy-<stamp>.zip)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_deploy)

    p = sub.add_parser("export", help="write a reproducible experiment package (full: private and complete; share: redacted)")
    p.add_argument("run_id")
    p.add_argument("--workspace", required=True)
    p.add_argument("--out", type=_new_file, default=None, help="zip path (default: <workspace>/exports/<run>-<kind>.zip)")
    p.add_argument("--kind", choices=["full", "share"], default="share")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("import", help="verify an experiment package and import it into a workspace")
    p.add_argument("path")
    p.add_argument("--workspace", required=True)
    p.add_argument("--inspect", action="store_true", help="verify only; import nothing")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("report", help="render a report bound to a run's stored result and plot data")
    p.add_argument("run_id")
    p.add_argument("--workspace", required=True)
    p.add_argument("--format", choices=["html", "md"], default="html")
    p.add_argument("--out", type=_new_file, default=None)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("runs", help="list, show and delete the runs of a workspace")
    rn = p.add_subparsers(dest="runs_command", required=True)
    q = rn.add_parser("list", help="list the runs, newest first")
    q.add_argument("--workspace", required=True)
    q.add_argument("--status", default=None,
                   choices=["queued", "running", "succeeded", "failed", "cancel_requested", "cancelled", "interrupted"])
    q.add_argument("--search", default=None, metavar="TEXT", help="part of the id, name, dataset, model or task")
    q.add_argument("--limit", type=_count, default=None, metavar="N", help="at most N runs")
    q.add_argument("--json", action="store_true")
    q = rn.add_parser("show", help="show a run: status, metrics, files, and the runs it uses or that use it")
    q.add_argument("id", metavar="run_id")
    q.add_argument("--workspace", required=True)
    q.add_argument("--json", action="store_true")
    q = rn.add_parser("delete", help="delete a run with its files; refused while it is active or another run needs it")
    q.add_argument("id", metavar="run_id")
    q.add_argument("--workspace", required=True)
    q.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    q.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_runs)

    def signal_options(q) -> None:
        q.add_argument("--fs", type=_finite, default=None, help="sample rate in Hz")
        q.add_argument("--bandwidth", type=_finite, default=None, help="main channel bandwidth in Hz")
        q.add_argument("--bw-sub-ch", dest="bw_sub_ch", type=_finite, default=None)
        q.add_argument("--n-sub-ch", dest="n_sub_ch", type=int, default=None)
        q.add_argument("--nperseg", type=int, default=None)
        q.add_argument("--units", choices=["normalized", "volts", "unknown"], default=None)

    p = sub.add_parser("datasets", help="manage workspace datasets")
    ds = p.add_subparsers(dest="datasets_command", required=True)
    q = ds.add_parser("import-builtin", help="register a packaged dataset in the workspace")
    q.add_argument("name")
    q.add_argument("--workspace", required=True)
    q.add_argument("--id", default=None, help="dataset id (default: slug of the name)")
    q = ds.add_parser("list", help="list workspace datasets")
    q.add_argument("--workspace", required=True)
    q.add_argument("--json", action="store_true")
    q = ds.add_parser("import", help="import a CSV, .npy/.npz or OpenDPD split directory (raw copy + contiguous split)")
    q.add_argument("path")
    q.add_argument("--workspace", required=True)
    q.add_argument("--id", default=None, help="dataset id (default: slug of the file name)")
    q.add_argument("--name", default=None, help="display name")
    q.add_argument("--map", action="append", metavar="LOGICAL=COLUMN",
                   help="column mapping, e.g. --map I_in=tx_i (logical: I_in, Q_in, I_out, Q_out; npz: input, output)")
    signal_options(q)
    q.add_argument("--waveform", default=None, metavar="PACKAGE",
                   help="bind the input column to a reference-waveform package (waveform.json or its directory); "
                        "refused when the input does not correlate with the waveform")
    q.add_argument("--origin", choices=["measured", "synthetic", "unknown"], default="unknown")
    from opendpd.core.splits import DEFAULT_GUARD_SAMPLES
    q.add_argument("--guard", type=int, default=DEFAULT_GUARD_SAMPLES, help="guard samples dropped between splits (>= frame length)")
    q.add_argument("--ratios", type=_finite, nargs=3, metavar=("TRAIN", "VAL", "TEST"), help="contiguous split ratios; defaults come from the shared split protocol")
    q.add_argument("--csv-format", choices=["auto", "complex_pair", "iq_columns"], help="validate the whole paired CSV before importing")
    q.add_argument("--csv-header", choices=["auto", "present", "absent"], default="auto")
    q.add_argument("--csv-map", action="append", metavar="ROLE=INDEX", help="CSV role to zero-based column index (input/output or I_in/Q_in/I_out/Q_out)")
    q.add_argument("--inspect-csv", action="store_true", help="validate the whole CSV and print guidance/split counts without importing")
    q.add_argument("--json", action="store_true")
    q = ds.add_parser("analyze", help="inspect a dataset version: shared measurements and bounded plot data (JSON)")
    q.add_argument("id")
    q.add_argument("--workspace", required=True)
    q.add_argument("--version", default="raw-v1")
    q = ds.add_parser("doctor", help="run Dataset Doctor and store the report")
    q.add_argument("id")
    q.add_argument("--workspace", required=True)
    q.add_argument("--version", default="raw-v1")
    q.add_argument("--json", action="store_true")
    q = ds.add_parser("preprocess", help="preview or create a preprocessing version (raw files are never modified)")
    q.add_argument("id")
    q.add_argument("--workspace", required=True)
    q.add_argument("--version", default=None, help="name of the new version (omit with --preview)")
    q.add_argument("--base", default="raw-v1")
    q.add_argument("--delay", type=_finite, default=0.0, help="output lags input by this many samples")
    q.add_argument("--gain-db", dest="gain_db", type=_finite, default=0.0)
    q.add_argument("--phase-deg", dest="phase_deg", type=_finite, default=0.0)
    q.add_argument("--interpolate-non-finite", dest="interpolate_non_finite", action="store_true")
    q.add_argument("--remove-outliers", dest="remove_outliers", action="store_true")
    q.add_argument("--normalize", action="store_true", help="scale by the input peak of the training split")
    q.add_argument("--preview", action="store_true")
    q.add_argument("--json", action="store_true")
    q = ds.add_parser("edit", help="change the metadata of a dataset (samples and hashes stay as they are)")
    q.add_argument("id")
    q.add_argument("--workspace", required=True)
    q.add_argument("--name", default=None, help="display name")
    q.add_argument("--origin", choices=["measured", "synthetic", "unknown"], default=None)
    q.add_argument("--notes", default=None, help="free text; an empty text clears it")
    signal_options(q)
    q.add_argument("--unset", action="append", choices=[name for name in SIGNAL_FIELDS if name != "units"],
                   help="mark a signal value as unknown again; repeat for several")
    q.add_argument("--json", action="store_true")
    q = ds.add_parser("delete", help="delete a dataset with all its versions; refused while a run uses it")
    q.add_argument("id")
    q.add_argument("--workspace", required=True)
    q.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    q.add_argument("--json", action="store_true")
    q = ds.add_parser("add-root", help="authorise a directory for imports")
    q.add_argument("name")
    q.add_argument("path")
    q.add_argument("--workspace", required=True)
    p.set_defaults(func=cmd_datasets)

    p = sub.add_parser("waveforms", help="generate or inspect reference waveforms and load published PA benchmarks")
    wv = p.add_subparsers(dest="waveforms_command", required=True)
    q = wv.add_parser("generate", help="write a reference-waveform package (waveform.json, x.npy to play in a loop, symbols.npy)")
    q.add_argument("--seed", type=_seed, default=0)
    q.add_argument("--subframes", type=int, default=10, help="length in 1 ms subframes (10 = one frame)")
    q.add_argument("--out", type=_new_directory, required=True, help="package directory")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_waveforms)
    q = wv.add_parser("show", help="print a package's specification and check that it regenerates to the recorded hash")
    q.add_argument("path", help="waveform.json or its directory")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_waveforms)

    q = wv.add_parser("pa-standard", help="list or load published PA Standard Signal Library waveforms")
    pa_standard = q.add_subparsers(dest="pa_standard_command", required=True)
    q = pa_standard.add_parser("list", help="list the packaged benchmark signals")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_pa_standard_waveforms)
    q = pa_standard.add_parser("load", help="save a published reference waveform as a PA input dataset")
    q.add_argument("signal_id")
    q.add_argument("--symbol-rate-hz", type=_finite, help="symbol rate in Hz (required for single-carrier QAM)")
    q.add_argument("--workspace", required=True)
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_pa_standard_waveforms)

    p = sub.add_parser("measurements", help="measured DPD evidence (plan S16): import captures of a physical PA driven by a run_dpd export")
    ms = p.add_subparsers(dest="measurements_command", required=True)
    q = ms.add_parser("import", help="align, score and store operator-provided captures as an evaluate_measured run")
    q.add_argument("--apply-run", required=True, help="the run_dpd run whose dpd-output file was played")
    q.add_argument("--with-dpd", required=True, help="capture of the PA output while u = DPD(x) was played (.csv/.npy/.npz)")
    q.add_argument("--without-dpd", help="capture of the PA output while x was played under the same conditions")
    q.add_argument("--conditions", required=True, help="JSON file with the declared conditions (MeasurementConditions)")
    q.add_argument("--columns", help="I,Q column names or .npz keys when they are not I,Q / I_out,Q_out")
    q.add_argument("--power-with", type=_finite, help="declared output power with DPD (dBm)")
    q.add_argument("--power-without", type=_finite, help="declared output power without DPD (dBm)")
    q.add_argument("--playback", choices=["loop", "single"], default="loop")
    q.add_argument("--profile", help="primary metric profile (default legacy-opendpd-v1; every profile is stored)")
    q.add_argument("--mock", action="store_true", help="the captures come from the mock adapter: the result is marked mock "
                                                                "(automatic when the capture's session record says so)")
    q.add_argument("--name")
    q.add_argument("--workspace", required=True)
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_measurements)

    p = sub.add_parser("instruments", help="instrument adapters with fail-closed safety (plan S16); only the mock ships")
    ins = p.add_subparsers(dest="instruments_command", required=True)
    q = ins.add_parser("list", help="registered adapters, their kind, RF capability and default limits")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_instruments)
    q = ins.add_parser("dry-run", help="export -> arm -> play -> capture -> RF off through an adapter; writes captures + a conditions template")
    q.add_argument("--apply-run", required=True, help="the run_dpd run whose dpd-output file is played")
    q.add_argument("--out", type=_new_directory, required=True, help="directory for with_dpd.npy, without_dpd.npy, session records and conditions.json")
    q.add_argument("--adapter", choices=["mock"], default="mock")
    q.add_argument("--arm", metavar="OPERATOR", help="the person arming the session; without it nothing is played")
    q.add_argument("--requested-power", type=_finite, help="requested output power (dBm), checked against the adapter ceiling")
    q.add_argument("--workspace", required=True)
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_instruments)

    p = sub.add_parser("gui", help="start the local Studio service and open the workbench "
                                   "(a native window when opendpd[desktop] is installed, else your browser)")
    p.add_argument("--workspace", default=None, help="workspace directory (default: $OPENDPD_WORKSPACE or ~/opendpd-workspace)")
    p.add_argument("--port", type=_port, default=None, help="loopback port (default: first free from 8765)")
    surface = p.add_mutually_exclusive_group()
    surface.add_argument("--no-browser", dest="no_browser", action="store_true",
                         help="print the URL only (SSH sessions, servers without a desktop)")
    surface.add_argument("--browser", action="store_true", help="open the system browser even when the native window is available")
    surface.add_argument("--window", action="store_true", help="require the native window; fail when it is not available")
    p.set_defaults(func=cmd_gui)

    p = sub.add_parser("benchmark", help="benchmark-v1: pre-registered plans, per-seed reports, regression checks")
    bm = p.add_subparsers(dest="benchmark_command", required=True)
    q = bm.add_parser("plan", help="write a pre-registered plan: the tier's model matrix x seeds under a fixed budget")
    q.add_argument("--dataset", required=True, help="workspace dataset id")
    q.add_argument("--tier", choices=["cpu_regression", "gpu_full"], default="cpu_regression")
    q.add_argument("--dpd-models", help="comma-separated DPD model keys to compare through one GRU PA per seed "
                                         "instead of the default tier matrix")
    q.add_argument("--seeds", type=_seeds, default=None, help="comma-separated seeds, at least 3 (default 0,1,2)")
    q.add_argument("--profile", default="legacy-opendpd-v1")
    q.add_argument("--device", default="cpu")
    q.add_argument("--version", default="raw-v1", help="dataset preprocessing version")
    q.add_argument("--workspace", default=None, help="look the dataset and its version up here before the plan is sealed")
    q.add_argument("--out", type=_new_file, required=True)
    q = bm.add_parser("run", help="execute every (entry, seed) of a plan in this process; finished runs are reused, "
                                  "interrupted ones get a new attempt")
    q.add_argument("plan")
    q.add_argument("--workspace", required=True)
    q.add_argument("--retry-failed", action="store_true", help="also give failed runs a new attempt")
    q.add_argument("--json", action="store_true")
    q = bm.add_parser("report", help="assemble the hash-bound per-seed report from the stored results")
    q.add_argument("plan")
    q.add_argument("--workspace", required=True)
    q.add_argument("--out", type=_new_file, required=True, help="report JSON")
    q.add_argument("--markdown", type=_new_file, default=None, help="also write a Markdown rendering")
    q = bm.add_parser("check", help="compare a report with a regression baseline (exit 1 when an approved band is left)")
    q.add_argument("report")
    q.add_argument("--baseline", required=True)
    q.add_argument("--json", action="store_true")
    q = bm.add_parser("baseline", help="draft a regression baseline from a report; unapproved until a maintainer signs it")
    q.add_argument("report")
    q.add_argument("--out", type=_new_file, required=True)
    q.add_argument("--tolerance-db", dest="tolerance_db", type=_finite, default=0.5)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("adaptation", help="conditions-v1: multi-condition cards, pre-registered adaptation plans, every-cell reports")
    ap = p.add_subparsers(dest="adaptation_command", required=True)
    q = ap.add_parser("card", help="seal a condition card (a JSON file or a built-in id) and audit it against a workspace")
    q.add_argument("card", help="card JSON path, or a built-in id (`opendpd adaptation card apa-200mhz-batches-v1`)")
    q.add_argument("--workspace", default=None, help="audit: every condition must be a registered dataset from its own capture")
    q.add_argument("--out", type=_new_file, default=None, help="write the sealed card")
    q.add_argument("--json", action="store_true")
    q = ap.add_parser("plan", help="pre-register a plan: entries x tasks x conditions x budgets x seeds; the hash keys every run")
    q.add_argument("card", help="card JSON path or built-in id")
    q.add_argument("--workspace", required=True)
    q.add_argument("--pa-recipe", dest="pa_recipe", required=True, help="PA recipe id (see `opendpd recipes`)")
    q.add_argument("--dpd-recipe", dest="dpd_recipe", default=None, help="DPD recipe id; its surrogate is the PA of the same condition")
    q.add_argument("--seeds", type=_seeds, default=None, help="comma-separated training seeds (default 0)")
    q.add_argument("--budgets", type=_ints, default=None, help="comma-separated few-shot budgets in samples of the target train split (default 2000)")
    q.add_argument("--tasks", default=None, help="comma-separated subset of zero_update,few_shot,full_retrain (default all)")
    q.add_argument("--profile", default="legacy-opendpd-v1")
    q.add_argument("--device", default="cpu")
    q.add_argument("--target-metric", dest="target_metric", default=None, help="what 'reaching the target' means, e.g. NMSE")
    q.add_argument("--target-threshold", dest="target_threshold", type=_finite, default=None)
    q.add_argument("--target-better", dest="target_better", choices=["lower", "higher"], default="lower")
    q.add_argument("--out", type=_new_file, required=True)
    q = ap.add_parser("run", help="execute every cell of a plan in this process; finished runs are reused, interrupted ones "
                                  "get a new attempt, refusals are recorded")
    q.add_argument("plan")
    q.add_argument("--workspace", required=True)
    q.add_argument("--retry-failed", action="store_true", help="also give failed cells a new attempt")
    q.add_argument("--json", action="store_true")
    q = ap.add_parser("report", help="assemble the hash-bound report (every cell, failures included) under <workspace>/adaptation/")
    q.add_argument("plan")
    q.add_argument("--workspace", required=True)
    q.add_argument("--out", type=_new_file, default=None, help="also write the report JSON here")
    q.add_argument("--markdown", type=_new_file, default=None, help="also write a Markdown rendering")
    q.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_adaptation)

    p = sub.add_parser("leaderboard", help="leaderboard-v1: submission cards, the review checklist with recomputation, versioned boards")
    lp = p.add_subparsers(dest="leaderboard_command", required=True)
    q = lp.add_parser("prepare", help="export one share package per run and draft the submission card (statements left TODO)")
    q.add_argument("runs", nargs="+", help="finished run ids of one method on one dataset, one per seed")
    q.add_argument("--workspace", required=True)
    q.add_argument("--out", type=_new_directory, required=True, help="directory for submission.json and the packages")
    q.add_argument("--id", required=True, help="submission id, e.g. mygroup-gru-2026-09")
    q.add_argument("--submitter", required=True, help="the person or group who answers for the submission")
    q.add_argument("--kind", choices=["external", "maintainer"], default="external")
    q = lp.add_parser("check", help="the review checklist (the same for everyone); --recompute re-scores every package in a fresh workspace")
    q.add_argument("card", help="submission.json (packages are resolved next to it)")
    q.add_argument("--board", default=None, help="also refuse duplicates of this board's entries")
    q.add_argument("--recompute", action="store_true")
    q.add_argument("--by", default=None, help="who recomputes")
    q.add_argument("--kind", choices=["external", "maintainer"], default="external")
    q.add_argument("--json", action="store_true")
    q = lp.add_parser("seed", help="a new board version from a hash-bound benchmark-v1 report (the maintainers' reference entries)")
    q.add_argument("report", help="benchmark report JSON")
    q.add_argument("--track", required=True, choices=["pa_modeling", "dpd_surrogate", "dpd_measured"])
    q.add_argument("--board-id", dest="board_id", required=True)
    q.add_argument("--version", required=True, help="e.g. v2026.09; a new version is a new file, never an overwrite")
    q.add_argument("--supersedes", default=None, help="board_sha256 of the previous version")
    q.add_argument("--out", type=_new_file, required=True, help="new board JSON, refused when it or its Markdown rendering (written next to it) exists")
    q = lp.add_parser("add", help="check a submission against the board and add it as `submitted`")
    q.add_argument("board")
    q.add_argument("card")
    q.add_argument("--recompute", action="store_true")
    q.add_argument("--by", default=None)
    q.add_argument("--kind", choices=["external", "maintainer"], default="external")
    q = lp.add_parser("review", help="record a review decision on a submitted or corrected entry; --recompute makes an accepted entry independently recomputed")
    q.add_argument("board")
    q.add_argument("entry")
    q.add_argument("--reviewer", required=True)
    q.add_argument("--kind", choices=["external", "maintainer"], required=True)
    q.add_argument("--decision", choices=["accepted", "rejected", "needs_changes"], required=True)
    q.add_argument("--notes", required=True)
    q.add_argument("--recompute", action="store_true")
    q.add_argument("--packages", default=None, help="directory of the entry's packages, relative to the board (default: next to it)")
    q = lp.add_parser("amend", help="retract or correct an accepted entry; a corrected card passes the checklist and is self-reported until reviewed again; "
                                      "the previous numbers stay in the history")
    q.add_argument("board")
    q.add_argument("entry")
    q.add_argument("--action", choices=["retract", "correct"], required=True)
    q.add_argument("--by", required=True)
    q.add_argument("--reason", required=True)
    q.add_argument("--card", default=None, help="the corrected submission card (correct only; packages are resolved next to it)")
    p.set_defaults(func=cmd_leaderboard)

    p = sub.add_parser("doctor", help="check that the GUI can start: dependencies, frontend assets, workspace, port")
    p.add_argument("--workspace", default=None)
    p.set_defaults(func=cmd_doctor)

    for name, func, help_text in (("validate", cmd_validate, "validate and resolve an experiment config"),
                                  ("run", cmd_run, "run an experiment in this process (headless)")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config", help="experiment config JSON")
        p.add_argument("--recipe", help="reference recipe id (see `opendpd recipes`)")
        p.add_argument("--dataset", help="workspace dataset id (with --recipe)")
        p.add_argument("--dataset-version", default=None, metavar="NAME",
                       help="with --recipe: a version made by `opendpd datasets preprocess` (default: the raw capture)")
        p.add_argument("--pa-run", dest="pa_run", help="PA run id for DPD recipes")
        p.add_argument("--device", default=None, choices=["cpu", "cuda", "mps", "auto"],
                       help="with --recipe (default: cpu); auto takes the detected device recommended for the models of the run")
        p.add_argument("--seed", type=_seed, default=None, help="with --recipe")
        p.add_argument("--name", default=None)
        p.add_argument("--json", action="store_true")
        if name == "run":
            p.add_argument("--workspace", required=True)
            p.add_argument("--idempotency-key", dest="idempotency_key", default=None)
        else:
            p.add_argument("--workspace", default=None, help="bind run references and check the existing workspace")
        p.set_defaults(func=func)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):               # a name the console's code page lacks (Windows) is escaped, as on stderr
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        code = int(args.func(args))
        sys.stdout.flush()                               # a closed pipe is answered here, not at interpreter shutdown
        return code
    except KeyboardInterrupt:
        print("stopped by Ctrl+C", file=sys.stderr)
        return 130
    except BrokenPipeError:                              # the reader left: `opendpd runs list | head`
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1
    except Exception as err:
        from opendpd.cli_errors import explain
        lines = explain(err, args)
        if lines is None:
            raise
        for line in lines:
            print(f"error: {line}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
