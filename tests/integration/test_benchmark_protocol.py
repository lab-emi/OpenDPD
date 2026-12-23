"""benchmark-v1 (plan S12): pre-registered plans with at least three seeds, idempotent execution, hash-bound reports
whose numbers cannot be edited unnoticed, and regression baselines that block only once a human approved them."""

import json
from datetime import date

import pytest
from pydantic import ValidationError

from opendpd.cli import studio_main
from opendpd.runtime.procs import worker_info
from opendpd.schemas import BenchmarkPlan, RunError, RunStatus
from opendpd.services import benchmark as bm
from opendpd.services.experiments import list_runs
from opendpd.services.workspace import Workspace, WorkspaceError, write_json_atomic

pytestmark = pytest.mark.integration

DATASET = "DPA_200MHz"           # measured built-in data: real signals, smoke budgets


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    ws = Workspace.create(tmp_path_factory.mktemp("ws"))
    ws.register_builtin_dataset(DATASET)
    return ws


@pytest.fixture(scope="module")
def plan():
    entries = [e for e in bm.default_entries("cpu_regression") if e.entry_id in ("pa-gru", "dpd-mp-ila")]
    return bm.make_plan("dpa-200mhz", tier="cpu_regression", seeds=(0, 1, 2), entries=entries)


@pytest.fixture(scope="module")
def executed(ws, plan):
    runs = bm.run_plan(ws, plan)
    assert {k for k in runs} == {(e, s) for e in ("pa-gru", "dpd-mp-ila") for s in (0, 1, 2)}
    assert all(r.status == RunStatus.succeeded for r in runs.values())
    return runs


def test_a_plan_needs_three_pre_registered_seeds_and_is_frozen_by_its_hash(tmp_path):
    with pytest.raises(ValidationError, match="at least 3"):
        bm.make_plan("dpa-200mhz", seeds=(0, 1))
    with pytest.raises(ValidationError, match="distinct"):
        bm.make_plan("dpa-200mhz", seeds=(0, 1, 1))
    plan = bm.make_plan("dpa-200mhz")
    assert plan.protocol_id == "benchmark-v1" and [e.entry_id for e in plan.entries] == ["pa-gru", "pa-mp-ls", "dpd-gru", "dpd-mp-ila"]
    assert plan.plan_sha256 == plan.compute_sha256()
    assert bm.make_plan("dpa-200mhz").plan_sha256 == plan.plan_sha256          # created_at is not part of the identity
    assert bm.make_plan("dpa-200mhz", seeds=(0, 1, 3)).plan_sha256 != plan.plan_sha256
    path = tmp_path / "plan.json"
    bm.write_plan(plan, path)
    assert bm.load_plan(path).plan_sha256 == plan.plan_sha256
    edited = json.loads(path.read_text())
    edited["seeds"] = [0, 1, 2, 3]
    path.write_text(json.dumps(edited))
    with pytest.raises(WorkspaceError, match="edited after registration"):
        bm.load_plan(path)
    with pytest.raises(ValidationError, match="pa_entry"):
        BenchmarkPlan(tier="cpu_regression", dataset={"id": "x"}, seeds=[0, 1, 2],
                      entries=[{"entry_id": "d", "task": "train_dpd", "model": {"key": "gru"}, "training": {}}])
    assert len(bm.default_entries("gpu_full")) == 6


def test_names_that_no_run_accepts_are_refused_before_a_plan_is_sealed(ws, tmp_path, capsys):
    """A sealed plan cannot be corrected: a typo would be found only when every run of the matrix is refused."""
    out = tmp_path / "plan.json"
    for flags, said in ((["--profile", "no-such-profile"], "'no-such-profile' is not registered"), (["--device", "tpu"], "'cpu', 'cuda' or 'mps'"),
                        (["--dataset", "../data"], "is not an identifier"),
                        (["--dataset", "missing", "--workspace", str(ws.root)], "dataset 'missing' is not registered"),
                        (["--version", "aligned-v9", "--workspace", str(ws.root)], "has no version 'aligned-v9'"),
                        (["--workspace", str(tmp_path / "no-workspace")], "no-workspace")):
        assert studio_main(["benchmark", "plan", "--dataset", "dpa-200mhz", "--out", str(out), *flags]) == 2
        err = capsys.readouterr().err
        assert said in err and "Traceback" not in err and not out.exists(), flags
    assert not (tmp_path / "no-workspace").exists()
    assert studio_main(["benchmark", "plan", "--dataset", "dpa-200mhz", "--out", str(out)]) == 0
    assert "were not looked up" in capsys.readouterr().err
    assert studio_main(["benchmark", "plan", "--dataset", "dpa-200mhz", "--workspace", str(ws.root), "--out", str(out)]) == 0
    assert capsys.readouterr().err == ""
    assert bm.load_plan(out).plan_sha256 == bm.make_plan("dpa-200mhz").plan_sha256         # looking names up changes no plan
    assert studio_main(["benchmark", "run", str(tmp_path / "absent.json"), "--workspace", str(ws.root)]) == 2
    assert "absent.json" in capsys.readouterr().err


def test_runs_are_keyed_by_the_plan_and_reused_on_a_second_execution(ws, plan, executed):
    before = {r.run_id for r in list_runs(ws)}
    again = bm.run_plan(ws, plan)
    assert {k: r.run_id for k, r in again.items()} == {k: r.run_id for k, r in executed.items()}
    assert {r.run_id for r in list_runs(ws)} == before
    assert executed[("pa-gru", 1)].idempotency_key == bm.run_key(plan, "pa-gru", 1)
    assert bm.find_runs(ws, plan).keys() == executed.keys()


def test_ctrl_c_stops_the_plan_and_the_next_execution_retries_what_did_not_finish(ws, tmp_path, monkeypatch, capsys):
    """A cancelled, interrupted or orphaned run used to occupy its cell for good, and Ctrl+C only skipped to the next one."""
    from opendpd.services import experiments
    from opendpd.services.live import LiveMonitor

    entries = [e.model_copy(update={"training": e.training.model_copy(update={"epochs": 1})})
               for e in bm.default_entries("cpu_regression") if e.entry_id in ("pa-gru", "dpd-mp-ila")]
    plan = bm.make_plan("dpa-200mhz", seeds=(7, 8, 9), entries=entries)
    path = tmp_path / "plan.json"
    bm.write_plan(plan, path)

    def execute(*flags):
        code = studio_main(["benchmark", "run", str(path), "--workspace", str(ws.root), *flags])
        return code, capsys.readouterr().out

    def attempts():
        prefix = f"bench-{plan.plan_sha256[:12]}-"
        return {r.idempotency_key.removeprefix(prefix): r for r in list_runs(ws) if (r.idempotency_key or "").startswith(prefix)}

    def interrupted(*_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(LiveMonitor, "stage", interrupted)
        code, out = execute()
    assert code == 130 and "0 of 6 runs succeeded" in out and "stopped by Ctrl+C" in out
    assert {k: r.status.value for k, r in attempts().items()} == {"pa-gru-s7": "cancelled"}, "no further run is started"

    def failing(ws_, run_id, **kwargs):
        record = experiments.load_run(ws_, run_id)
        if not record.name.endswith("pa-gru seed 8"):
            return experiments.execute_run(ws_, run_id, **kwargs)
        for status in (RunStatus.running, RunStatus.failed):
            record = experiments._transition(record, status)
        record = record.model_copy(update={"finished_at": record.created_at, "error": RunError(code="disk_full", stage="train", message="x")})
        experiments.save_run(ws_, record)
        return record

    with monkeypatch.context() as patch:
        patch.setattr(bm, "execute_run", failing)
        code, out = execute()
    runs = attempts()
    assert code == 1 and "4 of 6 runs succeeded; failed: pa-gru/s8; 1 not run" in out and "--retry-failed" in out
    assert runs["pa-gru-s7"].status == RunStatus.cancelled and runs["pa-gru-s7:attempt-2"].status == RunStatus.succeeded
    assert runs["pa-gru-s7:attempt-2"].parent_run_id == runs["pa-gru-s7"].run_id
    assert runs["dpd-mp-ila-s7"].status == RunStatus.succeeded, "the entry that waited for it runs too"

    # a run whose process is gone is an orphan; one whose process lives is never started twice
    def as_running(key, pid, create_time):
        worker = worker_info().model_copy(update={"pid": pid, "create_time": create_time})
        experiments.save_run(ws, runs[key].model_copy(update={"status": RunStatus.running, "finished_at": None, "result_id": None,
                                                              "exit_code": None, "worker": worker}))
    me = worker_info()
    as_running("dpd-mp-ila-s9", me.pid, me.create_time)
    code, out = execute()
    assert code == 1 and "still running in another process: dpd-mp-ila/s9" in out and set(attempts()) == set(runs)
    as_running("dpd-mp-ila-s9", me.pid, me.create_time - 3600)          # the pid was reused by this process
    code, out = execute()
    runs = attempts()
    assert code == 1 and runs["dpd-mp-ila-s9"].status == RunStatus.interrupted and "ended without" in runs["dpd-mp-ila-s9"].status_reason
    assert runs["dpd-mp-ila-s9:attempt-2"].status == RunStatus.succeeded
    assert runs["pa-gru-s8"].status == RunStatus.failed and "pa-gru-s8:attempt-2" not in runs, "a failed run is not repeated silently"

    code, out = execute("--retry-failed")
    runs = attempts()
    assert code == 0 and "6 of 6 runs succeeded" in out and runs["pa-gru-s8"].status == RunStatus.failed
    report = bm.build_report(ws, plan)
    assert all(not e.missing_seeds for e in report.entries)
    assert [s.run_id for s in report.entries[0].seeds] == [runs[k].run_id for k in ("pa-gru-s7:attempt-2", "pa-gru-s8:attempt-2", "pa-gru-s9")]
    assert len(attempts()) == 9 and execute("--json")[0] == 0 and len(attempts()) == 9


def test_ctrl_c_between_two_runs_is_reported_like_one_during_a_run(ws, plan, executed, tmp_path, monkeypatch, capsys):
    path = tmp_path / "plan.json"
    bm.write_plan(plan, path)

    def interrupted(*_, **__):
        raise KeyboardInterrupt
    monkeypatch.setattr(bm, "entry_config", interrupted)
    try:
        assert studio_main(["benchmark", "run", str(path), "--workspace", str(ws.root), "--json"]) == 130
    except KeyboardInterrupt:                              # would stop pytest itself
        pytest.fail("the interrupt was not handled")
    printed = json.loads(capsys.readouterr().out)
    assert printed["stopped"] is True and len(printed["runs"]) == 6


def test_report_binds_every_number_to_runs_and_hashes_and_reports_each_seed(ws, plan, executed):
    report = bm.build_report(ws, plan)
    assert report.intact and report.plan_sha256 == plan.plan_sha256 and report.seeds == [0, 1, 2]
    pa = next(e for e in report.entries if e.entry_id == "pa-gru")
    dpd = next(e for e in report.entries if e.entry_id == "dpd-mp-ila")
    assert [s.seed for s in pa.seeds] == [0, 1, 2] and pa.missing_seeds == [] and pa.training_path == "gradient"
    assert dpd.training_path == "ila_least_squares" and dpd.fit and dpd.fit["rank"] == dpd.fit["n_coefficients"] == 100
    for s in pa.seeds + dpd.seeds:
        assert s.run_id == executed[(("pa-gru" if s in pa.seeds else "dpd-mp-ila"), s.seed)].run_id
        assert s.config_sha256 and s.checkpoint_sha256 and s.wall_clock_s is not None and "NMSE" in s.metrics
    assert {s.surrogate_run_id for s in dpd.seeds} == {executed[("pa-gru", s)].run_id for s in (0, 1, 2)}
    assert pa.aggregate["NMSE"].n == 3 and pa.aggregate["NMSE"].std is not None
    assert pa.aggregate["NMSE"].min <= pa.aggregate["NMSE"].mean <= pa.aggregate["NMSE"].max
    assert any("not evidence of generality" in n for n in report.notes)
    assert any("equal parameter counts are not equal compute cost" in n for n in report.notes)
    assert report.dataset.raw_sha256 and report.dataset.reported_split == "test" and "physical validation" in report.dataset.statement
    assert "hostname" not in json.dumps(report.machine) and str(ws.root) not in report.model_dump_json()
    md = bm.report_markdown(report)
    assert "| seed | run |" in md and "mean ± std" in md and executed[("pa-gru", 2)].run_id in md
    assert "ila_least_squares" in md and f"report sha256 `{report.report_sha256}`" in md


def test_an_edited_report_is_detected(ws, plan, executed, tmp_path):
    report = bm.build_report(ws, plan)
    path = tmp_path / "report.json"
    write_json_atomic(path, report)
    assert bm.load_report(path).report_sha256 == report.report_sha256
    payload = json.loads(path.read_text())
    payload["entries"][0]["aggregate"]["NMSE"]["mean"] -= 1.0
    path.write_text(json.dumps(payload))
    with pytest.raises(WorkspaceError, match="does not match its report_sha256"):
        bm.load_report(path)


def test_baselines_block_only_when_approved_and_only_for_their_plan(ws, plan, executed):
    report = bm.build_report(ws, plan)
    draft = bm.draft_baseline(report, tolerance_db=0.5)
    assert not draft.approved and draft.plan_sha256 == plan.plan_sha256
    band = draft.entries["pa-gru"]["NMSE"]
    assert band.worse_is == "higher" and band.tolerance >= 0.5
    assert draft.entries["dpd-mp-ila"]["ACLR_AVG"].worse_is == "higher"
    check = bm.check_regression(report, draft)
    assert check.ok and not check.approved and not check.blocking and "advisory" in check.verdict

    approved = draft.model_copy(update={"approved_by": "maintainer", "approved_on": date(2026, 9, 6)})
    assert bm.check_regression(report, approved).ok and not bm.check_regression(report, approved).blocking
    shifted = approved.model_copy(update={"entries": {
        "pa-gru": {"NMSE": band.model_copy(update={"reference": band.reference - 5.0, "tolerance": 0.1})}}})
    check = bm.check_regression(report, shifted)
    assert not check.ok and check.blocking and check.items[0].status == "degraded" and "blocked" in check.verdict
    better = approved.model_copy(update={"entries": {
        "pa-gru": {"NMSE": band.model_copy(update={"reference": band.reference + 5.0, "tolerance": 0.1})}}})
    check = bm.check_regression(report, better)
    assert not check.ok and check.items[0].status == "improved" and "re-approved" in check.verdict
    missing = approved.model_copy(update={"entries": {"pa-gru": {"EVM_X": band}}})
    assert bm.check_regression(report, missing).items[0].status == "missing"
    other = approved.model_copy(update={"plan_sha256": "f" * 64})
    with pytest.raises(WorkspaceError, match="approved for one pre-registered plan"):
        bm.check_regression(report, other)


def test_the_cli_walks_plan_run_report_check_and_exits_nonzero_on_a_blocked_release(ws, plan, executed, tmp_path, capsys):
    root = str(ws.root)
    rc = studio_main(["benchmark", "plan", "--dataset", "dpa-200mhz", "--seeds", "0,1", "--out", str(tmp_path / "bad.json")])
    assert rc == 2 and "at least 3" in capsys.readouterr().err
    bm.write_plan(plan, tmp_path / "plan.json")                       # the module plan (two entries) keeps the test short
    rc = studio_main(["benchmark", "run", str(tmp_path / "plan.json"), "--workspace", root, "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0 and payload["failed"] == [] and len(payload["runs"]) == 6
    rc = studio_main(["benchmark", "report", str(tmp_path / "plan.json"), "--workspace", root,
                      "--out", str(tmp_path / "report.json"), "--markdown", str(tmp_path / "report.md")])
    assert rc == 0 and (tmp_path / "report.md").read_text().startswith("# benchmark-v1 report")
    capsys.readouterr()
    rc = studio_main(["benchmark", "baseline", str(tmp_path / "report.json"), "--out", str(tmp_path / "baseline.json")])
    assert rc == 0
    rc = studio_main(["benchmark", "check", str(tmp_path / "report.json"), "--baseline", str(tmp_path / "baseline.json")])
    out = capsys.readouterr().out
    assert rc == 0 and "advisory" in out and "within" in out
    baseline = json.loads((tmp_path / "baseline.json").read_text())
    baseline["approved_by"], baseline["approved_on"] = "maintainer", "2026-09-06"
    baseline["entries"]["pa-gru"]["NMSE"]["reference"] -= 5.0
    baseline["entries"]["pa-gru"]["NMSE"]["tolerance"] = 0.1
    (tmp_path / "baseline.json").write_text(json.dumps(baseline))
    rc = studio_main(["benchmark", "check", str(tmp_path / "report.json"), "--baseline", str(tmp_path / "baseline.json"), "--json"])
    check = json.loads(capsys.readouterr().out)
    nmse = next(i for i in check["items"] if i["entry_id"] == "pa-gru" and i["metric"] == "NMSE")
    assert rc == 1 and check["blocking"] and nmse["status"] == "degraded"


def test_a_key_collision_cannot_substitute_another_seed_or_enter_a_report(ws):
    from opendpd.services.experiments import create_run
    from opendpd.services.workspace import Conflict
    entry = bm.default_entries("cpu_regression")[0]
    plan = bm.make_plan("dpa-200mhz", seeds=(10, 20, 30), entries=[entry])
    key = bm.run_key(plan, entry.entry_id, 10)
    create_run(ws, bm.entry_config(plan, entry, 20, None), idempotency_key=key)
    for action in (bm.run_plan, bm.build_report):
        with pytest.raises(Conflict, match="different configuration"):
            action(ws, plan)


def test_the_benchmark_leaves_studio_owned_queue_entries_alone(ws, monkeypatch):
    from opendpd.services.experiments import create_run
    entry = bm.default_entries("cpu_regression")[0]
    plan = bm.make_plan("dpa-200mhz", seeds=(11, 21, 31), entries=[entry])
    for seed in plan.seeds:
        create_run(ws, bm.entry_config(plan, entry, seed, None), idempotency_key=bm.run_key(plan, entry.entry_id, seed))
    monkeypatch.setattr(bm, "is_indexed", lambda *_: True)
    monkeypatch.setattr(bm, "execute_run", lambda *_: pytest.fail("the queue belongs to Studio"))
    assert [r.status for r in bm.run_plan(ws, plan).values()] == [RunStatus.queued] * 3


@pytest.mark.parametrize("tier,epochs", [("cpu_regression", 10), ("gpu_full", 150)])
def test_dpd_study_shares_only_the_matching_pa_per_seed(tmp_path, tier, epochs):
    out = tmp_path / "study.json"
    models = ["gru", "tres_gru", "lstm", "tcn", "rvtdcnn", "tres_deltagru"]
    args = ["benchmark", "plan", "--dataset", "dpa-200mhz", "--tier", tier,
            "--seeds", "0,1,2,3,4", "--out", str(out), "--dpd-models"]
    for invalid in ("", "gru, gru", "gru,", "user_template", "unknown", "mp_ls"):
        assert studio_main([*args, invalid]) == 2
        assert not out.exists()
    assert studio_main([*args, ", ".join(models)]) == 0
    plan = bm.load_plan(out)
    pa, *entries = plan.entries
    assert pa.entry_id == "pa-gru" and pa.pa_entry is None
    assert [entry.model.key for entry in entries] == models
    assert plan.seeds == list(range(5)) and plan.intact
    assert all(entry.pa_entry == pa.entry_id for entry in entries)
    assert all(entry.training.epochs == epochs for entry in plan.entries)
    assert len({bm.run_key(plan, entry.entry_id, seed) for entry in plan.entries for seed in plan.seeds}) == 35
