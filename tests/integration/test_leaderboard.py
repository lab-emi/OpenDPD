"""S20: submissions drafted from runs, checked with a recomputation in a fresh workspace, boards seeded from the
hash-bound report, reviews, corrections and retractions with their history, and the label from the entries."""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from opendpd.cli import studio_main
from opendpd.core.measurement import to_iq
from opendpd.schemas import (ArtifactKind, BenchmarkReport, CaptureRef, MeasurementConditions, MetricStatus, Recomputation, Review, RunStatus,
                             SeedScore, SubmissionCard, SubmissionCheck)
from opendpd.schemas.benchmark import canonical_sha256
from opendpd.services import leaderboard as lb
from opendpd.services.experiments import create_run, execute_run
from opendpd.services.measurements import measurement_config, read_played
from opendpd.services.packages import export_run
from opendpd.services.recipes import instantiate, run_dpd_config
from opendpd.services.workspace import Workspace, WorkspaceError, sha256_file
from tests.integration.test_packages import _rewrite_package

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "benchmark" / "regression" / "cpu-regression-dpa-200mhz" / "report.json"
BOARDS = ROOT / "docs" / "leaderboard" / "v2026.09"
STATEMENTS = {"method": {"description": "GRU of the smoke recipe", "licence": "Apache-2.0"},
              "licence": {"code": "Apache-2.0", "weights": "Apache-2.0", "data": "built-in", "redistribution_allowed": True,
                          "statement": "everything redistributable"},
              "conflict_of_interest": "none", "citation": "Test Group 2026", "isolated_validation": "a machine without lab access"}


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    ws = Workspace.create(tmp_path_factory.mktemp("ws"))
    ws.register_builtin_dataset("DPA_200MHz")
    return ws


@pytest.fixture(scope="module")
def runs(ws):
    ids = []
    for seed in (0, 1):
        record = execute_run(ws, create_run(ws, instantiate("pa-gru-smoke-v1", "dpa-200mhz", seed=seed)).run_id)
        assert record.status == RunStatus.succeeded, record.error
        ids.append(record.run_id)
    return ids


@pytest.fixture(scope="module")
def measured(ws, runs):
    """One capture of an applied DPD scored twice: declared as an operator's capture and as the mock adapter's."""
    config = instantiate("dpd-gru-smoke-v1", "dpa-200mhz", pa_run_id=runs[0], seed=0)
    config.training.epochs, config.training.train_samples = 1, 4096
    trained = execute_run(ws, create_run(ws, config).run_id)
    applied = execute_run(ws, create_run(ws, run_dpd_config("dpa-200mhz", trained.run_id)).run_id)
    assert applied.status == RunStatus.succeeded, applied.error
    export = lb.experiments.load_artifacts(ws, applied.run_id).by_kind(ArtifactKind.dpd_output)[0]
    _, u = read_played(ws.run_dir(applied.run_id) / export.file.path)
    (ws.imports_dir / "captures").mkdir(parents=True, exist_ok=True)
    np.save(ws.imports_dir / "captures" / "with.npy", to_iq(np.roll(np.tile(2.0 * (u - 0.12 * np.abs(u) ** 2 * u), 2), 37)))
    conditions = MeasurementConditions(pa="synthetic cubic PA (test)", capture_chain="synthetic", sample_rate_hz=800e6, drive="digital full scale",
                                       calibration="none", measured_at=datetime(2026, 9, 6, 12, 0, tzinfo=timezone.utc), operator="pytest")
    out = {}
    for source in ("manual", "mock_adapter"):
        config = measurement_config(ws, applied.run_id, with_dpd=CaptureRef(path="captures/with.npy"), without_dpd=None, conditions=conditions, source=source)
        record = execute_run(ws, create_run(ws, config).run_id)
        assert record.status == RunStatus.succeeded, record.error
        out[source] = record.run_id
    return out


@pytest.fixture(scope="module")
def submission(ws, runs, tmp_path_factory):
    out = tmp_path_factory.mktemp("submission")
    card, path = lb.prepare(ws, runs, out, submission_id="test-group-gru", submitter="Test Group")
    return card, path


def filled(card: SubmissionCard, **changes) -> SubmissionCard:
    data = card.model_dump(mode="json")
    for key, value in STATEMENTS.items():
        data[key] = {**data[key], **value} if isinstance(value, dict) else value
    for key, value in changes.items():
        data[key] = {**data[key], **value} if isinstance(value, dict) else value
    return SubmissionCard.model_validate(data)


def edited(card: SubmissionCard, edit) -> SubmissionCard:
    data = card.model_dump(mode="json")
    edit(data)
    return SubmissionCard.model_validate(data)


def item(result: SubmissionCheck, name: str):
    return next(i for i in result.items if i.name == name)


def test_prepare_drafts_the_card_from_the_runs_and_the_check_blocks_on_todo_statements(submission, runs):
    card, path = submission
    assert card.track == "pa_modeling" and [s.run_id for s in card.result.seeds] == runs and [s.seed for s in card.result.seeds] == [0, 1]
    assert len(card.packages) == 2 and all((path.parent / p.path).exists() for p in card.packages)
    assert card.result.metrics["NMSE"].n == 2 and card.data.availability == "public" and card.data.raw_sha256
    assert card.model.n_parameters == 1911 and card.result.seeds[0].checkpoint_sha256
    result = lb.check(card, path.parent)
    assert not result.passed
    assert next(i for i in result.items if i.name == "statements").status == "fail"
    assert next(i for i in result.items if i.name == "packages").status == "ok"
    assert next(i for i in result.items if i.name == "seeds").status == "warn"
    good = lb.check(filled(card), path.parent)
    assert good.passed and {i.name: i.status for i in good.items}["licence"] == "ok"


def test_the_check_recomputes_every_package_in_a_fresh_workspace_and_catches_an_edited_number(submission, tmp_path):
    card, path = submission
    card = filled(card)
    rec = lb.recompute(card, path.parent, by="Reviewer", kind="external", workspace=tmp_path / "fresh")
    assert rec.within_tolerance and rec.max_abs_delta == 0.0 and "2 package(s)" in rec.note
    assert (tmp_path / "fresh" / "runs" / card.packages[0].run_id / "run.json").exists()
    data = card.model_dump(mode="json")
    data["result"]["seeds"][0]["metrics"]["NMSE"] -= 0.5
    edited = SubmissionCard.model_validate(data)
    bad = lb.recompute(edited, path.parent, by="Reviewer", kind="external", workspace=tmp_path / "fresh2")
    assert not bad.within_tolerance and bad.max_abs_delta == pytest.approx(0.5)
    assert not lb.check(edited, path.parent, recomputation=bad).passed
    assert "rounds differently" not in bad.note
    data["result"]["resources"]["device"] = "mps"             # the limit stays; the note names a likely reason
    other = lb.recompute(SubmissionCard.model_validate(data), path.parent, by="Reviewer", kind="external", workspace=tmp_path / "fresh3")
    assert not other.within_tolerance and "trained on mps, re-scored on cpu: an accelerator rounds differently" in other.note
    # a package that is not the card's is caught before any recomputation
    data = card.model_dump(mode="json")
    data["packages"][0]["sha256"] = "0" * 64
    assert "sha256 differs" in next(i for i in lb.check(SubmissionCard.model_validate(data), path.parent).items if i.name == "packages").detail


def test_an_edited_aggregate_blocks_the_check_and_the_recomputation(submission, tmp_path, capsys):
    card, path = submission
    card = filled(card)
    forged = edited(card, lambda d: d["result"]["metrics"]["NMSE"].update(mean=-99.0))
    assert lb.check(card, path.parent).passed and not lb.check(forged, path.parent).passed
    failed = item(lb.check(forged, path.parent), "aggregate")
    assert failed.status == "fail" and "NMSE: mean is -99.0, the per-seed values give" in failed.detail
    # every per-seed value reproduces exactly, so only the aggregate can stop the recomputation
    rec = lb.recompute(forged, path.parent, by="Reviewer", kind="external", workspace=tmp_path / "fresh")
    assert rec.max_abs_delta == 0.0 and not rec.within_tolerance and "NMSE: mean is -99.0" in rec.note
    (path.parent / "forged.json").write_text(forged.model_dump_json(), encoding="utf-8")
    assert studio_main(["leaderboard", "check", str(path.parent / "forged.json")]) == 1
    assert "[fail] aggregate" in capsys.readouterr().out

    for change in (lambda d: d["result"]["metrics"]["IBE"].update(std=0.0), lambda d: d["result"]["metrics"]["IBE"].update(std=None),
                   lambda d: d["result"]["metrics"]["IBE"].update(min=-99.0), lambda d: d["result"]["metrics"]["IBE"].update(max=float("nan")),
                   lambda d: d["result"]["metrics"].pop("IBE"), lambda d: d["result"]["seeds"][0]["metrics"].pop("IBE"),
                   lambda d: d["result"]["seeds"][0]["metrics"].update(IBE=float("nan"))):
        failed = item(lb.check(edited(card, change), path.parent), "aggregate")
        assert failed.status == "fail" and "IBE" in failed.detail and "NMSE" not in failed.detail


def test_every_seed_needs_the_package_of_its_own_run(submission):
    card, path = submission
    card = filled(card)

    def invented_seed(data):
        extra = {**data["result"]["seeds"][0], "seed": 7, "run_id": "run-never-packaged"}
        extra["metrics"] = {name: -99.0 for name in extra["metrics"]}
        data["result"]["seeds"].append(extra)
        stats = lb.aggregate([SeedScore.model_validate(s) for s in data["result"]["seeds"]])
        data["result"]["metrics"] = {name: s.model_dump() for name, s in stats.items()}

    padded = edited(card, invented_seed)
    result = lb.check(padded, path.parent)
    assert not result.passed
    assert item(result, "aggregate").status == "ok" and item(result, "seeds").status == "ok"
    assert item(result, "packages").status == "fail" and "seed 7: no share package for run run-never-packaged" in item(result, "packages").detail
    rec = lb.recompute(padded, path.parent, by="Reviewer", kind="external")
    assert not rec.within_tolerance and "no share package" in rec.note
    relabelled = edited(card, lambda d: d["result"]["seeds"][1].update(seed=5))
    assert not lb.check(relabelled, path.parent).passed
    assert "seed number differs from seed 5" in item(lb.check(relabelled, path.parent), "packages").detail


def test_a_metric_without_a_value_on_every_seed_is_left_out_of_the_aggregate(ws, runs, tmp_path, monkeypatch):
    stored = lb.experiments.load_result

    def ibe_failed_on_the_second_seed(ws, run_id, *args):
        result = stored(ws, run_id, *args)
        if run_id != runs[1]:
            return result
        return result.model_copy(update={"metrics": [
            m if m.name != "IBE" else m.model_copy(update={"value": None, "status": MetricStatus.failed, "reason": "test"}) for m in result.metrics]})

    monkeypatch.setattr(lb.experiments, "load_result", ibe_failed_on_the_second_seed)
    card, path = lb.prepare(ws, runs, tmp_path, submission_id="partial", submitter="Test Group")
    assert card.result.seeds[0].metrics["IBE"] is not None and card.result.seeds[1].metrics["IBE"] is None
    assert "IBE" not in card.result.metrics and card.result.metrics["NMSE"].n == 2
    assert item(lb.check(card, path.parent), "aggregate").status == "ok"


def test_the_recomputation_covers_every_metric_of_the_profile(submission, monkeypatch):
    card, path = submission
    card = filled(card)

    def without_ibe(data):
        for seed in data["result"]["seeds"]:
            seed["metrics"].pop("IBE")
        data["result"]["metrics"].pop("IBE")

    # a metric taken off the card is consistent with the aggregate, but it is not what the package gives
    selective = edited(card, without_ibe)
    assert lb.check(selective, path.parent).passed
    rec = lb.recompute(selective, path.parent, by="Reviewer", kind="external")
    assert not rec.within_tolerance and rec.max_abs_delta == 0.0 and rec.note.count("IBE has a value only in the recomputation") == 2

    # a metric the profile cannot score is None on both sides: that is agreement, not a failed recomputation
    scored = lb.evaluate_run

    def ibe_not_applicable(*args):
        result = scored(*args)
        return result.model_copy(update={"metrics": [
            m if m.name != "IBE" else m.model_copy(update={"value": None, "status": MetricStatus.not_applicable, "reason": "test"}) for m in result.metrics]})

    monkeypatch.setattr(lb, "evaluate_run", ibe_not_applicable)
    rec = lb.recompute(card, path.parent, by="Reviewer", kind="external")
    assert not rec.within_tolerance and "IBE has a value only on the card" in rec.note
    unavailable = edited(card, lambda d: (without_ibe(d), [s["metrics"].update(IBE=None) for s in d["result"]["seeds"]]))
    rec = lb.recompute(unavailable, path.parent, by="Reviewer", kind="external")
    assert rec.within_tolerance and "IBE" not in rec.note


def test_the_checked_in_boards_and_the_example_card_pass_the_aggregate_check():
    seen = 0
    for path in sorted(BOARDS.glob("*.json")):
        for entry in lb.load_board(path).entries:
            assert lb.check(entry.submission, path.parent).passed
            seen += 1
    assert seen == 4
    example = ROOT / "docs" / "community" / "submission-example.json"
    assert item(lb.check(lb.load_card(example), example.parent), "aggregate").status == "ok"


def test_mock_evidence_is_refused_by_prepare_and_by_check(ws, measured, submission, tmp_path, capsys):
    card, path = lb.prepare(ws, [measured["manual"]], tmp_path, submission_id="measured", submitter="Test Group")
    card = filled(card)
    assert card.track == "dpd_measured" and lb.check(card, path.parent).passed
    assert lb.recompute(card, path.parent, by="Reviewer", kind="external").within_tolerance
    mock = measured["mock_adapter"]
    assert studio_main(["leaderboard", "prepare", mock, "--workspace", str(ws.root), "--out", str(tmp_path / "mock"), "--id", "mock",
                        "--submitter", "Test Group"]) == 2
    assert "mock evidence" in capsys.readouterr().err and not list((tmp_path / "mock").glob("*"))

    # a card written by hand around the exported mock run: nothing on it says mock, the package does
    package = tmp_path / f"{mock}-share.zip"
    export_run(ws, mock, package, kind="share")

    def card_around(run_id: str, package: Path) -> SubmissionCard:
        def edit(data):
            data["result"]["seeds"][0].update(run_id=run_id, config_sha256=lb.experiments.load_run(ws, run_id).config_sha256)
            data["packages"] = [{"path": package.name, "sha256": sha256_file(package), "run_id": run_id}]
        return edited(card, edit)

    by_hand = card_around(mock, package)
    result = lb.check(by_hand, tmp_path)
    assert not result.passed and [i.name for i in result.items if i.status == "fail"] == ["packages"]
    assert item(result, "packages").detail == f"{package.name}: mock evidence: the captures come from the mock instrument adapter, not from a physical PA"
    rec = lb.recompute(by_hand, tmp_path, by="Reviewer", kind="external")
    assert not rec.within_tolerance and "mock evidence" in rec.note

    # the configuration or the result alone is enough, and an unreadable result does not pass as real
    export_run(ws, measured["manual"], tmp_path / "manual.zip", kind="share")
    for source, content, expected in ((mock, {"is_mock": False}, "mock evidence"), (measured["manual"], {"is_mock": True}, "mock evidence"),
                                      (measured["manual"], ["no result"], "cannot be read")):
        def replace_result(members):
            name = f"run/{source}/result.json"
            members[name] = json.dumps({**json.loads(members[name]), **content} if isinstance(content, dict) else content).encode()

        _rewrite_package(package if source == mock else tmp_path / "manual.zip", tmp_path / "edited.zip", replace_result)
        failed = item(lb.check(card_around(source, tmp_path / "edited.zip"), tmp_path), "packages")
        assert failed.status == "fail" and expected in failed.detail


def test_a_measured_card_is_backed_by_packages_of_measurement_runs(ws, measured, submission, tmp_path):
    surrogate, path = submission
    relabelled = edited(filled(surrogate), lambda d: (d.update(track="dpd_measured"), d["result"].update(evidence_type="dpd_measured")))
    failed = item(lb.check(relabelled, path.parent), "packages")
    assert failed.status == "fail" and "a train_pa run is not evidence for the dpd_measured track" in failed.detail
    card, path = lb.prepare(ws, [measured["manual"]], tmp_path, submission_id="measured", submitter="OpenDPD", kind="maintainer")
    without_packages = edited(filled(card), lambda d: d.update(packages=[], benchmark_report_sha256="a" * 64))
    failed = item(lb.check(without_packages, path.parent), "packages")
    assert failed.status == "fail" and "holds no measured runs" in failed.detail


def test_a_board_seeded_from_the_report_is_a_reference_benchmark_whose_entries_trace_to_the_report(tmp_path):
    report = BenchmarkReport.model_validate(json.loads(REPORT.read_text()))
    board = lb.seed_board(report, board_id="pa", version="v-test", track="pa_modeling")
    assert board.label == "reference benchmark" and {e.entry_id for e in board.entries} == {"pa-gru", "pa-mp-ls"}
    entry = board.entry("pa-gru")
    assert entry.status == "accepted" and entry.evidence_grade == "self_reported" and entry.reviews == []
    assert entry.submission.benchmark_report_sha256 == report.report_sha256 and len(entry.submission.result.seeds) == 3
    assert entry.submission.result.seeds[0].checkpoint_sha256 and entry.submission.data.raw_sha256 == report.dataset.raw_sha256
    surrogate = lb.seed_board(report, board_id="dpd", version="v-test", track="dpd_surrogate")
    assert {e.entry_id for e in surrogate.entries} == {"dpd-gru", "dpd-mp-ila"}
    assert any("surrogate" in f for f in surrogate.entry("dpd-gru").submission.failure_conditions)
    with pytest.raises(ValueError, match="not open"):
        lb.seed_board(report, board_id="x", version="v-test", track="deployment")
    edited = report.model_copy(update={"seeds": [0, 1, 2, 3]})
    with pytest.raises(ValueError, match="not intact"):
        lb.seed_board(edited, board_id="x", version="v-test", track="pa_modeling")
    # a report aggregates a metric over the seeds that have it; the board shows it only when every seed does
    first = next(e for e in report.entries if e.entry_id == "pa-gru")
    seeds = [first.seeds[0].model_copy(update={"metrics": {**first.seeds[0].metrics, "EVM": None}}), *first.seeds[1:]]
    partial = report.model_copy(update={"entries": [first.model_copy(update={"seeds": seeds, "aggregate": lb.aggregate(seeds)})]}).sealed()
    card = lb.seed_board(partial, board_id="x", version="v-test", track="pa_modeling").entry("pa-gru").submission
    assert "EVM" not in card.result.metrics and card.result.metrics["NMSE"] == first.aggregate["NMSE"]
    assert item(lb.check(card, tmp_path), "aggregate").status == "ok"
    written = lb.write_board(board, tmp_path / "boards" / "pa.json")
    assert written.intact and lb.load_board(tmp_path / "boards" / "pa.json").board_sha256 == written.board_sha256
    assert (tmp_path / "boards" / "pa.md").read_text().startswith("# pa v-test — reference benchmark")


def test_seeding_never_overwrites_a_board_or_a_document(tmp_path, capsys):
    def seed(out: Path) -> int:
        return studio_main(["leaderboard", "seed", str(REPORT), "--track", "pa_modeling", "--board-id", "pa", "--version", "v-test", "--out", str(out)])

    out = tmp_path / "v-test" / "pa.json"
    assert seed(out) == 0
    capsys.readouterr()
    assert studio_main(["leaderboard", "amend", str(out), "nobody", "--action", "retract", "--by", "M", "--reason", "r"]) == 2
    assert capsys.readouterr().err == "error: board pa v-test has no entry 'nobody'\n"
    board = lb.load_board(out)
    assert board.board_id == "pa" and len(board.entries) == 2
    lb.write_board(lb.amend_entry(board, "pa-gru", action="retract", by="Maintainer", reason="history that must survive"), out)
    before = {p: p.read_bytes() for p in (out, out.with_suffix(".md"))}
    capsys.readouterr()
    assert seed(out) == 2 and "already exists" in capsys.readouterr().err
    assert {p: p.read_bytes() for p in before} == before
    (tmp_path / "README.md").write_text("notes", encoding="utf-8")
    assert seed(tmp_path / "README.json") == 2 and not (tmp_path / "README.json").exists()
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == "notes"
    # the rendering would replace the board that was just written
    assert seed(tmp_path / "board.md") == 2 and not (tmp_path / "board.md").exists()


def test_a_board_edited_after_it_was_sealed_is_refused_instead_of_sealed_again(submission, tmp_path, capsys):
    card, path = submission
    (path.parent / "filled.json").write_text(filled(card).model_dump_json(), encoding="utf-8")
    board_path = tmp_path / "pa.json"
    report = BenchmarkReport.model_validate(json.loads(REPORT.read_text()))
    sealed = lb.write_board(lb.seed_board(report, board_id="pa", version="v-test", track="pa_modeling"), board_path)
    text = board_path.read_text(encoding="utf-8")

    def store(edit) -> bytes:
        data = json.loads(text)
        edit(data)
        board_path.write_text(json.dumps(data), encoding="utf-8")
        return board_path.read_bytes()

    for change in (lambda d: d["entries"][0]["submission"]["result"]["metrics"]["NMSE"].update(mean=-99.0),
                   lambda d: d["entries"][0].update(evidence_grade="independently_recomputed"),
                   lambda d: d["entries"][0]["history"].clear(), lambda d: d.update(board_sha256=None)):
        before = store(change)
        with pytest.raises(WorkspaceError, match="does not match its board_sha256"):
            lb.load_board(board_path)
        for command in (["check", str(path.parent / "filled.json"), "--board", str(board_path)], ["add", str(board_path), str(path.parent / "filled.json")],
                        ["review", str(board_path), "pa-gru", "--reviewer", "R", "--kind", "external", "--decision", "accepted", "--notes", "n"],
                        ["amend", str(board_path), "pa-gru", "--action", "retract", "--by", "M", "--reason", "r"]):
            assert studio_main(["leaderboard", *command]) == 2 and "does not match its board_sha256" in capsys.readouterr().err
        assert board_path.read_bytes() == before

    # another layout of the same content is not an edit, nor is a file of a release that did not know a field yet
    store(lambda d: None)
    assert lb.load_board(board_path) == sealed

    def older_release(data):
        del data["supersedes"], data["board_sha256"]
        data["board_sha256"] = canonical_sha256(data)

    store(older_release)
    assert lb.load_board(board_path).entries == sealed.entries


def test_a_board_that_could_not_be_loaded_again_is_not_written(submission, tmp_path):
    card, _ = submission
    board = lb.write_board(lb.Leaderboard(board_id="pa", version="v-test", track="pa_modeling"), tmp_path / "pa.json")
    before = (tmp_path / "pa.json").read_bytes()
    odd = edited(filled(card), lambda d: d["result"]["resources"].update(mean_wall_clock_s=float("nan")))
    board = lb.add_entry(board, odd, SubmissionCheck(submission_id="simulated", items=[]), by="Test Group")
    with pytest.raises(ValueError, match="would not load again"):
        lb.write_board(board, tmp_path / "pa.json")
    assert (tmp_path / "pa.json").read_bytes() == before and lb.load_board(tmp_path / "pa.json").entries == []


def test_review_correction_and_retraction_keep_history_and_the_bar_counts_external_entries_only(submission):
    card, path = submission
    report = BenchmarkReport.model_validate(json.loads(REPORT.read_text()))
    board = lb.seed_board(report, board_id="pa", version="v-test", track="pa_modeling")
    ok = Recomputation(by="Independent Reviewer", kind="external", within_tolerance=True, max_abs_delta=0.0, note="reproduced")
    board = lb.add_entry(board, filled(card, submission_id="ext-0", submitter={"name": "Group 0", "kind": "external"}),
                         lb.check(filled(card, submission_id="ext-0"), path.parent, board=board), by="Group 0")
    assert board.entry("ext-0").status == "submitted"
    with pytest.raises(ValueError, match="already on the board"):
        lb.add_entry(board, filled(card, submission_id="ext-1"), lb.check(filled(card, submission_id="ext-1"), path.parent, board=board), by="x")
    # the other external groups are simulated with a passed checklist: one workspace has one set of packages
    passed = SubmissionCheck(submission_id="simulated", items=[])
    for i in (1, 2):
        this = filled(card, submission_id=f"ext-{i}", submitter={"name": f"Group {i}", "kind": "external"})
        board = lb.add_entry(board, this, passed, by=f"Group {i}")
    with pytest.raises(ValueError, match="outside the tolerance"):
        lb.review_entry(board, "ext-0", Review(reviewer="R", kind="maintainer", decision="accepted", notes="no",
                                               recomputation=ok.model_copy(update={"within_tolerance": False})))
    board = lb.review_entry(board, "ext-0", Review(reviewer="Maintainer", kind="maintainer", decision="accepted", notes="checklist"))
    assert board.entry("ext-0").evidence_grade == "reviewed" and board.label == "reference benchmark"
    board = lb.review_entry(board, "ext-1", Review(reviewer="Independent Reviewer", kind="external", decision="accepted",
                                                   notes="recomputed", recomputation=ok))
    with pytest.raises(ValueError, match="cannot review their own submission"):
        lb.review_entry(board, "ext-2", Review(reviewer="Group 2", kind="external", decision="accepted", notes="self",
                                               recomputation=ok.model_copy(update={"by": "Group 2"})))
    board = lb.review_entry(board, "ext-2", Review(reviewer="Maintainer", kind="maintainer", decision="accepted",
                                                   notes="checklist only; submitter recomputed",
                                                   recomputation=ok.model_copy(update={"by": "Group 2"})))
    assert board.entry("ext-1").evidence_grade == "independently_recomputed"
    assert board.entry("ext-2").evidence_grade == "reviewed", "a recomputation by the submitter is not independent"
    assert board.external_accepted == 3 and board.independent_recomputations == 1 and board.label == "reference benchmark"
    with pytest.raises(ValueError, match="cannot become accepted"):
        lb.review_entry(board, "ext-2", Review(reviewer="Maintainer", kind="maintainer", decision="accepted", notes="again"))
    this = filled(card, submission_id="ext-3", submitter={"name": "Group 3", "kind": "external"})
    board = lb.add_entry(board, this, passed, by="Group 3")
    board = lb.review_entry(board, "ext-3", Review(reviewer="Independent Reviewer", kind="external", decision="accepted",
                                                   notes="recomputed", recomputation=ok))
    assert board.independent_recomputations == 2 and board.label == "community leaderboard"
    # corrections keep the previous numbers; retractions un-rank; both stay in the history
    corrected = filled(card, submission_id="ext-3", submitter={"name": "Group 3", "kind": "external"},
                       failure_conditions=["fails above 30 dBm"])
    board = lb.amend_entry(board, "ext-3", action="correct", by="Group 3", reason="failure conditions added", corrected=corrected, result=passed)
    assert board.entry("ext-3").status == "corrected" and board.entry("ext-3").ranked
    assert board.entry("ext-3").evidence_grade == "self_reported" and board.label == "reference benchmark", "nobody recomputed the corrected card"
    assert board.entry("ext-3").history[-1].previous_metrics["NMSE"].mean == card.result.metrics["NMSE"].mean
    again = Review(reviewer="Independent Reviewer", kind="external", decision="accepted", notes="recomputed again", recomputation=ok)
    restored = lb.review_entry(board, "ext-3", again)
    assert restored.entry("ext-3").status == "accepted" and restored.entry("ext-3").evidence_grade == "independently_recomputed"
    assert restored.label == "community leaderboard" and len(restored.entry("ext-3").reviews) == 2
    board = lb.amend_entry(board, "ext-1", action="retract", by="Group 1", reason="wrong data version")
    assert not board.entry("ext-1").ranked and board.label == "reference benchmark"
    with pytest.raises(ValueError, match="cannot become corrected"):
        lb.amend_entry(board, "ext-1", action="correct", by="Group 1", reason="x", corrected=corrected)
    with pytest.raises(ValueError, match="keeps the submission id"):
        lb.amend_entry(board, "ext-0", action="correct", by="Group 0", reason="x", corrected=corrected)
    md = lb.board_markdown(board.sealed())
    assert "previous metrics kept" in md and "| ext-1 | retracted |" in md and "fails above 30 dBm" in md
    assert [h.action for h in board.entry("ext-3").history] == ["submitted", "accepted", "corrected"]


def test_a_correction_passes_the_checklist_and_is_self_reported_until_somebody_recomputes_it(submission, tmp_path, capsys):
    card, path = submission
    card = filled(card)
    packages = path.parent
    board_path = tmp_path / "board.json"
    (packages / "filled.json").write_text(card.model_dump_json(), encoding="utf-8")
    lb.write_board(lb.Leaderboard(board_id="pa", version="v-test", track="pa_modeling"), board_path)
    assert studio_main(["leaderboard", "add", str(board_path), str(packages / "filled.json")]) == 0
    review = ["leaderboard", "review", str(board_path), card.submission_id, "--reviewer", "Reviewer", "--kind", "external", "--decision", "accepted",
              "--notes", "recomputed", "--recompute", "--packages", str(packages)]
    assert studio_main(review) == 0
    entry = lb.load_board(board_path).entry(card.submission_id)
    assert entry.evidence_grade == "independently_recomputed"

    def amend(corrected: SubmissionCard) -> int:
        (packages / "corrected.json").write_text(corrected.model_dump_json(), encoding="utf-8")
        capsys.readouterr()
        return studio_main(["leaderboard", "amend", str(board_path), card.submission_id, "--action", "correct", "--by", "Test Group",
                            "--reason", "better numbers", "--card", str(packages / "corrected.json")])

    before = board_path.read_bytes()
    assert amend(edited(card, lambda d: d["result"]["metrics"]["NMSE"].update(mean=-99.0))) == 2
    assert "does not pass the checklist: aggregate" in capsys.readouterr().err and board_path.read_bytes() == before

    # consistent but invented numbers pass the checklist, so they must not inherit the grade of the numbers they replace
    def invent(data):
        for seed in data["result"]["seeds"]:
            seed["metrics"]["NMSE"] = -99.0
        data["result"]["metrics"]["NMSE"].update(mean=-99.0, std=0.0, min=-99.0, max=-99.0)

    assert amend(edited(card, invent)) == 0 and "evidence grade self_reported" in capsys.readouterr().out
    entry = lb.load_board(board_path).entry(card.submission_id)
    assert entry.status == "corrected" and entry.evidence_grade == "self_reported" and entry.submission.result.metrics["NMSE"].mean == -99.0
    assert studio_main(review) == 2 and "outside the tolerance" in capsys.readouterr().err
    # the right numbers get the grade back through a new recomputation; the card is not a duplicate of the entry it corrects
    assert amend(card) == 0 and studio_main(review) == 0
    entry = lb.load_board(board_path).entry(card.submission_id)
    assert entry.status == "accepted" and entry.evidence_grade == "independently_recomputed" and len(entry.reviews) == 2
    assert [h.action for h in entry.history] == ["submitted", "accepted", "corrected", "corrected", "accepted"]


def test_a_correction_is_refused_without_a_check_and_on_another_track(submission):
    card, path = submission
    card = filled(card)
    passed = SubmissionCheck(submission_id="simulated", items=[])
    empty = lb.Leaderboard(board_id="pa", version="v-test", track="pa_modeling")
    board = lb.add_entry(empty, card, lb.check(card, path.parent, board=empty), by="Test Group")
    board = lb.review_entry(board, card.submission_id, Review(reviewer="R", kind="external", decision="accepted", notes="ok"))
    amend = dict(action="correct", by="Test Group", reason="x")
    with pytest.raises(ValueError, match="needs the checklist result"):
        lb.amend_entry(board, card.submission_id, corrected=card, **amend)
    moved = edited(card, lambda d: (d.update(track="dpd_surrogate"), d["result"].update(evidence_type="dpd_surrogate")))
    with pytest.raises(ValueError, match="does not go on the pa_modeling board"):
        lb.amend_entry(board, card.submission_id, corrected=moved, result=passed, **amend)


def test_non_comparable_entries_are_grouped_apart_and_the_rendering_carries_uncertainty_resources_and_failures(submission):
    card, path = submission
    report = BenchmarkReport.model_validate(json.loads(REPORT.read_text()))
    board = lb.seed_board(report, board_id="pa", version="v-test", track="pa_modeling")
    small = filled(card, submission_id="small-budget", failure_conditions=["not tried on other data"])
    small = SubmissionCard.model_validate({**small.model_dump(mode="json"),
                                           "result": {**small.model_dump(mode="json")["result"],
                                                      "resources": {**small.result.resources.model_dump(), "budget_class": "params<=2000"}}})
    board = lb.add_entry(board, small, lb.check(small, path.parent, board=board), by="Test Group")
    board = lb.review_entry(board, "small-budget", Review(reviewer="Maintainer", kind="maintainer", decision="accepted", notes="ok"))
    md = lb.board_markdown(board.sealed())
    groups = [line for line in md.splitlines() if line.startswith("## Group: ")]
    assert len(groups) == 2 and any("budget params&lt;=2000" in g for g in groups) and any("budget unbounded" in g for g in groups)
    assert "Ordered by NMSE (lower is better); the other columns are not a tie-break." in md
    assert "± " in md and "(n=3)" in md and "(n=2)" in md and "on cpu" in md and "not tried on other data" in md
    assert "cpu_regression tier" in md and "self_reported" in md and "reviewed" in md
    assert "**reference benchmark**" in md and "1 of the 3 required external submissions" in md
