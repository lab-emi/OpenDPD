"""Hash-bound content outlives schema changes: a field that a later release added is not an edit of what was sealed before it,
an edited value always is, and new hashes cover every field."""

import copy
import json
from pathlib import Path

import pytest

from opendpd.schemas import AdaptationPlan, AdaptationReport, BenchmarkPlan, BenchmarkReport, ConditionSet, Leaderboard, TargetRule
from opendpd.schemas.benchmark import canonical_sha256
from opendpd.schemas.examples import adaptation_report_mock
from opendpd.services import adaptation as ad
from opendpd.services import benchmark as bm
from opendpd.services.workspace import WorkspaceError

ROOT = Path(__file__).resolve().parents[2]
REGRESSION = ROOT / "benchmark" / "regression" / "cpu-regression-dpa-200mhz"
CARD = ad.builtin_card("apa-200mhz-batches-v1")


def _adaptation_plan():
    return AdaptationPlan(condition_set=CARD, entries=[ad._entry("pa", "pa-gru-smoke-v1")], target=TargetRule(metric="NMSE", threshold=-30.0))


def _stored(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sealed(payload, seal, *unsealed):
    return {**payload, seal: canonical_sha256({k: v for k, v in payload.items() if k not in (seal, *unsealed)})}


def _without(node, field):
    if isinstance(node, dict):
        return {k: _without(v, field) for k, v in node.items() if k != field}
    return [_without(v, field) for v in node] if isinstance(node, list) else node


# model, current content, the field an older release did not have, seal, fields outside the seal, one registered value and its edit
CASES = {
    "benchmark plan": (BenchmarkPlan, lambda: bm.make_plan("dpa-200mhz").model_dump(mode="json"), "train_samples",
                       ("plan_sha256", "created_at"), ("entries", 0, "training", "epochs"), 4),
    "adaptation plan": (AdaptationPlan, lambda: _adaptation_plan().model_dump(mode="json"), "train_samples",
                        ("plan_sha256", "created_at"), ("condition_set", "conditions", 1, "capture_batch"), "C"),
    "condition card": (ConditionSet, lambda: CARD.model_dump(mode="json"), "notes",
                       ("card_sha256", "created_at"), ("conditions", 0, "values", "capture_batch"), "C"),
    "benchmark report": (BenchmarkReport, lambda: _stored(REGRESSION / "report.json"), "surrogate_run_id",
                         ("report_sha256",), ("entries", 0, "aggregate", "NMSE", "mean"), -99.0),
    "adaptation report": (AdaptationReport, lambda: adaptation_report_mock().model_dump(mode="json"), "n_samples",
                          ("report_sha256",), ("cells", 0, "metrics", "NMSE"), -99.0),
    "leaderboard": (Leaderboard, lambda: _stored(ROOT / "docs" / "leaderboard" / "v2026.09" / "pa_modeling.json"), "previous_metrics",
                    ("board_sha256",), ("entries", 0, "status"), "retracted"),
}


@pytest.mark.parametrize("case", CASES)
def test_a_field_added_after_sealing_is_not_an_edit_but_a_changed_value_is(case):
    model, content, later, seal, path, edit = CASES[case]
    current = content()
    older = _sealed(_without(current, later), *seal)
    assert older != _sealed(current, *seal)
    for payload in (_sealed(current, *seal), older):
        assert model.model_validate(payload).intact
        edited = copy.deepcopy(payload)
        node = edited
        for key in path[:-1]:
            node = node[key]
        assert node[path[-1]] != edit
        node[path[-1]] = edit
        assert not model.model_validate(edited).intact
    assert not model.model_validate({**current, seal[0]: None}).intact


def test_the_committed_regression_plan_loads_and_an_edited_copy_is_refused(tmp_path):
    """It was registered before TrainingConfig had train_samples; the weekly workflow runs it as it stands."""
    path = REGRESSION / "plan.json"
    registered = _stored(path)
    assert all("train_samples" not in e["training"] for e in registered["entries"])
    plan = bm.load_plan(path)
    assert plan.plan_sha256 == registered["plan_sha256"] == bm.load_baseline(REGRESSION / "baseline.json").plan_sha256
    assert all(e.training.train_samples is None for e in plan.entries)
    for key, value in (("epochs", 30), ("train_samples", 2000), ("train_samples", None)):
        edited = copy.deepcopy(registered)
        edited["entries"][0]["training"][key] = value
        (tmp_path / "plan.json").write_text(json.dumps(edited))
        with pytest.raises(WorkspaceError, match="edited after registration"):
            bm.load_plan(tmp_path / "plan.json")


def test_a_new_plan_is_identified_by_every_field_including_the_unset_ones(tmp_path):
    for service, plan in ((bm, bm.make_plan("dpa-200mhz")), (ad, _adaptation_plan())):
        plan = plan.model_copy(update={"plan_sha256": plan.compute_sha256()})
        service.write_plan(plan, tmp_path / "plan.json")
        text = _stored(tmp_path / "plan.json")
        assert text["entries"][0]["training"]["train_samples"] is None
        assert _sealed(text, "plan_sha256", "created_at")["plan_sha256"] == plan.plan_sha256
        assert service.load_plan(tmp_path / "plan.json").plan_sha256 == plan.plan_sha256


def test_a_card_keeps_the_seal_it_was_published_under(tmp_path):
    older = _sealed(_without(CARD.model_dump(mode="json"), "notes"), "card_sha256", "created_at")
    path = tmp_path / "card.json"
    path.write_text(json.dumps(older))
    card = ad.load_card(path)
    assert card.card_sha256 == older["card_sha256"] != card.compute_sha256()
    assert ad.seal_card(card).card_sha256 == older["card_sha256"]
    changed = card.model_copy(update={"dimension": "drive"})
    assert ad.seal_card(changed).card_sha256 == changed.compute_sha256()
    path.write_text(json.dumps({**older, "dimension": "drive"}))
    with pytest.raises(WorkspaceError, match="edited after it was sealed"):
        ad.load_card(path)
