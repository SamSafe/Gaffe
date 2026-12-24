import datetime as dt
from dataclasses import replace

from fpl_bot.eval.season_review import discount_comparison
from fpl_bot.live.recommend import RecommendationContext, _discount_trial, _write_json_sidecar
from fpl_bot.optim.milp import MilpInputs
from fpl_bot.optim.state import GwDecisions
from fpl_bot.web.store import Store, read_json, write_json


def test_discount_pair_uses_same_inputs_and_scores_only_before_deadline(tmp_path, monkeypatch):
    store = Store(tmp_path, 26)
    directory = tmp_path / "data/live/recommendations/season_26/team_1/gw_17/archive/run"
    directory.mkdir(parents=True)
    baseline = directory / "recommendation.json"
    shadow = directory / "discount.json"
    write_json(directory / "complete.json", {"completed": True})
    ctx = RecommendationContext(26, 17, 1, {}, {}, {}, [17, 18], 15)
    pos = dict(enumerate(["GKP"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3))
    plan = GwDecisions(
        17,
        frozenset(pos),
        frozenset(pos) - {1, 6, 11, 14},
        2,
        3,
        frozenset(),
        frozenset(),
        None,
        0,
        0.0,
    )
    inputs = MilpInputs(None, [17, 18], list(pos), {}, {}, {}, {}, pos, {})
    _write_json_sidecar(baseline, ctx, plan, {"discount_horizon": False}, pos, {}, {}, {})
    original = baseline.read_bytes()
    deadline = dt.datetime.now(dt.UTC) + dt.timedelta(hours=1)

    def solve(trial, *, time_limit_s, frame):
        assert trial == replace(inputs, discount_horizon=True)
        assert time_limit_s == 180
        return replace(plan, captain=4, hits=1), {}

    monkeypatch.setattr("fpl_bot.optim.transfer_review.review_moves", solve)
    _discount_trial(inputs, None, deadline, baseline, ctx)
    assert not inputs.discount_horizon
    assert baseline.read_bytes() == original
    results = {17: {p: {"stats": {"total_points": 8 if p == 4 else 1, "minutes": 90}} for p in pos}}
    events = {17: {"deadline_time": deadline.isoformat()}}

    def comparison():
        return discount_comparison(store, 1, events, results, pos)["discount_minus_baseline"]

    assert comparison() == 3
    trial = read_json(shadow)
    write_json(shadow, {**trial, "generated_at": deadline.isoformat()})
    assert comparison() is None
    write_json(shadow, {**trial, "context": {**trial["context"], "state_before": {"bank": 3}}})
    assert comparison() is None
    write_json(shadow, trial)
    del results[17][1]
    assert comparison() is None


def test_discount_skip_near_deadline_and_solver_failure(tmp_path, monkeypatch):
    baseline = tmp_path / "recommendation.json"
    shadow = tmp_path / "discount.json"
    now = dt.datetime.now(dt.UTC)
    _discount_trial(None, None, now, baseline, None)
    assert read_json(shadow)["skipped"] == "Too close to deadline"

    def fail(*args, **kwargs):
        raise RuntimeError("private details")

    monkeypatch.setattr("fpl_bot.optim.transfer_review.review_moves", fail)
    inputs = MilpInputs(None, [], [], {}, {}, {}, {}, {}, {})
    _discount_trial(inputs, None, now + dt.timedelta(hours=1), baseline, None)
    assert read_json(shadow) == {"skipped": "RuntimeError"}
