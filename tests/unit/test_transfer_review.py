from types import SimpleNamespace

import polars as pl
import pytest

from fpl_bot.eval.season_review import four_week_gain
from fpl_bot.optim.milp import MilpInputs, solve_rolling_horizon
from fpl_bot.optim.state import BacktestState
from fpl_bot.optim.transfer_review import paired_gain, review_moves


def inputs():
    pool = list(range(16))
    positions = dict(enumerate(["GKP"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 4))
    prices = dict.fromkeys(pool, 50)
    return MilpInputs(
        BacktestState(26, 8, frozenset(pool[:15]), 0),
        [8, 9],
        pool,
        {(p, w): 10.0 if p == 15 else 1.0 for p in pool for w in [8, 9]},
        {},
        prices,
        prices,
        positions,
        {p: p % 8 for p in pool},
        rho=0.0,
    )


def test_real_solver_discount_and_bound():
    data = inputs()
    d, meta = review_moves(data, time_limit_s=10)
    assert d.captain == 15
    assert meta["hold_comparison"]["beats_roll_bound"]
    assert meta["objective"] == pytest.approx(60)
    data.discount_horizon = True
    _, discounted = solve_rolling_horizon(data, capture_path=True)
    assert discounted["objective"] == pytest.approx(58.5)
    assert discounted["path"][0]["multipliers"][15] == 2


def test_paired_gain_preserves_teammates_doubles_and_hits():
    frame = pl.DataFrame(
        {
            "gameweek": [8] * 4,
            "player_id": [1, 2, 2, 3],
            "point_draws": [[1, 1], [2, 4], [1, 2], [2, 4]],
        }
    )
    plan = [{"gw": 8, "multipliers": {1: 1, 2: 2}, "hits": 1}]
    roll = [{"gw": 8, "multipliers": {1: 1, 3: 1}, "hits": 0}]
    result = paired_gain(plan, roll, frame)
    assert (result["profit"], result["tie"], result["mean"]) == (0.5, 0.5, 2.0)


def test_close_solves_tighten_and_research_policy_rolls(monkeypatch):
    gaps = []

    def solve(data, **kw):
        gaps.append(kw.get("mip_rel_gap"))
        return SimpleNamespace(
            transferred_in=[] if data.hold_first_week else [15], chip_played=None
        ), {"objective": 100 if data.hold_first_week else 100.03, "upper_bound": 100.08}

    monkeypatch.setattr("fpl_bot.optim.transfer_review.solve_rolling_horizon", solve)
    d, meta = review_moves(inputs(), time_limit_s=2, prefer_roll=True)
    assert gaps == [None, None, 0.001, 0.001]
    assert not d.transferred_in and meta["hold_comparison"]["selected_roll"]


def test_four_week_gain_requires_complete_window():
    d = SimpleNamespace(
        transferred_in={1}, transferred_out={2}, gameweek=3, hits=1, chip_played=None
    )
    results = {
        gw: {p: {"stats": {"total_points": v}} for p, v in [(1, 6), (2, 4)]} for gw in range(3, 7)
    }
    assert four_week_gain(d, results) == 4
    del results[5]
    assert four_week_gain(d, results) is None
