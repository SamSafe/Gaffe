from types import SimpleNamespace

import polars as pl
import pytest

from fpl_bot.eval.policy_comparison import POLICIES, compare, paired_summary, summarize
from fpl_bot.eval.season_review import diagnostics, save_review
from fpl_bot.web.store import Store, read_json, write_json


def test_report_skips_provisional_and_updates_with_final_results(tmp_path):
    store = Store(tmp_path, 26)
    path = store.team_dir(1)
    write_json(path / "entry.json", {"id": 1})
    bootstrap = {
        "events": [{"id": 1, "data_checked": False, "average_entry_score": 41}],
        "elements": [],
    }
    write_json(path / "bootstrap.json", bootstrap)
    save_review(store, 1, path, bootstrap)
    report = path / "season_review.json"
    assert not report.exists()
    bootstrap["events"][0]["data_checked"] = True
    write_json(path / "bootstrap.json", bootstrap)
    save_review(store, 1, path, bootstrap)
    first = read_json(report)
    assert first["weekly"][0]["published_average"] == 41
    assert first["weekly"][0]["bot_net"] is None
    save_review(store, 1, path, bootstrap)
    assert first == read_json(report)


def test_weekly_metrics_and_matching_experiments():
    errors = {
        "top30_absolute_error": [(gw, gw) for gw in range(1, 7)],
        "goal_brier_market_0": [(1, 0.3), (1, 0.5), (2, 0.2)],
        "goal_brier_market_0.25": [(1, 0.2), (1, 0.2), (2, 0.3)],
    }
    misses = {1: [{"forecast": 1.1, "actual": i} for i in range(10)]}
    report = diagnostics(errors, misses, {1: {}, 2: {}}, {1: 38}, [{"gw": 1, "bot": 44}])
    assert report["error_trends"]["top30_absolute_error"]["all_three_worse"]
    paired = report["experiments"]["goal_brier_market_0.25"]
    assert paired["improved_weeks"] == 1
    assert paired["mean_weekly_error_change"] == pytest.approx(-0.05)
    assert [m["actual"] for m in report["weekly"][0]["largest_top30_misses"]] == [9, 8, 7, 6, 5]
    errors["goal_brier_market_0.25"][0] = (2, 0.2)
    with pytest.raises(ValueError, match="different gameweeks"):
        diagnostics(errors, misses, {}, {}, [])


def test_compare_rejects_different_outcomes_before_any_solve(tmp_path):
    frame = pl.DataFrame({"player_id": [1], "fixture_id": [3], "total_points": [4]})
    with pytest.raises(ValueError, match="different player-fixtures"):
        compare(25, frame, frame.with_columns(total_points=5), tmp_path)


def test_accounting_and_four_week_outcomes():
    records = []
    attrs = []
    for gw in range(1, 39):
        move = gw in (2, 36)
        d = SimpleNamespace(
            squad={1},
            transferred_in={2} if move else set(),
            transferred_out={1} if move else set(),
            hits=int(move),
            chip_played=None,
        )
        records.append(
            SimpleNamespace(gameweek=gw, decisions=d, actual_points=50, solve_status="optimal")
        )
        attrs.append(
            SimpleNamespace(
                gameweek=gw,
                captain_regret=2,
                lineup_regret=1,
                transfer_immediate_gain=-1 if move else 0,
            )
        )
    result = SimpleNamespace(
        gw_records=records,
        attribution_records=attrs,
        validity_feasibility=True,
        validity_budget=True,
        validity_transfers=True,
        validity_chips=True,
        validity_failures=[],
        validity_no_future_leakage=False,
    )
    report = summarize(result, {(2, gw): 3 for gw in range(2, 6)})
    assert report["totals"]["hit_points"] == 8
    assert report["totals"]["points"] == 1900
    assert report["four_week_windows"] == 1 and report["mean_four_week_gain"] == 8
    assert report["provenance_verified"] is False
    records.pop()
    with pytest.raises(ValueError, match="38-week"):
        summarize(result, {})


def test_bootstrap_respects_seasons_and_shared_squads():
    reports = {
        season: {
            name: {
                "opening_squad": [1, 2],
                "weekly": [
                    {"gw": gw, "points": season + int(name == "discount")} for gw in range(1, 39)
                ],
            }
            for name in POLICIES
        }
        for season in (23, 24)
    }
    summary = paired_summary(reports)
    assert summary["discount"]["interval_90"] == [1.0, 1.0]
    assert summary["discount"]["weekly_wins"] == 76
    assert summary["roll"]["weekly_ties"] == 76
    reports[24]["roll"]["opening_squad"] = [1, 3]
    with pytest.raises(ValueError, match="Opening squads"):
        paired_summary(reports)
