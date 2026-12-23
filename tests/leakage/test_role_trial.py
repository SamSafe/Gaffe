import datetime as dt

import pytest

from fpl_bot.eval.season_review import archives
from fpl_bot.live.role_trial import candidate, forecast_trial, prior_weeks, role_features
from fpl_bot.web.store import Store, write_json

pytestmark = pytest.mark.leakage


def test_unconfirmed_and_future_weeks_never_influence_roles(tmp_path):
    events = [{"id": i, "data_checked": i != 2} for i in range(1, 5)]
    for i in range(1, 5):
        write_json(
            tmp_path / f"live_gw{i}.json", {"elements": [{"id": 1, "stats": {"minutes": 90}}]}
        )
    assert [g for g, _ in prior_weeks(tmp_path, {"events": events}, 3)] == [1]
    now = dt.datetime.now(dt.UTC)
    write_json(tmp_path / "meta.json", {"refreshed_at": now.isoformat()})
    assert (
        forecast_trial(tmp_path, tmp_path, {"id": 3, "deadline_time": now.isoformat()}, [], now)
        == []
    )


def test_after_deadline_archive_cannot_replace_forecast(tmp_path):
    store = Store(tmp_path, 26)
    root = tmp_path / "data/live/recommendations/season_26/team_1/gw_3/archive"
    for day in (1, 3):
        path = root / str(day)
        write_json(path / "complete.json", {"completed": True})
        write_json(
            path / "recommendation.json",
            {
                "context": {"gameweek": 3, "season_id": 26, "team_id": 1},
                "generated_at": f"2026-10-0{day}T00:00:00Z",
            },
        )
    assert archives(store, 1, {3: {"deadline_time": "2026-10-03T00:00:00Z"}}) == {3: root / "1"}


def test_role_change_workload_and_prop_coverage():
    player = {"code": 50, "id": 1, "element_type": 3, "team": 2, "penalties_order": 1}
    weeks = [
        (i, {1: {"minutes": 90, "starts": 1, "expected_goals": 0.1 if i < 4 else 0.7}})
        for i in range(1, 7)
    ]
    features = role_features([player], {50: {**player, "penalties_order": 2}}, weeks)[50]
    r = {
        "p_minutes_full": 0.7,
        "p_minutes_short": 0.1,
        "expected_minutes": 60,
        "lambda_goals_per_90": 0.4,
        "lambda_assists_per_90": 0.2,
    }
    prop = {"market_n_books": 2, "market_p_anytime": 0.4, "market_goal_rate_per_90": 0.9}
    base = candidate(r, features, 0, None)
    adjusted = candidate(r, features, 90, prop)
    assert adjusted["start_rotation"] < base["start_rotation"]
    assert adjusted["goal_role"] > adjusted["goal_base"]
    assert adjusted["goal_market"] > base["goal_base"]
    assert "start_market" not in candidate(r, features, 90, {**prop, "market_n_books": 1})


def test_archived_trial_scores_only_deadline_known_information(tmp_path):
    import polars as pl

    from fpl_bot.eval.season_review import assess

    store = Store(tmp_path, 26)
    folder = store.team_dir(1) / "snapshots" / "sample"
    now = dt.datetime(2026, 10, 2, tzinfo=dt.UTC)
    target = {"id": 3, "deadline_time": "2026-10-03T00:00:00Z", "data_checked": False}
    player = {"id": 1, "code": 50, "element_type": 3, "team": 2}
    write_json(store.team_dir(1) / "current.json", {"snapshot": "sample"})
    write_json(folder / "entry.json", {"id": 1})
    write_json(folder / "meta.json", {"refreshed_at": now.isoformat()})
    write_json(folder / "bootstrap.json", {"events": [target], "elements": [player]})
    write_json(
        store.team_dir(1) / "manager_changes.json",
        [
            {"team_id": 2, "first_gw": 2, "recorded_at": "2026-10-01T00:00:00Z"},
            {"team_id": 2, "first_gw": 3, "recorded_at": "2026-10-04T00:00:00Z"},
        ],
    )
    path = tmp_path / "data/live/recommendations/season_26/team_1/gw_3"
    write_json(
        path / "recommendation.json",
        {
            "context": {"gameweek": 3, "season_id": 26, "team_id": 1},
            "generated_at": now.isoformat(),
        },
    )
    pl.DataFrame(
        [
            {
                "fixture_id": 8,
                "player_id": 50,
                "gameweek": 3,
                "p_minutes_full": 0.7,
                "p_minutes_short": 0.1,
                "expected_minutes": 60,
                "lambda_goals_per_90": 0.4,
                "lambda_assists_per_90": 0.2,
            }
        ]
    ).write_parquet(path / "fixture_predictions.parquet")
    trial = forecast_trial(
        folder,
        path,
        target,
        [],
        now,
        [{"fixture_id": 8, "player_id": 50, "p_minutes_full_news": 0.1, "p_minutes_short_news": 0}],
    )
    assert trial[0]["features"]["manager_since"] == 2
    write_json(path / "team_news_trial.json", {"finished_at": now.isoformat(), "role_trial": trial})
    write_json(
        folder / "fixtures.json",
        [{"event": 3, "team_h": 2, "team_a": 1, "id": 4, "code": 8, "finished": True}],
    )
    write_json(
        folder / "live_gw3.json",
        {"elements": [{"id": 1, "stats": {"minutes": 0, "total_points": 0, "starts": 0}}]},
    )
    assert assess(store, 1)["errors"] == {}
    target["data_checked"] = True
    write_json(folder / "bootstrap.json", {"events": [target], "elements": [player]})
    assert assess(store, 1)["errors"]["start_news_brier_start_news"]["mean"] == 0.01
