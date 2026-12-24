import datetime as dt

import polars as pl
import pytest

from fpl_bot.eval.market_trial import market_pairs, market_scores, scorer_players, trial_review
from fpl_bot.eval.season_review import recent_form, weekly_coverage
from fpl_bot.ingest.oddsapi_props import NameIndex, PlayerRow, resolve_player_name
from fpl_bot.web.store import write_json


def test_replay_excludes_post_deadline_pulls_and_unfinished_results(tmp_path):
    bootstrap = {
        "teams": [{"id": 1, "short_name": "ARS"}, {"id": 2, "short_name": "CHE"}],
        "events": [{"id": 1, "deadline_time": "2026-08-12T10:00:00Z"}],
    }
    fixture = {
        "event": 1,
        "kickoff_time": "2026-08-13T12:00:00Z",
        "team_h": 1,
        "team_a": 2,
        "code": 10,
        "team_h_score": 1,
        "team_a_score": 0,
        "finished": False,
    }
    event = {
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "commence_time": fixture["kickoff_time"],
        "bookmakers": [
            {
                "key": "one",
                "markets": [
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": n, "price": x}
                            for n, x in [("Arsenal", 2.0), ("Chelsea", 3.0), ("Draw", 4.0)]
                        ],
                    },
                    {
                        "key": "totals",
                        "outcomes": [
                            {"name": n, "price": 1.95, "point": 2.75} for n in ("Over", "Under")
                        ],
                    },
                ],
            }
        ],
    }
    for day in ("2026-08-11", "2026-08-12"):
        raw = tmp_path / "oddsapi" / day / "soccer_epl_h2h+spreads+totals.json"
        write_json(raw, [event])
        write_json(raw.with_suffix(".meta.json"), {"fetched_at": day + "T10:00:00Z"})
    pairs = market_pairs(tmp_path, bootstrap, [fixture], dt.datetime(2026, 8, 14, tzinfo=dt.UTC))
    assert len(pairs) == 1 and pairs[0]["fetched_at"].startswith("2026-08-11")
    assert pairs[0]["lines"] == ["totals_2.75"]
    assert market_scores(pairs, {10: fixture}) == {}
    fixture["finished"] = True
    scores = market_scores(pairs, {10: fixture})
    assert scores["other"]["fixtures"] == 1
    assert scores["overall"]["all"]["goal_log_loss"] > 0


def test_weight_requires_two_books_and_preserves_baseline():
    players = pl.DataFrame(
        {
            "market_n_books": [1, 2, 3],
            "lambda_goals_per_90_model": [0.2] * 3,
            "market_goal_rate_per_90": [1.0, 1.0, None],
            "lambda_goals_per_90": [0.2] * 3,
        }
    )
    assert scorer_players(players, 0.25)["lambda_goals_per_90"].to_list() == pytest.approx(
        [0.2, 0.4, 0.2]
    )
    assert players["lambda_goals_per_90"].to_list() == [0.2] * 3


def test_double_week_requires_both_fixtures_in_both_arms():
    trials = {
        1: {
            "matches": [],
            "points": [[10, 77, "model", 2], [10, 77, "blend25", 3], [11, 77, "model", 1]],
        }
    }
    fixtures = {10: {"event": 1}, 11: {"event": 1}}
    results = {1: {77: {"stats": {"total_points": 4}}}}
    assert not trial_review(trials, fixtures, results)["weekly_points_mae"]
    trials[1]["points"].append([11, 78, "blend25", 1])
    assert not trial_review(trials, fixtures, results)["weekly_points_mae"]
    trials[1]["points"].append([11, 77, "blend25", 1])
    row = trial_review(trials, fixtures, results)["weekly_points_mae"]["scorer_weight"][0]
    assert row == {"gw": 1, "players": 1, "model": 1.0, "blend25": 0.0}


def test_alias_requires_verified_player_on_either_club():
    index = NameIndex(
        [
            PlayerRow(491279, "Van de Ven", "Micky", "van de Ven", 19),
            PlayerRow(1, "Ven", "Other", "Ven", 1),
        ]
    )
    assert resolve_player_name("Mickey van de Ven", index, {19, 1}) == 491279
    assert resolve_player_name("Mickey van de Ven", index, {1, 3}) is None


def test_form_archive_ignores_future_and_provisional_points(tmp_path):
    b = {
        "elements": [{"id": 1, "code": 99}],
        "events": [{"id": n, "data_checked": n != 2} for n in range(1, 5)],
    }
    for n in range(1, 5):
        write_json(
            tmp_path / f"live_gw{n}.json", {"elements": [{"id": 1, "stats": {"total_points": n}}]}
        )
    form = recent_form(b, tmp_path, 4)
    assert form == {"weeks": [1, 3], "predictions": {"99": 2}}
    events = {4: {"deadline_time": "2026-10-01T12:00:00Z"}}
    args = events, {4: {99: {"stats": {"total_points": 4}}}}, {4: tmp_path}, {4: {99: 3.0}}
    write_json(tmp_path / "recent_form.json", {**form, "saved_at": "2026-10-01T10:00:00Z"})
    assert weekly_coverage(*args)[0]["comparison"] == {"n": 1, "model_mae": 1, "recent_form_mae": 2}
    write_json(tmp_path / "recent_form.json", {**form, "saved_at": events[4]["deadline_time"]})
    assert "comparison" not in weekly_coverage(*args)[0]
