import datetime as dt
import json

import polars as pl
import pytest

from fpl_bot.eval import blend_trial
from fpl_bot.eval.blend_trial import blend_payload, blend_review
from fpl_bot.live.recommend import _blend_trial

FRAME = pl.DataFrame({"fixture_id": [10, 10, 11, 20], "gameweek": [3, 3, 3, 4]})


def test_blend_averages_only_players_both_models_cover_in_the_decision_week():
    current = {(1, 3): 4.0, (2, 3): 2.0, (3, 3): 1.0, (1, 4): 9.0}
    direct = {(1, 3): 6.0, (1, 4): 1.0, (3, 3): 5.0}
    saved = blend_payload(3, current, direct, skip={3})
    assert saved["players"] == [{"player_id": 1, "current": 4.0, "direct": 6.0, "blend": 5.0}]


def test_blend_applies_the_same_availability_rules(tmp_path, monkeypatch):
    seen = []

    def points(season, train, fixtures):
        seen.extend(sorted(fixtures))
        return {(1, 3): 6.0, (2, 3): 6.0}

    monkeypatch.setattr(blend_trial, "gameweek_points", points)
    output = tmp_path / "blend_trial.json"
    halve = lambda predictions: {k: v / 2 for k, v in predictions.items()}  # noqa: E731
    _blend_trial(output, 26, 3, [25], FRAME, {(1, 3): 1.0, (2, 3): 1.0}, halve, skip={2})
    assert seen == [10, 11]
    assert json.loads(output.read_text())["players"] == [
        {"player_id": 1, "current": 1.0, "direct": 3.0, "blend": 2.0}
    ]


def test_failed_blend_is_recorded_without_raising(tmp_path, monkeypatch):
    def fail(*_):
        raise ValueError("private detail")

    monkeypatch.setattr(blend_trial, "gameweek_points", fail)
    output = tmp_path / "blend_trial.json"
    _blend_trial(output, 26, 3, [25], FRAME, {}, dict, skip=set())
    assert json.loads(output.read_text()) == {"error": "ValueError"}


def test_review_scores_both_forecasts_on_the_same_players():
    current = {(1, 3): 4.0, (2, 3): 2.0, (9, 3): 8.0}
    trial = blend_payload(3, current, {(1, 3): 0.0, (2, 3): 6.0, (9, 3): 8.0}, skip=set())
    results = {3: {1: {"stats": {"total_points": 2}}, 2: {"stats": {"total_points": 6}}}}
    assert blend_review({3: trial}, results) == [{
        "gw": 3, "players": 2,
        "current": {"squared_error": 10.0, "absolute_error": 3.0, "captain_points": 2},
        "blend": {"squared_error": 2.0, "absolute_error": 1.0, "captain_points": 6},
    }]


@pytest.mark.parametrize("late", [False, True])
def test_season_review_ignores_a_blend_saved_after_the_deadline(tmp_path, monkeypatch, late):
    from fpl_bot.eval import season_review
    from fpl_bot.web.store import Store, write_json

    deadline = dt.datetime(2026, 9, 1, 12, tzinfo=dt.UTC)
    write_json(tmp_path / "bootstrap.json", {
        "events": [{"id": 3, "data_checked": True, "deadline_time": deadline.isoformat()}],
        "elements": [{"id": 1, "code": 77, "element_type": 4, "web_name": "A"}],
    })
    write_json(tmp_path / "live_gw3.json", {
        "elements": [{"id": 1, "stats": {"total_points": 5, "minutes": 90}, "explain": []}],
    })
    archive = tmp_path / "archive"
    trial = blend_payload(3, {(77, 3): 4.0}, {(77, 3): 6.0}, skip=set())
    trial["finished_at"] = (deadline + dt.timedelta(hours=1 if late else -1)).isoformat()
    write_json(archive / "blend_trial.json", trial)
    monkeypatch.setattr(season_review, "archives", lambda *_: {3: archive})
    report = season_review.assess(Store(tmp_path, season=26), 1, snapshot=tmp_path)
    assert [r["gw"] for r in report["blend_trial"]] == ([] if late else [3])
