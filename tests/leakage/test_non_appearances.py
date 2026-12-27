"""A forecast must not depend on whether the player went on to appear."""

import datetime as dt

import polars as pl
import pytest

from fpl_bot.eval.blend_trial import FORM, _form
from fpl_bot.features import goals

pytestmark = pytest.mark.leakage
START = dt.datetime(2026, 8, 22, 14, tzinfo=dt.UTC)


def _rows(minutes: dict[tuple[int, int], int]) -> pl.DataFrame:
    return pl.DataFrame([
        {
            "player_id": player, "fixture_id": week, "season_id": 26, "gameweek": week,
            "kickoff_utc": START + dt.timedelta(days=7 * week), "minutes": mins,
            "goals": int(mins > 80), "assists": 0, "goals_conceded": 1, "was_home": True,
            "home_team_id": 1, "away_team_id": 2,
            "expected_goals": mins / 100 * week, "expected_assists": mins / 900,
        }
        for (player, week), mins in minutes.items()
    ])


@pytest.fixture
def table(monkeypatch):
    def build(minutes):
        rows = _rows(minutes)
        monkeypatch.setattr(goals.pit, "all_player_match_with_kickoff", lambda **_: rows)
        return goals.build_player_fixture_table([26]).sort("player_id", "fixture_id")

    monkeypatch.setattr(goals.pit, "all_player_positions", lambda: pl.DataFrame({
        "player_id": [1, 2], "position_code": ["FWD", "MID"],
    }))
    monkeypatch.setattr(goals.pit, "understat_player_match_history", pl.DataFrame)
    monkeypatch.setattr(goals.pit, "market_xg_for_fixtures", pl.DataFrame)
    monkeypatch.setattr(goals, "_resolved_pk_takers", lambda _: pl.DataFrame({
        "season_id": [26], "player_team_id": [1], "pk_taker_player_id": [2],
    }))
    monkeypatch.setattr(goals, "_resolved_set_piece_players", lambda _: pl.DataFrame({
        "season_id": [26], "player_team_id": [1], "player_id": [2],
        "is_corner_taker": [1], "is_fk_taker": [0],
    }))
    monkeypatch.setattr(goals, "_resolved_role_mismatch_player_ids", lambda: {2})
    return build


PLAYED = {(1, w): 90 for w in range(1, 6)} | {(2, w): 60 for w in range(1, 6)}


@pytest.mark.parametrize("absent", [{5}, {3}, {4, 5}, {3, 4}])
def test_goal_features_are_the_same_whether_or_not_the_player_appears(table, absent):
    first = min(absent)
    row = (pl.col("player_id") == 2) & (pl.col("fixture_id") == first)
    played = table(PLAYED).filter(row).select(goals.FEATURE_COLUMNS)
    missed_table = table(PLAYED | {(2, w): 0 for w in absent})
    missed = missed_table.filter(row)
    assert missed["minutes_factor"].to_list() == [None]
    assert missed["xg_per_90_last_3"][0] is not None
    assert missed.select(goals.FEATURE_COLUMNS).to_dicts() == played.to_dicts()
    assert missed_table.height == len(PLAYED)


def test_appearances_keep_their_original_features(table):
    minutes = PLAYED | {(2, 3): 0}
    combined = table(minutes).filter(pl.col("minutes_factor").is_not_null())
    original = goals.build_feature_table([26]).sort("player_id", "fixture_id")
    assert combined.equals(original.select(combined.columns).cast(combined.schema))


def test_direct_model_form_excludes_the_match_being_predicted():
    rows = _rows(PLAYED).with_columns(
        pl.lit(2).alias(c) for c in ("total_points", "bps", "bonus", "saves", "clean_sheet")
    )
    final = pl.col("fixture_id") == 5
    changed = rows.with_columns(
        pl.when(final).then(99).otherwise(pl.col(c)).alias(c)
        for c in ("total_points", "goals", "bps", "expected_goals")
    )
    before, after = (_form(r, shift=1).filter(final).select(FORM) for r in (rows, changed))
    assert before.equals(after)
