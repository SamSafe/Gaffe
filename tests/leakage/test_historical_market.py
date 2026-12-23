"""Current player status must not change a historical shortlist."""

import polars as pl
import pytest

from fpl_bot.eval.policy_comparison import roster_positions
from fpl_bot.optim import candidate_filter as candidates

pytestmark = pytest.mark.leakage


def test_archived_positions_exclude_manager_slots(tmp_path):
    path = tmp_path / "players_raw.csv"
    path.write_text("element_type,code,id\n2,876,1\n5,123,2\n", encoding="utf8")
    assert roster_positions(path) == {876: "DEF"}
    path.write_text("code,element_type\n876,1\n876,2\n", encoding="utf8")
    with pytest.raises(ValueError, match="Duplicate"):
        roster_positions(path)


def test_historical_shortlist_uses_week_prices_and_season_roles(monkeypatch):
    def fail(*args):
        pytest.fail("Read a current snapshot in historical selection")

    monkeypatch.setattr(candidates.pit, "all_player_positions", fail)
    monkeypatch.setattr(candidates, "_cheapest_k_per_position", fail)
    monkeypatch.setattr(candidates.manual_overrides, "set_piece_takers_raw", dict)
    monkeypatch.setattr(candidates.pit, "team_id_by_full_name", lambda seasons: {})
    monkeypatch.setattr(candidates.pit, "player_id_by_season_team_web_name", lambda seasons: {})
    ids = [1, 2, 3, 4, 5, 6]
    market = pl.DataFrame(
        {
            "player_id": ids,
            "position_code": ["MID"] * 5 + ["DEF"],
            "price_tenths": [95, 62, 40, 40, None, 60],
        }
    )
    forecasts = pl.DataFrame({"player_id": ids, "e_xpts": [8, 4, 3, 2, 1, 1]})
    assert candidates.select_candidates(
        season_id=23,
        historical_market=market,
        horizon_predictions=forecasts,
        top_n_per_position=1,
        cheap_k_per_position=1,
        current_squad={7},
    ) == {1, 3, 6, 7}
