"""Compare the simulator forecast with a blend that adds a direct points model.

The direct model predicts FPL points from recent form, minutes, transfers and
market goals, without simulating matches. Its settings and the equal weights
were fixed before the replay in docs/audits/2026-12-26-model-replay.md.
Nothing here feeds the squad optimizer.
"""

import datetime as dt
from statistics import mean

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.ensemble import ExtraTreesRegressor

from fpl_bot.db import pit
from fpl_bot.derive.team_ratings import market_xg_with_fallback
from fpl_bot.features.minutes import (
    FEATURE_COLUMNS,
    MARKET_FEATURE_COLUMNS,
    build_feature_table,
    build_prediction_feature_table,
)

HISTORY = [
    "total_points", "goals", "assists", "bps", "bonus", "saves",
    "expected_goals", "expected_assists", "clean_sheet",
]
WINDOWS = (5, 10, 38)
FORM = [f"{c}_{w}" for c in HISTORY for w in WINDOWS]
FEATURES = list(
    dict.fromkeys(
        [*FEATURE_COLUMNS, *MARKET_FEATURE_COLUMNS, "team_goals", "opponent_goals", *FORM, "was_home"]
    )
)


def _form(played: pl.DataFrame, *, shift: int) -> pl.DataFrame:
    """Rolling means per player; shift=1 excludes the row's own match."""
    return played.sort("player_id", "kickoff_utc").with_columns(
        pl.col(c)
        .cast(pl.Float32)
        .shift(shift)
        .rolling_mean(w, min_samples=1)
        .over("player_id")
        .alias(f"{c}_{w}")
        for c in HISTORY
        for w in WINDOWS
    )


def _with_market_goals(rows: pl.DataFrame, market: pl.DataFrame) -> pl.DataFrame:
    if market.is_empty():
        return rows.with_columns(
            pl.lit(None, dtype=pl.Float64).alias(c) for c in ("team_goals", "opponent_goals")
        )
    home = pl.col("was_home")
    rows = rows.with_columns(
        pl.when(home).then("home_team_id").otherwise("away_team_id").alias("_team"),
        pl.when(home).then("away_team_id").otherwise("home_team_id").alias("_opponent"),
    )
    for side, name in (("_team", "team_goals"), ("_opponent", "opponent_goals")):
        rows = rows.join(
            market.select("fixture_id", pl.col("team_id").alias(side), pl.col("lambda_market_xg").alias(name)),
            on=["fixture_id", side], how="left",
        )
    return rows


def _matrix(rows: pl.DataFrame) -> np.ndarray:
    return rows.select(pl.col(FEATURES).cast(pl.Float32)).to_numpy()


def direct_points(season_id: int, train_seasons: list[int], fixture_ids: list[int]) -> pl.DataFrame:
    """Expected points per player and upcoming fixture."""
    seasons = sorted({*train_seasons, season_id})
    played = build_feature_table(season_ids=seasons).filter(
        ~pl.col("fixture_id").is_in(fixture_ids)
    )
    train = _with_market_goals(_form(played, shift=1), pit.market_xg_for_fixtures())
    latest = _form(played, shift=0).group_by("player_id", maintain_order=True).last()
    upcoming = (
        build_prediction_feature_table(season_id, fixture_ids)
        .with_columns((pl.col("current_team_id") == pl.col("home_team_id")).alias("was_home"))
        .join(latest.select("player_id", *FORM), on="player_id", how="left")
    )
    upcoming = _with_market_goals(upcoming, market_xg_with_fallback(season_id, fixture_ids))

    x, target, x_new = _matrix(train), train["total_points"].to_numpy().astype(float), _matrix(upcoming)
    boosted = lgb.train(
        {
            "objective": "l2", "num_leaves": 15, "learning_rate": 0.03, "min_data_in_leaf": 200,
            "feature_fraction": 0.6, "bagging_fraction": 0.7, "bagging_freq": 1,
            "verbosity": -1, "num_threads": 4, "seed": 0,
        },
        lgb.Dataset(x, target),
        350,
    )
    trees = ExtraTreesRegressor(
        60, min_samples_leaf=20, max_features=0.35, max_samples=0.5,
        bootstrap=True, n_jobs=4, random_state=0,
    ).fit(np.nan_to_num(x, nan=-1), target)
    points = (np.asarray(boosted.predict(x_new)) + trees.predict(np.nan_to_num(x_new, nan=-1))) / 2
    return upcoming.select("player_id", "gameweek").with_columns(pl.Series("points", points))


def gameweek_points(
    season_id: int, train_seasons: list[int], fixture_ids: list[int]
) -> dict[tuple[int, int], float]:
    rows = direct_points(season_id, train_seasons, fixture_ids)
    return {
        (pid, gw): x
        for pid, gw, x in rows.group_by("player_id", "gameweek").agg(pl.col("points").sum()).iter_rows()
    }


def blend_payload(gw: int, current: dict, direct: dict, *, skip: set[int]) -> dict:
    """Equal weights over players both models cover. `skip` keeps manual minutes in charge."""
    return {
        "gw": gw,
        "finished_at": dt.datetime.now(dt.UTC).isoformat(),
        "players": [
            {
                "player_id": pid,
                "current": x,
                "direct": direct[pid, week],
                "blend": (x + direct[pid, week]) / 2,
            }
            for (pid, week), x in sorted(current.items())
            if week == gw and (pid, week) in direct and pid not in skip
        ],
    }


def blend_review(trials: dict, results: dict) -> list[dict]:
    """Both forecasts' errors on the same players, one row per finished gameweek."""
    weekly = []
    for gw, trial in sorted(trials.items()):
        rows = [
            (r, results[gw][r["player_id"]]["stats"]["total_points"])
            for r in trial["players"]
            if r["player_id"] in results[gw]
        ]
        if not rows:
            continue
        row: dict = {"gw": gw, "players": len(rows)}
        for arm in ("current", "blend"):
            errors = [r[arm] - y for r, y in rows]
            row[arm] = {
                "squared_error": round(mean(e * e for e in errors), 5),
                "absolute_error": round(mean(abs(e) for e in errors), 5),
                "captain_points": max(rows, key=lambda item: item[0][arm])[1],
            }
        weekly.append(row)
    return weekly
