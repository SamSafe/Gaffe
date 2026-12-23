"""Compare independent, no-chip seasons using the same two forecast views."""

import argparse
from pathlib import Path
from statistics import mean, pstdev

import polars as pl

from fpl_bot.eval.milp_backtest import _per_player_per_gw_actuals, backtest_season
from fpl_bot.web.store import write_json

POLICIES = {
    "baseline": {},
    "discount": {"discount_horizon": True},
    "conservative": {"prefer_roll": True},
    "combined": {"discount_horizon": True, "prefer_roll": True},
    "roll": {"always_roll": True},
}


def summarize(result, actual):
    if not all(
        (
            result.validity_feasibility,
            result.validity_budget,
            result.validity_transfers,
            result.validity_chips,
        )
    ):
        raise ValueError(result.validity_failures)
    if [r.gameweek for r in result.gw_records] != list(range(1, 39)):
        raise ValueError("Expected a complete 38-week season")
    weekly = []
    for record, a in zip(result.gw_records, result.attribution_records, strict=True):
        gw, d = record.gameweek, record.decisions
        if a.gameweek != gw or d.chip_played:
            raise ValueError("Expected aligned weeks without chips")
        gain = None
        if gw <= 35 and d.transferred_out:
            # The scoring harness gives zero to absences and blanks.
            gain = (
                sum(
                    actual.get((p, w), 0) * sign
                    for w in range(gw, gw + 4)
                    for players, sign in ((d.transferred_in, 1), (d.transferred_out, -1))
                    for p in players
                )
                - 4 * d.hits
            )
        weekly.append(
            dict(
                gw=gw,
                points=record.actual_points,
                transfers=len(d.transferred_out),
                hit_points=4 * d.hits,
                captain_regret=a.captain_regret,
                lineup_regret=a.lineup_regret,
                immediate=a.transfer_immediate_gain,
                four_week=gain,
                solver=record.solve_status,
            )
        )
    gains = [w["four_week"] for w in weekly if w["four_week"] is not None]
    return {
        "totals": {
            k: sum(w[k] for w in weekly)
            for k in (
                "points",
                "transfers",
                "hit_points",
                "captain_regret",
                "lineup_regret",
                "immediate",
            )
        },
        "weekly_sd": round(pstdev(w["points"] for w in weekly), 2),
        "four_week_windows": len(gains),
        "mean_four_week_gain": round(mean(gains), 2) if gains else None,
        "profitable_windows": sum(g > 0 for g in gains),
        "opening_squad": sorted(result.gw_records[0].decisions.squad),
        "weekly": weekly,
        "provenance_verified": result.validity_no_future_leakage,
        "warnings": result.validity_failures,
    }


def roster_positions(path):
    """FPL player codes persist across years. Element IDs and positions can change."""
    codes = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
    rows = pl.read_csv(path, columns=["code", "element_type"]).select("code", "element_type")
    if rows["code"].n_unique() != rows.height:
        raise ValueError("Duplicate player codes in season roster")
    # 2024/25 also listed assistant managers, who cannot occupy a player slot.
    return {pid: codes[pos] for pid, pos in rows.iter_rows() if pos in codes}


def compare(season, priced, ratings, destination, policies=POLICIES):
    from fpl_bot.config import settings

    keys = ["fixture_id", "player_id", "total_points"]
    if priced.select("fixture_id", "player_id").is_duplicated().any():
        raise ValueError("Duplicate player-fixture")
    if not priced.select(keys).sort(keys).equals(ratings.select(keys).sort(keys)):
        raise ValueError("Forecast inputs cover different player-fixtures or outcomes")
    for frame in (priced, ratings):
        if frame["e_xpts"].null_count() or not frame["e_xpts"].is_finite().all():
            raise ValueError("Missing or invalid forecast")
        if (
            frame["kickoff_utc"].min().year != 2000 + season
            or frame["kickoff_utc"].max().year != 2001 + season
        ):
            raise ValueError("Forecast season mismatch")
    roster = (
        settings.raw_dir
        / "vaastav"
        / "Fantasy-Premier-League"
        / "data"
        / f"20{season}-{season + 1}"
        / "players_raw.csv"
    )
    positions = roster_positions(roster)
    actual = _per_player_per_gw_actuals(priced)
    opening = None
    for policy in policies:
        print(f"Starting {season} {policy}", flush=True)
        result = backtest_season(
            season,
            list(range(19, season)),
            rho=0.0,
            alpha=0.8,
            beta=0.0,
            horizon=6,
            season_positions=positions,
            priced_eval_df=priced,
            unpriced_eval_df=ratings,
            priced_weeks=2,
            **POLICIES[policy],
        )
        report = summarize(result, actual)
        if opening is not None and opening != report["opening_squad"]:
            raise ValueError("Opening squads differ")
        opening = report["opening_squad"]
        if policy == "roll" and report["totals"]["transfers"]:
            raise ValueError("Roll benchmark made a transfer")
        write_json(destination / f"{season}_{policy}.json", report)
        print(season, policy, report["totals"], flush=True)


def paired_summary(reports):
    """Paired, four-week circular block bootstrap within each season."""
    import numpy as np

    if not reports:
        raise ValueError("No completed seasons")
    for season in reports.values():
        opening = season["baseline"]["opening_squad"]
        for name in POLICIES:
            if season[name]["opening_squad"] != opening:
                raise ValueError("Opening squads differ")
            if [w["gw"] for w in season[name]["weekly"]] != list(range(1, 39)):
                raise ValueError("Incomplete or misaligned weeks")
    rng = np.random.default_rng(42)
    starts = rng.integers(38, size=(5000, len(reports), 10, 1))
    indices = ((starts + np.arange(4)) % 38).reshape(5000, len(reports), 40)[:, :, :38]
    summary = {}

    def matrix(name):
        return np.array(
            [[w["points"] for w in season[name]["weekly"]] for season in reports.values()]
        )

    baseline = matrix("baseline")
    for name in POLICIES:
        scores = matrix(name)
        delta = scores - baseline
        draws = delta[np.arange(len(reports))[None, :, None], indices].mean(axis=(1, 2))
        summary[name] = {
            "points": int(scores.sum()),
            "points_by_season": dict(zip(reports, scores.sum(axis=1).tolist(), strict=True)),
            "weekly_wins": int((delta > 0).sum()),
            "weekly_ties": int((delta == 0).sum()),
            "weekly_losses": int((delta < 0).sum()),
            "points_per_week_vs_baseline": round(float(delta.mean()), 3),
            "interval_90": np.quantile(draws, [0.05, 0.95]).round(3).tolist(),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("season", type=int)
    parser.add_argument("priced", type=Path)
    parser.add_argument("ratings", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    compare(
        args.season, pl.read_parquet(args.priced), pl.read_parquet(args.ratings), args.destination
    )


if __name__ == "__main__":
    main()
