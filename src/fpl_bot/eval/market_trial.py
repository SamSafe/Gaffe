"""Compare legacy and all-line bookmaker fits without writing production xG."""

from collections import defaultdict
from math import exp, lgamma, log
from statistics import mean
from types import SimpleNamespace

from fpl_bot.derive.dixon_coles import (
    _consensus_market_probs,
    fit_lambdas,
    fit_lambdas_from_markets,
)
from fpl_bot.ingest.oddsapi import OA_TO_FPL_SHORT, _outcome_to_selection
from fpl_bot.web.store import read_json, timestamp


def fit_pair(rows, cutoff):
    markets = _consensus_market_probs(rows, as_of=cutoff)["markets"]
    if "1X2" not in markets:
        return None
    result = markets["1X2"]
    over = markets.get("totals_2.5", {}).get("over", 0.55)
    base = fit_lambdas(result["home"], result["draw"], over)
    home, away, _ = fit_lambdas_from_markets(markets, init=base)
    return {
        "legacy": list(base),
        "all": [home, away],
        "lines": sorted(k for k in markets if k.startswith("totals_")),
    }


def market_pairs(raw_dir, bootstrap, fixtures, now):
    """Use the last available file per match, never a later pull of earlier quotes."""
    clubs = {r["short_name"]: r["id"] for r in bootstrap["teams"]}
    deadlines = {r["id"]: timestamp(r["deadline_time"]) for r in bootstrap["events"]}
    lookup = {
        (f["team_h"], f["team_a"], timestamp(f["kickoff_time"]).date()): f
        for f in fixtures
        if f.get("kickoff_time") and f.get("event") in deadlines
    }
    pairs = {}
    for path in sorted(
        (raw_dir / "oddsapi").glob("*/soccer_epl_h2h+spreads+totals.json"), reverse=True
    ):
        meta = read_json(path.with_suffix(".meta.json")) or {}
        fetched = timestamp(meta.get("fetched_at"))
        if fetched.year < 2000 or fetched > now:
            continue
        for event in read_json(path) or []:
            home, away = event["home_team"], event["away_team"]
            fixture = lookup.get(
                (
                    clubs.get(OA_TO_FPL_SHORT.get(home)),
                    clubs.get(OA_TO_FPL_SHORT.get(away)),
                    timestamp(event["commence_time"]).date(),
                )
            )
            if not fixture or fixture["code"] in pairs or fetched >= deadlines[fixture["event"]]:
                continue
            rows = []
            for book in event["bookmakers"]:
                for market in book["markets"]:
                    quote = timestamp(
                        market.get("last_update") or book.get("last_update") or meta["fetched_at"]
                    )
                    if quote.year < 2000 or quote > fetched:
                        continue
                    for outcome in market["outcomes"]:
                        selection, key = _outcome_to_selection(market["key"], outcome, home, away)
                        if selection:
                            rows.append(
                                SimpleNamespace(
                                    bookmaker=book["key"],
                                    market=key,
                                    selection=selection,
                                    decimal_odds=outcome["price"],
                                    quote_time=quote,
                                )
                            )
            try:
                pair = fit_pair(rows, fetched)
            except RuntimeError:
                continue
            if pair:
                pairs[fixture["code"]] = dict(
                    pair,
                    fixture=fixture["code"],
                    gw=fixture["event"],
                    fetched_at=fetched.isoformat(),
                )
    return list(pairs.values())


def market_scores(pairs, fixtures):
    groups = defaultdict(list)
    for pair in pairs:
        match = fixtures.get(pair["fixture"])
        if not match or not match.get("finished") or match["event"] != pair["gw"]:
            continue
        goals = [match["team_h_score"], match["team_a_score"]]
        if None in goals:
            continue
        line = "2.5" if "totals_2.5" in pair["lines"] else ("other" if pair["lines"] else "none")
        for group in ("overall", line):
            groups[group].append((pair, goals))

    scores = {}
    for group, samples in groups.items():
        result = {"fixtures": len(samples), "weeks": sorted({p["gw"] for p, _ in samples})}
        for arm in ("legacy", "all"):
            sides = [(mu, y) for p, goals in samples for mu, y in zip(p[arm], goals, strict=True)]
            result[arm] = {
                "goal_log_loss": round(
                    mean(mu - y * log(mu) + lgamma(y + 1) for mu, y in sides), 6
                ),
                "clean_sheet_brier": round(mean((exp(-mu) - (y == 0)) ** 2 for mu, y in sides), 6),
            }
        scores[group] = result
    return scores


def scorer_players(players, weight):
    import polars as pl

    eligible = (pl.col("market_n_books") >= 2) & pl.col("market_goal_rate_per_90").is_not_null()
    return players.with_columns(
        pl.when(eligible)
        .then(
            (1 - weight) * pl.col("lambda_goals_per_90_model")
            + weight * pl.col("market_goal_rate_per_90")
        )
        .otherwise(pl.col("lambda_goals_per_90_model"))
        .alias("lambda_goals_per_90")
    )


def simulate_trials(prepared, simulator, gw, directory):
    """Resimulate only the decision week. Each fixture has its own deterministic seed."""
    import datetime as dt
    from dataclasses import replace

    import polars as pl
    from sqlalchemy import select

    from fpl_bot.db.models import FactOdds
    from fpl_bot.db.session import session_scope
    from fpl_bot.features.bps import fixture_inputs_iter
    from fpl_bot.web.store import write_json

    cutoff = dt.datetime.now(dt.UTC)
    current = replace(prepared, fixtures=prepared.fixtures.filter(pl.col("gameweek") == gw))
    quotes = defaultdict(list)
    with session_scope() as db:
        query = select(FactOdds).where(
            FactOdds.fixture_id.in_(current.fixtures["fixture_id"].to_list()),
            FactOdds.recorded_at <= cutoff,
            FactOdds.quote_time <= cutoff,
        )
        for row in db.scalars(query):
            quotes[row.fixture_id].append(row)
    matches, points = [], []
    for f in fixture_inputs_iter(current):
        try:
            pair = fit_pair(quotes[f.fixture_id], cutoff)
        except RuntimeError:
            # A failed goal-rate fit must not discard independent scorer comparisons.
            pair = None
        arms = {}
        if pair:
            matches.append(dict(pair, fixture=f.fixture_id, gw=gw))
            for name in ("legacy", "all"):
                h, a = pair[name]
                arms[name] = replace(
                    f,
                    home_team_lambda=h,
                    away_team_lambda=a,
                    home_market_cs_prob=exp(-a),
                    away_market_cs_prob=exp(-h),
                )
        if f.players.filter(pl.col("market_n_books") >= 2).height:
            arms["model"] = replace(f, players=scorer_players(f.players, 0))
            arms["blend25"] = replace(f, players=scorer_players(f.players, 0.25))
        for arm, inputs in arms.items():
            sim = simulator.simulate_fixture(inputs)
            for pid, x in sim.select("player_id", "e_xpts").iter_rows():
                points.append([f.fixture_id, pid, arm, x])
    write_json(
        directory / "market_trial.json",
        {
            "gw": gw,
            "cutoff": cutoff.isoformat(),
            "finished_at": dt.datetime.now(dt.UTC).isoformat(),
            "matches": matches,
            "points": points,
            "iterations": simulator.n_iterations,
            "seed": simulator.seed,
        },
    )


def trial_review(trials, fixtures, results):
    """Only score complete gameweeks for each arm, including doubles and non-appearances."""
    matches = []
    scores = {}
    for gw, trial in trials.items():
        matches.extend(trial["matches"])
        for label, base, alt in (
            ("market_lines", "legacy", "all"),
            ("scorer_weight", "model", "blend25"),
        ):
            values = defaultdict(lambda: defaultdict(float))
            covered = defaultdict(set)
            player_fixtures = defaultdict(set)
            for fid, pid, arm, x in trial["points"]:
                if arm in (base, alt):
                    values[pid][arm] += x
                    covered[arm].add(fid)
                    player_fixtures[pid, arm].add(fid)
            expected = {fid for fid, f in fixtures.items() if f["event"] == gw}
            if not expected or covered[base] != expected or covered[alt] != expected:
                continue
            rows = [
                (v[base], v[alt], results[gw][pid]["stats"]["total_points"])
                for pid, v in values.items()
                if len(v) == 2
                and pid in results[gw]
                and player_fixtures[pid, base] == player_fixtures[pid, alt]
            ]
            if rows:
                scores.setdefault(label, []).append(
                    {
                        "gw": gw,
                        "players": len(rows),
                        base: round(mean(abs(x - y) for x, _, y in rows), 5),
                        alt: round(mean(abs(x - y) for _, x, y in rows), 5),
                    }
                )
    return {"team_metrics": market_scores(matches, fixtures), "weekly_points_mae": scores}
