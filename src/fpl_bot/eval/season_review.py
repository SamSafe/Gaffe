"""Read-only scoring of deadline archives and the independent bot ledger."""

from collections import Counter, defaultdict
from math import exp
from statistics import mean

import polars as pl

from fpl_bot.eval.milp_backtest import _build_gw_attribution
from fpl_bot.live.ledger import Ledger, decision
from fpl_bot.optim.scorer import ScorerInputs, score_gw
from fpl_bot.web.service import POSITIONS, optimal_lineup
from fpl_bot.web.store import read_json, timestamp
from fpl_bot.web.team_news import actual_for_fixture


def archives(store, team, events):
    latest = {}
    for path, rec in store.recommendations(team):
        gw = rec["context"]["gameweek"]
        when = timestamp(rec.get("generated_at"))
        if gw not in events or when.year < 2000 or when >= timestamp(events[gw]["deadline_time"]):
            continue
        if path.parent.name.endswith("-previous"):
            continue
        latest[gw] = path.parent
    return latest


def discount_comparison(store, team, events, results, positions):
    """Score the latest complete pair per deadline from the same manager state."""
    pairs = {}
    for path, base in store.recommendations(team):
        gw = base["context"]["gameweek"]
        if gw not in results or path.parent.name.endswith("-previous"):
            continue
        trial = read_json(path.with_name("discount.json")) or {}
        if trial.get("context") != base["context"]:
            continue
        if base.get("solve_meta", {}).get("discount_horizon") is not False:
            continue
        if trial.get("solve_meta", {}).get("discount_horizon") is not True:
            continue
        start = timestamp(base.get("generated_at"))
        end = timestamp(trial.get("generated_at"))
        if start.year >= 2000 and start <= end < timestamp(events[gw]["deadline_time"]):
            pairs[gw] = (base, trial)

    rows = []
    for gw, pair in sorted(pairs.items()):
        actual = results[gw]
        points = {p: r["stats"]["total_points"] for p, r in actual.items()}
        minutes = {p: r["stats"]["minutes"] for p, r in actual.items()}
        scores = []
        for rec in pair:
            plan = rec["decisions"]
            d = decision(plan, gw)
            if not d.squad <= points.keys() or not d.squad <= positions.keys():
                break
            order = {p: 4.0 - i for i, p in enumerate(plan["bench_order"])}
            scores.append(score_gw(ScorerInputs(d, points, minutes, positions, order)).gw_points)
        if len(scores) == 2:
            base_score, trial_score = scores
            rows.append(
                {
                    "gameweek": gw,
                    "baseline": base_score,
                    "discount": trial_score,
                    "difference": trial_score - base_score,
                }
            )
    return {
        "weekly": rows,
        "discount_minus_baseline": sum(r["difference"] for r in rows) if rows else None,
    }


def four_week_gain(d, results):
    moved = d.transferred_in | d.transferred_out
    if not moved or d.chip_played in {"WC1", "WC2", "FH1", "FH2"} or d.gameweek == 1:
        return None
    gain = -4 * d.hits
    for gw in range(d.gameweek, d.gameweek + 4):
        if not moved <= results.get(gw, {}).keys():
            return None
        for pid in moved:
            gain += results[gw][pid]["stats"]["total_points"] * (
                1 if pid in d.transferred_in else -1
            )
    return gain


def score_bot(data, results, users, forecasts, positions):
    rows = []
    initial = data["initial_state"]["squad"]
    for record in data["records"]:
        gw = record["gameweek"]
        if record["status"] != "scored" or gw not in results:
            continue
        frozen = record["frozen"]
        d = decision(frozen["decisions"], gw)
        pts = {pid: v["stats"]["total_points"] for pid, v in results[gw].items()}
        mins = {pid: v["stats"]["minutes"] for pid, v in results[gw].items()}
        if not d.squad <= pts.keys():
            continue
        pos = {int(pid): v for pid, v in frozen["positions"].items()}
        order = {p: 4.0 - i for i, p in enumerate(frozen["decisions"]["bench_order"])}
        scored = score_gw(ScorerInputs(d, pts, mins, pos, order))
        actual = record["result"]["points"]
        if scored.gw_points != actual:
            raise ValueError(f"GW{gw} scoring replay disagrees with the frozen result")
        a = _build_gw_attribution(
            gw=gw,
            decisions=d,
            bot_points=actual,
            final_scoring_players=scored.starting_xi_final,
            actual_pts_this_gw=pts,
            actual_minutes_this_gw=mins,
            actual_by_pgw={(p, gw): v for p, v in pts.items()},
            positions=pos,
            bench_order_xpts=order,
            candidates=set(d.squad),
        )
        roll = None
        if gw in forecasts and set(initial) <= pts.keys() & positions.keys():
            predictions = forecasts[gw]
            players = {
                p: {"position": positions[p], "xpts": predictions.get(p, 0.0)} for p in initial
            }
            lineup = optimal_lineup(initial, players)
            roll = score_gw(
                ScorerInputs(decision(lineup, gw), pts, mins, positions, predictions)
            ).gw_points
        rows.append(
            {
                "gw": gw,
                "bot": actual,
                "user": users.get(gw),
                "always_roll_no_chips": roll,
                "captain_regret": a.captain_regret,
                "lineup_regret": a.lineup_regret,
                "four_week_player_gain_after_hits": four_week_gain(d, results),
            }
        )
    return rows


def diagnostics(errors, misses, events, users, bot):
    """Compare experiment errors on identical observations and flag sustained increases."""
    weekly = defaultdict(dict)
    for name, observations in errors.items():
        grouped = defaultdict(list)
        for gw, value in observations:
            grouped[gw].append(value)
        for gw, values in grouped.items():
            weekly[gw][name] = {"n": len(values), "mean": round(mean(values), 6)}

    changes = {}
    for name, observations in errors.items():
        if name.startswith("goal_brier_market_") and name != "goal_brier_market_0":
            baseline = "goal_brier_market_0"
        elif "_brier_" in name and not name.endswith("_base"):
            baseline = name.split("_brier_")[0] + "_brier_" + name.split("_")[0] + "_base"
        else:
            continue
        if baseline not in errors:
            continue
        deltas = defaultdict(list)
        for (gw, candidate), (week, base) in zip(observations, errors[baseline], strict=True):
            if gw != week:
                raise ValueError("Experiment and baseline cover different gameweeks")
            deltas[gw].append(candidate - base)
        changes[name] = {
            "baseline": baseline,
            "weeks": len(deltas),
            "improved_weeks": sum(mean(d) < 0 for d in deltas.values()),
            "mean_weekly_error_change": round(mean(mean(d) for d in deltas.values()), 6),
        }

    trends = {}
    for name in errors:
        weeks = sorted(g for g in weekly if name in weekly[g])
        if len(weeks) < 6:
            continue
        recent = [weekly[g][name]["mean"] for g in weeks[-3:]]
        prior = mean(weekly[g][name]["mean"] for g in weeks[-6:-3])
        trends[name] = {
            "weeks": weeks[-6:],
            "previous_three": round(prior, 6),
            "latest_three": round(mean(recent), 6),
            "all_three_worse": all(v > prior for v in recent),
        }

    scored = {r["gw"]: r["bot"] for r in bot}
    rows = []
    for gw, e in sorted(events.items()):
        rows.append(
            {
                "gw": gw,
                "user_net": users.get(gw),
                "bot_net": scored.get(gw),
                "published_average": e.get("average_entry_score"),
                "errors": weekly.get(gw, {}),
                "largest_top30_misses": sorted(
                    misses.get(gw, []), key=lambda r: abs(r["actual"] - r["forecast"]), reverse=True
                )[:5],
            }
        )
    return {"weekly": rows, "experiments": changes, "error_trends": trends}


def save_review(store, team, snapshot, bootstrap):
    """Publish the latest complete review alongside the finalized snapshot."""
    if not any(e.get("data_checked") for e in bootstrap["events"]):
        return
    from fpl_bot.web.store import write_json

    report = assess(store, team, snapshot=snapshot)
    write_json(snapshot / "season_review.json", report)


def recent_form(bootstrap, folder, gw):
    """Archive the four latest finalized weeks available when the forecast runs."""
    previous = sorted(
        e["id"] for e in bootstrap["events"] if e["id"] < gw and e.get("data_checked")
    )[-4:]
    ids = {p["id"]: p["code"] for p in bootstrap["elements"]}
    values = defaultdict(list)
    for week in previous:
        for player in (read_json(folder / f"live_gw{week}.json") or {}).get("elements", []):
            if player["id"] in ids:
                values[ids[player["id"]]].append(player["stats"]["total_points"])
    return {
        "weeks": previous,
        "predictions": {str(p): mean(v) for p, v in values.items() if len(v) == len(previous)},
    }


def weekly_coverage(events, results, paths, forecasts):
    rows = []
    for gw in sorted(events):
        path = paths.get(gw)
        status = (
            "missing results"
            if gw not in results
            else "no pre-deadline forecast"
            if not path
            else "missing player projections"
            if gw not in forecasts
            else "scored"
        )
        row = {"gw": gw, "status": status}
        if status == "scored":
            saved = read_json(path / "recent_form.json") or {}
            if (
                timestamp(saved.get("saved_at")) < timestamp(events[gw]["deadline_time"])
                and timestamp(saved.get("saved_at")).year >= 2000
            ):
                form = saved["predictions"]
                ranked = sorted(forecasts[gw], key=forecasts[gw].get, reverse=True)[:30]
                common = [p for p in ranked if str(p) in form and p in results[gw]]
                if common:
                    actual = {p: results[gw][p]["stats"]["total_points"] for p in common}
                    row["comparison"] = {
                        "n": len(common),
                        "model_mae": round(
                            mean(abs(forecasts[gw][p] - actual[p]) for p in common), 4
                        ),
                        "recent_form_mae": round(
                            mean(abs(form[str(p)] - actual[p]) for p in common), 4
                        ),
                    }
        rows.append(row)
    return rows


def assess(store, team, *, replay=False, snapshot=None):
    folder = snapshot or store.snapshot_dir(team)
    if not folder:
        raise ValueError("No local season snapshot")
    bootstrap = read_json(folder / "bootstrap.json") or {}
    events = {e["id"]: e for e in bootstrap["events"] if e.get("data_checked")}
    ids = {p["id"]: p["code"] for p in bootstrap["elements"]}
    positions = {
        p["code"]: POSITIONS[p["element_type"]]
        for p in bootstrap["elements"]
        if p["element_type"] in POSITIONS
    }
    results = {}
    for gw in events:
        rows = (read_json(folder / f"live_gw{gw}.json") or {}).get("elements", [])
        if rows:
            results[gw] = {ids[r["id"]]: r for r in rows if r["id"] in ids}
    users = {
        r["event"]: r["points"] - r.get("event_transfers_cost", 0)
        for r in (read_json(folder / "history.json") or {}).get("current", [])
    }
    fixtures = {
        f["code"]: f for f in (read_json(folder / "fixtures.json") or []) if f.get("finished")
    }
    counts = Counter(
        (f["event"], club) for f in fixtures.values() for club in (f["team_h"], f["team_a"])
    )
    errors = defaultdict(list)
    misses = defaultdict(list)
    names = {p["code"]: p.get("web_name") for p in bootstrap["elements"]}
    forecasts = {}
    experiments = []
    paths = archives(store, team, events)
    trials = {}
    blends = {}
    for gw, path in paths.items():
        if gw not in results:
            continue
        actual = results[gw]
        for name, saved in (("market_trial.json", trials), ("blend_trial.json", blends)):
            trial = read_json(path / name) or {}
            end = timestamp(trial.get("finished_at"))
            if (
                trial.get("gw") == gw
                and end.year >= 2000
                and end < timestamp(events[gw]["deadline_time"])
            ):
                saved[gw] = trial
        if replay and (path / "player_predictions.json").exists():
            experiments.append(replay_week(folder, path, actual))
        trial = read_json(path / "team_news_trial.json") or {}
        forecasts[gw] = {
            r["player_id"]: r["expected_points"]
            for r in (read_json(path / "player_predictions.json") or [])
            if r["gameweek"] == gw
        }
        if not forecasts[gw]:
            del forecasts[gw]
        else:
            for pid, x in sorted(forecasts[gw].items(), key=lambda item: -item[1])[:30]:
                if pid in actual:
                    misses[gw].append(
                        {
                            "player": names.get(pid),
                            "player_id": pid,
                            "forecast": round(x, 3),
                            "actual": actual[pid]["stats"]["total_points"],
                        }
                    )
                    errors["top30_absolute_error"].append(
                        (gw, abs(x - actual[pid]["stats"]["total_points"]))
                    )
        prop = path / "player_prop_shadow.parquet"
        if prop.exists():
            for r in pl.read_parquet(prop).iter_rows(named=True):
                f = fixtures.get(r["fixture_id"])
                player = actual.get(r["player_id"])
                if (
                    not f
                    or f["event"] != gw
                    or actual_for_fixture(player, f["id"]) is None
                    or r["e_minutes"] is None
                    or r["market_n_books"] < 2
                ):
                    continue
                goal = int(
                    any(
                        s["identifier"] == "goals_scored" and s["value"] > 0
                        for match in player.get("explain", [])
                        if match["fixture"] == f["id"]
                        for s in match["stats"]
                    )
                )
                for weight in (0, 0.25, 0.5, 1):
                    rate = (1 - weight) * r["lambda_goals_per_90_model"] + weight * r[
                        "market_goal_rate_per_90"
                    ]
                    errors[f"goal_brier_market_{weight}"].append(
                        (gw, (1 - exp(-rate * r["e_minutes"] / 90) - goal) ** 2)
                    )
        if not (
            timestamp(trial.get("finished_at")).year >= 2000
            and timestamp(trial["finished_at"]) < timestamp(events[gw]["deadline_time"])
        ):
            continue
        for r in trial.get("role_trial", []):
            f = fixtures.get(r["fixture_id"])
            player = actual.get(r["player_id"])
            if (
                not f
                or f["event"] != gw
                or not player
                or any(counts[gw, f[k]] != 1 for k in ("team_h", "team_a"))
            ):
                continue
            if actual_for_fixture(player, f["id"]) is None:
                continue
            for arm, target in (
                ("start_rotation", "starts"),
                ("start_market", "starts"),
                ("start_news", "starts"),
                ("goal_role", "goals_scored"),
                ("assist_role", "assists"),
            ):
                if arm not in r or target not in player["stats"]:
                    continue
                outcome = int(player["stats"][target] > 0)
                for key in (arm.split("_")[0] + "_base", arm):
                    errors[arm + "_brier_" + key].append((gw, (r[key] - outcome) ** 2))
    from fpl_bot.eval.blend_trial import blend_review
    from fpl_bot.eval.market_trial import trial_review
    from fpl_bot.live.rolling_trial import RollingTrial

    data = Ledger(store, team).read()
    bot = score_bot(data, results, users, forecasts, positions) if data else []
    return {
        **diagnostics(errors, misses, events, users, bot),
        "weekly_coverage": weekly_coverage(events, results, paths, forecasts),
        "market_trials": trial_review(trials, fixtures, results),
        "blend_trial": blend_review(blends, results),
        "rolling_strategies": RollingTrial(store, team).report(),
        "policy_replays": experiments,
        "discount_comparison": discount_comparison(store, team, events, results, positions),
        "finalized_weeks": sorted(results),
        "missed_bot_weeks": [r["gameweek"] for r in data["records"] if r["status"] == "missed"]
        if data
        else [],
        "bot": bot,
        "paired_leads": {
            name: {"weeks": len(pairs), "bot_minus_baseline": sum(pairs) if pairs else None}
            for name in ("user", "always_roll_no_chips")
            for pairs in [[r["bot"] - r[name] for r in bot if r[name] is not None]]
        },
        "errors": {
            key: {
                "n": len(vals),
                "weeks": sorted({g for g, v in vals}),
                "mean": round(mean(v for g, v in vals), 6),
            }
            for key, vals in errors.items()
        },
    }


def replay_week(folder, path, actual):
    """Paired, independent one-week replays from saved pre-deadline states."""
    from fpl_bot.live.market_state import selling_price
    from fpl_bot.optim.milp import MilpInputs, solve_rolling_horizon
    from fpl_bot.optim.state import BacktestState
    from fpl_bot.optim.transfer_review import review_moves

    rec = read_json(path / "recommendation.json") or {}
    ctx = rec["context"]
    gw = ctx["gameweek"]
    before = ctx["state_before"]
    snapshots = [
        p.parent
        for p in sorted(folder.parent.glob("*/meta.json"))
        if timestamp((read_json(p) or {}).get("refreshed_at")).year >= 2000
        and timestamp((read_json(p) or {})["refreshed_at"]) <= timestamp(rec["generated_at"])
        and (read_json(p.parent / "state.json") or {}).get("gameweek") == gw
    ]
    if not snapshots:
        return {"gw": gw, "skipped": "No earlier market snapshot"}
    snapshot = snapshots[-1]
    basis = {int(k): v for k, v in (read_json(snapshot / "state.json") or {})["cost_basis"].items()}
    state = BacktestState(
        ctx["season_id"],
        gw,
        frozenset(before["squad"]),
        before["bank_tenths"],
        before["free_transfers"],
        frozenset(before["chips_used"]),
        basis,
    )
    market = {
        p["code"]: p
        for p in (read_json(snapshot / "bootstrap.json") or {})["elements"]
        if p["element_type"] in POSITIONS
    }
    pred = {
        (r["player_id"], r["gameweek"]): r["expected_points"]
        for r in (read_json(path / "player_predictions.json") or [])
    }
    weeks = sorted({w for _, w in pred if w >= gw})[:6]
    if len(state.squad) != 15 or not state.squad <= market.keys() or not weeks or weeks[0] != gw:
        return {"gw": gw, "skipped": "Incomplete market or forecast"}
    pool = set(state.squad)
    for pos in POSITIONS:
        ranked = sorted(
            (p for p in market if market[p]["element_type"] == pos and (p, gw) in pred),
            key=lambda p: (-sum(pred.get((p, w), 0) for w in weeks), p),
        )
        pool.update(ranked[:15])
        pool.update(sorted(ranked, key=lambda p: market[p]["now_cost"])[:3])
    prices = {p: market[p]["now_cost"] for p in pool}
    sell = {p: selling_price(v, basis.get(p, v)) for p, v in prices.items()}
    positions = {p: POSITIONS[market[p]["element_type"]] for p in pool}
    inputs = MilpInputs(
        state,
        weeks,
        sorted(pool),
        pred,
        {},
        prices,
        sell,
        positions,
        {p: market[p]["team"] for p in pool},
        rho=0.0,
        alpha=0.0,
        beta=0.0,
    )
    result = {
        "gw": gw,
        "price_basis_estimated": bool(
            (read_json(snapshot / "state.json") or {}).get("approximate_prices")
            or state.squad - basis.keys()
        ),
    }
    for label in ("baseline", "prefer_roll", "discount", "roll"):
        inputs.discount_horizon = label == "discount"
        inputs.hold_first_week = label == "roll"
        if label == "prefer_roll":
            d, meta = review_moves(inputs, time_limit_s=15, prefer_roll=True)
        else:
            d, meta = solve_rolling_horizon(inputs, time_limit_s=15)
        if not d.squad <= actual.keys():
            result[label] = None
            continue
        points = score_gw(
            ScorerInputs(
                d,
                {p: actual[p]["stats"]["total_points"] for p in d.squad},
                {p: actual[p]["stats"]["minutes"] for p in d.squad},
                positions,
                {p: pred.get((p, gw), 0.0) for p in d.squad},
            )
        ).gw_points
        result[label] = {
            "points": points,
            "transfers": len(d.transferred_in),
            "hits": d.hits,
            "solver": meta["termination"],
        }
    return result
