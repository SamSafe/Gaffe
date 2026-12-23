"""Prospective next-week trials. Only completed, pre-deadline snapshots enter features."""

import itertools
from collections import defaultdict
from datetime import timedelta
from math import exp
from statistics import mean

import polars as pl

from fpl_bot.web.store import read_json, timestamp

DUTIES = ("penalties_order", "direct_freekicks_order", "corners_and_indirect_freekicks_order")


def prior_weeks(folder, bootstrap, gw):
    weeks = []
    for event in sorted(bootstrap["events"], key=lambda e: e["id"]):
        if event["id"] >= gw or not event.get("data_checked"):
            continue
        rows = (read_json(folder / f"live_gw{event['id']}.json") or {}).get("elements", [])
        if rows:
            weeks.append((event["id"], {p["id"]: p["stats"] for p in rows}))
    return weeks[-8:]


def role_features(players, previous, weeks, manager_since=None):
    """Compare three recent weeks with up to five preceding weeks, within club."""
    clubs = defaultdict(list)
    for p in players:
        clubs[p["team"]].append(p)
    out = {}
    for team, club in clubs.items():
        since = (manager_since or {}).get(team, 1)
        tenure = [(g, week) for g, week in weeks if g >= since]
        cores = [
            {p["id"] for p in club if week.get(p["id"], {}).get("starts")} for _, week in tenure
        ]
        churn = [
            len(a - b) / len(a) for a, b in itertools.pairwise(cores) if len(a) == len(b) == 11
        ]
        for p in club:
            pid = p["id"]
            old = previous.get(p["code"])
            history = [week[pid] for _, week in weeks if pid in week]
            starts = [int(r.get("starts", 0) > 0) for r in history]
            peers = [q for q in club if q["element_type"] == p["element_type"] and q != p]
            rivals = sum(
                q.get("status") == "a" and any(q["id"] in c for c in cores[-2:]) for q in peers
            )
            absent = sum(
                q.get("status") in {"i", "s", "u"} and sum(q["id"] in c for c in cores) >= 3
                for q in peers
            )
            features = {
                "manager_since": since,
                "rotation": mean(churn) if churn else None,
                "rivals": rivals,
                "absent": absent,
                "returning": len(history) >= 2
                and history[-2]["minutes"] == 0
                and 0 < history[-1]["minutes"] < 60,
                "recent_starts": mean(starts[-4:]) if starts else None,
                "position_change": bool(old and old["element_type"] != p["element_type"]),
                "duties": [int(p.get(k) == 1) - int(old.get(k) == 1) if old else 0 for k in DUTIES],
            }
            for metric in ("expected_goals", "expected_assists"):
                shares = []
                for window in (weeks[:-3], weeks[-3:]):
                    own = total = 0.0
                    for _, week in window:
                        if pid not in week:
                            continue
                        own += float(week[pid].get(metric) or 0)
                        total += sum(float(week.get(q["id"], {}).get(metric) or 0) for q in club)
                    shares.append(own / (total + 1))
                features[metric] = shares[1] - shares[0] if len(history) >= 6 else 0.0
            out[p["code"]] = features
    return out


def candidate(r, features, workload, prop):
    full, short = r["p_minutes_full"], r["p_minutes_short"]
    baseline = full + 0.15 * short
    risk = min(0.2, workload / 900) * (1 + (features["rotation"] or 0))
    recent = features["recent_starts"]
    start = baseline if recent is None else 0.8 * baseline + 0.2 * recent
    start *= 1 - risk
    if features.get("short_rest_minutes"):
        start *= 1 - min(0.12, features["short_rest_minutes"] / 1200)
    if features["returning"]:
        start += 0.08 * (1 - start)
    start *= 1 - 0.02 * max(0, features["rivals"] - 2)
    start = min(1.0, start + 0.03 * features["absent"] * (1 - start))
    pen, direct, corners = features["duties"]
    goal, assist = r["lambda_goals_per_90"], r["lambda_assists_per_90"]
    # A reclassification makes the old involvement share less informative.
    goal_weight = 0.15 if features["position_change"] else 0.35
    role_goal = max(
        0.0, goal + goal_weight * features["expected_goals"] + 0.08 * pen + 0.02 * direct
    )
    role_assist = max(0.0, assist + 0.35 * features["expected_assists"] + 0.035 * corners)
    exposure = r["expected_minutes"] / 90
    result = {
        "start_base": baseline,
        "start_rotation": start,
        "goal_base": 1 - exp(-goal * exposure),
        "goal_role": 1 - exp(-role_goal * exposure),
        "assist_base": 1 - exp(-assist * exposure),
        "assist_role": 1 - exp(-role_assist * exposure),
    }
    if prop and prop["market_n_books"] >= 2:
        result["goal_market"] = 1 - exp(
            -(0.75 * goal + 0.25 * prop["market_goal_rate_per_90"]) * exposure
        )
        if goal >= 0.15:
            implied = min(1.0, prop["market_p_anytime"] / (1 - exp(-goal)))
            result["start_market"] = 0.85 * baseline + 0.15 * implied
    return result


def forecast_trial(folder, staging, target, workload, now, news=()):
    gw = target["id"]
    captured = timestamp((read_json(folder / "meta.json") or {}).get("refreshed_at"))
    if captured.year < 2000 or not captured <= now < timestamp(target["deadline_time"]):
        return []
    bootstrap = read_json(folder / "bootstrap.json") or {}
    if not bootstrap.get("elements") or not (staging / "fixture_predictions.parquet").exists():
        return []
    previous = {}
    for path in sorted(folder.parent.glob("*/meta.json"), reverse=True):
        when = timestamp((read_json(path) or {}).get("refreshed_at"))
        if when.year >= 2000 and when < captured and (captured - when).days >= 2:
            previous = {
                p["code"]: p
                for p in (read_json(path.parent / "bootstrap.json") or {}).get("elements", [])
            }
            break
    changes = read_json(folder.parent.parent / "manager_changes.json") or []
    manager_since = {}
    for change in changes:
        observed = timestamp(change.get("recorded_at"))
        if observed.year >= 2000 and observed <= now and change["first_gw"] <= gw:
            team = change["team_id"]
            manager_since[team] = max(manager_since.get(team, 1), change["first_gw"])
    weeks = prior_weeks(folder, bootstrap, gw)
    features = role_features(bootstrap["elements"], previous, weeks, manager_since)
    press = {(r["player_id"], r["fixture_id"]): r for r in news}
    players = {p["code"]: p for p in bootstrap["elements"]}
    last_match = {}
    for f in read_json(folder / "fixtures.json") or []:
        if not f.get("finished") or not f.get("event") or f["event"] >= gw:
            continue
        when = timestamp(f.get("kickoff_time"))
        if when >= captured:
            continue
        for club in (f["team_h"], f["team_a"]):
            if club not in last_match or when > last_match[club][0]:
                last_match[club] = when, f["event"]
    history = dict(weeks)
    loads = {(r["player_id"], r["fixture_id"]): r["workload_minutes"] for r in workload}
    path = staging / "player_prop_shadow.parquet"
    props = (
        {(p["player_id"], p["fixture_id"]): p for p in pl.read_parquet(path).to_dicts()}
        if path.exists()
        else {}
    )
    rows = []
    frame = pl.read_parquet(staging / "fixture_predictions.parquet")
    for r in frame.filter(pl.col("gameweek") == gw).iter_rows(named=True):
        key = r["player_id"], r["fixture_id"]
        if key[0] not in features:
            continue
        context = features[key[0]].copy()
        player = players[key[0]]
        last = last_match.get(player["team"])
        if last and timedelta(0) < r["kickoff_utc"] - last[0] <= timedelta(hours=96):
            context["short_rest_minutes"] = (
                history.get(last[1], {}).get(player["id"], {}).get("minutes", 0)
            )
        values = candidate(r, context, loads.get(key, 0), props.get(key))
        if key in press:
            row = press[key]
            values["start_news"] = row["p_minutes_full_news"] + 0.15 * row["p_minutes_short_news"]
        rows.append({"player_id": key[0], "fixture_id": key[1], **values, "features": context})
    return rows
