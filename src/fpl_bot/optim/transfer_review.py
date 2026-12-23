"""Compare feasible paths with common fixture draws and solver bounds."""

from dataclasses import replace

import numpy as np

from fpl_bot.optim.milp import HIT_COST, solve_rolling_horizon


def paired_gain(plan, hold, frame):
    """Fixed XI paths, including chips and hits, before automatic substitutions."""
    delta = np.zeros(len(frame["point_draws"][0]))
    for path, sign in ((plan, 1), (hold, -1)):
        for step in path:
            delta -= sign * HIT_COST * step["hits"]
            week = frame.filter(frame["gameweek"] == step["gw"])
            for pid, draws in week.select("player_id", "point_draws").iter_rows():
                mult = step["multipliers"].get(pid, 0)
                if mult:
                    delta += (sign * mult) * np.asarray(draws)
    return {
        "draws": len(delta),
        "mean": round(float(delta.mean()), 3),
        "profit": float(np.mean(delta > 0)),
        "tie": float(np.mean(delta == 0)),
        "p10": float(np.quantile(delta, 0.1)),
        "p90": float(np.quantile(delta, 0.9)),
    }


def review_moves(inputs, *, time_limit_s, frame=None, prefer_roll=False):
    capture = frame is not None and "point_draws" in frame.columns
    plan, meta = solve_rolling_horizon(inputs, time_limit_s=time_limit_s, capture_path=capture)
    if (
        not inputs.state.squad
        or not plan.transferred_in
        or plan.chip_played in {"WC1", "WC2", "FH1", "FH2"}
    ):
        meta.pop("path", None)
        return plan, meta
    locked = replace(inputs, hold_first_week=True)
    try:
        hold, alt = solve_rolling_horizon(
            locked, time_limit_s=min(time_limit_s, 120), capture_path=capture
        )
    except RuntimeError:
        meta.pop("path", None)
        meta["review_status"] = "roll unavailable"
        return plan, meta

    # Only a feasible move beating the roll upper bound establishes an advantage.
    refined = False
    if alt.get("upper_bound") is None or meta["objective"] <= alt["upper_bound"] + 0.001:
        for candidate in (inputs, locked):
            try:
                choice, result = solve_rolling_horizon(
                    candidate,
                    time_limit_s=min(time_limit_s, 30),
                    mip_rel_gap=0.001,
                    capture_path=capture,
                )
            except RuntimeError:
                continue
            refined = True
            if candidate is locked:
                if result["objective"] >= alt["objective"]:
                    hold, alt = choice, result
            elif result["objective"] >= meta["objective"]:
                plan, meta = choice, result

    path, other = meta.pop("path", None), alt.pop("path", None)
    if not plan.transferred_in or plan.chip_played in {"WC1", "WC2", "FH1", "FH2"}:
        return plan, meta
    gain = meta["objective"] - alt["objective"]
    bound = alt.get("upper_bound")
    proven = bound is not None and meta["objective"] > bound + 0.001
    review = {
        "plan_objective": round(meta["objective"], 2),
        "hold_objective": round(alt["objective"], 2),
        "gain": round(gain, 2),
        "weeks": len(inputs.horizon_weeks),
        "roll_upper_bound": bound,
        "refined": refined,
        "beats_roll_bound": proven,
        "tolerance": round(max(0, bound - alt["objective"]) + 0.005, 2)
        if bound is not None
        else None,
    }
    if capture:
        review["simulation"] = paired_gain(path, other, frame)
    if prefer_roll and not proven:
        plan, meta = hold, alt
        review["selected_roll"] = True
    meta["hold_comparison"] = review
    return plan, meta
