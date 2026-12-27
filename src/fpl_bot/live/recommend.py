"""Phase 6 live recommend pipeline.

End-to-end: read state → build candidates → apply status filter → run
MILP → emit recommendation files (markdown + JSON).

Reuses every Phase 1 → Phase 5 component. The only new logic vs the
backtest harness is the status override path: injured players are dropped
from the candidate set; doubtful players have their xPts attenuated by
chance_of_playing/100 before the MILP sees them.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import polars as pl

from fpl_bot.db import pit
from fpl_bot.eval.milp_backtest import (
    _per_player_per_gw_appearances,
    _per_player_per_gw_predictions,
    _per_player_per_gw_prices,
    _resolve_price_at_gw,
    _team_id_per_player_for_season,
)
from fpl_bot.eval.xpts_eval import run_predict_only
from fpl_bot.features import manual_overrides
from fpl_bot.live.market_state import apply_current_market, selling_price
from fpl_bot.live.state_builder import (
    LiveStatusOverrides,
    load_status_overrides,
    load_user_sell_prices,
    load_user_state,
)
from fpl_bot.models.validation import TRAINING_POLICY_VERSION
from fpl_bot.optim.candidate_filter import select_candidates
from fpl_bot.optim.chip_scheduler import (
    free_hit_gws,
    horizon_before_free_hit,
    make_chip_schedule,
)
from fpl_bot.optim.eo import eo_for_candidates
from fpl_bot.optim.fixture_analytics import load_fixture_analytics
from fpl_bot.optim.milp import MilpInputs, solve_rolling_horizon
from fpl_bot.optim.prediction_postprocess import apply_prediction_postprocessing
from fpl_bot.optim.state import (
    ALL_CHIP_SLOTS,
    CHIPS_FIRST_HALF,
    SECOND_HALF_FIRST_GW,
    BacktestState,
)

OUTPUT_ROOT = Path("data/live/recommendations")


@dataclass
class RecommendationContext:
    """All inputs needed to write a recommendation."""

    season_id: int
    gameweek: int
    team_id: int
    state_before: dict  # serialized BacktestState fields
    chip_schedule: dict[str, int]
    overrides: dict  # excluded_player_ids, xpts_attenuator
    horizon_gws: list[int]
    candidates_count: int


DOUBT_PRICED_WITHIN_HOURS = 12.0
# Simulated predictions per process, keyed by every input that shapes them.
_PREDICTIONS: dict[tuple, pl.DataFrame] = {}


def _attenuate_predictions(
    pred_by_pgw: dict[tuple[int, int], float],
    overrides: LiveStatusOverrides,
    *,
    news_attenuator: dict[tuple[int, int], float] | None = None,
    unexclude_returning: set[int] | None = None,
    doubt_priced_gws: frozenset[int] = frozenset(),
) -> dict[tuple[int, int], float]:
    """Multiply pred by attenuator for doubtful players; drop excluded.

    Phase 7 2.1: `news_attenuator` is a per-(player, gw) multiplier from
    parsed news text (e.g., 0.0 for the GWs a player is out, no entry for
    GWs after their return-date). `unexclude_returning` lists players who
    are currently in excluded_player_ids but have a return-date inside the
    horizon — we KEEP them as candidates so the MILP can pick them for
    post-return GWs.

    `doubt_priced_gws` are gameweeks whose minutes already price the doubt:
    the market minutes model reads managers' reaction to the same flag, and
    multiplying by chance_of_playing again under-predicted flagged players
    (2026/27 GW2/GW4, data/audits/2026-10-19/doubtful_check.py).
    """
    out: dict[tuple[int, int], float] = {}
    unexcl = unexclude_returning or set()
    for (pid, gw), v in pred_by_pgw.items():
        if pid in overrides.excluded_player_ids and pid not in unexcl:
            continue
        mult = 1.0 if gw in doubt_priced_gws else overrides.xpts_attenuator.get(pid, 1.0)
        if news_attenuator is not None:
            mult *= news_attenuator.get((pid, gw), 1.0)
        out[(pid, gw)] = v * mult
    return out


def generate_recommendation(
    *,
    season_id: int,
    gameweek: int,
    team_id: int,
    train_seasons: list[int],
    horizon: int = 6,
    rho: float = 0.0,
    alpha: float = 0.8,
    beta: float = 0.0,
    n_iterations: int = 500,
    cache_predictions: bool = True,
    cache_dir: Path = Path("data/cache/xpts_predictions"),
    output_dir: Path | None = None,
    state_override: BacktestState | None = None,
    compare_hold: bool = True,
    discount_horizon: bool = False,
    discount_deadline: dt.datetime | None = None,
    news_trial=None,
) -> tuple[Path, Path]:
    """Run the full Phase 6 pipeline and write recommendation files.

    Returns (markdown_path, json_path).
    ``cache_predictions`` is retained for caller compatibility; live horizons
    always regenerate because historical evaluation caches lack freshness keys.
    """
    # 1. Generate fresh predictions from upcoming-fixture feature rows.
    eval_df: pl.DataFrame | None = None
    # Historical evaluation caches are not live forecasts: their keys do not
    # identify current results, odds, news, overrides, or feature code. Always
    # regenerate the live horizon rather than silently serving stale values.

    # A live cache miss needs only upcoming predictions. Running a historical
    # evaluation fold here trains the stack twice and cannot fill future GWs.

    pred_by_pgw: dict[tuple[int, int], float] = {}
    if eval_df is not None and not eval_df.is_empty():
        pred_by_pgw = _per_player_per_gw_predictions(eval_df)

    cached_gws = sorted({gw for (_, gw) in pred_by_pgw if gw > 0})
    target_horizon_gws = list(range(gameweek, min(39, gameweek + horizon)))
    from fpl_bot.live.news_extract import (
        build_pred_attenuator,
        latest_news_per_player,
        return_gw_for_date,
    )

    # The current extractor emits explicit availability masks (principally
    # pre-return 0.0). Feed them into upcoming-fixture minutes probabilities;
    # the later xPts attenuator remains as a fallback for cached predictions.
    news_attenuator = build_pred_attenuator(
        season_id=season_id, horizon_gws=target_horizon_gws
    )
    missing_gws = [w for w in target_horizon_gws if w not in cached_gws]
    expected_minutes: dict[tuple[int, int], float] = {}

    if missing_gws:
        # Phase 6 v2: predict-only for upcoming fixtures
        from sqlalchemy import select as sa_select

        from fpl_bot.db.models import DimFixture
        from fpl_bot.db.session import session_scope
        with session_scope() as s:
            upcoming_ids = [
                int(r[0])
                for r in s.execute(
                    sa_select(DimFixture.fixture_id).where(
                        (DimFixture.season_id == season_id)
                        & (DimFixture.gameweek.in_(missing_gws))
                    )
                ).all()
            ]
        if upcoming_ids:
            # Phase 8 shadow log lands beside the recommendation for this GW.
            shadow_dir = output_dir or (
                OUTPUT_ROOT / f"season_{season_id}" / f"gw_{gameweek}"
            )
            # Manual team-news overrides (configs/expected_minutes_overrides.yaml).
            # Resolved here so an unresolvable name fails before the expensive
            # solve rather than after it.
            expected_minutes = manual_overrides.resolve_expected_minutes(
                season_id=season_id,
                gameweeks=missing_gws,
                web_name_to_player_id=pit.web_name_to_player_id(),
            )
            if expected_minutes:
                console_note = (
                    f"applying {len(expected_minutes)} manual expected-minutes override(s)"
                )
                print(console_note)
            # The bot's plan follows the user's forecast in the same worker
            # process and needs identical predictions; only the squad differs.
            key = (
                season_id,
                tuple(train_seasons),
                tuple(sorted(upcoming_ids)),
                tuple(sorted((news_attenuator or {}).items())),
                tuple(sorted((expected_minutes or {}).items())),
                n_iterations,
            )
            if key not in _PREDICTIONS or news_trial is not None:
                _PREDICTIONS[key] = run_predict_only(
                    test_season=season_id,
                    train_seasons=train_seasons,
                    upcoming_fixture_ids=upcoming_ids,
                    availability_by_pgw=news_attenuator,
                    expected_minutes_by_pgw=expected_minutes,
                    n_iterations=n_iterations,
                    seed=42,
                    keep_draws=True,
                    prop_shadow_out=shadow_dir / "player_prop_shadow.parquet",
                    trial_week=gameweek if discount_deadline else None,
                    news_trial=news_trial,
                )
            predict_df = _PREDICTIONS[key]
            if not predict_df.is_empty():
                if eval_df is None or eval_df.is_empty():
                    eval_df = predict_df
                else:
                    # Normalize kickoff_utc TZ so both paths concat cleanly
                    # (cache typically has session-TZ Datetime; predict_df
                    # is UTC). Push both to UTC.
                    if "kickoff_utc" in eval_df.columns:
                        col = eval_df.schema["kickoff_utc"]
                        if isinstance(col, pl.Datetime) and col.time_zone is not None:
                            eval_df = eval_df.with_columns(
                                pl.col("kickoff_utc").dt.convert_time_zone("UTC")
                            )
                    eval_df = pl.concat(
                        [eval_df, predict_df], how="diagonal_relaxed"
                    )
                # Refresh pred_by_pgw with combined data
                pred_by_pgw = _per_player_per_gw_predictions(eval_df)

    if not pred_by_pgw:
        raise RuntimeError(f"Could not generate predictions for season {season_id}")

    def postprocess(frame, predictions):
        return apply_prediction_postprocessing(
            predictions, season_id=season_id, train_seasons=train_seasons, cache_dir=cache_dir,
            appearance_exposure_by_pgw=_per_player_per_gw_appearances(frame),
        )

    pred_by_pgw = postprocess(eval_df, pred_by_pgw)

    all_gws = sorted({gw for (_, gw) in pred_by_pgw if gw > 0})
    all_players = sorted({pid for (pid, _) in pred_by_pgw})

    # 2. Load user state from latest snapshot
    if state_override is not None and (state_override.season_id != season_id or state_override.gameweek != gameweek):
        raise ValueError("The supplied bot state must match the forecast season and gameweek")
    state = state_override or load_user_state(season_id=season_id, gameweek=gameweek, team_id=team_id)
    exact_sell_prices = {} if state_override is not None else load_user_sell_prices(
        season_id=season_id, gameweek=gameweek, team_id=team_id
    )

    # 3. Status overrides — applied BEFORE candidate filter.
    # Phase 7 2.1: parse FPL news text for return dates; players currently
    # excluded but returning inside the horizon are un-excluded (kept as
    # candidates) with their pre-return GW pred zeroed.
    overrides = load_status_overrides(candidate_player_ids=all_players)
    horizon_gws_for_news = target_horizon_gws
    # Un-exclude players who have a return-date strictly inside the horizon
    unexclude_returning: set[int] = set()
    for ex in latest_news_per_player(season_id=season_id):
        if ex.return_date is None or ex.out_for_season:
            continue
        rg = return_gw_for_date(ex.return_date, season_id)
        if rg is None or rg > max(horizon_gws_for_news):
            continue
        if ex.player_id in overrides.excluded_player_ids:
            unexclude_returning.add(ex.player_id)
    from fpl_bot.eval.bps_eval import LIVE_MINUTES_MARKET

    # Within 12 hours of the deadline most of the week's transfers are in (82%
    # at six hours for GW7), so the crowd signal can stand in for the flag.
    snapshot = pit.gameweek_market_snapshot(season_id, gameweek) if LIVE_MINUTES_MARKET else None
    market_priced = (
        snapshot is not None
        and not snapshot.is_empty()
        and float(snapshot["hours_to_deadline"].max()) <= DOUBT_PRICED_WITHIN_HOURS
    )
    def attenuate(predictions):
        return _attenuate_predictions(
            predictions, overrides,
            news_attenuator=news_attenuator, unexclude_returning=unexclude_returning,
            doubt_priced_gws=frozenset({gameweek}) if market_priced else frozenset(),
        )

    pred_by_pgw_filtered = attenuate(pred_by_pgw)

    # Current bootstrap is authoritative for live clubs and purchase prices,
    # including owned players absent from the prediction table.
    market_players = sorted(set(all_players) | set(state.squad))
    teams = _team_id_per_player_for_season(season_id, market_players)
    prices_by_pgw = _per_player_per_gw_prices(season_id, market_players)
    status_team_price = pit.latest_team_and_price_per_player(season_id)
    apply_current_market(teams, prices_by_pgw, status_team_price, target_horizon_gws)
    positions = (
        pit.all_player_positions()
        .to_pandas()
        .set_index("player_id")["position_code"]
        .to_dict()
    )
    valid_players = [
        p
        for p in all_players
        if p in positions and p in teams
        and (p not in overrides.excluded_player_ids or p in unexclude_returning)
    ]

    # 5. Chip schedule + DGW set (Phase 5)
    fixture_analytics = load_fixture_analytics(season_id)
    pred_df = pl.DataFrame(
        [
            {"player_id": pid, "gameweek": gw, "e_xpts": v}
            for (pid, gw), v in pred_by_pgw_filtered.items()
            if pid in valid_players
        ]
    )
    chip_schedule_obj = make_chip_schedule(
        analytics=fixture_analytics,
        predictions_df=pred_df,
        team_id_per_player={p: teams[p] for p in valid_players if p in teams},
        chips_used=frozenset(state.chips_used),
    )
    chip_schedule = chip_schedule_obj.as_dict()

    # 6. Candidate set for the current GW horizon
    horizon_gws = [w for w in range(gameweek, gameweek + horizon) if w in all_gws]
    horizon_gws = horizon_before_free_hit(horizon_gws, chip_schedule)
    if not horizon_gws:
        raise RuntimeError(
            f"No predictions for any GW in horizon starting at GW{gameweek}"
        )
    is_current_free_hit = gameweek in free_hit_gws(chip_schedule)

    def shortlist(frame):
        pool = select_candidates(
            season_id=season_id, horizon_predictions=frame.filter(pl.col("gameweek").is_in(horizon_gws)),
            current_squad=set(state.squad), top_n_per_position=25, cheap_k_per_position=3,
        )
        return sorted((pool & set(valid_players)) | set(state.squad))

    candidates = shortlist(pred_df)
    reranked = candidates
    shadow_full = None
    if news_trial is not None and news_trial.updates:
        adjusted = news_trial.adjusted_frame(eval_df)
        shadow = attenuate(postprocess(adjusted, _per_player_per_gw_predictions(adjusted)))
        shadow_full = pred_df.with_columns(pl.Series("e_xpts", [
            shadow.get(key, 0.0) for key in pred_df.select("player_id", "gameweek").iter_rows()
        ]))
        reranked = shortlist(shadow_full)
        news_trial.shortlist = {
            "entered": sorted(set(reranked) - set(candidates)),
            "left": sorted(set(candidates) - set(reranked)),
        }
    priced_players = sorted(set(candidates) | set(reranked))

    # 7. Prices + sell-tax for state.squad players. Phase 7 2.2: project
    # sell_prices to horizon-end using the price-change predictor so the
    # MILP's terminal-value chain rewards holding rising players. buy_prices
    # stay at current (we pay today).
    buy_prices = {p: _resolve_price_at_gw(p, gameweek, prices_by_pgw) for p in priced_players}
    sell_prices: dict[int, int] = {}
    try:
        from fpl_bot.live.price_predict import (
            predict_one_step_price_deltas,
            projected_horizon_sell_price,
        )
        deltas = predict_one_step_price_deltas(
            season_id=season_id,
            gameweek=gameweek,
            candidates=priced_players,
            train_seasons=train_seasons,
        )
        price_predict_available = True
    except Exception as exc:
        # Fall back to flat sell_prices if the predictor can't run (no
        # training data, missing features). Logged so it's visible in
        # the smoke output.
        print(f"  price-change predictor unavailable: {exc}; sell_prices = current")
        deltas = {p: 0.0 for p in priced_players}
        price_predict_available = False
    for p in priced_players:
        current = buy_prices[p]
        delta = deltas.get(p, 0.0)
        projected_horizon_end = (
            projected_horizon_sell_price(current, delta, horizon)
            if price_predict_available
            else current
        )
        basis = state.cost_basis.get(p) if p in state.squad else None
        if basis is not None:
            if price_predict_available:
                sell_prices[p] = selling_price(projected_horizon_end, basis)
            else:
                sell_prices[p] = exact_sell_prices.get(p, selling_price(current, basis))
        else:
            sell_prices[p] = projected_horizon_end

    pred_dict = {
        (p, w): pred_by_pgw_filtered.get((p, w), 0.0)
        for p in candidates
        for w in horizon_gws
    }
    eo = eo_for_candidates(priced_players) if rho else {}
    teams_dict = {p: teams[p] for p in candidates if p in teams}
    positions_dict = {p: positions.get(p, "MID") for p in candidates}

    inputs = MilpInputs(
        state=state,
        horizon_weeks=horizon_gws,
        candidates=candidates,
        predictions=pred_dict,
        eo=eo,
        buy_prices=buy_prices,
        sell_prices=sell_prices,
        positions=positions_dict,
        teams=teams_dict,
        rho=rho,
        alpha=alpha,
        beta=beta,
        enable_chips=True,
        full_predictions=None if is_current_free_hit else pred_df,
        chip_schedule=chip_schedule,
    )

    inputs.discount_horizon = discount_horizon
    if compare_hold:
        from fpl_bot.optim.transfer_review import review_moves

        decisions, meta = review_moves(inputs, time_limit_s=180, frame=eval_df)
    else:
        decisions, meta = solve_rolling_horizon(inputs, time_limit_s=180)
    meta["discount_horizon"] = discount_horizon
    meta["rho"] = rho
    meta["alpha"] = alpha
    meta["beta"] = beta
    from sqlalchemy import func as sa_func
    from sqlalchemy import select

    from fpl_bot.db.models import DimFixture, FactMarketXg, FactPlayerMatch
    from fpl_bot.db.session import session_scope

    with session_scope() as s:
        market_coverage = s.execute(
            select(
                DimFixture.gameweek,
                sa_func.count(sa_func.distinct(DimFixture.fixture_id)),
                sa_func.count(sa_func.distinct(FactMarketXg.fixture_id)),
            ).outerjoin(FactMarketXg, FactMarketXg.fixture_id == DimFixture.fixture_id)
            .where(DimFixture.season_id == season_id, DimFixture.gameweek.in_(target_horizon_gws))
            .group_by(DimFixture.gameweek).order_by(DimFixture.gameweek)
        ).all()
        latest_results_gw = s.scalar(
            select(sa_func.max(DimFixture.gameweek))
            .join(FactPlayerMatch, FactPlayerMatch.fixture_id == DimFixture.fixture_id)
            .where(DimFixture.season_id == season_id)
        )
    from fpl_bot.ingest.oddsapi import latest_fetch_time

    odds_fetched_at = latest_fetch_time()
    meta["data_quality"] = {
        "training_policy": TRAINING_POLICY_VERSION,
        "completed_results_through_gw": latest_results_gw,
        "odds_fetched_at": odds_fetched_at.isoformat() if odds_fetched_at else None,
        "simulation_iterations": n_iterations,
        "train_seasons": train_seasons,
        "bookmaker_coverage": {
            str(gw): {"fixtures": int(total), "priced_fixtures": int(priced)}
            for gw, total, priced in market_coverage
        },
        "gameweeks_with_market_fallback": [
            int(gw) for gw, total, priced in market_coverage if priced < total
        ],
    }

    # 8. Write outputs
    if output_dir is None:
        output_dir = OUTPUT_ROOT / f"season_{season_id}" / f"gw_{gameweek}"
    output_dir.mkdir(parents=True, exist_ok=True)

    if eval_df is not None:
        eval_df.drop("point_draws", strict=False).write_parquet(output_dir / "fixture_predictions.parquet")
    forecast_rows = [
        {"player_id": pid, "gameweek": gw, "expected_points": value}
        for (pid, gw), value in sorted(pred_by_pgw_filtered.items())
        if gw in target_horizon_gws
    ]
    (output_dir / "player_predictions.json").write_text(
        json.dumps(forecast_rows, indent=2),
        encoding="utf-8",
    )

    md_path = output_dir / "recommendation.md"
    json_path = output_dir / "recommendation.json"

    ctx = RecommendationContext(
        season_id=season_id,
        gameweek=gameweek,
        team_id=team_id,
        state_before={
            "squad": sorted(state.squad),
            "bank_tenths": state.bank,
            "free_transfers": state.free_transfers,
            "chips_used": sorted(state.chips_used),
        },
        chip_schedule=chip_schedule,
        overrides={
            "excluded_player_ids": sorted(overrides.excluded_player_ids),
            "xpts_attenuator": overrides.xpts_attenuator,
        },
        horizon_gws=horizon_gws,
        candidates_count=len(candidates),
    )

    _write_json_sidecar(
        json_path,
        ctx,
        decisions,
        meta,
        positions_dict,
        buy_prices,
        sell_prices,
        pred_dict,
    )
    _write_markdown(
        md_path,
        ctx,
        decisions,
        meta,
        positions_dict,
        buy_prices,
        sell_prices,
        pred_dict,
    )

    if shadow_full is not None:
        def record(label, plan):
            news_trial.decisions[label] = {
                "starting_xi": sorted(plan.starting_xi), "captain": plan.captain,
                "transferred_in": sorted(plan.transferred_in),
                "transferred_out": sorted(plan.transferred_out),
            }

        record("baseline", decisions)
        for label, pool in (("news", candidates), ("reranked", reranked)):
            if label == "reranked" and pool == candidates and "news" in news_trial.decisions:
                news_trial.decisions[label] = news_trial.decisions["news"].copy()
                continue
            limit = 180
            if news_trial.deadline is not None:
                limit = min(limit, int((news_trial.deadline - dt.datetime.now(dt.UTC)).total_seconds()) - 5)
            if limit <= 0:
                news_trial.skipped.append(f"Insufficient time for the {label} squad comparison.")
                break
            trial_inputs = replace(inputs, candidates=pool,
                predictions={(p, w): shadow.get((p, w), 0.0) for p in pool for w in horizon_gws},
                positions={p: positions[p] for p in pool}, teams={p: teams[p] for p in pool if p in teams},
                eo=eo,
                full_predictions=None if is_current_free_hit else shadow_full)
            try:
                plan, _ = solve_rolling_horizon(trial_inputs, time_limit_s=limit)
            except RuntimeError as exc:
                news_trial.skipped.append(f"{label} squad comparison unavailable: {exc}")
            else:
                record(label, plan)
    if discount_deadline and eval_df is not None:
        _blend_trial(
            json_path.with_name("blend_trial.json"), season_id, gameweek, train_seasons, eval_df,
            pred_by_pgw_filtered, attenuate,
            skip={pid for pid, week in expected_minutes if week == gameweek},
        )
    if discount_deadline and not discount_horizon and len(horizon_gws) > 1:
        _discount_trial(inputs, eval_df, discount_deadline, json_path, ctx)
    return md_path, json_path


def _blend_trial(output, season_id, gameweek, train_seasons, frame, current, attenuate, *, skip):
    """Forecast the decision week with the blend. A failure never affects the recommendation."""
    from fpl_bot.eval.blend_trial import blend_payload, gameweek_points

    fixtures = frame.filter(pl.col("gameweek") == gameweek)["fixture_id"].unique().to_list()
    try:
        direct = attenuate(gameweek_points(season_id, train_seasons, fixtures))
        payload = blend_payload(gameweek, current, direct, skip=skip)
    except Exception as exc:
        payload = {"error": type(exc).__name__}
    output.write_text(json.dumps(payload), encoding="utf-8")


def _discount_trial(inputs, frame, deadline, baseline, ctx):
    """Use the same solver budget and inputs without changing the published decision."""
    from fpl_bot.optim.transfer_review import review_moves

    output = baseline.with_name("discount.json")
    # Two solves (180 + 120 seconds), two 30-second refinements and I/O.
    if (deadline - dt.datetime.now(dt.UTC)).total_seconds() < 390:
        output.write_text(json.dumps({"skipped": "Too close to deadline"}), encoding="utf-8")
        return
    try:
        plan, meta = review_moves(
            replace(inputs, discount_horizon=True), time_limit_s=180, frame=frame
        )
        meta["discount_horizon"] = True
        _write_json_sidecar(
            output,
            ctx,
            plan,
            meta,
            inputs.positions,
            inputs.buy_prices,
            inputs.sell_prices,
            inputs.predictions,
        )
    except Exception as exc:
        output.write_text(json.dumps({"skipped": type(exc).__name__}), encoding="utf-8")


def _write_json_sidecar(
    path: Path,
    ctx: RecommendationContext,
    decisions,
    meta: dict,
    positions: dict[int, str],
    buy_prices: dict[int, int],
    sell_prices: dict[int, int],
    pred_dict: dict[tuple[int, int], float],
) -> None:
    out = {
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "context": asdict(ctx),
        "decisions": {
            "gameweek": decisions.gameweek,
            "squad": sorted(decisions.squad),
            "starting_xi": sorted(decisions.starting_xi),
            "captain": decisions.captain,
            "vice": decisions.vice,
            "transferred_in": sorted(decisions.transferred_in),
            "transferred_out": sorted(decisions.transferred_out),
            "chip_played": decisions.chip_played,
            "hits": decisions.hits,
            "objective_value": decisions.objective_value,
            "bench_order": sorted(
                decisions.squad - decisions.starting_xi,
                key=lambda p: (-pred_dict.get((p, ctx.gameweek), 0.0), p),
            ),
            "expected_points_by_player": {
                str(p): pred_dict.get((p, ctx.gameweek), 0.0)
                for p in sorted(decisions.squad)
            },
            "expected_gw_points": sum(
                pred_dict.get((p, ctx.gameweek), 0.0)
                for p in (decisions.squad if decisions.chip_played in ("BB1", "BB2") else decisions.starting_xi)
            ) + (2 if decisions.chip_played in ("TC1", "TC2") else 1)
            * pred_dict.get((decisions.captain, ctx.gameweek), 0.0) - 4 * decisions.hits,
        },
        "solve_meta": meta,
    }
    path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")


def _player_label(pid: int, web_names: dict[int, str], positions: dict[int, str]) -> str:
    name = web_names.get(pid, str(pid))
    pos = positions.get(pid, "?")
    return f"{name} ({pos})"


def _write_markdown(
    path: Path,
    ctx: RecommendationContext,
    decisions,
    meta: dict,
    positions: dict[int, str],
    buy_prices: dict[int, int],
    sell_prices: dict[int, int],
    pred_dict: dict[tuple[int, int], float],
) -> None:
    # Resolve web_names from dim_player
    from sqlalchemy import select

    from fpl_bot.db.models import DimPlayer
    from fpl_bot.db.session import session_scope
    pids = set(decisions.squad) | set(decisions.transferred_in) | set(decisions.transferred_out)
    with session_scope() as s:
        rows = s.execute(select(DimPlayer).where(DimPlayer.player_id.in_(pids))).scalars().all()
    web_names = {r.player_id: r.web_name for r in rows}

    # Group by position for display
    def _by_pos(pids_set: set[int]) -> dict[str, list[int]]:
        out = {"GKP": [], "DEF": [], "MID": [], "FWD": []}
        for p in pids_set:
            pos = positions.get(p, "MID")
            if pos in out:
                out[pos].append(p)
        for k in out:
            out[k].sort(key=lambda p: pred_dict.get((p, ctx.gameweek), 0.0), reverse=True)
        return out

    squad_by_pos = _by_pos(set(decisions.squad))
    xi_by_pos = _by_pos(set(decisions.starting_xi))
    # Same key as the JSON `bench_order` that retrospectives score against.
    bench = sorted(
        set(decisions.squad) - set(decisions.starting_xi),
        key=lambda p: (-pred_dict.get((p, ctx.gameweek), 0.0), p),
    )

    lines: list[str] = []
    lines.append(f"# GW {ctx.gameweek} Recommendation — season 20{ctx.season_id}/{(ctx.season_id+1)%100:02d}")
    lines.append("")
    lines.append(f"Generated: {dt.datetime.now(dt.UTC).isoformat()}")
    lines.append(f"Solver: {meta.get('termination', 'unknown')} (obj={meta.get('objective', 'NA'):.2f})")
    quality = meta.get("data_quality", {})
    if quality:
        lines.append(f"Completed results through GW{quality['completed_results_through_gw']}.")
        fallback = quality.get("gameweeks_with_market_fallback", [])
        if fallback:
            lines.append("Bookmaker coverage is incomplete for " + ", ".join(f"GW{gw}" for gw in fallback) + "; those forecasts use team ratings fitted to recent odds.")
    lines.append("")
    lines.append("## Squad (15 players)")
    for pos in ("GKP", "DEF", "MID", "FWD"):
        ids = squad_by_pos.get(pos, [])
        if ids:
            names = " · ".join(_player_label(p, web_names, positions) for p in ids)
            lines.append(f"- **{pos}**: {names}")
    lines.append("")
    lines.append("## Starting XI")
    for pos in ("GKP", "DEF", "MID", "FWD"):
        ids = xi_by_pos.get(pos, [])
        if ids:
            names = " · ".join(_player_label(p, web_names, positions) for p in ids)
            lines.append(f"- **{pos}**: {names}")
    lines.append("")
    lines.append("## Bench (in order)")
    for i, p in enumerate(bench, start=1):
        lines.append(f"{i}. {_player_label(p, web_names, positions)}  (xPts: {pred_dict.get((p, ctx.gameweek), 0.0):.2f})")
    lines.append("")

    cap_name = web_names.get(decisions.captain, str(decisions.captain)) if decisions.captain else "—"
    vice_name = web_names.get(decisions.vice, str(decisions.vice)) if decisions.vice else "—"
    lines.append(f"## Captain: **{cap_name}** (vice: {vice_name})")
    lines.append("")

    lines.append("## Transfers")
    review = meta.get("hold_comparison")
    if review:
        lines.append(f"Plan minus rolling over {review['weeks']} weeks is {review['gain']:+.2f} objective points.")
        if not review["beats_roll_bound"]:
            lines.append("The solver could not establish that moving beats rolling.")
        sim = review.get("simulation")
        if sim:
            lines.append(
                f"Across {sim['draws']} paired simulations, moving wins {sim['profit']:.1%} "
                f"and ties {sim['tie']:.1%}. Mean gain {sim['mean']:+.2f} points, "
                f"10th to 90th percentile {sim['p10']:+.1f} to {sim['p90']:+.1f}. "
                "Fixed lineups include hits and chips, before auto-subs and forecast corrections."
            )

    if decisions.transferred_in or decisions.transferred_out:
        for p in sorted(decisions.transferred_out):
            lines.append(f"- OUT: {_player_label(p, web_names, positions)}  (sell £{sell_prices.get(p, 0)/10:.1f}m)")
        for p in sorted(decisions.transferred_in):
            lines.append(f"- IN:  {_player_label(p, web_names, positions)}  (buy £{buy_prices.get(p, 0)/10:.1f}m)")
        lines.append(f"- Hits: **{decisions.hits}** (× -4 pts = {-4 * decisions.hits} pts)")
    else:
        lines.append("- No transfers.")
    lines.append("")

    chip_played = decisions.chip_played or "—"
    lines.append(f"## Chip: **{chip_played}**")
    lines.append("")
    lines.append("## Season chip plan")
    # The scheduler plans all eight slots from the fixture calendar alone; it
    # does not know which ones the manager has already spent. The MILP does
    # (it fixes an already-used slot's activation to 0), so an unmarked plan
    # line here is purely a reporting lie — it reads as "you still have a
    # Bench Boost banked for GW19" when that chip is gone. Mark them.
    chips_used = set(ctx.state_before.get("chips_used") or ())
    for slot, gw in ctx.chip_schedule.items():
        if slot in chips_used:
            lines.append(f"- {slot}: ~~GW{gw}~~ — ALREADY PLAYED, not available")
            continue
        marker = " ← this GW" if gw == ctx.gameweek else ""
        lines.append(f"- {slot}: GW{gw}{marker}")
    # The scheduler places a Free Hit only on a known blank GW, so a banked
    # chip can be absent from the plan entirely. Silence there reads as
    # "nothing to decide" while the chip quietly expires.
    for slot in ALL_CHIP_SLOTS:
        if slot in chips_used or slot in ctx.chip_schedule:
            continue
        expires = SECOND_HALF_FIRST_GW - 1 if slot in CHIPS_FIRST_HALF else 38
        if ctx.gameweek <= expires:
            lines.append(
                f"- {slot}: unscheduled, still available — lost if unused by GW{expires}"
            )
    lines.append("")

    if ctx.overrides["excluded_player_ids"] or ctx.overrides["xpts_attenuator"]:
        lines.append("## Live status overrides applied")
        if ctx.overrides["excluded_player_ids"]:
            lines.append(f"- Excluded (injured/suspended/unavailable): {len(ctx.overrides['excluded_player_ids'])} players")
        if ctx.overrides["xpts_attenuator"]:
            lines.append(f"- Attenuated (doubtful): {len(ctx.overrides['xpts_attenuator'])} players")

    path.write_text("\n".join(lines), encoding="utf-8")
