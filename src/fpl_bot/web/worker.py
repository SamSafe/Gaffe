"""Public refresh and model workers, isolated from the interactive server."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import yaml
from sqlalchemy.exc import OperationalError

from fpl_bot.config import settings
from fpl_bot.web.store import ODDS_MAX_AGE, Store, read_json, timestamp, write_json

FPL = "https://fantasy.premierleague.com/api"


class UserError(ValueError):
    """Only fixed, explicitly safe worker messages can reach the browser."""


def progress(value: int, message: str):
    print("GAFFE_PROGRESS " + json.dumps({"progress": value, "message": message}), flush=True)


def next_event(bootstrap):
    now = dt.datetime.now(dt.UTC)
    return next((e for e in bootstrap["events"] if timestamp(e["deadline_time"]) > now), None)


def permanent_purchases(history, transfers):
    chips = {c["event"]: c["name"] for c in history.get("chips", [])}
    # Transfers in a Free Hit week are temporary and cannot set permanent cost basis.
    latest_buy = {}
    last_gw = max((row["event"] for row in history.get("current", [])), default=0)
    for transfer in sorted(transfers, key=lambda t: t.get("time", "")):
        if transfer["event"] > last_gw:
            continue
        if chips.get(transfer["event"]) != "freehit":
            latest_buy[transfer["element_in"]] = transfer["element_in_cost"]
    return latest_buy


def opening_squad_prices(elements, history, transfers, picks, basis, get):
    entry_week = min(row["event"] for row in history["current"])
    bought = permanent_purchases(history, transfers)
    codes = {element["id"]: str(element["code"]) for element in elements}
    opening = {}
    for pick in picks:
        player = pick["element"]
        if player in bought or codes[player] in basis:
            continue
        summary = get(f"element-summary/{player}")
        for row in summary.get("history", []):
            if row.get("round") == entry_week and row.get("value") is not None:
                opening[player] = row["value"]
                break
    return opening


def reconstruct_state(bootstrap, history, transfers, picks, previous_basis, opening_prices):
    """Public endpoints omit cost basis and FT. Reconstruct and flag unknown costs."""
    from fpl_bot.live.market_state import selling_price

    ft = 1
    chips = {c["event"]: c["name"] for c in history.get("chips", [])}
    from fpl_bot.optim.state import next_free_transfers

    for index, row in enumerate(sorted(history.get("current", []), key=lambda r: r["event"])):
        ft = next_free_transfers(
            ft, row.get("event_transfers", 0), opening=index == 0,
            transfer_chip=chips.get(row["event"]) in {"wildcard", "freehit"},
        )
    chip_names = {"wildcard": "WC", "freehit": "FH", "bboost": "BB", "3xc": "TC"}
    used = [
        chip_names[c["name"]] + ("1" if c["event"] <= 19 else "2")
        for c in history.get("chips", [])
        if c["name"] in chip_names
    ]
    elements = {e["id"]: e for e in bootstrap["elements"]}
    latest_buy = permanent_purchases(history, transfers)
    result, basis, approximate = [], {}, []
    for pick in picks:
        element = elements[pick["element"]]
        pid = str(element["code"])
        purchase = latest_buy.get(
            element["id"], previous_basis.get(pid, opening_prices.get(element["id"]))
        )
        if purchase is None:
            purchase = element["now_cost"]
            approximate.append(element["code"])
        sale = selling_price(element["now_cost"], purchase)
        result.append({**pick, "purchase_price": purchase, "selling_price": sale})
        basis[pid] = purchase
    return {
        "picks": result,
        "free_transfers": ft,
        "chips_used": used,
        "cost_basis": basis,
        "cost_basis_version": 2,
        "approximate_prices": approximate,
        "source": "Public FPL history",
    }


def link_or_copy(source, destination):
    # Snapshot files are only ever replaced atomically, so sharing an inode is safe.
    try:
        destination.hardlink_to(source)
    except OSError:
        shutil.copy2(source, destination)


def prune_snapshots(folder, bootstrap, keep: int = 12):
    """Keep the newest snapshots plus the last one before each deadline, for audits."""
    stamps = sorted(p.name for p in (folder / "snapshots").iterdir() if p.is_dir())
    taken = {s: dt.datetime.strptime(s, "%Y%m%dT%H%M%S%f").replace(tzinfo=dt.UTC) for s in stamps}
    retained = set(stamps[-keep:])
    for event in bootstrap.get("events", []):
        deadline = timestamp(event.get("deadline_time"))
        before = [s for s in stamps if taken[s] < deadline]
        if before:
            retained.add(before[-1])
    for stamp in stamps:
        if stamp not in retained:
            shutil.rmtree(folder / "snapshots" / stamp, ignore_errors=True)


def refresh(store: Store, team_id: int, refresh_odds: bool):
    folder = store.team_dir(team_id)
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder, prefix=".refresh-") as staging:
        _refresh(store, team_id, refresh_odds, Path(staging))


def _refresh(store: Store, team_id: int, refresh_odds: bool, staging: Path):
    from fpl_bot.ingest import fpl_api

    folder = store.team_dir(team_id)
    previous = store.snapshot_dir(team_id)
    previous_state = read_json(previous / "state.json", {}) if previous else {}
    basis = previous_state.get("cost_basis", {})
    basis = {
        p: v for p, v in basis.items() if int(p) not in previous_state.get("approximate_prices", [])
    }
    if previous_state.get("source") == "Public FPL history" and previous_state.get("cost_basis_version", 1) < 2:
        # Earlier refreshes could cache a different gameweek's price as exact.
        basis = {}
    elif not basis and previous:
        reconstruction = read_json(previous / "state_reconstruction.json", {})
        states = [v for k, v in reconstruction.items() if k.startswith("state_for_gw")]
        basis = states[-1].get("cost_basis", {}) if states else {}
    progress(5, "Fetching current players and fixtures…")
    with httpx.Client(
        timeout=settings.request_timeout_seconds,
        headers={"User-Agent": settings.user_agent},
        follow_redirects=True,
    ) as client:

        def get(endpoint):
            response = client.get(f"{FPL}/{endpoint}/")
            response.raise_for_status()
            return response.json()

        bootstrap = get("bootstrap-static")
        fixtures = get("fixtures")
        if (
            not bootstrap.get("events")
            or timestamp(bootstrap["events"][0]["deadline_time"]).year != 2000 + store.season
        ):
            raise UserError(
                "The public feed belongs to another season. Update the configured season before refreshing."
            )
        entry, history, transfers = (
            get(f"entry/{team_id}"),
            get(f"entry/{team_id}/history"),
            get(f"entry/{team_id}/transfers"),
        )
        target = next_event(bootstrap)
        latest = max((r["event"] for r in history.get("current", [])), default=0)
        if not latest:
            raise UserError("This entry has no current squad yet.")
        target = target or {"id": 39}
        # A Free Hit snapshot is temporary. Use the preceding permanent squad.
        chip = next((c["name"] for c in history.get("chips", []) if c["event"] == latest), None)
        pick_gw = latest - 1 if chip == "freehit" else latest
        payload = get(f"entry/{team_id}/event/{pick_gw}/picks")
        progress(15, "Reconstructing bank, free transfers and purchase prices…")
        opening = opening_squad_prices(
            bootstrap["elements"], history, transfers, payload["picks"], basis, get
        )
        state = reconstruct_state(bootstrap, history, transfers, payload["picks"], basis, opening)
        bank_row = next(r for r in history["current"] if r["event"] == pick_gw)
        state.update(gameweek=target["id"], bank_tenths=bank_row["bank"])
        stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%S%f")
        snapshot = staging / stamp
        for name, data in [
            ("bootstrap", bootstrap),
            ("fixtures", fixtures),
            ("entry", entry),
            ("history", history),
            ("transfers", transfers),
            ("state", state),
        ]:
            write_json(snapshot / f"{name}.json", data)
        from fpl_bot.ingest.team_news import capture_feed
        from fpl_bot.live.workload import refresh_workload

        refresh_workload(store, client, bootstrap, dt.datetime.now(dt.UTC))
        prior_news = read_json(previous / "team_news_feed.json", {}) if previous else {}
        write_json(snapshot / "team_news_feed.json",
                   capture_feed(client, bootstrap, fixtures, target, prior_news))
        if previous and (previous / "bot_vs_team.json").exists():
            shutil.copy2(previous / "bot_vs_team.json", snapshot / "bot_vs_team.json")
        for event in bootstrap["events"]:
            if not event.get("data_checked"):
                continue
            gw = event["id"]
            old = previous / f"live_gw{gw}.json" if previous else None
            if old and old.exists() and gw < latest - 1:
                link_or_copy(old, snapshot / old.name)
            else:
                write_json(snapshot / f"live_gw{gw}.json", get(f"event/{gw}/live"))
        write_json(
            snapshot / "meta.json",
            {
                "refreshed_at": dt.datetime.now(dt.UTC).isoformat(),
                "source": "Public FPL API",
                "season_id": store.season,
            },
        )
    progress(45, "Saving finalized results to the model database…")
    sync_path = store.web / f"model_sync_{store.season}.json"
    sync = read_json(sync_path, {})
    for endpoint, filename in [("bootstrap-static", "bootstrap"), ("fixtures", "fixtures")]:
        fpl_api.parse_raw_fpl_api(endpoint, snapshot / f"{filename}.json", season_id=store.season)
    for event in bootstrap["events"]:
        gw = event["id"]
        gw_fixtures = [f for f in fixtures if f.get("event") == gw]
        counts = {}
        for fixture in gw_fixtures:
            for club in (fixture["team_h"], fixture["team_a"]):
                counts[club] = counts.get(club, 0) + 1
        if (
            event.get("data_checked")
            and gw_fixtures
            and all(f["finished"] for f in gw_fixtures)
            and max(counts.values()) == 1
        ):
            import hashlib

            signature = hashlib.sha256((snapshot / f"live_gw{gw}.json").read_bytes()).hexdigest()
            if sync.get(str(gw)) != signature:
                fpl_api.parse_raw_fpl_event_live_matches(
                    snapshot / f"live_gw{gw}.json", season_id=store.season, gameweek=gw
                )
                sync[str(gw)] = signature
                write_json(sync_path, sync)
    # The live feed omits transfers and ownership; the minutes model trains on them.
    from fpl_bot.ingest.fpl_market import backfill_market_history, missing_market_gameweeks

    if missing_market_gameweeks(store.season):
        progress(55, "Recording last gameweek's transfers and ownership…")
        try:
            backfill_market_history(store.season, [e["id"] for e in bootstrap["elements"]])
        except httpx.HTTPError:
            progress(58, "Transfer history was unavailable. It will be retried next refresh.")
    enriched = {
        "picks": state["picks"],
        "transfers": {"bank": state["bank_tenths"], "free_transfers": state["free_transfers"]},
        "chips": history.get("chips", []),
    }
    write_json(snapshot / "model_team.json", enriched)
    fpl_api.parse_my_team(
        snapshot / "model_team.json", season_id=store.season, gameweek=target["id"], team_id=team_id
    )
    # Make the new dashboard visible only once the model has imported the same squad.
    destination = folder / "snapshots" / stamp
    destination.parent.mkdir(exist_ok=True)
    snapshot = snapshot.rename(destination)
    write_json(folder / "current.json", {"snapshot": stamp})
    prune_snapshots(folder, bootstrap)
    from fpl_bot.live.ledger import Ledger

    Ledger(store, team_id).reconcile(bootstrap, snapshot, dt.datetime.now(dt.UTC))
    try:
        from fpl_bot.live.rolling_trial import RollingTrial

        RollingTrial(store, team_id).reconcile(bootstrap, snapshot, dt.datetime.now(dt.UTC))
    except Exception as exc:
        progress(91, f"Rolling trial settlement unavailable ({type(exc).__name__}).")
    try:
        from fpl_bot.eval.season_review import save_review

        save_review(store, team_id, snapshot, bootstrap)
    except Exception as error:
        # A broken archive must not block the next pre-deadline forecast.
        write_json(snapshot / "season_review.json", {"error": type(error).__name__})
        progress(92, "Season review failed. Run gaffe live season-review to inspect the archive.")
    if refresh_odds:
        refresh_bookmaker_odds(store)
    progress(
        95,
        "Public snapshot ready. New transfers made after the last deadline may not be visible yet.",
    )


def refresh_bookmaker_odds(store: Store):
    """Match odds (~3 API credits), derived team xG, then goalscorer odds."""
    from fpl_bot.derive.dixon_coles import derive_market_xg_for_season
    from fpl_bot.ingest import oddsapi

    progress(80, "Refreshing bookmaker odds…")
    counts = oddsapi.parse_raw_oddsapi(oddsapi.fetch_raw_oddsapi(), season_id=store.season)
    if not counts["fact_odds"]:
        raise UserError("Bookmaker feed contained no matching odds. Check the fixture refresh.")
    derive_market_xg_for_season(store.season)
    collect_player_props(store)


def latest_odds_fetch() -> dt.datetime | None:
    from fpl_bot.ingest.oddsapi import latest_fetch_time

    return latest_fetch_time()


def ensure_fresh_odds(store: Store, now: dt.datetime | None = None, *, force: bool = False):
    """Before a forecast, refresh odds older than ODDS_MAX_AGE when a key is set.

    A failed refresh never blocks the forecast; it runs on the last saved odds.
    """
    if not settings.odds_api_key:
        return
    now = now or dt.datetime.now(dt.UTC)
    latest = latest_odds_fetch()
    if not force and latest is not None and dt.timedelta(0) <= now - latest < ODDS_MAX_AGE:
        return
    try:
        refresh_bookmaker_odds(store)
    except Exception:
        # Any refresh failure (network, payload, parse or DB) falls back to saved odds.
        progress(
            12, "Bookmaker odds could not be refreshed. The forecast uses the last saved odds."
        )


def restore_cached_odds(store: Store, gameweek: int):
    """A raw fetch may have succeeded against another DB, or before a failed import."""
    from sqlalchemy import func, select

    from fpl_bot.db.models import DimFixture, FactMarketXg, FactPlayerOdds
    from fpl_bot.db.session import session_scope
    from fpl_bot.derive.dixon_coles import derive_market_xg_for_season
    from fpl_bot.ingest import oddsapi, oddsapi_props

    directory = settings.raw_dir / "oddsapi"
    market = oddsapi.DEFAULT_MARKETS.replace(",", "+")
    for table, filename in (
        (FactMarketXg, f"{oddsapi.EPL_SPORT_KEY}_{market}.json"),
        (FactPlayerOdds, f"{oddsapi.EPL_SPORT_KEY}_player_props.json"),
    ):
        for path in sorted(directory.glob(f"*/{filename}"), reverse=True):
            meta = read_json(path.with_suffix(".meta.json"), {})
            fetched = timestamp(meta.get("fetched_at"))
            if fetched.year >= 2000 + store.season and fetched <= dt.datetime.now(dt.UTC):
                break
        else:
            continue
        with session_scope() as session:
            imported = session.scalar(
                select(func.max(table.recorded_at))
                .select_from(DimFixture)
                .join(table, table.fixture_id == DimFixture.fixture_id)
                .where(DimFixture.season_id == store.season, DimFixture.gameweek == gameweek)
            )
        if imported and imported >= fetched:
            continue
        if table is FactMarketXg:
            counts = oddsapi.parse_raw_oddsapi(path, season_id=store.season)
            if counts["fact_odds"]:
                derive_market_xg_for_season(store.season)
            else:
                progress(14, "No saved match odds mapped to fixtures. Missing prices use ratings.")
        else:
            oddsapi_props.parse_raw_player_props(path, season_id=store.season)


def prepare_forecast_odds(store: Store, gameweek: int, *, refresh_odds: bool):
    if refresh_odds:
        ensure_fresh_odds(store)
    try:
        restore_cached_odds(store, gameweek)
    except Exception as exc:
        progress(
            14, f"Could not restore saved odds ({type(exc).__name__}). Missing prices use ratings."
        )


def collect_player_props(store: Store):
    """Record anytime-goalscorer odds (~10 API credits per gameweek).

    They carry zero weight in forecasts. The history is collected so that
    market-implied availability can later be validated against actual minutes.
    """
    from fpl_bot.ingest import oddsapi_props

    progress(88, "Recording goalscorer odds…")
    try:
        raw = oddsapi_props.fetch_raw_player_props()
        oddsapi_props.parse_raw_player_props(raw, season_id=store.season)
    except Exception:
        progress(90, "Goalscorer odds were unavailable. Match odds are saved.")


@contextmanager
def recommendation_overrides(store, team_id, gameweek, state):
    """Combine the current public snapshot with explicit manager corrections for one solve."""
    if state.get("approximate_prices"):
        raise UserError(
            "Some purchase prices are unknown. Add your exact cost basis using the live runbook "
            "before generating a budget-safe recommendation."
        )
    if state.get("gameweek") != gameweek:
        yield
        return
    fields = ("bank_tenths", "free_transfers", "chips_used", "cost_basis", "squad")
    combined = {key: state[key] for key in fields if key in state}
    overrides = {store.season: {gameweek: {team_id: combined}}}
    original = settings.live_state_overrides_path
    with TemporaryDirectory() as folder:
        path = Path(folder) / "overrides.yaml"
        path.write_text(yaml.safe_dump(overrides), encoding="utf-8")
        settings.live_state_overrides_path = path
        try:
            yield
        finally:
            settings.live_state_overrides_path = original


def recommend(store: Store, team_id: int, horizon: int, *, refresh_odds: bool):
    from fpl_bot.live.recommend import generate_recommendation

    folder = store.snapshot_dir(team_id)
    bootstrap = store.bootstrap(folder)
    target = next_event(bootstrap) if bootstrap else None
    if not target:
        raise UserError("Refresh public data before generating a recommendation.")
    state = read_json(folder / "state.json", {}) if folder else {}
    destination = (
        store.root
        / f"data/live/recommendations/season_{store.season}/team_{team_id}/gw_{target['id']}"
    )
    # Build off to the side; a failed solve must never replace a usable forecast.
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%S%f")
    staging = destination / "archive" / stamp
    from fpl_bot.live.team_news import NewsTrial
    from fpl_bot.web.team_news import forecast_reports

    reports = forecast_reports(store, target, folder)
    trial = NewsTrial(reports, deadline=timestamp(target["deadline_time"]))
    state = store.corrected_squad(state, team_id, bootstrap)
    with recommendation_overrides(store, team_id, target["id"], state):
        prepare_forecast_odds(store, target["id"], refresh_odds=refresh_odds)
        progress(15, "Training on finalized matches and simulating upcoming fixtures…")
        generate_recommendation(
            season_id=store.season,
            gameweek=target["id"],
            team_id=team_id,
            train_seasons=settings.train_season_ids,
            horizon=horizon,
            n_iterations=1000,
            output_dir=staging,
            news_trial=trial if reports else None,
            discount_deadline=timestamp(target["deadline_time"]),
        )
    from fpl_bot.eval.season_review import recent_form
    from fpl_bot.live.role_trial import forecast_trial
    from fpl_bot.live.workload import comparison

    workload = comparison(store, staging / "fixture_predictions.parquet", target["id"], timestamp(target["deadline_time"]))
    roles = forecast_trial(folder, staging, target, workload, dt.datetime.now(dt.UTC), trial.rows) if folder else []
    write_json(staging / "team_news_trial.json", {
        "role_trial": roles,
        "workload": workload,
        "started_at": stamp, "finished_at": dt.datetime.now(dt.UTC).isoformat(),
        "deadline": target["deadline_time"], "reports": reports, "rows": trial.rows,
        "shortlist": trial.shortlist, "decisions": trial.decisions, "skipped": trial.skipped, "seed": 42, "iterations": 1000,
    })
    form = recent_form(bootstrap, folder, target["id"])
    write_json(staging / "recent_form.json", {**form, "saved_at": dt.datetime.now(dt.UTC).isoformat()})
    write_json(staging / "complete.json", {"completed": True})
    progress(95, "Saving the optimized squad and forecast…")
    # Archive existing artifacts before replacement. Historical primary remains intact.
    if (destination / "recommendation.json").exists():
        old = destination / "archive" / (stamp + "-previous")
        old.mkdir(parents=True, exist_ok=True)
        for file in destination.iterdir():
            if file.is_file():
                shutil.copy2(file, old / file.name)
    for file in staging.iterdir():
        if file.is_file() and file.name != "discount.json":
            shutil.copy2(file, destination / file.name)
    try:
        from fpl_bot.live.rolling_trial import RollingTrial

        RollingTrial(store, team_id).forecast(folder, bootstrap, target, state, staging, horizon)
    except Exception as exc:
        write_json(staging / "rolling_skipped.json", {"error": type(exc).__name__})
        progress(95, "Primary forecast saved. Rolling comparison unavailable.")


def bot(store: Store, team_id: int, horizon: int, freeze: bool = False):
    from fpl_bot.live.ledger import Ledger, decode_state
    from fpl_bot.live.recommend import generate_recommendation
    from fpl_bot.optim.state import BacktestState

    folder = store.snapshot_dir(team_id)
    bootstrap = store.bootstrap(folder)
    target = next_event(bootstrap) if bootstrap else None
    if not folder or not target:
        raise UserError("Refresh a current squad before starting the bot.")
    ledger = Ledger(store, team_id)
    if not ledger.read():
        snapshot = store.corrected_squad(read_json(folder / "state.json", {}), team_id, bootstrap)
        if snapshot.get("gameweek") != target["id"] or snapshot.get("approximate_prices"):
            raise UserError("The bot needs a refreshed current squad and exact purchase prices.")
        elements = {e["id"]: e["code"] for e in bootstrap["elements"]}
        state = BacktestState(
            season_id=store.season,
            gameweek=target["id"],
            squad=frozenset(snapshot.get("squad") or [elements[p["element"]] for p in snapshot["picks"]]),
            bank=snapshot["bank_tenths"],
            free_transfers=snapshot["free_transfers"],
            chips_used=frozenset(snapshot["chips_used"]),
            cost_basis={int(p): v for p, v in snapshot["cost_basis"].items()},
        )
        ledger.seed(state, dt.datetime.now(dt.UTC), target["deadline_time"])
    ledger.reconcile(bootstrap, folder, dt.datetime.now(dt.UTC))
    state = decode_state(ledger.read()["state"])
    if state.gameweek != target["id"]:
        progress(95, "The current bot decision is frozen. Its next squad is carried independently.")
        return
    progress(20, "Generating the independent bot plan from its own bank, squad and chips…")
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%S%f")
    output = store.team_dir(team_id) / "bot" / "forecasts" / f"gw_{state.gameweek}" / stamp
    generate_recommendation(
        season_id=store.season,
        gameweek=state.gameweek,
        team_id=team_id,
        train_seasons=settings.train_season_ids,
        horizon=horizon,
        n_iterations=1000,
        output_dir=output,
        state_override=state,
        compare_hold=False,
    )
    rec = read_json(output / "recommendation.json")
    ledger.propose(rec, bootstrap, dt.datetime.now(dt.UTC))
    if freeze:
        ledger.freeze(dt.datetime.now(dt.UTC))
    progress(
        95,
        "Independent bot plan saved"
        + (
            " and frozen before the deadline."
            if freeze
            else ". The last plan saved before the deadline becomes its decision."
        ),
    )


def draft_bot_plan(store: Store, team_id: int, horizon: int):
    """A manual forecast also drafts the independent bot's plan.

    Without the always-on scheduler, this keeps the bot deciding whenever the
    app is opened before a deadline. Its failure never fails your forecast.
    """
    from fpl_bot.live.ledger import Ledger

    try:
        if Ledger(store, team_id).read():
            bot(store, team_id, horizon)
    except Exception:
        progress(95, "Your forecast is ready. The independent bot plan was not updated this time.")


def freeze_bot(store: Store, team_id: int):
    from fpl_bot.live.ledger import Ledger

    folder = store.snapshot_dir(team_id)
    if not folder:
        raise UserError("Refresh the team before settling the bot.")
    ledger = Ledger(store, team_id)
    now = dt.datetime.now(dt.UTC)
    ledger.reconcile(store.bootstrap(folder), folder, now)
    if ledger.freeze(now):
        progress(95, "The bot's saved decision is now frozen before its deadline.")
    else:
        progress(95, "Bot results and deadline state checked.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["refresh", "recommend", "bot", "cycle", "freeze"])
    parser.add_argument("--team-id", type=int, required=True)
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--refresh-odds", action="store_true")
    parser.add_argument("--freeze-bot", action="store_true")
    args = parser.parse_args()
    store = Store(season=args.season)
    try:
        if args.kind == "refresh":
            refresh(store, args.team_id, args.refresh_odds)
        elif args.kind == "recommend":
            recommend(store, args.team_id, args.horizon, refresh_odds=True)
            draft_bot_plan(store, args.team_id, args.horizon)
        elif args.kind == "bot":
            folder = store.snapshot_dir(args.team_id)
            target = next_event(store.bootstrap(folder)) if folder else None
            if target:
                prepare_forecast_odds(store, target["id"], refresh_odds=args.refresh_odds)
            bot(store, args.team_id, args.horizon, args.freeze_bot)
        elif args.kind == "freeze":
            freeze_bot(store, args.team_id)
        else:
            refresh(store, args.team_id, False)
            if args.refresh_odds:
                ensure_fresh_odds(store, force=True)
            recommend(store, args.team_id, args.horizon, refresh_odds=False)
            bot(store, args.team_id, args.horizon, args.freeze_bot)
    except UserError as exc:
        progress(-1, str(exc))
        return 1
    except OperationalError:
        message = (
            "Public data saved, but the model database is unavailable. Check PostgreSQL and database migrations, then refresh again."
            if args.kind == "refresh"
            else "The model database is unavailable. Check PostgreSQL and database migrations, then retry."
        )
        progress(-1, message)
        return 1
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        progress(-1, f"FPL returned HTTP {code}. Check the team ID and try again later.")
        return 1
    except httpx.HTTPError:
        progress(-1, "Could not reach FPL. Check the connection and retry.")
        return 1
    except Exception:
        # No exception text: upstream errors can contain connection URLs and API keys.
        progress(
            -1,
            "The model job could not finish. Check database migrations, historical data and solver installation in the runbook, then retry.",
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
