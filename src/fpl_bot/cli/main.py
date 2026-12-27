"""Phase 1 developer CLI — smoke commands per §8.

Examples:
  fpl-bot ingest fpl --raw-only
  fpl-bot ingest fpl --parse-only --season-id 24
  fpl-bot pit player-status --player-id 1 --as-of 2024-08-16T18:30:00Z
  fpl-bot leakage-check
  fpl-bot ingest-audit --source fpl_api
"""
from __future__ import annotations

import datetime as dt
import subprocess
import sys
from typing import Annotated

import httpx
import typer
from rich.console import Console
from rich.table import Table

from fpl_bot.config import DEFAULT_PORT, settings
from fpl_bot.db import pit
from fpl_bot.derive import dixon_coles
from fpl_bot.ingest import audit as audit_module
from fpl_bot.ingest import (
    footballdata,
    fpl_api,
    livefpl,
    oddsapi,
    oddsapi_props,
    understat,
    vaastav,
)

app = typer.Typer(no_args_is_help=True, add_completion=False)
console = Console()


@app.command()
def serve(
    port: Annotated[int, typer.Option(min=1024, max=65535, help="Local browser port")] = DEFAULT_PORT,
    open_browser: Annotated[bool, typer.Option("--open/--no-open", help="Open your browser")] = True,
) -> None:
    """Open the desktop and mobile-ready local Gaffe app."""
    try:
        from fpl_bot.web.launch import AlreadyRunning, run_server
    except ImportError:
        console.print("[red]Install the app dependencies first: uv sync --all-extras[/red]")
        raise typer.Exit(1) from None
    if open_browser:
        import threading
        import webbrowser
        threading.Timer(1.5, webbrowser.open, args=(f"http://127.0.0.1:{port}",)).start()
    console.print(f"[green]Gaffe → http://127.0.0.1:{port}[/green]")
    try:
        run_server(port)
    except AlreadyRunning as exc:
        console.print(str(exc))
        raise typer.Exit(1) from None

_SUPPORTED_SOURCES = {
    "fpl",
    "vaastav",
    "footballdata",
    "understat",
    "oddsapi",
    "oddsapi-props",
    "livefpl",
}


@app.command("workload-match")
def workload_match(competition: str, match_id: int) -> None:
    """Record a completed external match by ESPN competition slug and event ID."""
    from fpl_bot.live.workload import capture
    from fpl_bot.web.store import Store

    store = Store()
    bootstrap = store.bootstrap(store.snapshot_dir(store.preferences().team_id))
    with httpx.Client(timeout=12) as client:
        capture(store, client, competition, match_id, bootstrap)


@app.command("install-service")
def install_app_service() -> None:
    """Keep the app and enabled schedules running after the terminal closes."""
    from pathlib import Path

    from fpl_bot.web.service_install import install
    try:
        path=install(Path.cwd())
    except (ValueError,subprocess.CalledProcessError) as exc:
        console.print(f"[red]Could not install the user service: {exc}[/red]")
        raise typer.Exit(1) from None
    console.print(f"[green]Gaffe user service installed: {path}[/green]")


@app.command()
def ingest(
    source: Annotated[str, typer.Argument(help="Source: fpl | vaastav (more in 1B)")],
    raw_only: Annotated[bool, typer.Option("--raw-only")] = False,
    parse_only: Annotated[bool, typer.Option("--parse-only")] = False,
    season_id: Annotated[
        int, typer.Option("--season-id", help="For 'fpl' parse")
    ] = settings.current_season_id,
    season_folder: Annotated[
        str | None,
        typer.Option("--season-folder", help="For 'vaastav' parse, e.g. 2024-25"),
    ] = None,
    horizon_days: Annotated[
        int,
        typer.Option(
            "--horizon-days",
            help="For 'oddsapi-props': only fetch fixtures kicking off within N days.",
        ),
    ] = oddsapi_props.DEFAULT_HORIZON_DAYS,
) -> None:
    """Run an ingestion. Default: fetch then parse. Use --raw-only or --parse-only."""
    if source not in _SUPPORTED_SOURCES:
        console.print(
            f"[red]Source '{source}' not yet implemented. Available: {_SUPPORTED_SOURCES}[/red]"
        )
        raise typer.Exit(1)
    if raw_only and parse_only:
        console.print("[red]--raw-only and --parse-only are mutually exclusive[/red]")
        raise typer.Exit(1)

    if source == "fpl":
        endpoints = ["bootstrap-static", "fixtures"]
        for ep in endpoints:
            if not parse_only:
                console.print(f"[blue]fetch_raw_fpl_api({ep!r})[/blue]")
                path = fpl_api.fetch_raw_fpl_api(ep)
                console.print(f"  → {path}")
            if not raw_only:
                path = fpl_api.latest_raw_for_today(ep)
                if path is None:
                    console.print(
                        f"[yellow]No raw payload found for {ep}; run without --parse-only first.[/yellow]"
                    )
                    continue
                console.print(f"[blue]parse_raw_fpl_api({ep!r}, season_id={season_id})[/blue]")
                counts = fpl_api.parse_raw_fpl_api(ep, path, season_id=season_id)
                for k, v in counts.items():
                    console.print(f"  {k}: {v}")

    elif source == "vaastav":
        if not parse_only:
            console.print("[blue]fetch_raw_vaastav() — git clone/pull[/blue]")
            path = vaastav.fetch_raw_vaastav()
            console.print(f"  → {path}")
        if not raw_only:
            if season_folder is None:
                console.print(
                    "[red]vaastav parse requires --season-folder, e.g. --season-folder 2024-25[/red]"
                )
                raise typer.Exit(1)
            console.print(f"[blue]parse_raw_vaastav_season({season_folder!r})[/blue]")
            counts = vaastav.parse_raw_vaastav_season(season_folder)
            for k, v in counts.items():
                console.print(f"  {k}: {v}")

    elif source == "footballdata":
        if season_folder is None:
            console.print(
                "[red]footballdata requires --season-folder, e.g. --season-folder 2024-25[/red]"
            )
            raise typer.Exit(1)
        if not parse_only:
            console.print(f"[blue]fetch_raw_footballdata({season_folder!r})[/blue]")
            path = footballdata.fetch_raw_footballdata(season_folder)
            console.print(f"  → {path}")
        if not raw_only:
            path = (
                settings.raw_dir / "footballdata"
                / dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")
                / f"E0_{season_folder}.csv"
            )
            if not path.exists():
                console.print(
                    f"[yellow]No raw payload found at {path}; run without --parse-only first.[/yellow]"
                )
                return
            console.print(
                f"[blue]parse_raw_footballdata(season_id={season_id})[/blue]"
            )
            counts = footballdata.parse_raw_footballdata(path, season_id=season_id)
            for k, v in counts.items():
                console.print(f"  {k}: {v}")

    elif source == "livefpl":
        if season_folder is None:
            console.print(
                "[red]livefpl requires --season-folder (current season, e.g. 2025-26)[/red]"
            )
            raise typer.Exit(1)
        season_id_for_parse = int(season_folder.split("-")[0]) - 2000
        if not parse_only:
            console.print("[blue]fetch_raw_livefpl() — scraping LiveFPL /EO[/blue]")
            path = livefpl.fetch_raw_livefpl()
            console.print(f"  → {path}")
        if not raw_only:
            today = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")
            raw_path = settings.raw_dir / "livefpl" / today / "EO.html"
            if not raw_path.exists():
                console.print(
                    f"[yellow]No raw payload at {raw_path}; run without --parse-only first.[/yellow]"
                )
                raise typer.Exit(1)
            # GW from FPL bootstrap: pick the next-up event. For now require it
            # via CLI later; for the smoke we hardcode discovery via FPL API.
            import json as _json
            import urllib.request as _ur
            with _ur.urlopen(
                "https://fantasy.premierleague.com/api/bootstrap-static/", timeout=20
            ) as r:
                bootstrap = _json.loads(r.read())
            current_gw = next(
                (e["id"] for e in bootstrap["events"] if e.get("is_next") or e.get("is_current")),
                None,
            )
            if current_gw is None:
                console.print("[yellow]Could not infer current GW from bootstrap[/yellow]")
                raise typer.Exit(1)
            console.print(
                f"[blue]parse_raw_livefpl(season_id={season_id_for_parse}, gw={current_gw})[/blue]"
            )
            counts = livefpl.parse_raw_livefpl(
                raw_path, season_id=season_id_for_parse, gameweek=current_gw
            )
            for k, v in counts.items():
                console.print(f"  {k}: {v}")

    elif source == "oddsapi":
        # Live pre-deadline odds via the-odds-api.com. Needs FPL_BOT_ODDS_API_KEY.
        if not parse_only:
            console.print("[blue]fetch_raw_oddsapi() — pulling live EPL odds[/blue]")
            path = oddsapi.fetch_raw_oddsapi()
            console.print(f"  → {path}")
            meta = path.with_suffix(".meta.json")
            if meta.exists():
                import json as _json
                m = _json.loads(meta.read_text(encoding="utf-8"))
                console.print(
                    f"  quota: remaining={m.get('remaining_requests')}  "
                    f"used={m.get('used_requests')}"
                )
        if not raw_only:
            if season_folder is None:
                console.print(
                    "[red]oddsapi parse requires --season-folder (current season, e.g. 2025-26)[/red]"
                )
                raise typer.Exit(1)
            season_id_for_parse = int(season_folder.split("-")[0]) - 2000
            today = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")
            raw_path = (
                settings.raw_dir / "oddsapi" / today / "soccer_epl_h2h+spreads+totals.json"
            )
            if not raw_path.exists():
                console.print(
                    f"[yellow]No raw payload at {raw_path}; run without --parse-only first.[/yellow]"
                )
                raise typer.Exit(1)
            console.print(f"[blue]parse_raw_oddsapi(season_id={season_id_for_parse})[/blue]")
            counts = oddsapi.parse_raw_oddsapi(raw_path, season_id=season_id_for_parse)
            for k, v in counts.items():
                console.print(f"  {k}: {v}")

    elif source == "oddsapi-props":
        # Phase 8: anytime-goalscorer props, per-event endpoint. Listing events
        # is free and an unpriced event costs nothing, so an early-week run is
        # a safe no-op; a priced GW costs ~1 credit per fixture.
        if not parse_only:
            console.print(
                "[blue]fetch_raw_player_props() — anytime-goalscorer props[/blue]"
            )
            path = oddsapi_props.fetch_raw_player_props(horizon_days=horizon_days)
            console.print(f"  → {path}")
            meta = path.with_suffix(".meta.json")
            if meta.exists():
                import json as _json
                m = _json.loads(meta.read_text(encoding="utf-8"))
                console.print(
                    f"  events: requested={m.get('events_requested')} "
                    f"priced={m.get('events_with_prices')} "
                    f"upcoming={m.get('events_upcoming')}"
                )
                console.print(
                    f"  quota: remaining={m.get('remaining_requests')}  "
                    f"used={m.get('used_requests')}"
                )
                if not m.get("events_requested"):
                    # Distinct from "priced nothing": we never asked about any
                    # fixture, so this says nothing about bookmaker coverage.
                    console.print(
                        "[yellow]No fixtures inside the "
                        f"{m.get('horizon_days')}-day horizon, so no market was "
                        "queried. Widen it with --horizon-days if the next "
                        "deadline is further out.[/yellow]"
                    )
                elif not m.get("events_with_prices"):
                    console.print(
                        "[yellow]No bookmaker has priced this market yet — normal "
                        "until ~2-3 days before kickoff. Re-run closer to the "
                        "deadline (costs no credits while empty).[/yellow]"
                    )
        if not raw_only:
            if season_folder is None:
                console.print(
                    "[red]oddsapi-props parse requires --season-folder, e.g. 2026-27[/red]"
                )
                raise typer.Exit(1)
            season_id_for_parse = int(season_folder.split("-")[0]) - 2000
            today = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")
            raw_path = settings.raw_dir / "oddsapi" / today / "soccer_epl_player_props.json"
            if not raw_path.exists():
                console.print(
                    f"[yellow]No raw payload at {raw_path}; run without --parse-only first.[/yellow]"
                )
                raise typer.Exit(1)
            console.print(
                f"[blue]parse_raw_player_props(season_id={season_id_for_parse})[/blue]"
            )
            counts = oddsapi_props.parse_raw_player_props(
                raw_path, season_id=season_id_for_parse
            )
            for k, v in counts.items():
                console.print(f"  {k}: {v}")
            if counts.get("skipped_unresolved_player"):
                console.print(
                    "[yellow]Unresolved bookmaker names written to "
                    f"{raw_path.with_suffix('.unresolved.json')} — check for a "
                    "systematic naming change before trusting coverage.[/yellow]"
                )

    elif source == "understat":
        if season_folder is None:
            console.print(
                "[red]understat requires --season-folder, e.g. --season-folder 2024-25[/red]"
            )
            raise typer.Exit(1)
        if not parse_only:
            console.print(
                f"[blue]fetch_raw_understat({season_folder!r}) — vaastav-mirror shim[/blue]"
            )
            path = understat.fetch_raw_understat(season_folder)
            console.print(f"  → {path}")
        if not raw_only:
            console.print(f"[blue]parse_raw_understat_season({season_folder!r})[/blue]")
            counts = understat.parse_raw_understat_season(season_folder)
            for k, v in counts.items():
                console.print(f"  {k}: {v}")


derive_app = typer.Typer(help="Derived computations from raw fact tables.")
app.add_typer(derive_app, name="derive")


@derive_app.command("market-xg")
def derive_market_xg(
    season_id: Annotated[int, typer.Option("--season-id")],
    as_of: Annotated[
        dt.datetime | None,
        typer.Option("--as-of", help="Use only quotes at or before this ISO timestamp."),
    ] = None,
    fit_mode: Annotated[
        str,
        typer.Option("--fit-mode", help="Goal-rate fitter: legacy or all."),
    ] = "legacy",
) -> None:
    """Invert bookmaker markets into team goal rates for one season."""
    console.print(
        f"[blue]derive_market_xg_for_season(season_id={season_id}, "
        f"as_of={as_of}, fit_mode={fit_mode})[/blue]"
    )
    counts = dixon_coles.derive_market_xg_for_season(
        season_id,
        as_of=as_of,
        fit_mode=fit_mode,
    )
    for k, v in counts.items():
        console.print(f"  {k}: {v}")


pit_app = typer.Typer(help="PIT (point-in-time) query smoke commands.")
app.add_typer(pit_app, name="pit")


@pit_app.command("player-status")
def pit_player_status(
    player_id: Annotated[int, typer.Option("--player-id")],
    as_of: Annotated[dt.datetime, typer.Option("--as-of")],
) -> None:
    """Show the latest player_status row with recorded_at <= as_of."""
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=dt.UTC)
    result = pit.player_status_as_of(player_id, as_of)
    if result is None:
        console.print(f"[yellow]No player_status for player_id={player_id} as of {as_of}[/yellow]")
        raise typer.Exit(2)
    for k, v in result.items():
        console.print(f"  {k}: {v}")


live_app = typer.Typer(help="Phase 6 live-run commands (ingest + recommend).")
app.add_typer(live_app, name="live")


def _resolve_team_id(team_id: int | None) -> int:
    """Resolve --team-id, falling back to settings.team_id (FPL_BOT_TEAM_ID
    in .env). Errors clearly if neither is set."""
    resolved = team_id if team_id is not None else settings.team_id
    if resolved is None:
        console.print(
            "[red]No team id. Pass --team-id or set FPL_BOT_TEAM_ID in .env.[/red]"
        )
        raise typer.Exit(1)
    return resolved


@live_app.command("ingest")
def live_ingest(
    gameweek: Annotated[int, typer.Option("--gameweek")],
    team_id: Annotated[int | None, typer.Option("--team-id", envvar="FPL_TEAM_ID")] = None,
    season_id: Annotated[int, typer.Option("--season-id")] = settings.current_season_id,
) -> None:
    """Pull bootstrap-static + fixtures + my-team for the user's live state."""
    team_id = _resolve_team_id(team_id)
    from fpl_bot.ingest import fpl_api

    console.print("[blue]bootstrap-static[/blue]")
    bs_raw = fpl_api.fetch_raw_fpl_api("bootstrap-static")
    bs_counts = fpl_api.parse_raw_fpl_api("bootstrap-static", bs_raw, season_id=season_id)
    for k, v in bs_counts.items():
        console.print(f"  {k}: {v}")

    console.print("[blue]fixtures[/blue]")
    fx_raw = fpl_api.fetch_raw_fpl_api("fixtures")
    fx_counts = fpl_api.parse_raw_fpl_api("fixtures", fx_raw, season_id=season_id)
    for k, v in fx_counts.items():
        console.print(f"  {k}: {v}")

    console.print(f"[blue]my-team team_id={team_id} gw={gameweek}[/blue]")
    if settings.fpl_access_token or settings.fpl_cookie:
        console.print("[blue]authenticated current my-team[/blue]")
        mt_raw = fpl_api.fetch_current_my_team(team_id=team_id)
    else:
        console.print(
            "[yellow]FPL_BOT_FPL_ACCESS_TOKEN not set; using public historical "
            "picks endpoint[/yellow]"
        )
        try:
            mt_raw = fpl_api.fetch_my_team(team_id=team_id, gameweek=gameweek)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                raise
            # The public picks endpoint only exists once a GW has finished.
            # Before the season's first deadline that is every GW, and it is
            # not an error: `live recommend --gameweek 1` solves from a
            # cold-start state. Bootstrap + fixtures above already landed.
            console.print(
                f"[yellow]No public picks for gw={gameweek} (404) — normal for a "
                "gameweek that hasn't finished.[/yellow]"
            )
            if gameweek == 1:
                console.print(
                    "[yellow]GW1: recommend will solve from a cold start "
                    "(no squad, £100.0m). Set FPL_BOT_FPL_ACCESS_TOKEN first if you "
                    "have already picked a squad you want it to work from.[/yellow]"
                )
            else:
                console.print(
                    "[yellow]Re-run with --gameweek pointing at the last "
                    "FINISHED gameweek, or set FPL_BOT_FPL_ACCESS_TOKEN.[/yellow]"
                )
            return
    n = fpl_api.parse_my_team(
        mt_raw, season_id=season_id, gameweek=gameweek, team_id=team_id
    )
    console.print(f"  fact_user_team_snapshot: {n}")


@live_app.command("season-review")
def season_review(
    team_id: Annotated[int | None, typer.Option("--team-id", envvar="FPL_TEAM_ID")] = None,
    season_id: int = settings.current_season_id,
    replay: bool = False,
    market_replay: bool = False,
) -> None:
    """Score finalized local forecasts and the independent bot, optionally replaying transfers."""
    from fpl_bot.eval.season_review import assess
    from fpl_bot.web.store import Store

    store = Store(season=season_id)
    team = team_id or store.preferences().team_id
    if not team:
        raise typer.BadParameter("Supply --team-id")
    report = assess(store, team, replay=replay)
    if market_replay:
        from fpl_bot.eval.market_trial import market_pairs, market_scores
        from fpl_bot.web.store import read_json

        folder = store.snapshot_dir(team)
        bootstrap = store.bootstrap(folder)
        fixtures = read_json(folder / "fixtures.json") or []
        done = {e["id"] for e in bootstrap["events"] if e.get("data_checked")}
        pairs = market_pairs(settings.raw_dir, bootstrap, fixtures, dt.datetime.now(dt.UTC))
        report["retrospective_markets"] = market_scores(
            pairs, {f["code"]: f for f in fixtures if f["event"] in done}
        )
    console.print_json(data=report)


@live_app.command("recommend")
def live_recommend(
    gameweek: Annotated[int, typer.Option("--gameweek")],
    discount_horizon: Annotated[bool, typer.Option("--discount-horizon")] = False,
    team_id: Annotated[int | None, typer.Option("--team-id", envvar="FPL_TEAM_ID")] = None,
    rho: Annotated[float, typer.Option("--rho", min=0.0, help="Ownership penalty; 0 maximizes expected points")] = 0.0,
    season_id: Annotated[int, typer.Option("--season-id")] = settings.current_season_id,
    train_seasons: Annotated[
        str, typer.Option("--train-seasons", help="comma-separated")
    ] = settings.train_seasons,
) -> None:
    """Run Phase 5 stack + status overrides; emit markdown + JSON recommendation."""
    team_id = _resolve_team_id(team_id)
    from pathlib import Path

    from fpl_bot.live.recommend import generate_recommendation

    ts = [int(s) for s in train_seasons.split(",") if s.strip()]
    md_path, json_path = generate_recommendation(
        season_id=season_id, gameweek=gameweek, team_id=team_id, train_seasons=ts, rho=rho,
        discount_horizon=discount_horizon,
        output_dir=Path(f"data/audits/discount/{season_id}/{team_id}/{gameweek}") if discount_horizon else None,
    )
    console.print(f"[green]wrote {md_path}[/green]")
    console.print(f"[green]wrote {json_path}[/green]")


@live_app.command("retrospective")
def live_retrospective(
    gameweek: Annotated[int, typer.Option("--gameweek")],
    team_id: Annotated[int | None, typer.Option("--team-id", envvar="FPL_TEAM_ID")] = None,
    season_id: Annotated[int, typer.Option("--season-id")] = settings.current_season_id,
) -> None:
    """Post-GW: pull actuals (assumes bootstrap-static re-ingest after GW close),
    apply auto-sub scorer to the prior recommendation, write actuals.json."""
    team_id = _resolve_team_id(team_id)
    from fpl_bot.live.retrospective import compute_retrospective

    p = compute_retrospective(season_id=season_id, gameweek=gameweek, team_id=team_id)
    console.print(f"[green]wrote {p}[/green]")


@app.command("leakage-check")
def leakage_check() -> None:
    """Run the leakage test suite (currently: static-import audit)."""
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/leakage/", "-v", "--no-header"],
        check=False,
    )
    raise typer.Exit(r.returncode)


@app.command("ingest-audit")
def ingest_audit_cmd(
    source: Annotated[str | None, typer.Option("--source")] = None,
    limit: Annotated[int, typer.Option("--limit")] = 25,
) -> None:
    """Show recent ingest audit rows (compliance review)."""
    rows = audit_module.recent_audit(source=source, limit=limit)
    if not rows:
        console.print("[yellow]No audit rows found.[/yellow]")
        return
    table = Table(title=f"ingest_audit (last {len(rows)})")
    for col in ["audit_id", "source", "request_ts", "response_code", "byte_size", "parse_status"]:
        table.add_column(col)
    for r in rows:
        table.add_row(
            str(r["audit_id"]),
            r["source"],
            r["request_ts"].isoformat(),
            str(r["response_code"]),
            str(r["byte_size"]),
            r["parse_status"] or "",
        )
    console.print(table)


if __name__ == "__main__":
    app()
