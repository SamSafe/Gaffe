# Gaffe

Fantasy Premier League squad planner: forecasts player points over several gameweeks (LightGBM +
Monte Carlo) and plans transfers, lineup, captain and chips with a mixed-integer optimizer (Pyomo/PuLP,
CBC or HiGHS). Python package `fpl_bot` in `src/`, CLI `gaffe`, FastAPI browser app, PostgreSQL. The user
plays the 2026/27 season with it (team 718959). README covers the product; `docs/APP.md` the app;
`docs/RUNBOOK_live.md` the weekly cycle (its dated "Update" sections supersede older notes below them).

## Run and test (Windows)

- Python 3.12 via uv (`.python-version`). `uv sync --all-extras`, then `uv run gaffe --help`.
- Day-to-day the user starts it with `Start-Gaffe.cmd`: it starts the private PostgreSQL 18 cluster in
  `%LOCALAPPDATA%\Gaffe\pgdata` on 127.0.0.1:55432, then `gaffe serve` on http://127.0.0.1:8080.
  The database URL and API keys (`FPL_BOT_ODDS_API_KEY`, ...) are in the ignored `.env`: never print them.
- Schema changes go through Alembic: `uv run alembic revision ...`, `uv run alembic upgrade head`. Ask before
  running a migration against the user's live database in `%LOCALAPPDATA%\Gaffe`; it holds the season's history.
- Checks (same as CI): `uv run ruff check src tests` and `uv run pytest tests/ -q`. Tests marked `integration`
  need a live PostgreSQL; `leakage` tests guard against future data leaking into training. Also
  `uv run pyright` for type changes.
- `gaffe install-service` (systemd) is Linux-only; on Windows the scheduler runs only while `gaffe serve` is open.

## Rules

- **No look-ahead leakage.** Features and training for gameweek N may only use data available before N's
  deadline. Keep the `tests/leakage` suite passing and add a case when you add a feature.
- **Frozen decisions are evidence.** Frozen bot weeks and saved drafts are hash-chained; never edit or
  rewrite them, and never change how past gameweeks were scored to make results look better.
- Benchmarks are reported with their caveats (`docs/OPERATIONS_BENCHMARK.md`): closing odds and metadata
  can postdate deadlines. Don't present backtest gains as live performance.
- The Odds API free tier is 500 requests a month: don't run odds ingests in loops or tests.
- Phone pairing and the tunnel are a single-owner gateway; keep API keys, cookies and tokens out of logs and
  the UI (`docs/APP.md` "Data and local boundary").
- Model and optimizer design notes live in `docs/design/`; audits in `docs/audits/`. Update the relevant one
  when behavior changes.
- ML training is memory-heavy: one training or backtest run at a time on this 16 GB laptop.

## Local leftovers

`.claude/settings.json` (untracked) still allows WSL-era paths (`/tmp`, `/mnt/wslg`, `apt list`); those no
longer apply on this Windows setup.
