# Gaffe

Gaffe is a Fantasy Premier League squad planner. It forecasts player points over several gameweeks and compares the expected return from making a transfer with the return from keeping your squad.

[App guide](docs/APP.md) · [Mobile view](docs/images/app-mobile.png) · [Model design](docs/design/) · [Run locally](#run-locally)

![The gameweek overview in Gaffe’s desktop dashboard, showing a demo squad](docs/images/app-desktop.png)

*Demo squad and season totals, with real GW18 player forecasts.*

## Gameweek planning

| Decision | What Gaffe shows |
| --- | --- |
| Spend a transfer or roll it | The projected points gain over holding, accounting for selling prices, available funds and transfer hits. |
| Pick the matchday squad | A starting XI, bench order and captain that fit the formation and club limits. |
| Time a chip | Suggested gameweeks for the available chips across the planning horizon. |
| Check team news | Injury and minutes reports for upcoming fixtures, with a parallel forecast showing whether they change the plan. |
| Review a decision | The points earned by recommendations saved before the deadline, once the gameweek is complete. |

## Forecast and optimization

Gaffe estimates playing time, goals, assists, clean sheets and bonus points using player history, set-piece roles and market-implied team strength. A Monte Carlo simulation combines these outcomes into a distribution of points for each player. A mixed-integer optimizer then selects a squad and plans transfers within the game’s budget and roster constraints.

The Python implementation uses Polars and PostgreSQL for historical inputs, LightGBM for prediction, and Pyomo with CBC for optimization. FastAPI serves the dashboard. [Prediction model](docs/design/phase2_5_joint_xpts.md) · [Squad optimizer](docs/design/phase3_deterministic_milp.md) · [Set-piece observations](configs/set_piece_observations.csv)

## Reviewing forecasts

After each refresh with finalized results, Gaffe saves a weekly error report.
Run `uv run gaffe live season-review` to see the largest misses, experimental
forecast comparisons and any sustained increases in error.
[Scoring and strategy comparisons](docs/design/transfer_and_role_trials.md#automated-scoring)

## Second model on trial

Each forecast also saves a **Blend** for the next gameweek: the average of the current forecast and a second model that predicts points directly. In a [replay of past gameweeks](docs/audits/2026-12-26-model-replay.md), the blend had lower squared error than the current forecast in 2024/25, 2025/26 and the first ten gameweeks of 2026/27. The result for GW11–16 was inconclusive, and it did not pick better captains this season.

The dashboard shows both numbers. The blend does not change recommendations. The season review scores both on forecasts saved before each deadline.

## Historical benchmark

Five transfer strategies started from the same squad each season, with chips disabled. Across 114 gameweeks from 2023/24 to 2025/26, the baseline scored 7,071 points. Never making a transfer scored 1,251 fewer. Taking a transfer only when it clearly beats holding scored 121 more, and discounting later weeks 25 more, but both ranges include zero, so neither is a proven improvement.

This December 2026 rerun replaced an earlier version whose forecasts partly revealed who did not play. Some historical inputs still postdate the deadlines, so these results guide further testing and may overstate live performance. See the [season results and weekly scores](docs/audits/2026-12-27-transfer-policies.md). An [earlier benchmark](docs/OPERATIONS_BENCHMARK.md) has not been rerun.

## Run locally

Install Python 3.11 or later, uv and PostgreSQL. From the repository root, install the dependencies and inspect the CLI.

```bash
uv sync --all-extras
uv run gaffe --help
```

Configure PostgreSQL using the app guide, then apply the migrations and launch the dashboard.

```bash
uv run alembic upgrade head
uv run gaffe serve
```

The dashboard opens at `http://127.0.0.1:8092`. If that port is in use, add `--port` and a free one. Generating forecasts also requires a populated training database. The CBC solver is installed with the dependencies.

On a Windows PC that is already set up, `Start-Gaffe.cmd` starts the local database and the dashboard together. It accepts the same options.

[App setup](docs/APP.md) · [Forecast runbook](docs/RUNBOOK_live.md)
