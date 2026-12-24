# Gaffe

Gaffe is a Fantasy Premier League squad planner. It forecasts player points over several gameweeks and compares the expected return from making a transfer with the return from keeping your squad.

[App guide](docs/APP.md) · [Mobile view](docs/images/app-mobile.png) · [Model design](docs/design/) · [Run locally](#run-locally)

![The gameweek overview in Gaffe’s desktop dashboard](docs/images/app-desktop.png)

## Gameweek planning

| Decision | What Gaffe shows |
| --- | --- |
| Spend a transfer or roll it | The projected points gain over holding, accounting for selling prices, available funds and transfer hits. |
| Pick the matchday squad | A starting XI, bench order and captain that fit the formation and club limits. |
| Time a chip | Suggested gameweeks for the available chips across the planning horizon. |
| Review a decision | The points earned by recommendations saved before the deadline, once the gameweek is complete. |

## Forecast and optimization

Gaffe estimates playing time, goals, assists, clean sheets and bonus points using player history, set-piece roles and market-implied team strength. A Monte Carlo simulation combines these outcomes into a distribution of points for each player. A mixed-integer optimizer then selects a squad and plans transfers within the game’s budget and roster constraints.

The Python implementation uses Polars and PostgreSQL for historical inputs, LightGBM for prediction, and Pyomo with CBC for optimization. [Prediction model](docs/design/phase2_5_joint_xpts.md) · [Squad optimizer](docs/design/phase3_deterministic_milp.md) · [Set-piece observations](configs/set_piece_observations.csv)

## Reviewing forecasts

After each refresh with finalized results, Gaffe saves a weekly error report.
Run `uv run gaffe live season-review` to see the largest misses, experimental
forecast comparisons and any sustained increases in error.
[Scoring and strategy comparisons](docs/design/transfer_and_role_trials.md#automated-scoring)

## Historical benchmark

Five transfer strategies started from the same squad each season, with chips disabled. Across 114 gameweeks from 2023/24 to 2025/26, the baseline scored 7,128 points. Discounting later weeks gained 128 points and beat the baseline every season. Adding conservative transfer decisions gained 166 points over baseline overall but lost 33 in the final season.

Some historical inputs postdate the deadlines. These results guide further testing and may overstate live performance. See the [season results and weekly scores](docs/audits/2026-12-23-transfer-policies.md) and the [earlier benchmark](docs/OPERATIONS_BENCHMARK.md).

## Run on the migrated Windows PC

Open `Start-Gaffe.cmd` from the project folder to start the local database and dashboard.
The launcher uses the Windows virtual environment and the private PostgreSQL cluster
under `%LOCALAPPDATA%\Gaffe` on loopback port 55432. The database URL is in the ignored
`.env` file.

## Run locally

Install Python 3.11 or later and uv. From the repository root, install the dependencies and inspect the CLI.

```bash
uv sync --all-extras
uv run gaffe --help
```

Configure PostgreSQL using the app guide, then apply the migrations and launch the dashboard.

```bash
uv run alembic upgrade head
uv run gaffe serve
```

The dashboard opens at `http://127.0.0.1:8080`. Generating forecasts also requires CBC and a populated training database. [App setup](docs/APP.md) · [Forecast runbook](docs/RUNBOOK_live.md)
