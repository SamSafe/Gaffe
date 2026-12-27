# Model replay, 26 December 2026

Can another model type beat Gaffe's forecasts? This compares the current simulator with a model that predicts points directly and with a fixed 50/50 mix, on 2024/25, 2025/26 and 2026/27 GW1-16.

## Backtest leak

At the time of this replay, `_train_goals_or_assists_predictor` in [bps_eval.py](../../src/fpl_bot/eval/bps_eval.py) only predicted player-fixtures with at least one minute played. `assemble_fold_predictions` filled 0.05 goals and assists per 90 for the rest, so historical forecasts partly revealed who did not play. The live path builds features for every player and is unaffected.

Filling the gap with real pre-match features changed the current model's squared error as follows:

| Season | With leak | Corrected |
|---|---:|---:|
| 2024/25 | 4.228 | 4.324 |
| 2025/26 | 3.556 | 3.634 |

Any backtest built on `_run_one_fold` before the fix, including its prediction caches, is about 2% too optimistic in absolute terms. Comparisons between two versions of the simulator share the leak and are less affected. Backtests now use `build_player_fixture_table`, which gives every player pre-match features. Cache names changed to `chronological_v2`, so older predictions are not reused.

## Results

Squared error per player-gameweek. Lower is better. Brackets are 90% gameweek-block intervals for the difference from the current model.

| Period | Current | Direct | 50/50 mix | Mix minus current |
|---|---:|---:|---:|---:|
| 2024/25 | 4.324 | 4.235 | 4.237 | -0.087 (-0.112 to -0.063) |
| 2025/26 | 3.634 | 3.651 | 3.603 | -0.032 (-0.055 to -0.011) |
| 2026/27 GW1-10 | 4.391 | 4.281 | 4.288 | -0.103 (-0.174 to -0.042) |
| 2026/27 GW11-16 | 4.347 | 4.364 | 4.318 | -0.029 (-0.060 to +0.004) |

Points from each model's top-ranked player each week, before doubling:

| Season | Current | Direct | Mix |
|---|---:|---:|---:|
| 2024/25 | 287 | 374 | 294 |
| 2025/26 | 216 | 268 | 226 |
| 2026/27 GW1-16 | 117 | 114 | 108 |

The direct model's captain gain comes largely from choosing Salah 24 times in 2024/25 and Haaland 21 times in 2025/26. It did not repeat this season and was noticed after the fact.

Across 92 gameweeks, the mix's 20 highest-ranked players averaged 0.09 points more than the current model's (-0.01 to +0.18).

## Method and limits

- The mix weight and direct-model settings were fixed before GW11-16 were scored. They had already been tried on 2024/25, 2025/26 and 2026/27 GW1-6, so only the later weeks are new evidence.
- Past seasons and GW1-10 train on earlier seasons only. GW11-16 also train on GW1-10. Every forecast is one gameweek ahead.
- The simulator uses 200 iterations, transfer-based minutes and the standard post-processing.
- Match odds are closing prices and can postdate the deadline. Transfer counts are final, not a snapshot from before the deadline. Injury flags are not replayed.
- This measures forecasts, not transfers or season points. Multi-week forecasts are untested.
- These weeks are a retrospective replay. They are not added to the bot ledger or the saved pre-deadline forecasts.

Scripts and scored rows are in `data/audits/2026-12-26/` (local only).
GW11-16 results were loaded into the main database after a backup, saved in the same folder. The closing odds were used only in a temporary copy.
football-data.co.uk now redirects its `www` address. `FOOTBALL_DATA_BASE` points to the new one.
The mix now runs beside each dashboard forecast as a trial. See [the trial notes](../design/transfer_and_role_trials.md#forecast-blend).
