# Gaffe transfer comparison, 2023/24 through 2025/26

No strategy reliably beat the baseline once the backtest leak was fixed. Discounting later weeks gained 25 points in total, down from 128 in the [first run](2026-12-23-transfer-policies.md), and lost points in two of three seasons. Conservative had the largest total, +121, and gained in every season (+33, +30 and +58), but its 90% interval still includes zero. Combined gained 100 overall and lost 52 in 2025/26. The live defaults stay as they are.

The first run used forecasts that [partly revealed who did not play](2026-12-26-model-replay.md#backtest-leak). This run rebuilt all six forecast files with the fix and kept the same seed, iterations, settings and strategies. Forecast squared error rose by 3% to 4%, which is the advantage the leak gave.

| Policy | First run, total vs baseline | Fixed run, total vs baseline |
|---|---:|---:|
| Discount | +128 | +25 |
| Conservative | +105 | +121 |
| Combined | +166 | +100 |
| Roll | -1256 | -1251 |

The opening squads also differ between runs, because the optimizer picks them from the forecasts. Small changes to a season's path move totals by tens of points, so neither run can rank strategies that are this close.

All five policies started with the same squad each season and carried their own balance and transfers for 38 gameweeks. Points include auto-subs, vice-captain substitution and hit costs. Chips were disabled.

| Policy | 2023/24 | 2024/25 | 2025/26 | Total | Weekly difference vs baseline (90% interval) | Wins / ties / losses vs baseline |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2438 | 2302 | 2331 | 7071 | +0.00 (+0.00 to +0.00) | 0 / 114 / 0 |
| Discount | 2511 | 2286 | 2299 | 7096 | +0.22 (-1.22 to +1.59) | 46 / 23 / 45 |
| Conservative | 2471 | 2332 | 2389 | 7192 | +1.06 (-0.12 to +2.30) | 46 / 33 / 35 |
| Combined | 2560 | 2332 | 2279 | 7171 | +0.88 (-0.84 to +2.67) | 50 / 19 / 45 |
| Roll | 2003 | 1917 | 1900 | 5820 | -10.97 (-14.13 to -7.95) | 24 / 8 / 82 |

## Decisions across 114 gameweeks

| Policy | Transfers | Hit points | Profitable four-week windows | Mean four-week gain | Captain regret | Lineup regret | Weekly points SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 127 | 68 | 56 / 75 | +10.84 | 852 | 874 | 18.67 |
| Discount | 126 | 60 | 61 / 86 | +9.26 | 804 | 839 | 20.11 |
| Conservative | 128 | 68 | 54 / 68 | +12.53 | 831 | 819 | 18.52 |
| Combined | 125 | 56 | 52 / 73 | +11.41 | 813 | 730 | 19.46 |
| Roll | 0 | 0 | N/A | N/A | 708 | 368 | 18.34 |

## What the comparison measures

Baseline uses equal weights across six weeks. Discount uses 100%, 95%, 85%, 75%, 65% and 55%. Conservative rolls when the transfer plan cannot beat the solver’s bound for holding. Combined applies both changes. Roll makes no transfers after GW1 and chooses its weekly lineup from the opening squad.

The [weekly scores](2026-12-27-transfer-policies.csv) include 404 of 570 weekly plans that the solver could not prove optimal in time. The intervals use 5,000 paired resamples of four-week circular blocks within each season. They describe weekly variation under these historical inputs. Three seasons provide limited evidence about new seasons.

Four-week windows compare points bought and sold after hits, including the transfer week. Windows overlap and exclude moves after GW35. Regret is a hindsight comparison. Captain and lineup regret can overlap.

The optimizer used archived positions and weekly prices. Some underlying player features, closing odds and club metadata can postdate the deadline. The two-week odds cutoff reduces look-ahead, but the replay cannot establish live performance. Rules are held constant across years. See the [methodology](../design/transfer_and_role_trials.md#comparing-full-seasons).
