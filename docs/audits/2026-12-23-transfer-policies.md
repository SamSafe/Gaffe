# Gaffe transfer comparison, 2023/24 through 2025/26

> **Note, 27 December 2026:** these results predate a fix to backtests that partly revealed who
> did not play, and have not been rerun. Absolute forecast accuracy was about 2% too optimistic.
> See the [model replay](2026-12-26-model-replay.md).

Combined gained 166 points overall, with 172 of that gain in 2024/25 alone. It trailed baseline by 33 points in 2025/26. Discount gained 37, 61 and 30 points respectively. Test Discount alongside baseline using forecasts saved before each deadline before changing the default.

All five policies started with the same squad each season and carried their own balance and transfers for 38 gameweeks. Points include auto-subs, vice-captain substitution and hit costs. Chips were disabled.

| Policy | 2023/24 | 2024/25 | 2025/26 | Total | Weekly difference vs baseline (90% interval) | Wins / ties / losses vs baseline |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2491 | 2372 | 2265 | 7128 | +0.00 (+0.00 to +0.00) | 0 / 114 / 0 |
| Discount | 2528 | 2433 | 2295 | 7256 | +1.12 (+0.10 to +2.10) | 50 / 21 / 43 |
| Conservative | 2510 | 2470 | 2253 | 7233 | +0.92 (+0.09 to +1.72) | 46 / 29 / 39 |
| Combined | 2518 | 2544 | 2232 | 7294 | +1.46 (+0.17 to +2.70) | 51 / 19 / 44 |
| Roll | 1942 | 1920 | 2010 | 5872 | -11.02 (-14.42 to -7.74) | 27 / 5 / 82 |

## Decisions across 114 gameweeks

| Policy | Transfers | Hit points | Profitable four-week windows | Mean four-week gain | Captain regret | Lineup regret | Weekly points SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 129 | 72 | 58 / 77 | +9.01 | 771 | 943 | 18.21 |
| Discount | 129 | 72 | 59 / 79 | +11.13 | 800 | 862 | 18.99 |
| Conservative | 127 | 64 | 51 / 63 | +11.87 | 766 | 954 | 19.95 |
| Combined | 120 | 36 | 56 / 72 | +11.61 | 703 | 976 | 19.87 |
| Roll | 0 | 0 | N/A | N/A | 677 | 471 | 16.83 |

## What the comparison measures

Baseline uses equal weights across six weeks. Discount uses 100%, 95%, 85%, 75%, 65% and 55%. Conservative rolls when the transfer plan cannot beat the solver’s bound for holding. Combined applies both changes. Roll makes no transfers after GW1 and chooses its weekly lineup from the opening squad.

The [weekly scores](2026-12-23-transfer-policies.csv) include feasible solver results where optimality was unproven. The intervals use 5,000 paired resamples of four-week circular blocks within each season. They describe weekly variation under these historical inputs. Three seasons provide limited evidence about new seasons.

Four-week windows compare points bought and sold after hits, including the transfer week. Windows overlap and exclude moves after GW35. Regret is a hindsight comparison. Captain and lineup regret can overlap.

The optimizer used archived positions and weekly prices. Some underlying player features, closing odds and club metadata can postdate the deadline. The two-week odds cutoff reduces look-ahead, but the replay cannot establish live performance. Rules are held constant across years. See the [methodology](../design/transfer_and_role_trials.md#comparing-full-seasons).
