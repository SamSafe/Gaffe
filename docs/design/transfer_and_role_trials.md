# Transfer decisions and prospective model trials

Run `uv run gaffe live season-review` against the saved dashboard snapshot. Add
`--replay` for the four paired policy solves per eligible week. The command
reads local files only. It never refreshes odds, edits decisions or submits transfers.

## What changes in a new forecast

The dashboard and Markdown report compare the optimizer's chosen path with
a path that buys nobody this week. Both can transfer in later weeks.
When the chosen objective does not beat CBC's upper bound for rolling,
both solves get up to 30 additional seconds at a 0.1% relative gap. The
better feasible solution survives for each side. Missing bounds cannot
establish an advantage. Solver precision says nothing about forecast accuracy.

A simulation win means strictly more FPL points on the proposed path. Both
paths use the same player draws, including teammates, opponents and both
fixtures in a double. The score includes captain multipliers, chips and
hits. It uses fixed lineups before auto-subs, vice substitution and downstream
forecast corrections. Terminal squad value and ownership adjustments affect
optimization only. These in-sample win rates describe the model's scenarios.
They have not been calibrated against live outcomes.

The existing expected weekly total already subtracts hits. The dashboard
now uses it directly. Historic artifacts are unchanged.

## Experiments

- `uv run gaffe live recommend --gameweek N --discount-horizon` writes a separate
  forecast under `data/audits/discount`. Relative gameweek weights are 1, .95,
  .85, .75, .65 and .55, flat thereafter. The last weight applies to terminal
  value. This requires a populated local model database.
- `backtest_season` accepts `discount_horizon`, `prefer_roll` and `always_roll`.
  Use deterministic solves and disable chips for a pure no-transfer comparison.
  Supply the matching unpriced ratings fold for later weeks. Historical closing
  odds and metadata may postdate deadlines. The conservative policy rolls
  whenever the move fails to beat the hold bound.
- Web forecasts save separate candidate probabilities in the existing
  `team_news_trial.json`. All coefficients are hypotheses. The starting proxy
  uses the 60+ probability plus 15% of the short appearance probability.
  Alternatives include prior starts, competition for places, regular absences,
  returns after missing a week, league congestion, cup workload, reported
  news and availability inferred from scorer odds. The latter is particularly
  uncertain because scoring ability and minutes are confounded.
- The rotation rate measures changes between complete starting XIs under
  the current manager. Without known manager dates it uses club history.
  Optional `data/web/season_26/team_<id>/manager_changes.json` contains a list
  of records like `{"team_id":1,"first_gw":8,"recorded_at":"2026-10-01T12:00:00Z"}`.
  Use FPL club IDs and the actual observation time. No dates are inferred.
- Attacking trials use changes in recent team xG and xA share, penalty,
  free-kick and corner duties, and FPL position reclassification. Current
  roster membership approximates past teammates. Tactical positions are
  unavailable. The baseline and candidates are scored on matching rows
  after finalization. Single-week starts, goals and assists skip double
  gameweeks. Scorer-odds checks use fixture-specific actuals and two or more books.

## Reading the results

The independent ledger is verified before scoring. Missed weeks remain missing.
The no-chip rolling benchmark keeps the original squad and selects a weekly XI,
captain, vice and bench from the latest saved pre-deadline forecasts. The
four-week transfer diagnostic sums points bought minus points sold and hits,
ignoring later sales and lineup selection. Incomplete windows remain null.
Captain and lineup regret are separate hindsight comparisons and can overlap.

The replay resets to each archived squad using earlier saved market prices.
It shortlists 15 players and three budget options per position plus the squad,
disables chips and terminal value and caps each solve at 15 seconds. Results
are one-week diagnostics, not a continuously managed season.

On the local snapshot through GW10, GW7 and GW8 replay scores were 63 and 44
for the baseline and conservative policy, 83 and 50 for discounting, and 81
and 51 for rolling. All were feasible solutions. In 1,078 priced player-fixtures
from GW2, GW4 and GW8, anytime goal Brier scores were .052940, .050702,
.051073 and .057787 at 0%, 25%, 50% and 100% market weights respectively.
These exploratory results cannot establish a season-long advantage. Keep
experimental policies off until several independent gameweek blocks support
better outcomes and the joint expected-points model is validated.
