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

## Prospective discount comparison

Each dashboard recommendation with at least two forecast weeks also solves
the same manager decision with horizon discounting. Both use the same player
predictions, starting squad, chip schedule, candidate pool and transfer
review budget. The baseline remains the recommendation. The comparison
does not change the independent bot ledger or carry an experimental squad
into the next week.

Look for `discount.json` next to `recommendation.json` in the completed
gameweek archive. A trial starting less than 390 seconds before the deadline
is skipped to leave time for publishing the recommendation. A failed trial
records the exception type. The dashboard can take up to about six extra
minutes per forecast when both policies need transfer reviews.

After results are finalized, `season-review` reports `discount_comparison`.
It selects the latest complete matching pair saved before each deadline,
scores both squads with hits, chips, automatic substitutions and vice-captain
replacement, and reports the weekly and cumulative net difference. Positive
values favor discounting. Weeks with missing player results are excluded.
An empty comparison has a null total. No historical decisions are backfilled.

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

## Automated scoring

Once Gaffe has finalized results, every dashboard refresh writes
`season_review.json` next to the snapshot's `history.json`. Read it with
`uv run gaffe live season-review` to recompute from the current local data.
There are no extra API calls. If an archive cannot be scored, the snapshot
records the exception type and the forecast job can still proceed.

Each weekly row includes the user's net points, any verified bot result and
the published FPL average. These use different chip histories. The five largest
absolute errors among the 30 highest forecasts identify which players to
investigate. Weeks without those forecasts stay empty. The experiment summary
compares each candidate with its own baseline on matching observations, then
averages the differences across gameweeks with equal weight. Negative changes
favor the candidate. The trend check flags a metric when each of the latest
three scored weeks is worse than the mean of the preceding three scored weeks.
It is a prompt to investigate and cannot change model settings.

## Comparing full seasons

The offline harness accepts two matching prediction exports for a complete
season and uses the same PostgreSQL fixture, price and scoring history for all
five strategies. The shortlist and squad constraints use each season’s
Vaastav `players_raw.csv` positions and that gameweek’s prices. Player codes
connect seasons. Assistant manager slots are excluded. The underlying forecast
exports may still reflect later position data. Example for 2023/24 from
PowerShell in the project root

```powershell
$dir = 'data/audits/2026-12-23'
uv run python -m fpl_bot.eval.policy_comparison 23 "$dir/priced_23.parquet" "$dir/unpriced_ratings_23.parquet" "$dir/rosters"
```

The first file contains fixture predictions with bookmaker prices. The second
uses team ratings in place of bookmaker prices. Training uses seasons 19
through the year before the test season, 200 simulations and seed 42. A
six-week optimizer uses the priced view for the first two weeks, ratings
thereafter, a terminal weight of 0.8, no ownership penalty and no chips.
Every strategy starts with the same 15 players and independently carries
bank, purchase prices and free transfers forward. Roll keeps the opening
squad and still chooses its lineup and captain every week.

Each JSON result includes net weekly points, transfers excluding GW1,
hit costs, captain and lineup regret, weekly standard deviation, and four-week
player gains. Gains include hits and exclude incomplete windows. A blank
counts as zero. These windows overlap and assume the moved players are held.
Do not sum them to estimate the value of the strategy. Use net season totals.

This is a retrospective comparison. Closing odds, season-wide club assignments
and later fixtures' rolling player features may use information that arrived
after a decision. Ratings are lagged relative to the fixture, so they can also
postdate early planning decisions. The optimizer applies the current transfer
rules across all years. The output keeps the historical provenance warning.
