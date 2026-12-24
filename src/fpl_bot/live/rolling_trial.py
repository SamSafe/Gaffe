"""Two independently managed squads, published as one atomic local document."""

import datetime as dt

from fpl_bot.config import settings
from fpl_bot.live.ledger import Ledger, decode_state
from fpl_bot.optim.state import BacktestState
from fpl_bot.web.store import read_json, timestamp, write_json

POLICIES = ("baseline", "discount")


class _Arm(Ledger):
    def __init__(self, store, team, data, policy):
        super().__init__(store, team)
        self.data, self.policy = data, policy

    def _load(self):
        return self.data.get(self.policy)

    def save(self, data):
        self.data[self.policy] = data


class RollingTrial:
    def __init__(self, store, team):
        self.store, self.team = store, team
        self.path = store.team_dir(team) / "rolling_trial.json"
        self.data = read_json(self.path) if self.path.exists() else {}
        if self.data is None or (self.path.exists() and set(self.data) != set(POLICIES)):
            raise ValueError("Invalid rolling trial archive")
        self.arms = {p: _Arm(store, team, self.data, p) for p in POLICIES}
        for arm in self.arms.values():
            arm.read()
        if (
            self.data
            and self.data["baseline"]["initial_state"] != self.data["discount"]["initial_state"]
        ):
            raise ValueError("Rolling policies must share the opening squad")

    def reconcile(self, bootstrap, folder, now):
        if self.data:
            for arm in self.arms.values():
                arm.reconcile(bootstrap, folder, now)
            write_json(self.path, self.data)

    def propose(self, plans, state, bootstrap, now, deadline):
        for name, arm in self.arms.items():
            if not arm.read():
                arm.seed(state, now, deadline)
            if plans[name]["solve_meta"]["discount_horizon"] != (name == "discount"):
                raise ValueError("Inconsistent rolling policy")
            arm.propose(plans[name], bootstrap, now)
        write_json(self.path, self.data)

    def report(self):
        rows = {}
        for policy, arm in self.arms.items():
            for record in (arm.read() or {}).get("records", []):
                rows.setdefault(record["gameweek"], {})[policy] = (
                    record["result"]["points"] if record["status"] == "scored" else record["status"]
                )
        scored = [
            r["discount"] - r["baseline"]
            for r in rows.values()
            if all(isinstance(r.get(p), int) for p in POLICIES)
        ]
        return {
            "weekly": rows,
            "paired_weeks": len(scored),
            "discount_minus_baseline": sum(scored) if scored else None,
        }

    def forecast(self, folder, bootstrap, target, snapshot, archive, horizon):
        from fpl_bot.live.recommend import generate_recommendation

        now = dt.datetime.now(dt.UTC)
        self.reconcile(bootstrap, folder, now)
        gw, deadline = target["id"], target["deadline_time"]
        base = read_json(archive / "recommendation.json")
        if not base:
            raise ValueError("Missing baseline forecast")
        before = base["context"]["state_before"]
        if snapshot["gameweek"] != gw or snapshot.get("approximate_prices"):
            raise ValueError("Exact current prices are required")
        manager = BacktestState(
            self.store.season,
            gw,
            frozenset(before["squad"]),
            before["bank_tenths"],
            before["free_transfers"],
            frozenset(before["chips_used"]),
            {int(p): v for p, v in snapshot["cost_basis"].items() if int(p) in before["squad"]},
        )
        states = {
            name: decode_state(saved["state"]) if (saved := arm.read()) else manager
            for name, arm in self.arms.items()
        }
        if any(state.gameweek != gw for state in states.values()):
            raise ValueError("Rolling state is not current")
        if (
            all(state == manager for state in states.values())
            and len(base["context"]["horizon_gws"]) > 1
        ):
            plans = {"baseline": base, "discount": read_json(archive / "discount.json") or {}}
            if plans["discount"].get("context") != base["context"]:
                raise ValueError("Missing matching discount forecast")
        else:
            # Once squads diverge, use their own prices, bank, chip history and transfers.
            if (timestamp(deadline) - now).total_seconds() < 900:
                raise ValueError("Too close to the deadline for two additional solves")
            plans = {}
            for policy, state in states.items():
                destination = archive / "rolling" / policy
                generate_recommendation(
                    season_id=self.store.season,
                    gameweek=gw,
                    team_id=self.team,
                    train_seasons=settings.train_season_ids,
                    horizon=horizon,
                    n_iterations=1000,
                    output_dir=destination,
                    state_override=state,
                    discount_horizon=policy == "discount",
                )
                plan = read_json(destination / "recommendation.json")
                if not plan:
                    raise ValueError("Missing rolling forecast")
                plans[policy] = plan
        self.propose(plans, manager, bootstrap, dt.datetime.now(dt.UTC), deadline)
