"""Deadline-aware persistent scheduling, sharing the app's single-job boundary."""

from __future__ import annotations

import datetime as dt
import threading
from zoneinfo import ZoneInfo

from fpl_bot.live.ledger import Ledger
from fpl_bot.web.jobs import ACTIVE, BusyError
from fpl_bot.web.schemas import JobRequest
from fpl_bot.web.store import Store, read_json, timestamp, write_json

LEAD = dt.timedelta(hours=6)
FINAL_LEAD = dt.timedelta(minutes=90)


def early_lead(deadline: dt.datetime, prefs) -> dt.timedelta:
    """How far ahead of a deadline the first forecast cycle may run.

    When the final run would land in the user's quiet hours (computer asleep),
    start from 45 minutes before quiet hours begin, the evening before.
    """
    if not (prefs.quiet_start and prefs.quiet_end):
        return LEAD
    final = (deadline - FINAL_LEAD).astimezone(ZoneInfo(prefs.timezone))
    start, end = dt.time.fromisoformat(prefs.quiet_start), dt.time.fromisoformat(prefs.quiet_end)
    t = final.time()
    asleep = start <= t < end if start < end else (t >= start or t < end)
    if not asleep:
        return LEAD
    begin = final.replace(hour=start.hour, minute=start.minute, second=0, microsecond=0)
    if begin > final:
        begin -= dt.timedelta(days=1)
    return max(LEAD, deadline - (begin - dt.timedelta(minutes=45)))


class Automation:
    def __init__(self, store: Store, manager):
        self.store, self.manager = store, manager
        self.stop_event = threading.Event()
        self.thread = None
        self.path = store.web / "automation.json"

    def status(self):
        data = read_json(self.path, {})
        prefs = self.store.preferences()
        return {
            "enabled": prefs.automation_enabled,
            "message": data.get(
                "message", "Enable scheduled updates to run the weekly cycle automatically."
            ),
            "last_check": data.get("last_check"),
            "next_run": data.get("next_run"),
            "lead_hours": 6,
            "quiet_hours": [prefs.quiet_start, prefs.quiet_end],
            "final_lead_minutes": 90,
            "fallback_freeze_minutes": 15,
            "refresh_hours": 6,
            "state": data.get("state", "idle"),
        }

    def start(self):
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=3)

    def _loop(self):
        while not self.stop_event.is_set():
            try:
                self.tick(dt.datetime.now(dt.UTC))
            except Exception:
                data = read_json(self.path, {})
                data.update(
                    message="Scheduling paused by a data error. Refresh your team and inspect the latest job.",
                    state="error",
                )
                write_json(self.path, data)
            self.stop_event.wait(60)

    def tick(self, now: dt.datetime):
        prefs = self.store.preferences()
        state = read_json(self.path, {"slots": {}})
        state.setdefault("slots", {})
        state["last_check"] = now.isoformat()
        if not prefs.automation_enabled or not prefs.team_id:
            state.update(next_run=None, state="disabled", message="Scheduled updates are disabled.")
            write_json(self.path, state)
            return
        jobs = self.manager.list()
        if any(j["status"] in ACTIVE for j in jobs):
            state.update(state="running", message="Waiting for the current job to finish.")
            write_json(self.path, state)
            return
        # Commit completed slots; failures retry after 15 minutes without flooding API quota.
        for slot in state["slots"].values():
            if slot.get("status") != "running":
                continue
            job = self.manager.get(slot["job_id"])
            if job is None:
                slot.update(status="failed", retry_at=(now + dt.timedelta(minutes=15)).isoformat())
            elif job["status"] not in ACTIVE:
                slot["status"] = job["status"]
                if job["status"] == "failed":
                    slot["retry_at"] = (now + dt.timedelta(minutes=15)).isoformat()
        folder = self.store.snapshot_dir(prefs.team_id)
        bootstrap = self.store.bootstrap(folder)
        events = bootstrap.get("events", [])
        ledger = Ledger(self.store, prefs.team_id).read()
        target = next((e for e in events if timestamp(e["deadline_time"]) > now), None)
        keybase = f"{self.store.season}:{prefs.team_id}"
        candidates = []
        if ledger:
            for record in ledger["records"]:
                gw = record["gameweek"]
                event = next((e for e in events if e["id"] == gw), {})
                deadline = timestamp(event.get("deadline_time"))
                if (
                    record.get("status") == "draft"
                    and event.get("deadline_time")
                    and deadline - dt.timedelta(minutes=15) <= now < deadline
                ):
                    candidates.append((f"freeze:{keybase}:{gw}", JobRequest(kind="freeze")))
                if record.get("status") == "frozen" and event.get("data_checked"):
                    candidates.append((f"settle:{keybase}:{gw}", JobRequest(kind="refresh")))
            current = next((e for e in events if e["id"] == ledger["state"]["gameweek"]), None)
            if current and timestamp(current["deadline_time"]) <= now:
                candidates.append(
                    (f"catchup:{keybase}:{current['id']}", JobRequest(kind="refresh"))
                )
        if (not ledger or not ledger["records"]) and (target or not events):
            candidates.append((f"initialize:{keybase}", JobRequest(kind="cycle")))
        state["next_run"] = None
        if target:
            deadline = timestamp(target["deadline_time"])
            seconds = (deadline - now).total_seconds()
            lead = early_lead(deadline, prefs)
            if 20 * 60 < seconds <= 90 * 60:
                candidates.append(
                    (
                        f"final:{keybase}:{target['id']}",
                        JobRequest(
                            kind="cycle", refresh_odds=prefs.automation_odds, freeze_bot=True
                        ),
                    )
                )
            elif 90 * 60 < seconds <= lead.total_seconds():
                candidates.append(
                    (
                        f"early:{keybase}:{target['id']}",
                        JobRequest(kind="cycle", refresh_odds=prefs.automation_odds),
                    )
                )
            elif (
                ledger
                and ledger["records"]
                and lead.total_seconds() < seconds <= 48 * 3600
                and not any(
                    r["gameweek"] == target["id"] and r.get("draft") for r in ledger["records"]
                )
            ):
                # Save a free forecast in case the app is closed near the deadline.
                candidates.append(
                    (
                        f"backup:{keybase}:{target['id']}",
                        JobRequest(kind="cycle", refresh_odds=False),
                    )
                )
            state["next_run"] = (
                deadline - lead
                if seconds > lead.total_seconds()
                else deadline - dt.timedelta(minutes=90)
            ).isoformat()
        # Hourly while results are provisional or a frozen bot week awaits settlement.
        provisional = any(
            not e.get("data_checked") and timestamp(e["deadline_time"]) <= now for e in events
        )
        waiting = bool(ledger and any(r.get("status") == "frozen" for r in ledger["records"]))
        interval = 3600 if provisional or waiting else 6 * 3600
        bucket = int(now.timestamp()) // interval
        refresh_at = dt.datetime.fromtimestamp((bucket + 1) * interval, dt.UTC)
        if target or provisional or waiting:
            planned = timestamp(state.get("next_run"))
            state["next_run"] = (
                min(planned, refresh_at).isoformat() if planned > now else refresh_at.isoformat()
            )
            candidates.append(
                (f"refresh:{keybase}:{interval}:{bucket}", JobRequest(kind="refresh"))
            )
        for key, request in candidates:
            slot = state["slots"].get(key, {})
            if slot.get("status") == "completed" or timestamp(slot.get("retry_at")) > now:
                continue
            if request.refresh_odds:
                from fpl_bot.config import settings

                request.refresh_odds = bool(settings.odds_api_key)
            try:
                job = self.manager.start(request, prefs)
            except BusyError:
                break
            state["slots"][key] = {
                "job_id": job["id"],
                "status": "running",
                "started_at": now.isoformat(),
            }
            state.update(
                state="running",
                message=f"Scheduled {request.kind} started for team {prefs.team_id}.",
            )
            break
        else:
            state.update(
                state="waiting",
                message="Watching results and the next deadline. Latest scheduled work is complete.",
            )
        write_json(self.path, state)
