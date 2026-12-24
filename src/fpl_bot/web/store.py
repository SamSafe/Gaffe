"""Small atomic file store, with read-only fallback to existing audited artifacts."""

from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
import time
from pathlib import Path

from fpl_bot.config import settings
from fpl_bot.web.schemas import Preferences

ODDS_MAX_AGE = dt.timedelta(hours=6)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".gaffe-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2)
        # Windows readers and file scanners can briefly hold the destination open.
        for attempt in range(6):
            try:
                os.replace(name, path)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in {5, 32} or attempt == 5:
                    raise
                time.sleep(0.01 * (2**attempt))
    finally:
        Path(name).unlink(missing_ok=True)


def timestamp(value: str | None) -> dt.datetime:
    try:
        parsed = dt.datetime.fromisoformat((value or "").replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.UTC)
    except ValueError:
        return dt.datetime.min.replace(tzinfo=dt.UTC)


class Store:
    def __init__(self, root: Path = Path("."), season: int | None = None):
        self.root = root.resolve()
        self.season = season or settings.current_season_id
        self.web = self.root / "data/web"

    def preferences(self) -> Preferences:
        data = read_json(self.web / "preferences.json", {})
        return Preferences.model_validate({"team_id": settings.team_id, **data})

    def save_preferences(self, value: Preferences) -> None:
        write_json(self.web / "preferences.json", value.model_dump())

    def team_dir(self, team_id: int) -> Path:
        return self.web / f"season_{self.season}" / f"team_{team_id}"

    def snapshot_dir(self, team_id: int | None) -> Path | None:
        if team_id is None:
            return None
        current = self.team_dir(team_id)
        pointer = read_json(current / "current.json", {})
        stamp = pointer.get("snapshot", "")
        if stamp and stamp.isalnum():
            snapshot = current / "snapshots" / stamp
            if read_json(snapshot / "entry.json", {}).get("id") == team_id:
                return snapshot
        if read_json(current / "entry.json", {}).get("id") == team_id:
            return current
        for folder in sorted((self.root / "data/audits").glob("*"), reverse=True):
            if read_json(folder / "entry.json", {}).get("id") != team_id:
                continue
            bootstrap = read_json(folder / "bootstrap.json", {})
            events = bootstrap.get("events", [])
            if events and timestamp(events[0].get("deadline_time")).year == 2000 + self.season:
                return folder
        return None

    def bootstrap(self, snapshot: Path | None) -> dict:
        candidates = list((self.root / "data/raw/fpl_api").glob("*/bootstrap-static.json"))
        if snapshot:
            candidates.append(snapshot / "bootstrap.json")
        candidates = [p for p in candidates if p.exists()]

        def captured_at(path: Path) -> dt.datetime:
            modified = dt.datetime.fromtimestamp(path.stat().st_mtime, dt.UTC)
            if snapshot and path.parent == snapshot:
                refreshed = read_json(snapshot / "meta.json", {}).get("refreshed_at")
                if refreshed:
                    return timestamp(refreshed)
            try:
                day = dt.date.fromisoformat(path.parent.name)
            except ValueError:
                return modified
            # Restoring an archive can reset its file time long after capture.
            return modified if modified.date() == day else dt.datetime.combine(day, dt.time(), dt.UTC)

        for path in sorted(candidates, key=captured_at, reverse=True):
            data = read_json(path, {})
            events = data.get("events", [])
            if events and timestamp(events[0].get("deadline_time")).year == 2000 + self.season:
                return data
        return {}

    def corrected_squad(self, state: dict, team_id: int, bootstrap: dict) -> dict:
        """Resolve the manager's local corrections for the saved holding and gameweek."""
        if not state.get("gameweek") or not settings.live_state_overrides_path.exists():
            return state
        from fpl_bot.live.state_builder import _as_int_key_map, _team_override_blocks

        gw = state["gameweek"]
        blocks = _team_override_blocks(season_id=self.season, team_id=team_id)
        manual = blocks.get(gw, {})
        unknown = set(state.get("approximate_prices", []))
        if not manual and not unknown:
            return state
        prices = dict(state.get("cost_basis", {}))
        elements = {p["id"]: p["code"] for p in bootstrap.get("elements", [])}
        picks = state.get("picks", [])
        if "squad" in manual:
            squad = list(map(int, manual["squad"]))
            held = {elements.get(p["element"]) for p in picks}
            if held != set(squad):
                picks = []
            state = {**state, "squad": squad}
            unknown &= set(squad)
            unknown.update(pid for pid in squad if str(pid) not in prices)
        # Older corrections fill gaps only. A later permanent buy establishes a new price.
        corrections = {}
        for week, block in sorted(blocks.items()):
            if week > gw:
                break
            entries = _as_int_key_map(block.get("cost_basis") or block.get("purchase_prices"))
            for pid, value in entries.items():
                if week != gw and pid not in unknown:
                    continue
                try:
                    price = int(value)
                except (ValueError, TypeError):
                    continue
                if price > 0:
                    corrections[pid] = price
        prices.update({str(pid): value for pid, value in corrections.items()})
        corrected_picks = []
        for pick in picks:
            player = elements.get(pick["element"])
            if player in corrections:
                pick = {**pick, "purchase_price": corrections[player]}
            corrected_picks.append(pick)
        weekly = {key: manual[key] for key in ("bank_tenths", "free_transfers", "chips_used")
                  if key in manual}
        return {
            **state,
            **weekly,
            "picks": corrected_picks,
            "cost_basis": prices,
            "approximate_prices": sorted(unknown - corrections.keys()),
        }

    def recommendations(self, team_id: int | None) -> list[tuple[Path, dict]]:
        if team_id is None:
            return []
        base = self.root / f"data/live/recommendations/season_{self.season}"
        paths = list(base.glob("gw_*/recommendation.json"))
        paths += list(base.glob(f"team_{team_id}/gw_*/recommendation.json"))
        paths += list(base.glob(f"team_{team_id}/gw_*/archive/*/recommendation.json"))
        result = []
        for path in paths:
            if "archive" in path.parts and not read_json(path.parent / "complete.json", {}).get(
                "completed"
            ):
                continue
            data = read_json(path, {})
            context = data.get("context", {})
            if context.get("team_id") == team_id and context.get("season_id") == self.season:
                result.append((path, data))
        return sorted(result, key=lambda item: timestamp(item[1].get("generated_at")))
