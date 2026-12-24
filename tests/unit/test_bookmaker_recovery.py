import datetime as dt
from contextlib import contextmanager
from unittest.mock import Mock

import httpx
import pytest

from fpl_bot.config import settings
from fpl_bot.db import session
from fpl_bot.derive import dixon_coles
from fpl_bot.ingest import audit, oddsapi, oddsapi_props
from fpl_bot.web import worker
from fpl_bot.web.store import Store, write_json


def test_restore_both_feeds_from_separate_days_without_network(tmp_path, monkeypatch):
    store = Store(tmp_path, 24)
    monkeypatch.setattr(settings, "raw_data_dir", tmp_path)
    monkeypatch.setattr(
        worker, "ensure_fresh_odds", lambda *args: pytest.fail("Unexpected paid fetch")
    )
    for day, suffix in [("2024-10-10", "h2h+spreads+totals"), ("2024-10-09", "player_props")]:
        path = tmp_path / "oddsapi" / day / f"soccer_epl_{suffix}.json"
        write_json(path, [{"bookmakers": [{"key": "example"}]}])
        write_json(path.with_suffix(".meta.json"), {"fetched_at": f"{day}T12:00:00Z"})
    orphan = tmp_path / "oddsapi/2024-10-11/soccer_epl_h2h+spreads+totals.meta.json"
    write_json(orphan, {"fetched_at": "2024-10-11T12:00:00Z"})
    assert oddsapi.latest_fetch_time() == dt.datetime(2024, 10, 10, 12, tzinfo=dt.UTC)
    imported = None

    @contextmanager
    def database():
        conn = Mock()
        conn.scalar.return_value = imported
        yield conn

    monkeypatch.setattr(session, "session_scope", database)
    matches = Mock(return_value={"fact_odds": 9})
    players = Mock()
    fit = Mock()
    monkeypatch.setattr(oddsapi, "parse_raw_oddsapi", matches)
    monkeypatch.setattr(oddsapi_props, "parse_raw_player_props", players)
    monkeypatch.setattr(dixon_coles, "derive_market_xg_for_season", fit)
    worker.prepare_forecast_odds(store, 8, refresh_odds=False)
    imported = dt.datetime(2024, 10, 12, tzinfo=dt.UTC)
    worker.prepare_forecast_odds(store, 8, refresh_odds=False)
    matches.assert_called_once_with(
        orphan.parent.parent / "2024-10-10/soccer_epl_h2h+spreads+totals.json", season_id=24
    )
    players.assert_called_once_with(path, season_id=24)
    fit.assert_called_once_with(24)


@pytest.mark.parametrize("source", ["oddsapi", "oddsapi_props"])
def test_errors_do_not_save_authenticated_request_urls(source, monkeypatch):
    saved = []
    monkeypatch.setattr(audit, "_write_audit_row", saved.append)
    with pytest.raises(httpx.ConnectError), audit.audit_fetch(source, "safe") as row:
        row.response_code = 403
        raise httpx.ConnectError("private request URL")
    assert saved[0].parse_error == "ConnectError"
    assert saved[0].response_code == 403


def test_empty_feed_keeps_previous_prices(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "raw_data_dir", tmp_path)
    monkeypatch.setattr(settings, "odds_api_key", "test-value")
    monkeypatch.setattr(audit, "_write_audit_row", lambda row: None)
    payload = [{"bookmakers": [{"key": "test"}]}]

    def get(self, url):
        return httpx.Response(200, json=payload, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.Client, "get", get)
    path = oddsapi.fetch_raw_oddsapi()
    meta = path.with_suffix(".meta.json")
    previous = path.read_bytes(), meta.read_bytes()
    payload.clear()
    with pytest.raises(ValueError, match="No bookmaker prices"):
        oddsapi.fetch_raw_oddsapi()
    assert previous == (path.read_bytes(), meta.read_bytes())


def test_scheduled_failure_does_not_cancel_prediction(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "odds_api_key", "test-value")
    monkeypatch.setattr(worker, "latest_odds_fetch", lambda: dt.datetime.now(dt.UTC))
    fetch = Mock(side_effect=httpx.ConnectError("offline"))
    monkeypatch.setattr(worker, "refresh_bookmaker_odds", fetch)
    monkeypatch.setattr(worker, "refresh", Mock())
    recommend, bot = Mock(), Mock()
    monkeypatch.setattr(worker, "recommend", recommend)
    monkeypatch.setattr(worker, "bot", bot)
    monkeypatch.setattr(
        "sys.argv", ["worker", "cycle", "--team-id", "1", "--season", "24", "--refresh-odds"]
    )
    assert worker.main() == 0
    fetch.assert_called_once()
    recommend.assert_called_once()
    assert not recommend.call_args.kwargs["refresh_odds"]
    bot.assert_called_once()
