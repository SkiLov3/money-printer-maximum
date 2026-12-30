"""Regression tests for Batch 1 critical & high codebase review swarm findings."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest
import requests

from src.agents.execution_agent import ExecutionAgent
from src.agents.news_agent import NewsAgent
from src.agents.risk_agent import RiskAgent
from src.agents.supervisor_agent import SupervisorAgent
from src.api.projectx_client import ProjectXClient
from src.optimization.combine_rules import evaluate_combine_rules
from src.strategies.engine import StrategyEngine
from src.strategies.lw_vol_breakout import LWVolBreakoutStrategy
from src.trading.filters import FilterManager
from src.trading.router import RouterRejection, TradeRouter
from src.utils.backtester import Backtester


def _make_supervisor(tmp_path: Path | None = None, symbols: list[str] | None = None) -> SupervisorAgent:
    with (
        patch("src.agents.supervisor_agent.ProjectXClient"),
        patch("src.agents.supervisor_agent.RiskAgent"),
        patch("src.agents.supervisor_agent.ExecutionAgent"),
        patch("src.agents.supervisor_agent.NewsAgent"),
        patch("src.agents.supervisor_agent.TelemetryStore"),
        patch("src.agents.supervisor_agent.DatabaseService"),
        patch("src.agents.supervisor_agent.DiscoveryService"),
        patch("src.agents.supervisor_agent.StrategyHealthMonitor"),
        patch("src.agents.supervisor_agent.FilterManager"),
        patch("src.agents.supervisor_agent.TradeRouter"),
    ):
        sup = SupervisorAgent(symbols=symbols or ["MESH7", "MYMH7"], account_id="31313443")
    sup.execution_agent.mode = "live"
    sup.client.user_is_connected = True
    sup.risk_agent._lock = __import__("threading").RLock()
    sup.risk_agent.open_positions = {}
    sup.risk_agent.consecutive_losses = {}
    sup.risk_agent.recent_trade_results = {}
    sup.risk_agent.symbol_halts = set()
    sup.risk_agent.max_consecutive_losses = 2
    sup.risk_agent._extract_base = lambda s: s[:-2] if len(s) > 3 and s[-1].isdigit() else s
    sup._schedule_status_write = MagicMock()
    return sup


@pytest.mark.anyio
async def test_1_flatten_all_emergency_returns_false_on_failure_and_true_when_flat():
    sup = _make_supervisor()
    sup.loop = asyncio.get_running_loop()
    sup.active_positions = {"MESH7": [{"side": "Buy", "qty": 1, "entry": 7400.0}]}
    sup.client.get_positions = MagicMock(return_value=None)
    sup.execution_agent.flatten_position = MagicMock(return_value={"status": "ok"})
    assert await sup._flatten_all_emergency() is False

    sup._close_in_flight.clear()
    sup._close_in_flight_since.clear()
    sup.client.get_positions = MagicMock(
        return_value=[{"contractId": "CON.F.US.MES.H27", "type": 1, "size": 1, "averagePrice": 7400.0}]
    )
    sup._resolve_symbol_from_payload = lambda _p: "MESH7"
    sup.execution_agent.flatten_position = MagicMock(return_value={"status": "error", "message": "503"})
    assert await sup._flatten_all_emergency() is False

    sup.execution_agent.flatten_position = MagicMock(return_value={"status": "ok"})
    assert await sup._flatten_all_emergency() is True


@pytest.mark.anyio
async def test_2_flatten_all_emergency_attributes_missing_open_pos_and_skips_flat_recently_closed():
    sup = _make_supervisor()
    sup.loop = asyncio.get_running_loop()
    sup.active_positions = {
        "MESH7": [{"side": "Buy", "qty": 1, "entry": 7400.0, "order_id": "101", "time": time.time() - 60}],
        "MYMH7": [],
    }
    sup.client.get_positions = MagicMock(return_value=[])
    sup.client.cancel_open_orders_for_symbol = MagicMock()
    sup._pending_fill_pnl = {"MESH7": -42.5}
    sup._pending_fill_pnl_ts = {"MESH7": time.time()}
    sup._attribute_closed_position = MagicMock()

    ok = await sup._flatten_all_emergency()
    assert ok is True
    sup._attribute_closed_position.assert_called_once()
    call_args = sup._attribute_closed_position.call_args
    assert call_args.args[0] == "MESH7"
    assert call_args.args[2] == -42.5
    assert call_args.args[3] == "emergency_flatten_reconcile"
    assert "MESH7" in sup._recently_closed
    assert "MYMH7" not in sup._recently_closed


@pytest.mark.anyio
async def test_3_entry_ramp_requires_working_entry_status_and_cancel_checks_broker_flat():
    sup = _make_supervisor()
    sup.loop = asyncio.get_running_loop()
    sup.risk_agent.pending_orders = set()
    sup.active_positions = {
        "MESH7": [{"side": "Buy", "qty": 2, "entry": 7400.0, "order_id": "oid-1", "time": time.time()}]
    }
    sup._pending_fill_pnl = {}
    sup._order_filled_qty = {}
    sup._order_statuses = {}  # Missing status -> must NOT be treated as entry ramp
    sup._attribute_closed_position = MagicMock()

    await sup._handle_position_open_update("MESH7", "Buy", 1, 7400.0)
    # Must have processed as a partial reduce, not an entry ramp
    assert sup._attribute_closed_position.call_count == 1
    assert sup._net_size_reduced_qty["MESH7"][0] == 1

    # Broker still holds 1 contract -> cancel_open_orders_for_symbol must NOT run
    sup._resolve_symbol_from_payload = lambda _p: "MESH7"
    sup.client.cancel_open_orders_for_symbol = MagicMock()
    sup.client.get_positions = MagicMock(
        return_value=[{"contractId": "CON.F.US.MES.H27", "type": 1, "size": 1}]
    )
    await sup._cancel_open_orders_if_broker_flat("MESH7")
    sup.client.cancel_open_orders_for_symbol.assert_not_called()

    sup.client.get_positions = MagicMock(return_value=[])
    await sup._cancel_open_orders_if_broker_flat("MESH7")
    sup.client.cancel_open_orders_for_symbol.assert_called_once_with("MESH7")


def test_4_retroactive_multi_fill_accumulates_beyond_5s_and_updates_streak():
    sup = _make_supervisor()
    sup.active_positions = {}
    sup._recently_closed = {"MESH7": time.time() - 12.0}  # >5s, <30s
    sup._resolve_symbol_from_payload = lambda _p: "MESH7"
    sup._persist_closed_trade_outcome = MagicMock()
    sup._notify_strategy_stop_exit = MagicMock()
    sup._session_opening_balance = Decimal("0")
    sup.risk_agent = RiskAgent("31313443")
    sup.risk_agent.recent_trade_results = {"MESH7": [-100.0, 0.0]}
    sup.risk_agent.consecutive_losses = {"MESH7": 1, "MES": 1}
    sup.risk_agent.max_consecutive_losses = 2
    now_iso = datetime.now(timezone.utc).isoformat()
    sup._recent_trades = [
        {"symbol": "MESH7", "pnl": -100.0, "still_open": False, "timestamp": now_iso, "trade_key": "tk0"},
        {
            "symbol": "MESH7",
            "pnl": 0.0,
            "pnl_pending": True,
            "pending_open_fees": 1.22,
            "still_open": False,
            "timestamp": now_iso,
            "trade_key": "tk1",
        },
    ]

    # Fill 1: +$10 gross -> +$8.78 after open fee (looks like win, streak=0)
    sup.on_user_event("GatewayUserTrade", {"symbol": "MESH7", "profitAndLoss": 10.0, "fees": 0.0, "orderId": "exit-99"})
    assert sup._recent_trades[-1]["pnl"] == 8.78
    assert sup.risk_agent.consecutive_losses["MESH7"] == 0

    # Fill 2: -$50 gross -> cumulative -$41.22 net loser -> streak MUST become 2 and halt MES!
    sup.on_user_event("GatewayUserTrade", {"symbol": "MESH7", "profitAndLoss": -50.0, "fees": 0.0, "orderId": "exit-99"})
    assert sup._recent_trades[-1]["pnl"] == -41.22
    assert sup._consecutive_losses["MESH7"] == 2
    assert sup.risk_agent.consecutive_losses["MESH7"] == 2
    assert "MESH7" in sup.risk_agent.symbol_halts
    assert "MES" in sup.risk_agent.symbol_halts


@pytest.mark.anyio
async def test_5_sync_positions_forwards_sl_ticks_and_protects_case1_rebuild():
    sup = _make_supervisor()
    sup.loop = asyncio.get_running_loop()
    sup._resolve_symbol_from_payload = lambda _p: "MESH7"
    sup._desync_start_time = {"MESH7": time.time() - 120}
    sup._recently_closed = {}
    sup.active_positions = {
        "MESH7": [{"side": "Buy", "qty": 1, "entry": 7400.0, "sl_ticks": 185, "time": time.time() - 120}]
    }
    sup.risk_agent.record_position_open = MagicMock()
    sup.clear_position = MagicMock(side_effect=lambda s: sup.active_positions[s].pop(0) if sup.active_positions.get(s) else None)
    sup._ensure_protective_stop_for_position = AsyncMock()

    await sup._sync_positions([{"contractId": "CON.F.US.MES.H27", "type": 1, "size": 2, "averagePrice": 7400.0}])
    sup.risk_agent.record_position_open.assert_called_once_with("MESH7", "Buy", 2, 7400.0, sl_ticks=185)
    sup._ensure_protective_stop_for_position.assert_awaited_once_with("MESH7", "Buy", 2, 7400.0, sl_ticks=185)


@pytest.mark.anyio
async def test_6_drain_queued_not_popped_by_case_b_or_partial_close():
    sup = _make_supervisor()
    sup.loop = asyncio.get_running_loop()
    sup._drain_queued = {"MESH7": True}
    sup._close_in_flight = {"MESH7": True}
    sup._close_in_flight_since = {"MESH7": time.time()}
    sup.active_positions = {"MESH7": [{"side": "Buy", "qty": 2, "entry": 7400.0, "order_id": "1", "time": time.time()}]}
    sup.risk_agent.pending_orders = set()
    sup._resolve_symbol_from_payload = lambda _p: "MESH7"
    sup._pending_fill_pnl = {"MESH7": -10.0}
    sup._attribute_closed_position = MagicMock()

    sup.on_order_update({"symbol": "MESH7", "status": 7, "type": 4, "side": 1, "fillVolume": 1, "id": "stop-1"})
    assert sup._drain_queued.get("MESH7") is True

    await sup._handle_position_close_update("MESH7", "stop", -10.0, drain=False, qty=1, is_partial_order=True)
    assert sup._drain_queued.get("MESH7") is True
    assert sup._close_in_flight.get("MESH7") is True


def test_7_restore_session_loss_streaks_replays_halts_on_restart():
    sup = _make_supervisor()
    now_iso = datetime.now(timezone.utc).isoformat()
    sup._recent_trades = [
        {"symbol": "MESH7", "pnl": -120.0, "still_open": False, "timestamp": now_iso},
        {"symbol": "MESH7", "pnl": -80.0, "still_open": False, "timestamp": now_iso},
    ]
    sup._restore_session_loss_streaks()
    assert sup._consecutive_losses["MESH7"] == 2
    assert sup.risk_agent.consecutive_losses["MESH7"] == 2
    assert "MESH7" in sup.risk_agent.symbol_halts
    assert "MES" in sup.risk_agent.symbol_halts


def test_8_risk_agent_mll_remaining_uses_cash_and_fails_closed_unknown_tick_value():
    ra = RiskAgent("31313443")
    ra.current_balance = Decimal("48300")
    ra.minimum_balance = Decimal("48000")
    ra.routing_config = {
        "risk_per_trade_pct": 0.5,
        "daily_loss_halt": 650,
        "max_single_trade_risk_pct": 0.4,
        "mll_scale_start_headroom": 1800,
        "mll_scale_min_mult": 0.45,
    }
    ra.register_contract("MESH7", {"tickSize": 0.25, "tickValue": 1.25})
    ra.register_contract("MYMH7", {"tickSize": 1.0, "tickValue": 0.5})
    ra.open_positions = {"MESH7": [{"side": "Buy", "qty": 1, "entry": Decimal("7400"), "sl_ticks": 160}]}
    # Real cash headroom after $50 buffer = $250; open stop risk = $200.61 -> only $49.39 remains
    ra.unrealized_pnl = Decimal("150")
    assert ra.calculate_instrument_quantity("MYMH7", sl_ticks=215, atr_scaled_sl=True) == 0

    # Negative unrealized loss must NOT double-subtract entry-based stop risk
    ra.unrealized_pnl = Decimal("-100")
    assert ra.calculate_instrument_quantity("MYMH7", sl_ticks=50, atr_scaled_sl=True) == 1

    # Unknown tick value on open position fails closed
    ra.open_positions = {"UNKNOWNX7": [{"side": "Buy", "qty": 1, "entry": Decimal("100"), "sl_ticks": 20}]}
    ra.unrealized_pnl = Decimal("0")
    assert ra.calculate_instrument_quantity("MYMH7", sl_ticks=20, atr_scaled_sl=True) == 0


def test_9_router_keeps_pending_orders_set_on_ambiguous_timeout(monkeypatch):
    monkeypatch.setenv("MODE", "live")
    monkeypatch.setenv("ACTUAL_LIVE_TRADING", "true")
    client = ProjectXClient()
    client.access_token = "tok"
    client.account_id = "31313443"
    client.symbol_to_id_cache = {"MESH7": "CON.F.US.MES.H27"}
    monkeypatch.setattr(client, "_request_with_refresh", lambda *_a, **_k: (_ for _ in ()).throw(requests.exceptions.ReadTimeout("timeout")))
    ra = RiskAgent("31313443")
    ra.current_balance = Decimal("50000")
    ra.minimum_balance = Decimal("48000")
    ra.register_contract("MESH7", {"tickSize": 0.25, "tickValue": 1.25})
    router = TradeRouter(ra, ExecutionAgent(client), filter_manager=FilterManager({"entry_filters": {}}))
    out = router.route_trade(
        {"symbol": "MESH7", "strategy_name": "lw_vol_breakout", "side": "Buy", "quantity": 1, "sl_ticks": 40, "tp_ticks": 200},
        {"market_open": True, "news_standdown": False, "near_close": False, "active_count": 0, "max_positions": 2, "pending_order": False, "last_signal_time": 0, "cooldown_seconds": 0},
    )
    assert isinstance(out, RouterRejection)
    assert out.stage == "execution_ambiguous"
    assert "MESH7" in ra.pending_orders


def test_10_runtime_risk_override_ignores_blank_account_and_stale_env(monkeypatch, tmp_path):
    ov = tmp_path / "runtime_risk_override.json"
    monkeypatch.setenv("RUNTIME_RISK_OVERRIDE_PATH", str(ov))
    monkeypatch.setenv("MAX_DAILY_LOSS", "650")

    ov.write_text(json.dumps({"max_daily_loss": 1200, "account_id": ""}), encoding="utf-8")
    assert RiskAgent("31313443").max_daily_loss == Decimal("650")

    ov.write_text(json.dumps({"max_daily_loss": 1200, "account_id": "31313443", "env_max_daily_loss": "900"}), encoding="utf-8")
    assert RiskAgent("31313443").max_daily_loss == Decimal("650")

    ov.write_text(json.dumps({"max_daily_loss": 500, "account_id": "31313443", "env_max_daily_loss": "650"}), encoding="utf-8")
    assert RiskAgent("31313443").max_daily_loss == Decimal("500")


def test_11_place_order_ambiguity_for_522_chunked_and_invalid_json(monkeypatch):
    monkeypatch.setenv("MODE", "live")
    client = ProjectXClient()
    client.access_token = "tok"
    client.account_id = "31313443"
    client.symbol_to_id_cache = {"MESH7": "CON.F.US.MES.H27"}

    resp_522 = MagicMock(status_code=522)
    monkeypatch.setattr(client, "_request_with_refresh", lambda *_a, **_k: resp_522)
    assert client.place_order("MESH7", 1, "Buy").get("ambiguous") is True

    monkeypatch.setattr(
        client,
        "_request_with_refresh",
        lambda *_a, **_k: (_ for _ in ()).throw(requests.exceptions.ChunkedEncodingError("broken")),
    )
    assert client.place_order("MESH7", 1, "Buy").get("ambiguous") is True

    resp_bad_json = MagicMock(status_code=200)
    resp_bad_json.raise_for_status.return_value = None
    resp_bad_json.json.side_effect = ValueError("no json")
    monkeypatch.setattr(client, "_request_with_refresh", lambda *_a, **_k: resp_bad_json)
    assert client.place_order("MESH7", 1, "Buy").get("ambiguous") is True

    resp_400 = MagicMock(status_code=400)
    http_400 = requests.exceptions.HTTPError("bad request", response=resp_400)
    resp_400.raise_for_status.side_effect = http_400
    monkeypatch.setattr(client, "_request_with_refresh", lambda *_a, **_k: resp_400)
    out_400 = client.place_order("MESH7", 1, "Buy")
    assert out_400.get("ambiguous") is None


def test_12_signalr_identity_gating_and_unauthorized_hub_error(monkeypatch):
    class UnAuthorizedHubError(Exception):
        pass

    assert ProjectXClient._is_auth_error(UnAuthorizedHubError()) is True

    client = ProjectXClient()
    old_conn = object()
    new_conn = object()
    client.connection = new_conn
    client.user_connection = object()
    client.access_token = "fresh-jwt"
    client.is_connected = True
    client.session_revoked = False

    client._handle_market_data_replaced(source_conn=old_conn)
    assert client.is_connected is True
    assert client.market_data_replaced is False

    client._handle_gateway_logout("MarketHub", source_conn=old_conn)
    assert client.access_token == "fresh-jwt"
    assert client.session_revoked is False

    # start_streaming marks session_revoked on UnAuthorizedHubError
    client.is_connected = False
    client.connection = None
    fake_conn = MagicMock()
    fake_conn.start.side_effect = UnAuthorizedHubError()
    monkeypatch.setattr(client, "_ensure_token", lambda: True)
    monkeypatch.setattr(client, "setup_signalr", lambda **_k: setattr(client, "connection", fake_conn))
    assert client.start_streaming() is False
    assert client.session_revoked is True


def test_13_news_agent_2027_official_dates():
    na = NewsAgent()
    date_set = {(y, m, d, t, name) for (y, m, d, t, name) in na.fixed_events}
    assert (2027, 2, 11, "08:30", "US CPI Inflation") in date_set
    assert (2027, 3, 10, "08:30", "US CPI Inflation") in date_set
    assert (2027, 6, 9, "14:00", "FOMC Rate Decision") in date_set
    assert (2027, 6, 10, "08:30", "US CPI Inflation") in date_set
    assert (2027, 11, 17, "14:00", "FOMC Rate Decision") in date_set
    assert (2027, 12, 3, "08:30", "US Non-Farm Payrolls (NFP)") in date_set
    assert (2027, 12, 10, "08:30", "US CPI Inflation") in date_set


def test_14_backtester_eod_lwvb_rebuild_and_engine_catchup():
    # Backtester enforces EOD flatten in optimizer_fast
    bt = Backtester("MES", routing_mode="optimizer_fast")
    bt.active_trades = [{
        "symbol": "MES",
        "side": "Buy",
        "qty": 1,
        "entry": 7400.0,
        "entry_price": 7400.0,
        "sl_price": 7390.0,
        "tp_price": 7600.0,
        "sl_ticks": 40,
        "tp_ticks": 800,
        "mfe_price": 7400.0,
        "mae_price": 7400.0,
        "trail_trigger_ticks": 999,
        "trail_stop_atr_mult": 0.0,
        "strategy_name": "lw_vol_breakout",
        "entry_time": "2026-12-10T15:00:00+00:00",
        "time_open": "2026-12-10T15:00:00+00:00",
        "metadata": {},
    }]
    eod_row = {
        "timestamp": "2026-12-10T20:54:00+00:00",  # 15:54 ET
        "open": 7410.0, "high": 7411.0, "low": 7409.0, "close": 7410.5, "atr": 2.0,
    }
    bt._update_active_trades(eod_row)
    assert bt.active_trades == []

    # LWVolBreakoutStrategy._rebuild_prefix preserves _fired_day
    ts = pd.date_range("2026-12-10 14:30", periods=10, freq="1min", tz="UTC")
    df = pd.DataFrame({
        "timestamp": ts,
        "open": [7400.0] * 10,
        "high": [7401.0] * 10,
        "low": [7399.0] * 10,
        "close": [7400.5] * 10,
        "volume": [100.0] * 10,
        "price": [7400.5] * 10,
    })
    strat = LWVolBreakoutStrategy("MESH7", {"tick_size": 0.25})
    strat._fired_day = "2026-12-10"
    strat._rebuild_prefix(df, 5)
    assert strat._fired_day == "2026-12-10"

    # StrategyEngine.prepare_data detects in-place bar mutation at constant length
    eng = StrategyEngine("MESH7", 1, {"sl": 40, "tp": 100, "tick_size": 0.25, "tick_value": 1.25}, config={"strategies": []})
    d1 = eng.prepare_data(df)
    df2 = df.copy()
    df2.loc[2, "high"] = 7420.0
    d2 = eng.prepare_data(df2)
    assert d2["high"].iloc[2] == 7420.0 and d1["high"].iloc[2] == 7401.0

    # StrategyEngine.analyze catch-up unlocks discarded LWVB signal (unlike startup prime)
    eng2 = StrategyEngine(
        "MESH7",
        1,
        {"sl": 40, "tp": 100, "tick_size": 0.25, "tick_value": 1.25},
        config={"strategies": [{"name": "lw_vol_breakout", "enabled": True, "priority": 150, "params": {"enabled_symbols": ["MES"]}}]},
    )
    lw = eng2.strategies[0]
    assert isinstance(lw, LWVolBreakoutStrategy)
    lw.warmup_bars = 0
    lw._last_processed_ts = ts[0].to_pydatetime()
    eng2._last_processed_timestamp = ts[0]
    fired = []
    def fake_on_bar(idx, bars, ind):
        if idx == 1:
            from src.strategies.base import StrategySignal
            lw._fired_day = "2026-12-10"
            sig = StrategySignal("lw_vol_breakout", "Buy", 1, 20, 200, metadata={"tday": "2026-12-10"})
            fired.append(idx)
            return sig
        return None
    lw.on_bar = fake_on_bar
    eng2.analyze(df.iloc[:4].copy())
    assert fired == [1]
    assert lw._fired_day is None


def test_15_combine_rules_all_green_has_zero_daily_loss():
    res = evaluate_combine_rules(
        {
            "summary": {"total_pnl": 4000.0},
            "trades": [
                {"entry_time": "2026-12-01T15:00:00Z", "exit_time": "2026-12-01T19:00:00Z", "pnl": 1500.0, "qty": 1, "symbol": "MES"},
                {"entry_time": "2026-12-02T15:00:00Z", "exit_time": "2026-12-02T19:00:00Z", "pnl": 1300.0, "qty": 1, "symbol": "MES"},
                {"entry_time": "2026-12-03T15:00:00Z", "exit_time": "2026-12-03T19:00:00Z", "pnl": 1200.0, "qty": 1, "symbol": "MES"},
            ],
        },
        {"starting_balance": 50000, "profit_target": 3000, "max_loss_limit": 2000, "consistency_max_best_day_pct": 50, "evaluate_daily_loss": True, "daily_loss_limit": 1000},
    )
    assert res["checks"]["daily_loss_limit"]["worst_day_loss"] == 0.0
    assert res["checks"]["daily_loss_limit"]["ok"] is True
    assert res["passed"] is True


def test_16_mcp_semantic_search_security_blocks_traversal_and_secrets(tmp_path, monkeypatch):
    from scripts import ollama_mcp_server, semantic_code_search

    out = ollama_mcp_server.semantic_search_code("secret", directory="/etc")
    assert out and "error" in out[0]

    assert semantic_code_search._is_sensitive_path(Path("/repo/.env")) is True
    assert semantic_code_search._is_sensitive_path(Path("/repo/.env.prod")) is True
    assert semantic_code_search._is_sensitive_path(Path("/repo/id_rsa")) is True
    assert semantic_code_search._is_sensitive_path(Path("/repo/certs/app.key")) is True
    assert semantic_code_search._is_sensitive_path(Path("/repo/my_secret.py")) is True
    assert semantic_code_search._is_sensitive_path(Path("/repo/src/app.py")) is False

    # Verify sibling path prefix isolation in semantic_search
    db_file = tmp_path / "emb.db"
    target = tmp_path / "app"
    sibling = tmp_path / "app_other"
    target.mkdir()
    sibling.mkdir()
    (target / "a.py").write_text("def hello(): pass\n", encoding="utf-8")
    (sibling / "b.py").write_text("def hello_sibling(): pass\n", encoding="utf-8")
    monkeypatch.setattr(semantic_code_search, "CACHE_DB_PATH", db_file)
    monkeypatch.setattr(semantic_code_search, "embed_batch", lambda texts, **_k: [[1.0, 0.0] for _ in texts])

    semantic_code_search.index_directory(sibling)
    hits = semantic_code_search.semantic_search("hello", root_dir=str(target))
    assert all(Path(h["file"]).resolve().is_relative_to(target.resolve()) for h in hits)
