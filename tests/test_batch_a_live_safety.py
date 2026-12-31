from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.agents.data_agent import DataAgent
from src.agents.execution_agent import ExecutionAgent
from src.agents.news_agent import NewsAgent
from src.agents.risk_agent import RiskAgent
from src.agents.supervisor_agent import SupervisorAgent
from src.api.account_resolver import AccountResolver
from src.api.projectx_client import ProjectXClient
from src.persistence.database import DatabaseService
from src.trading.filters import CooldownFilter, MaxPositionsFilter, TradingFilterContext
from src.trading.router import TradeRouter
from src.utils.session_utils import parse_timestamp_to_utc


def test_flatten_all_emergency_serialized_no_duplicate_orders():
    """Concurrent _flatten_all_emergency calls must serialize via _flatten_lock."""
    async def _run():
        sup = SupervisorAgent.__new__(SupervisorAgent)
        sup.logger = MagicMock()
        sup.loop = asyncio.get_running_loop()
        sup._lock = asyncio.Lock()
        sup._flatten_lock = asyncio.Lock()
        sup.official_symbols = ["MESZ6"]
        sup.active_positions = {"MESZ6": [{"side": "Buy", "qty": 1, "entry": 6000.0}]}
        sup._close_in_flight = {}
        sup._close_in_flight_since = {}
        sup._recently_closed = {}
        sup._latest_broker_positions_snapshot = {}
        sup._latest_broker_positions_at = 0.0
        sup._schedule_status_write = MagicMock()

        sup.risk_agent = MagicMock()
        sup.risk_agent._lock = MagicMock()
        sup.risk_agent.open_positions = {}

        state = {"open": True}
        flatten_calls = 0

        def get_positions():
            if state["open"]:
                return [{"contractId": "CON.F.US.MES.Z26", "symbol": "MESZ6", "type": 1, "size": 1, "averagePrice": 6000.0}]
            return []

        def flatten_position(sym, qty, side):
            nonlocal flatten_calls
            flatten_calls += 1
            state["open"] = False
            return {"status": "ok", "success": True}

        sup.client = MagicMock()
        sup.client.user_is_connected = True
        sup.client.symbol_to_id_cache = {"MESZ6": "CON.F.US.MES.Z26"}
        sup.client.get_positions.side_effect = get_positions
        sup.execution_agent = MagicMock()
        sup.execution_agent.mode = "live"
        sup.execution_agent.flatten_position.side_effect = flatten_position

        await asyncio.gather(sup._flatten_all_emergency(), sup._flatten_all_emergency())
        assert flatten_calls == 1

    asyncio.run(_run())


def test_flatten_all_emergency_simulation_mode_attributes_pnl():
    async def _run():
        sup = SupervisorAgent.__new__(SupervisorAgent)
        sup.logger = MagicMock()
        sup.loop = asyncio.get_running_loop()
        sup._lock = asyncio.Lock()
        sup._flatten_lock = asyncio.Lock()
        sup.official_symbols = ["MESZ6"]
        sup.active_positions = {"MESZ6": [{"side": "Buy", "qty": 1, "entry": 6000.0, "time": 1790000000.0}]}
        sup._close_in_flight = {}
        sup._close_in_flight_since = {}
        sup._recently_closed = {}
        sup._latest_broker_positions_snapshot = {}
        sup._latest_broker_positions_at = 0.0
        sup._recent_trades = []
        sup._last_trade_won = {}
        sup._consecutive_losses = {}
        sup._chart_trade_events = []
        sup._schedule_status_write = MagicMock()
        sup.client = MagicMock()
        sup.telemetry = MagicMock()
        sup.database = None
        sup.discovery = None
        sup.experience_store = None
        sup.mega_vision = None

        sup.risk_agent = RiskAgent("SIM-1")
        sup.risk_agent.register_contract("MESZ6", {"tickSize": 0.25, "tickValue": 1.25})
        sup.risk_agent.record_position_open("MESZ6", "Buy", 1, 6000.0)

        dagent = MagicMock()
        dagent.current_bar = {"close": 6005.0}
        sup.data_agents = {"MESZ6": dagent}

        sup.execution_agent = MagicMock()
        sup.execution_agent.mode = "simulation"

        await sup._flatten_all_emergency()
        assert sup.active_positions["MESZ6"] == []
        assert len(sup._recent_trades) == 1
        assert sup._recent_trades[0]["pnl"] == 25.0  # 5 pts = 20 ticks * $1.25

    asyncio.run(_run())


def test_on_order_update_limit_entry_while_flat_does_not_cancel_brackets():
    sup = SupervisorAgent.__new__(SupervisorAgent)
    sup.logger = MagicMock()
    sup.official_symbols = ["MESZ6"]
    sup.active_positions = {}
    sup._drain_queued = {}
    sup._close_in_flight = {}
    sup._close_in_flight_since = {}
    sup._pending_fill_pnl = {}
    sup.risk_agent = MagicMock()
    sup.risk_agent.pending_orders = {"MESZ6"}
    sup.client = MagicMock()
    sup.client.symbol_to_id_cache = {"MESZ6": "CON.F.US.MES.Z26"}

    called = []
    sup._handle_position_close_update = lambda *a, **kw: called.append((a, kw))

    # Simulate SignalR Limit fill (type=1, status=2) while active_positions is empty
    sup.on_order_update({
        "contractId": "CON.F.US.MES.Z26",
        "type": 1,
        "status": 2,
        "side": 0,
        "fillVolume": 1,
        "filledPrice": 6000.0,
        "id": 999,
    })
    assert called == []
    sup.client.cancel_open_orders_for_symbol.assert_not_called()


def test_balance_zero_transient_does_not_trip_risk_halt():
    sup = SupervisorAgent.__new__(SupervisorAgent)
    sup.logger = MagicMock()
    sup.risk_agent = RiskAgent("123")
    sup.risk_agent.current_balance = Decimal("50500")
    sup.risk_agent.current_daily_pnl = Decimal("200")
    sup._session_opening_balance = Decimal("50000")
    sup._session_pnl_from_fills = 500.0

    for bad_payload in ({"balance": 0}, {"balance": None}, {"balance": float("nan")}, {"balance": -100}):
        assert sup._apply_broker_account_state(bad_payload, open_pos_count=0, source="GatewayUserAccount") is False
        assert sup.risk_agent.current_balance == Decimal("50500")
        assert sup.risk_agent.current_daily_pnl == Decimal("200")

    assert sup._apply_broker_account_state({"balance": 50600}, open_pos_count=0, source="account_poll") is True
    assert sup.risk_agent.current_balance == Decimal("50600")
    assert sup._session_pnl_from_fills == 600.0


def test_retroactive_pnl_update_replaces_placeholder_without_duplicating():
    ra = RiskAgent("123")
    ra.record_trade_result(0.0, symbol="MESZ6")
    assert ra.recent_trade_results["MESZ6"] == [0.0]

    ra.update_last_trade_result(125.0, symbol="MESZ6")
    assert ra.recent_trade_results["MESZ6"] == [125.0]
    assert ra.consecutive_losses["MESZ6"] == 0

    ra.record_trade_result(0.0, symbol="MESZ6")
    ra.update_last_trade_result(-50.0, symbol="MESZ6")
    assert ra.recent_trade_results["MESZ6"] == [125.0, -50.0]
    assert ra.consecutive_losses["MESZ6"] == 1


def test_resolve_symbol_from_payload_rejects_wrong_contract_month():
    sup = SupervisorAgent.__new__(SupervisorAgent)
    sup.official_symbols = ["MESZ6"]
    sup.client = MagicMock()
    sup.client.symbol_to_id_cache = {"MESZ6": "CON.F.US.MES.Z26"}
    sup._match_symbol_variant = lambda a, b: False

    # CON.F.US.MES.H27 must NOT match MESZ6 even though ".MES." is present
    resolved = sup._resolve_symbol_from_payload({"contractId": "CON.F.US.MES.H27"})
    assert resolved != "MESZ6"


def test_database_rollback_on_sqlite_error_and_part_join(tmp_path: Path):
    db_path = tmp_path / "test_batch_a.db"
    db = DatabaseService({"enabled": True, "backend": "sqlite", "sqlite_path": str(db_path)})
    assert db.connected

    # Test :part: join with trade_contexts & trade_key returned in list_recent_trades
    base_key = "MESZ6:101"
    db.persist_trade_context(
        trade_key=base_key,
        symbol="MESZ6",
        strategy_name="mtf_trend_scalper",
        side="Buy",
        quantity=2,
        order_id="101",
        entry_price=6000.0,
        opened_at="2026-11-20T15:00:00+00:00",
        session="NY RTH",
        strategy_params={},
        selected_signal={},
        candidates=[],
        blender_metadata={},
        route_context={},
        discovery_context={},
        account_snapshot={"account_id": "28028758"},
        chart_artifacts={},
    )
    db.persist_trade_outcome(
        trade_key=f"{base_key}:part:1795000000",
        symbol="MESZ6",
        order_id="101",
        account_id="28028758",
        session="NY RTH",
        pnl=75.0,
        close_type="partial_reduce",
        closed_at="2026-11-20T15:05:00+00:00",
        outcome={"account_id": "28028758"},
    )

    recent = db.list_recent_trades(5, account_id="28028758")
    assert len(recent) == 1
    assert recent[0]["trade_key"] == f"{base_key}:part:1795000000"
    assert recent[0]["order_id"] == "101"
    assert recent[0]["strategy"] == "mtf_trend_scalper"

    unanalyzed = db.list_closed_unanalyzed_trades(5, account_id="28028758")
    assert len(unanalyzed) == 1
    assert unanalyzed[0]["trade_key"] == f"{base_key}:part:1795000000"
    assert unanalyzed[0]["parent_trade_key"] == base_key
    assert unanalyzed[0]["outcome"]["pnl"] == 75.0

    # Analyzing the partial outcome must NOT mark the final close as already analyzed
    db.create_learning_batch("batch-1", "test", [unanalyzed[0]["trade_key"]])
    db.complete_learning_batch(
        batch_id="batch-1",
        status="completed",
        raw_output_path="",
        html_report_path="",
        json_report_path="",
        summary={},
        analyzed_trade_keys=[unanalyzed[0]["trade_key"]],
    )
    db.persist_trade_outcome(
        trade_key=base_key,
        symbol="MESZ6",
        order_id="101",
        account_id="28028758",
        session="NY RTH",
        pnl=125.0,
        close_type="takeprofit",
        closed_at="2026-11-20T15:10:00+00:00",
        outcome={"account_id": "28028758"},
    )
    remaining = db.list_closed_unanalyzed_trades(5, account_id="28028758")
    assert len(remaining) == 1
    assert remaining[0]["trade_key"] == base_key
    assert remaining[0]["outcome"]["pnl"] == 125.0

    # Test _run_sqlite_write handles sqlite3.Error + rolls back cleanly
    def failing_op(conn):
        conn.execute("INSERT INTO non_existent_table VALUES (1)")

    ok = db._run_sqlite_write("failing_op", failing_op)
    assert ok is False
    assert db._conn.in_transaction is False
    db.close()

    # Read-only or bad path in _connect sets degraded instead of raising
    with patch("sqlite3.connect", side_effect=sqlite3.OperationalError("locked")):
        bad_db = DatabaseService({"enabled": True, "backend": "sqlite", "sqlite_path": str(db_path)})
        assert bad_db.connected is False
        assert "degraded" in bad_db.reason


def test_projectx_client_place_order_side_and_order_types():
    client = ProjectXClient()
    client.account_id = 123
    client.session_token = "tok"
    client.token_expiry = 9999999999.0
    client.symbol_to_id_cache = {"MESZ6": "CON.F.US.MES.Z26"}

    captured_payloads = []

    def fake_request(fn, url, json=None, **kw):
        captured_payloads.append(json)
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json.return_value = {"success": True, "orderId": 42}
        return resp

    client._request_with_refresh = fake_request

    # String "1" must map to Sell (1), NOT Buy (0)
    res = client.place_order("MESZ6", 1, "1", "StopLimit", limit_price=6005.0, stop_price=6004.0)
    assert res["success"] is True
    assert captured_payloads[-1]["side"] == 1
    assert captured_payloads[-1]["type"] == 3
    assert captured_payloads[-1]["limitPrice"] == 6005.0
    assert captured_payloads[-1]["stopPrice"] == 6004.0

    # Unrecognized order_type and side must fail closed
    assert client.place_order("MESZ6", 1, "Buy", "BananaType")["status"] == "error"
    assert client.place_order("MESZ6", 1, "Sideways", "Market")["status"] == "error"
    assert client.place_order("MESZ6", 0, "Buy", "Market")["status"] == "error"

    # get_orders(active=False) must NOT send "active": False
    client.get_orders(active=False)
    assert "active" not in captured_payloads[-1]


def test_account_resolver_numeric_id_no_substring_fallback():
    client = MagicMock()
    client.get_accounts.return_value = {
        "accounts": [
            {"id": 9912345, "name": "50KTC-12345", "canTrade": True, "balance": 50000},
        ]
    }
    resolver = AccountResolver(client)
    with patch.dict("os.environ", {"MODE": "live"}):
        # Searching for numeric ID "12345" must NOT match name "50KTC-12345"
        assert resolver.resolve_account("12345", mode="live") is None


def test_risk_agent_set_account_id_reloads_override(tmp_path: Path):
    override_file = tmp_path / "override.json"
    override_file.write_text(json.dumps({"account_id": "28028758", "max_daily_loss": 750}), encoding="utf-8")

    with patch.dict("os.environ", {"RUNTIME_RISK_OVERRIDE_PATH": str(override_file), "MAX_DAILY_LOSS": "1000"}):
        ra = RiskAgent(None)
        assert ra.max_daily_loss == Decimal("1000")
        ra.set_account_id("28028758")
        assert ra.max_daily_loss == Decimal("750")


def test_filters_canonical_side_and_naive_cooldown():
    f = MaxPositionsFilter(enabled=True, allow_flips=True)
    ctx = TradingFilterContext(
        symbol="MESZ6",
        now_dt=datetime(2026, 11, 20, 15, 0, tzinfo=timezone.utc),
        trade_intent={"side": "long"},
        market_open=True,
        news_standdown=False,
        near_close=False,
        active_count=1,
        max_positions=1,
        pending_order=False,
        last_signal_time=0.0,
        cooldown_seconds=60,
        existing_side="Buy",
    )
    # Same direction ("long" vs "Buy") must NOT be treated as a flip
    assert f.evaluate(ctx).allowed is False

    # CooldownFilter with naive UTC datetime matches UTC last_signal_time regardless of host TZ
    cd = CooldownFilter(enabled=True)
    naive_now = datetime(2026, 11, 20, 15, 1, 0)
    utc_last = datetime(2026, 11, 20, 15, 0, 30, tzinfo=timezone.utc).timestamp()
    ctx_cd = TradingFilterContext(
        symbol="MESZ6",
        now_dt=naive_now,
        trade_intent={"side": "Buy"},
        market_open=True,
        news_standdown=False,
        near_close=False,
        active_count=0,
        max_positions=1,
        pending_order=False,
        last_signal_time=utc_last,
        cooldown_seconds=60,
    )
    assert cd.evaluate(ctx_cd).allowed is False


def test_router_and_execution_agent_limit_order_bracket_parity():
    ra = RiskAgent("123")
    ra.current_balance = Decimal("50000")
    ra.register_contract("MESZ6", {"tickSize": 0.25, "tickValue": 1.25})
    client = MagicMock()
    client.get_contract_meta.return_value = {"tickSize": 0.25, "tickValue": 1.25}
    ex = ExecutionAgent(client)
    ex.mode = "simulation"
    router = TradeRouter(ra, ex)

    # Current price is 6005.0, Limit Buy at 6000.0 with stop at 5996.0 (valid 16t stop relative to limit_price)
    intent = {
        "symbol": "MESZ6",
        "side": "Buy",
        "quantity": 1,
        "order_type": "Limit",
        "limit_price": 6000.0,
        "sl_ticks": 16,
        "tp_ticks": 32,
        "metadata": {"stop_price": 5996.0, "target_price": 6008.0},
    }
    res = router.route_trade(intent, {"current_price": 6005.0})
    assert res.accepted is True


def test_data_agent_rejects_nan_inf_and_session_utils_yyyymmdd():
    da = DataAgent("MESZ6")
    da.handle_market_data({"symbol": "MESZ6", "price": float("nan"), "volume": 10, "timestamp": "2026-11-20T15:00:00Z"})
    da.handle_market_data({"symbol": "MESZ6", "price": float("inf"), "volume": 10, "timestamp": "2026-11-20T15:00:00Z"})
    assert da.current_bar is None

    parsed = parse_timestamp_to_utc("20261129", fallback_to_now=False)
    assert parsed is not None
    assert parsed.year == 2026 and parsed.month == 11 and parsed.day == 29

    # NewsAgent DST replace safety: Spring forward day (2026-03-08) early AM vs 16:50 ET
    na = NewsAgent()
    dst_morning = datetime(2026, 3, 8, 6, 30, tzinfo=timezone.utc)  # 01:30 EST before 02:00 jump
    assert na.is_near_close(dst_morning) is False
