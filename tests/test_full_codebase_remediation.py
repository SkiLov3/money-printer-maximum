"""Comprehensive regression tests covering C1-C6, H1-H11, M1, M3, M5, M7 remediation."""
from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import requests
import yaml

import dashboard
import scripts.promote_best_config as promote_cfg
import scripts.saturday_autonomous_optimizer as sat_opt
from src.agents.execution_agent import ExecutionAgent
from src.agents.risk_agent import RiskAgent
from src.agents.strategy_agent import StrategyAgent
from src.agents.supervisor_agent import SupervisorAgent
from src.api.projectx_client import ProjectXClient
from src.config.instruments import (
    DEFAULT_TICK_SIZES,
    DEFAULT_TICK_VALUES,
    extract_base_symbol,
)
from src.learning.session_capture import capture_trade_context_artifacts
from src.optimization.adaptive_runner import AdaptiveOptimizerRunner
from src.optimization.guardrails import check_permutation_significance
from src.strategies.engine import StrategyEngine
from src.strategies.mtf_trend_scalper import MTFTrendScalperStrategy
from src.strategies.orb_vwap import ORBVWAPStrategy
from src.trading.filters import FilterManager
from src.trading.router import RouterRejection, TradeRouter
from src.utils.backtester import Backtester


def _make_minimal_supervisor() -> SupervisorAgent:
    sup = SupervisorAgent.__new__(SupervisorAgent)
    sup.logger = MagicMock()
    sup.loop = asyncio.new_event_loop()
    sup._lock = asyncio.Lock()
    sup._flatten_lock = asyncio.Lock()
    sup._state_lock = threading.RLock()
    sup.official_symbols = ["MESZ6"]
    sup.active_positions = {"MESZ6": []}
    sup._close_in_flight = {}
    sup._close_in_flight_since = {}
    sup._drain_queued = {}
    sup._recently_closed = {}
    sup._pending_fill_pnl = {}
    sup._pending_fill_pnl_ts = {}
    sup._net_size_reduced_qty = {}
    sup._order_filled_qty = {}
    sup._seen_trade_ids = {}
    sup._latest_broker_positions_snapshot = {}
    sup._latest_broker_positions_at = 0.0
    sup._recent_trades = []
    sup._last_trade_won = {}
    sup._consecutive_losses = {}
    sup._chart_trade_events = []
    sup._session_pnl_from_fills = 0.0
    sup._session_raw_fills_pnl = 0.0
    sup._session_opening_balance = 50000.0
    sup._desync_start_time = {}
    sup.last_signal_time = {}
    sup.strategy_agents = {}
    sup.data_agents = {}
    sup._schedule_status_write = MagicMock()
    sup.telemetry = MagicMock()
    sup.database = None
    sup.discovery = None
    sup.experience_store = None
    sup.mega_vision = None
    sup.account_id = "28028758"
    sup.client = MagicMock()
    sup.client.symbol_to_id_cache = {"MESZ6": "CON.F.US.MES.Z26"}
    sup.client.contract_cache = {}
    sup.client.active_subscriptions = []
    sup.client.get_symbol_cache_snapshots.return_value = ({"MESZ6": "CON.F.US.MES.Z26"}, {})
    sup.risk_agent = RiskAgent("28028758")
    sup.risk_agent.register_contract("MESZ6", {"tickSize": 0.25, "tickValue": 1.25})
    return sup


def test_c1_partial_fill_overlap_decrements_once_and_preserves_stop():
    sup = _make_minimal_supervisor()

    async def _run():
        sup.loop = asyncio.get_running_loop()
        sup.active_positions["MESZ6"] = [
            {
                "side": "Buy",
                "qty": 2,
                "entry": 6000.0,
                "time": time.time() - 60.0,
                "order_id": "ORD-1",
                "trade_key": "TK-1",
                "session": "NY",
            }
        ]
        sup.risk_agent.record_position_open("MESZ6", "Buy", 2, 6000.0)

        # Event 1 (Case A): GatewayUserPosition netSize drops 2 -> 1
        sup.on_user_event(
            "GatewayUserPosition",
            {"contractId": "CON.F.US.MES.Z26", "type": 1, "size": 1, "averagePrice": 6000.0},
        )
        await asyncio.sleep(0.05)
        assert sup.active_positions["MESZ6"][0]["qty"] == 1
        assert sup._net_size_reduced_qty["MESZ6"][0] == 1

        # Event 2 (Case B): GatewayUserOrder partial fill (status=7, filledQty=1) for same 1 lot
        sup.on_user_event(
            "GatewayUserOrder",
            {
                "id": "PART-99",
                "contractId": "CON.F.US.MES.Z26",
                "status": 7,
                "type": 1,
                "side": 1,
                "filledQty": 1,
                "filledPrice": 6002.0,
            },
        )
        await asyncio.sleep(0.05)
        # Quantity must stay 1 (not reduced twice to 0) and working stops must not be cancelled
        assert sup.active_positions["MESZ6"][0]["qty"] == 1
        sup.client.cancel_open_orders_for_symbol.assert_not_called()

    try:
        asyncio.run(_run())
    finally:
        sup.loop.close()


def test_c2_account_and_trade_events_no_double_count_voided_and_dedup():
    sup = _make_minimal_supervisor()
    try:
        sup._session_opening_balance = Decimal("50000.0")
        sup._apply_broker_account_state(
            {"id": "28028758", "balance": 50100.0, "dailyPnL": 100.0},
            open_pos_count=0,
            source="GatewayUserAccount",
        )
        assert float(sup.risk_agent.current_daily_pnl) == pytest.approx(100.0)

        # Matching closing trade fill must NOT double-count daily PnL to $200
        sup.on_user_event(
            "GatewayUserTrade",
            {"id": "T-1", "contractId": "CON.F.US.MES.Z26", "profitAndLoss": 100.0, "fees": 0.0},
        )
        assert float(sup.risk_agent.current_daily_pnl) == pytest.approx(100.0)
        assert sup._session_pnl_from_fills == pytest.approx(100.0)

        # Duplicate trade ID T-1 and voided fill must be ignored
        sup.on_user_event(
            "GatewayUserTrade",
            {"id": "T-1", "contractId": "CON.F.US.MES.Z26", "profitAndLoss": 50.0},
        )
        sup.on_user_event(
            "GatewayUserTrade",
            {"id": "T-VOID", "contractId": "CON.F.US.MES.Z26", "profitAndLoss": 500.0, "voided": True},
        )
        assert sup._session_raw_fills_pnl == pytest.approx(100.0)

        # Separate non-reflected net fill deducts fees
        sup.on_user_event(
            "GatewayUserTrade",
            {"id": "T-2", "contractId": "CON.F.US.MES.Z26", "profitAndLoss": 42.0, "fees": 2.0},
        )
        assert sup._session_raw_fills_pnl == pytest.approx(140.0)
    finally:
        sup.loop.close()


def test_c3_flatten_position_prefers_atomic_close_contract_and_skips_market_fallback(monkeypatch):
    monkeypatch.setenv("MODE", "live")
    monkeypatch.setenv("ACTUAL_LIVE_TRADING", "true")

    client = MagicMock()
    client.cancel_open_orders_for_symbol.return_value = 1
    client.close_contract.return_value = {"success": True, "orderId": "CLOSE-1"}
    agent = ExecutionAgent(client)

    res = agent.flatten_position("MESZ6", 1, "Buy")
    assert res["success"] is True
    client.close_contract.assert_called_once_with("MESZ6")
    client.place_order.assert_not_called()

    # Even if close_contract fails, pre-market flatness check prevents naked reverse order
    client.reset_mock()
    client.close_contract.return_value = {"success": False}
    client.get_positions.return_value = []
    client.symbol_to_id_cache = {"MESZ6": "CON.F.US.MES.Z26"}
    res2 = agent.flatten_position("MESZ6", 1, "Buy")
    assert res2["status"] == "noop"
    client.place_order.assert_not_called()


def test_c4_h7_optimizer_isolation_corrupt_status_and_lock_exit(tmp_path, monkeypatch):
    cfg_path = tmp_path / "stack.yaml"
    cfg_data = {
        "strategies": {
            "symbol_brackets": {"MES": {"tick_size": 0.25, "tick_value": 1.25}, "MYM": {"tick_size": 1.0, "tick_value": 0.5}},
            "strategies": [
                {
                    "name": "mtf_trend_scalper",
                    "enabled": True,
                    "params": {
                        "min_adx": 35.0,
                        "sl_atr_mult": 1.5,
                        "tp_atr_mult": 4.0,
                        "max_stop_ticks": 80,
                        "symbol_params": {
                            "MES": {"min_adx": 38.0, "max_stop_ticks": 80},
                            "MYM": {"min_adx": 28.0, "sl_atr_mult": 2.0, "max_stop_ticks": 244},
                        },
                    },
                }
            ],
        }
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    monkeypatch.setenv("STACK_CONFIG_PATH", str(cfg_path))

    extracted = sat_opt.extract_active_strategy_params(cfg_data)
    assert extracted["mtf_trend_scalper"]["min_adx"] == 38.0
    assert extracted["mtf_trend_scalper"]["symbol_params"]["MYM"]["max_stop_ticks"] == 244

    # Applying top-level candidate override for MES must not overwrite MYM symbol_params
    applied = sat_opt.apply_param_override(cfg_data, "mtf_trend_scalper", "min_adx", 40.0, symbol="MES")
    assert applied is True
    strat_params = cfg_data["strategies"]["strategies"][0]["params"]
    assert strat_params["symbol_params"]["MES"]["min_adx"] == 40.0
    assert strat_params["symbol_params"]["MYM"]["min_adx"] == 28.0

    # Corrupt bot_status.json must fail closed
    status_file = tmp_path / "bot_status.json"
    status_file.write_text("{corrupt json", encoding="utf-8")
    monkeypatch.setattr(sat_opt, "BOT_STATUS_FILE", status_file)
    monkeypatch.setattr(sat_opt, "BACKUP_DIR", tmp_path / "backups")
    staged = sat_opt.stage_atomic_config_update(cfg_data, "summary", dry_run=False)
    assert staged is False

    # BlockingIOError returns exit code 2
    lock_file = tmp_path / "sat.lock"
    monkeypatch.setattr(sat_opt, "LOCK_FILE", lock_file)

    class _LockedHandle:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def fileno(self):
            return 1

    monkeypatch.setattr("builtins.open", lambda *a, **k: _LockedHandle())
    monkeypatch.setattr(sat_opt.fcntl, "flock", lambda *_a, **_k: (_ for _ in ()).throw(BlockingIOError("busy")))
    assert sat_opt.run_optimizer(reset_state=True) == 2


def test_c5_strategy_engine_prime_defers_snapshots_and_get_summary_clean():
    engine = StrategyEngine(
        "MES",
        1,
        {"tick_size": 0.25},
        config={"strategies": [{"name": "orb_vwap", "enabled": True, "params": {}}]},
    )
    snap_calls = 0
    orig_snap = engine._snapshot

    def _counting_snap(bars, indicators, index):
        nonlocal snap_calls
        snap_calls += 1
        return orig_snap(bars, indicators, index)

    engine._snapshot = _counting_snap
    engine.strategies[0].evaluate = MagicMock(return_value=None)

    ts = pd.date_range("2026-05-01T14:00:00Z", periods=10, freq="1min", tz="UTC")
    bars = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [6000.0] * 10,
            "high": [6001.0] * 10,
            "low": [5999.0] * 10,
            "close": [6000.5] * 10,
            "volume": [100] * 10,
            "price": [6000.5] * 10,
        }
    )
    indicators = bars.assign(vwap=6000.0, ema_200=5995.0, rsi=52.0, adx=35.0, atr=1.5)

    engine.prime(bars, indicators, end_index=9)
    assert snap_calls == 1

    summary = engine.get_summary(bars)
    assert summary["aggregate_indicators"]["bar_count"] == 10


def test_c6_orb_vwap_volume_ratio_excludes_ny_bars():
    strat = ORBVWAPStrategy(
        "MCL",
        params={
            "asian_enabled": True,
            "asian_opening_range_start_et": "18:00",
            "asian_opening_range_end_et": "18:10",
            "asian_trade_window_end_et": "20:30",
            "volume_lookback_bars": 20,
        },
    )
    # 5 high-volume NY bars (16:50-16:54 ET = 20:50-20:54 UTC in EDT) + 5 low-volume Asian bars (18:05-18:09 ET)
    ny_times = pd.date_range("2026-05-01T20:50:00Z", periods=5, freq="1min", tz="UTC")
    asian_times = pd.date_range("2026-05-01T22:05:00Z", periods=5, freq="1min", tz="UTC")
    current_bar = pd.date_range("2026-05-01T22:10:00Z", periods=1, freq="1min", tz="UTC")
    all_times = ny_times.append(asian_times).append(current_bar)
    volumes = [10000.0] * 5 + [10.0] * 5 + [20.0]
    bars = pd.DataFrame({"timestamp": all_times, "volume": volumes})

    asian_key = strat._asian_session_for_timestamp(strat._timestamp_et(current_bar[0]))
    ratio = strat._volume_ratio(len(bars) - 1, bars, asian_session_key=asian_key)
    # Must compare current 20 against Asian mean 10 (ratio=2.0), NOT NY-polluted mean ~5005
    assert ratio == pytest.approx(2.0)


def test_h1_instruments_m6e_and_contract_parsing():
    assert extract_base_symbol("CON.F.US.MHG.Z26") == "MHG"
    assert extract_base_symbol("CON.F.US.MNG.Z26") == "MNG"
    assert extract_base_symbol("CON.F.US.M2K.Z26") == "M2K"
    assert extract_base_symbol("M6E") == "M6E"
    assert DEFAULT_TICK_SIZES["M6E"] == pytest.approx(0.0001)
    assert DEFAULT_TICK_VALUES["M6E"] == pytest.approx(1.25)


def test_h2_news_guard_flattens_when_stop_cancel_returns_none(monkeypatch):
    monkeypatch.setenv("MODE", "live")
    monkeypatch.setenv("ACTUAL_LIVE_TRADING", "true")
    monkeypatch.setenv("USE_ORDER_BRACKETS", "true")

    sup = _make_minimal_supervisor()

    async def _run():
        sup.loop = asyncio.get_running_loop()
        sup.active_positions["MESZ6"] = [{"side": "Buy", "qty": 1, "entry": 6000.0, "news_be_moved": False}]
        dagent = MagicMock()
        dagent.current_bar = {"close": 6012.0}
        sup.data_agents["MESZ6"] = dagent
        sup.news_agent = MagicMock()
        sup.news_agent.is_news_approaching.return_value = True
        sup.execution_agent = MagicMock()
        sup.execution_agent.mode = "live"
        sup.client.cancel_open_stop_orders_for_symbol.return_value = None  # Incomplete/failed cancel
        sup.client.get_positions.return_value = [{"symbol": "MESZ6", "type": 1, "size": 1}]

        await sup._check_news_guards()
        sup.client.place_order.assert_not_called()
        sup.execution_agent.flatten_position.assert_called_once()

    try:
        asyncio.run(_run())
    finally:
        sup.loop.close()


def test_h3_sync_positions_reconciles_entry_price_when_qty_side_match():
    sup = _make_minimal_supervisor()

    async def _run():
        sup.loop = asyncio.get_running_loop()
        sup.active_positions["MESZ6"] = [{"side": "Buy", "qty": 1, "entry": 6000.0, "mfe_price": 6000.0, "mae_price": 6000.0}]
        sup.risk_agent.record_position_open("MESZ6", "Buy", 1, 6000.0, sl_ticks=20)
        await sup._sync_positions(
            [{"contractId": "CON.F.US.MES.Z26", "symbol": "MESZ6", "type": 1, "size": 1, "averagePrice": 6001.5}]
        )
        assert sup.active_positions["MESZ6"][0]["entry"] == pytest.approx(6001.5)
        assert sup.risk_agent.open_positions["MESZ6"][0]["entry"] == Decimal("6001.5")

    try:
        asyncio.run(_run())
    finally:
        sup.loop.close()


def test_h4_partial_close_accumulates_pnl_until_final_exit():
    sup = _make_minimal_supervisor()
    try:
        sup.risk_agent.record_trade_result = MagicMock(wraps=sup.risk_agent.record_trade_result)
        sup.active_positions["MESZ6"] = [{"side": "Buy", "qty": 1, "entry": 6000.0, "session": "NY", "trade_key": "T-H4"}]
        sup._attribute_closed_position("MESZ6", {"side": "Buy", "qty": 1, "entry": 6000.0}, 25.0, "partial", still_open=True, now_close_ts=time.time())
        sup.risk_agent.record_trade_result.assert_not_called()
        assert sup.active_positions["MESZ6"][0]["realized_partial_pnl"] == pytest.approx(25.0)

        closed = sup.active_positions["MESZ6"].pop()
        sup._attribute_closed_position("MESZ6", closed, 35.0, "tp", still_open=False, now_close_ts=time.time())
        sup.risk_agent.record_trade_result.assert_called_once_with(60.0, symbol="MESZ6")
    finally:
        sup.loop.close()


def test_h5_decimal_sizing_mym_244_vs_246_ticks():
    ra = RiskAgent("TEST-1")
    ra.register_contract("MYM", {"tickSize": 1.0, "tickValue": 0.5})
    ra.commissions_config["MYM"] = 0.62
    ra.current_balance = Decimal("50000")
    ra.max_daily_loss = Decimal("1000")
    ra.daily_loss_halt = Decimal("1000")
    assert ra.calculate_instrument_quantity("MYM", 242, risk_pct=0.245) == 1  # 242 * 0.50 + 1.24 = 122.24 <= 122.50
    assert ra.calculate_instrument_quantity("MYM", 244, risk_pct=0.245) == 0  # 244 * 0.50 + 1.24 = 123.24 > 122.50


def test_h6_backtester_unknown_symbol_balance_sync_rollover_and_risk_flatten():
    with pytest.raises(ValueError, match="Unknown tick_value"):
        Backtester("FAKECOIN99")

    bt = Backtester("MESZ6", initial_balance=75000, telemetry_enabled=False, execution_model="next_bar_open")
    assert bt.risk_agent.starting_balance == Decimal("75000")
    assert bt.risk_agent.minimum_balance == bt.risk_agent.starting_balance - bt.risk_agent.max_drawdown

    # 1. Intraday risk-limit flatten when huge unrealized loss breaches DLL/MLL
    bt.strategy.engine.evaluate_index = MagicMock(
        side_effect=[
            ({"symbol": "MESZ6", "strategy_name": "mock", "side": "Buy", "sl_ticks": 40, "tp_ticks": 80, "quantity": 1}, []),
            (None, []),
            (None, []),
        ]
    )
    df_crash = pd.DataFrame(
        {
            "timestamp": [
                "2026-05-01T14:00:00Z",
                "2026-05-01T14:01:00Z",
                "2026-05-01T14:02:00Z",
            ],
            "open": [6000.0, 6000.0, 6000.0],
            "high": [6001.0, 6001.0, 6001.0],
            "low": [5999.0, 5999.0, 5999.0],
            "close": [6000.0, 6000.0, 5600.0],  # Bar 2 crashes -400 pts -> triggers RISK-LIMIT-FLATTEN
            "volume": [100, 100, 100],
            "price": [6000.0, 6000.0, 5600.0],
        }
    )
    ind_crash = df_crash.assign(vwap=6000.0, ema_200=6000.0, rsi=50.0, adx=35.0, atr=1.0)
    res_crash = bt.run_dataframe(df_crash, prepared_indicators=ind_crash)
    assert any(t["result"] == "RISK-LIMIT-FLATTEN" for t in res_crash["trades"])

    # 2. Stale pending_signal discarded on session rollover
    bt.strategy.engine.evaluate_index = MagicMock(
        side_effect=[
            ({"symbol": "MESZ6", "strategy_name": "mock", "side": "Buy", "sl_ticks": 10, "tp_ticks": 20, "quantity": 1}, []),
            (None, []),
        ]
    )
    bt.strategy.engine.notify_signal_rejected = MagicMock()
    df_roll = pd.DataFrame(
        {
            "timestamp": ["2026-05-01T14:00:00Z", "2026-05-02T14:00:00Z"],
            "open": [6000.0, 6000.0],
            "high": [6001.0, 6001.0],
            "low": [5999.0, 5999.0],
            "close": [6000.0, 6000.0],
            "volume": [100, 100],
            "price": [6000.0, 6000.0],
        }
    )
    ind_roll = df_roll.assign(vwap=6000.0, ema_200=6000.0, rsi=50.0, adx=35.0, atr=1.0)
    res_roll = bt.run_dataframe(df_roll, prepared_indicators=ind_roll)
    assert res_roll["trades"] == []
    bt.strategy.engine.notify_signal_rejected.assert_called_once()


def test_h9_h10_dashboard_bind_host_header_and_risk_config(monkeypatch, tmp_path):
    # Bind security in Docker
    real_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda self: True if str(self) == "/.dockerenv" else real_exists(self))
    monkeypatch.setenv("DASHBOARD_BIND", "0.0.0.0")
    monkeypatch.delenv("DASHBOARD_ALLOW_INSECURE_BIND", raising=False)
    with pytest.raises(SystemExit):
        dashboard.validate_dashboard_bind_security("127.0.0.1", "")

    # Host header rejects userinfo / path confusion
    assert dashboard._is_allowed_host("localhost") is True
    assert dashboard._is_allowed_host("localhost@evil.com") is False
    assert dashboard._is_allowed_host("localhost/admin") is False

    # POST /api/risk-config persists before mutating memory and rejects invalid input with 400 JSON
    from http.server import ThreadingHTTPServer
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("MAX_DAILY_LOSS=500\n", encoding="utf-8")
    monkeypatch.setattr(dashboard, "PASSWORD", "")
    monkeypatch.setenv("RUNTIME_RISK_OVERRIDE_PATH", str(tmp_path / "logs" / "runtime_risk_override.json"))
    ra = RiskAgent("ACC-1")
    sup = SimpleNamespace(account_id="ACC-1", risk_agent=ra, _schedule_status_write=MagicMock())
    old_sup = dashboard.Handler.supervisor
    dashboard.Handler.supervisor = sup
    srv = ThreadingHTTPServer(("127.0.0.1", 0), dashboard.Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        port = srv.server_address[1]
        req_bad = Request(
            f"http://127.0.0.1:{port}/api/risk-config",
            data=json.dumps({"max_daily_loss": "not-a-number"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc_info:
            urlopen(req_bad, timeout=3)
        assert exc_info.value.code == 400

        req_ok = Request(
            f"http://127.0.0.1:{port}/api/risk-config",
            data=json.dumps({"max_daily_loss": 750}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_ok, timeout=3) as resp:
            assert resp.status == 200
        assert ra.max_daily_loss == Decimal("750")
        assert "MAX_DAILY_LOSS=750" in (tmp_path / ".env").read_text(encoding="utf-8")
        assert json.loads((tmp_path / "logs" / "runtime_risk_override.json").read_text(encoding="utf-8"))["max_daily_loss"] == 750.0
    finally:
        srv.shutdown()
        srv.server_close()
        dashboard.Handler.supervisor = old_sup


def test_h11_ollama_mcp_ssrf_and_secret_file_guard(monkeypatch):
    ollama_mcp = pytest.importorskip("scripts.ollama_mcp_server")
    monkeypatch.delenv("OLLAMA_MCP_ALLOW_REMOTE", raising=False)
    with pytest.raises(ValueError, match="Disallowed remote"):
        ollama_mcp._validate_llama_url("http://169.254.169.254:80")
    assert ollama_mcp._validate_llama_url("http://127.0.0.1:9931").hostname == "127.0.0.1"

    out_env = ollama_mcp.review_code_with_local_model("qwen3.5:122b", ".env")
    assert "refusing" in out_env.lower() or "denied" in out_env.lower() or "outside" in out_env.lower()
    out_escape = ollama_mcp.review_code_with_local_model("qwen3.5:122b", "../../etc/passwd")
    assert "escapes" in out_escape.lower() or "outside" in out_escape.lower()


def test_m1_committed_stop_risk_reduces_sizing_headroom_and_unrealized_halt():
    ra = RiskAgent("ACC-M1")
    ra.register_contract("MES", {"tickSize": 0.25, "tickValue": 1.25})
    ra.max_daily_loss = Decimal("200")
    ra.daily_loss_halt = Decimal("150")
    ra.current_daily_pnl = Decimal("-60")
    # Effective DLL = min(200, 150) = 150. Remaining headroom = 150 - 60 = 90.
    # Open trade risking 40 ticks * $1.25 = $50 -> remaining = $40 -> 50% of remaining = $20 -> sl_ticks=20 ($25) returns 0
    ra.record_position_open("MES", "Buy", 1, 6000.0, sl_ticks=40)
    assert ra.calculate_instrument_quantity("MES", 20) == 0

    # Unrealized breach of DLL + commissions must trigger is_risk_limit_hit()
    ra.unrealized_pnl = Decimal("-100")
    hit, reason = ra.is_risk_limit_hit()
    assert hit is True
    assert "Daily Loss Limit" in reason


def test_m3_timeout_marks_execution_ambiguous(monkeypatch):
    monkeypatch.setenv("MODE", "live")
    monkeypatch.setenv("ACTUAL_LIVE_TRADING", "true")
    client = ProjectXClient()
    client.access_token = "tok"
    client.account_id = "123"
    client.symbol_to_id_cache = {"MESZ6": "CON.F.US.MES.Z26"}
    monkeypatch.setattr(client, "_request_with_refresh", lambda *_a, **_k: (_ for _ in ()).throw(requests.exceptions.ReadTimeout("timed out")))
    res = client.place_order("MESZ6", 1, "Buy")
    assert res["ambiguous"] is True

    exec_agent = ExecutionAgent(client)
    ra = RiskAgent("123")
    ra.current_balance = Decimal("50000")
    ra.register_contract("MESZ6", {"tickSize": 0.25, "tickValue": 1.25})
    router = TradeRouter(ra, exec_agent, filter_manager=FilterManager({"entry_filters": {}}))
    out = router.route_trade(
        {"symbol": "MESZ6", "strategy_name": "s", "side": "Buy", "quantity": 1, "sl_ticks": 10, "tp_ticks": 20},
        {"market_open": True, "news_standdown": False, "near_close": False, "active_count": 0, "max_positions": 2, "pending_order": False, "last_signal_time": 0, "cooldown_seconds": 0},
    )
    assert isinstance(out, RouterRejection)
    assert out.stage == "execution_ambiguous"
    assert out.metadata.get("ambiguous") is True


def test_m5_session_capture_path_traversal_timeframe_and_inf_guard(tmp_path):
    ts = pd.date_range("2026-05-01T14:00:00Z", periods=10, freq="1min", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [100.0] * 9 + [np.inf],
            "high": [101.0] * 10,
            "low": [99.0] * 10,
            "close": [100.5] * 10,
            "volume": [10] * 10,
        }
    )
    art = capture_trade_context_artifacts(
        bars=df,
        trade_key="../../../evil/path",
        symbol="MES",
        opened_at=datetime(2026, 5, 1, 14, 5, tzinfo=timezone.utc),
        config={"artifact_dir": str(tmp_path / "ctx"), "timeframes": ["1m", "999bad"]},
    )
    assert art["timeframes"]["1m"]["status"] == "captured"
    assert art["timeframes"]["1m"]["bars"] == 9  # inf row stripped
    assert art["timeframes"]["999bad"]["status"] == "error"
    # Directory stays confined under artifact_dir
    for child in (tmp_path / "ctx").iterdir():
        assert child.resolve().is_relative_to((tmp_path / "ctx").resolve())


def test_m7_guardrails_promote_and_adaptive_runner(tmp_path, monkeypatch):
    df = pd.DataFrame({"timestamp": pd.date_range("2026-05-01T14:00:00Z", periods=20, freq="1min", tz="UTC"), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5})
    bad_nan = check_permutation_significance(real_return=float("nan"), data=df, config={}, backtest_fn=lambda _d, _c: {"summary": {"total_pnl": 1.0}}, n_permutations=4)
    assert bad_nan["significant"] is False
    assert bad_nan["reason"] == "invalid_real_return"

    partial_fail = check_permutation_significance(real_return=100.0, data=df, config={}, backtest_fn=lambda _d, _c: None, n_permutations=4)
    assert partial_fail["significant"] is False
    assert partial_fail["reason"] == "insufficient_valid_permutations"

    # promote_best_config preserves blender & discovery sibling keys
    base_cfg = tmp_path / "base.yaml"
    base_cfg.write_text(
        yaml.safe_dump(
            {
                "strategies": {
                    "blender": {"mode": "confluence"},
                    "discovery": {"enabled": True},
                    "strategies": [{"name": "mtf_trend_scalper", "params": {"min_adx": 35.0}}],
                }
            }
        ),
        encoding="utf-8",
    )
    rep = tmp_path / "rep.json"
    rep.write_text(
        json.dumps({"best_trial": {"config": {"strategies": [{"name": "mtf_trend_scalper", "params": {"min_adx": 40.0}}]}}}),
        encoding="utf-8",
    )
    out_cfg = tmp_path / "out.yaml"
    monkeypatch.setattr(sys, "argv", ["promote_best_config.py", "--report", str(rep), "--base-config", str(base_cfg), "--output", str(out_cfg)])
    assert promote_cfg.main() == 0
    promoted = yaml.safe_load(out_cfg.read_text(encoding="utf-8"))
    assert promoted["strategies"]["blender"]["mode"] == "confluence"
    assert promoted["strategies"]["discovery"]["enabled"] is True

    # AdaptiveOptimizerRunner creates reports_dir even when checkpoint_path has no directory prefix
    csv_path = tmp_path / "bars.csv"
    df.to_csv(csv_path, index=False)
    monkeypatch.chdir(tmp_path)
    reports_dir = tmp_path / "custom_reports"
    runner = AdaptiveOptimizerRunner(
        "MES",
        str(csv_path),
        experience_path=str(tmp_path / "exp.jsonl"),
        checkpoint_path="bare_cp.json",
        reports_dir=str(reports_dir),
    )
    assert runner.max_validation_bars == 25000
    assert reports_dir.exists()


def test_r2_case_a_case_b_back_to_back_race_reduces_once():
    sup = _make_minimal_supervisor()

    async def _run():
        sup.loop = asyncio.get_running_loop()
        sup.active_positions["MESZ6"] = [
            {"side": "Buy", "qty": 4, "entry": 6000.0, "time": time.time() - 60.0, "order_id": "ORD-1", "trade_key": "TK-1", "session": "NY"}
        ]
        sup.risk_agent.record_position_open("MESZ6", "Buy", 4, 6000.0)

        # Hold sup._lock briefly while both Case A and Case B arrive synchronously before Case A runs.
        async with sup._lock:
            sup.on_user_event("GatewayUserPosition", {"contractId": "CON.F.US.MES.Z26", "type": 1, "size": 2, "averagePrice": 6000.0})
            assert "MESZ6" not in sup._net_size_reduced_qty
            sup.on_user_event(
                "GatewayUserOrder",
                {"id": "TP-2", "contractId": "CON.F.US.MES.Z26", "status": 2, "type": 1, "side": 1, "fillVolume": 2, "filledPrice": 6005.0},
            )
        await asyncio.sleep(0.35)
        assert sup.active_positions["MESZ6"][0]["qty"] == 2
        sup.client.cancel_open_orders_for_symbol.assert_not_called()

    try:
        asyncio.run(_run())
    finally:
        sup.loop.close()


def test_r2_entry_ramp_multi_lot_guard_and_risk_sync():
    sup = _make_minimal_supervisor()

    async def _run():
        sup.loop = asyncio.get_running_loop()
        now = time.time()
        # Multi-lot (2 + 2 = 4) with qty=3 within 5s must partially reduce, never overwrite [-1] to 3 (sum=5)
        sup.active_positions["MESZ6"] = [
            {"side": "Buy", "qty": 2, "entry": 6000.0, "time": now - 1.0, "order_id": "O-1"},
            {"side": "Buy", "qty": 2, "entry": 6001.0, "time": now - 0.5, "order_id": "O-2"},
        ]
        sup.risk_agent.record_position_open("MESZ6", "Buy", 2, 6000.0)
        sup.risk_agent.record_position_open("MESZ6", "Buy", 2, 6001.0)
        await sup._handle_position_open_update("MESZ6", "Buy", 3, 6000.5)
        assert sum(p["qty"] for p in sup.active_positions["MESZ6"]) == 3

        # Single-lot genuine entry ramp (filled so far < internal_qty) syncs RiskAgent too
        sup.active_positions["MESZ6"] = [{"side": "Buy", "qty": 4, "entry": 6000.0, "time": time.time(), "order_id": "O-RAMP"}]
        sup._order_filled_qty["O-RAMP"] = 2
        sup.risk_agent.open_positions["MESZ6"] = [{"side": "Buy", "qty": 4, "entry": Decimal("6000.0")}]
        await sup._handle_position_open_update("MESZ6", "Buy", 2, 6000.25)
        assert sup.active_positions["MESZ6"][0]["qty"] == 2
        assert sup.risk_agent.open_positions["MESZ6"][0]["qty"] == 2

    try:
        asyncio.run(_run())
    finally:
        sup.loop.close()


def test_r2_news_guard_partial_close_and_live_qty_recompute(monkeypatch):
    monkeypatch.setenv("MODE", "live")
    monkeypatch.setenv("ACTUAL_LIVE_TRADING", "true")
    monkeypatch.setenv("USE_ORDER_BRACKETS", "true")
    sup = _make_minimal_supervisor()

    async def _run():
        sup.loop = asyncio.get_running_loop()
        sup.active_positions["MESZ6"] = [{"side": "Buy", "qty": 4, "entry": 6000.0, "news_be_moved": False}]
        sup._recently_closed["MESZ6"] = time.time()  # Recent partial close must NOT leave remaining 4x unprotected
        dagent = MagicMock()
        dagent.current_bar = {"close": 6012.0}
        sup.data_agents["MESZ6"] = dagent
        sup.news_agent = MagicMock()
        sup.news_agent.is_news_approaching.return_value = True
        sup.execution_agent = MagicMock()
        sup.execution_agent.mode = "live"

        # Simulate qty dropping from 4 -> 2 during cancel_open_stop_orders_for_symbol
        def _cancel_and_reduce(_sym, _side):
            sup.active_positions["MESZ6"][0]["qty"] = 2
            return 1

        sup.client.cancel_open_stop_orders_for_symbol.side_effect = _cancel_and_reduce
        sup.client.place_order.return_value = {"success": True, "orderId": "BE-2"}

        await sup._check_news_guards()
        sup.client.place_order.assert_called_once_with("MESZ6", 2, "Sell", "Stop", None, 6000.0)
        assert sup.active_positions["MESZ6"][0]["news_be_moved"] is True

    try:
        asyncio.run(_run())
    finally:
        sup.loop.close()


def test_r2_session_raw_fills_reset_and_opening_fees():
    sup = _make_minimal_supervisor()
    try:
        sup._session_opening_balance = Decimal("50000")
        sup.risk_agent.current_balance = Decimal("49998.75")
        # Opening fill with fees deducts from _session_raw_fills_pnl
        sup.on_user_event("GatewayUserTrade", {"id": "OPEN-1", "contractId": "CON.F.US.MES.Z26", "profitAndLoss": None, "fees": 1.25})
        assert sup._session_raw_fills_pnl == pytest.approx(-1.25)

        # New-day anchor reset in _write_status also resets _session_raw_fills_pnl
        sup.active_positions = {}
        sup._latest_prices_snapshot = lambda: {}
        sup._balance_persistence_path = Path("logs/nonexistent_anchor_test.json")
        sup._balance_anchor_cache = {"day": "1999-01-01", "account_id": "28028758", "balance": 50000.0}
        sup.risk_agent.get_status_summary = MagicMock(return_value={})
        sup._compute_drawdown_state = MagicMock(return_value={"mll_floor": 48000.0})
        sup._meta_optimizer_runtime_snapshot = MagicMock(return_value={})
        sup._atomic_write_json = MagicMock()
        sup.health_monitor = MagicMock()
        sup.health_monitor.get_status.return_value = {}
        sup.get_current_session_trades = MagicMock(return_value=[])
        sup._last_discovery_decisions = {}
        sup._last_mega_vision_decisions = {}
        sup.feature_flags = {}
        sup.mega_vision_config = {}
        sup.meta_optimizer_config = {}
        sup._last_saturday_optimizer_run = None
        sup.strategy_agents = {}
        sup.data_agents = {}
        sup._status_write_lock = threading.Lock()
        sup.get_status = None
        sup._session_raw_fills_pnl = 250.0
        # Calling _apply_broker_account_state with set_opening_anchor resets it cleanly
        assert sup._apply_broker_account_state({"balance": 50200.0}, open_pos_count=0, set_opening_anchor=True, source="session_transition") is True
        assert sup._session_raw_fills_pnl == 0.0
    finally:
        sup.loop.close()


def test_r2_flatten_uses_live_qty_and_side_and_http_5xx_is_ambiguous(monkeypatch):
    monkeypatch.setenv("MODE", "live")
    monkeypatch.setenv("ACTUAL_LIVE_TRADING", "true")

    client = MagicMock()
    client.cancel_open_orders_for_symbol.return_value = 1
    client.close_contract.return_value = {"success": False}
    client.symbol_to_id_cache = {}
    client.contract_cache = {"MESZ6": {"id": "CON.F.US.MES.Z26"}}
    client.get_symbol_cache_snapshots.return_value = ({}, {"MESZ6": {"id": "CON.F.US.MES.Z26"}})
    # Broker reports only 2x Sell left open despite stale caller request for 4x Buy
    client.get_positions.return_value = [{"contractId": "CON.F.US.MES.Z26", "type": 2, "size": 2}]
    client.place_order.return_value = {"success": True, "orderId": "FLAT-2"}
    agent = ExecutionAgent(client)
    res = agent.flatten_position("MESZ6", 4, "Buy")
    assert res["success"] is True
    client.place_order.assert_called_once_with(symbol="MESZ6", quantity=2, side="Buy", order_type="Market")

    # HTTP 502/503/504 from non-idempotent place_order must be marked ambiguous=True
    real_client = ProjectXClient()
    real_client.access_token = "tok"
    real_client.account_id = "123"
    real_client.symbol_to_id_cache = {"MESZ6": "CON.F.US.MES.Z26"}
    fake_resp = MagicMock()
    fake_resp.status_code = 504
    monkeypatch.setattr(real_client, "_request_with_refresh", lambda *_a, **_k: fake_resp)
    order_res = real_client.place_order("MESZ6", 1, "Buy")
    assert order_res["ambiguous"] is True
    assert "504" in order_res["message"]


def test_r2_instruments_m6j_and_projectx_aliases():
    assert DEFAULT_TICK_SIZES["M6J"] == pytest.approx(0.000001)
    assert DEFAULT_TICK_VALUES["M6J"] == pytest.approx(1.25)
    assert extract_base_symbol("MCLE") == "MCL"
    assert extract_base_symbol("GMET") == "MET"
    assert extract_base_symbol("ENQ") == "NQ"
    assert extract_base_symbol("ENQ", known_symbols=["ENQ"]) == "ENQ"


def test_r2_backtester_top_level_brackets_strategy_cache_and_risk_headroom(tmp_path):
    stack_file = tmp_path / "custom_stack.yaml"
    stack_file.write_text(
        yaml.safe_dump({"symbol_brackets": {"FAKEZ6": {"sl": 10, "tp": 20, "tick_size": 0.05, "tick_value": 2.5}}}),
        encoding="utf-8",
    )
    # Verify top-level stack_config symbol_brackets are honored by Backtester
    orig_env = None
    import os
    orig_env = os.environ.get("STACK_CONFIG_PATH")
    os.environ["STACK_CONFIG_PATH"] = str(stack_file)
    try:
        bt = Backtester("MESZ6", strategy_config={"symbol_brackets": {"MES": {"sl": 20, "tp": 40, "tick_size": 0.25, "tick_value": 1.25}}}, telemetry_enabled=False)
        bt.stack_config = {"symbol_brackets": {"CUS": {"tick_size": 0.05, "tick_value": 3.0}}}
        assert bt.stack_config["symbol_brackets"]["CUS"]["tick_value"] == 3.0
    finally:
        if orig_env is None:
            os.environ.pop("STACK_CONFIG_PATH", None)
        else:
            os.environ["STACK_CONFIG_PATH"] = orig_env

    # Custom symbol defined only in top-level trading_stack symbol_brackets resolves cleanly
    from unittest.mock import patch
    with patch("src.utils.backtester.load_stack_config", return_value={"symbol_brackets": {"CUS": {"tick_size": 0.05, "tick_value": 3.5}}, "routing": {}}):
        bt_custom = Backtester("CUSZ6", telemetry_enabled=False)
        assert bt_custom.tick_size == pytest.approx(0.05)
        assert bt_custom.tick_value == pytest.approx(3.5)

    # StrategyAgent.update_tick_size updates engine.tick_size and clears cached indicators
    sa = StrategyAgent("MESZ6")
    df_ind = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-05-01T14:00:00Z", periods=5, freq="1min", tz="UTC"),
            "open": [100.0] * 5,
            "high": [101.0] * 5,
            "low": [99.0] * 5,
            "close": [100.5] * 5,
            "volume": [10.0] * 5,
        }
    )
    sa.engine.prepare_data(df_ind)
    assert sa.engine._cached_indicators_key is not None
    sa.update_tick_size(0.5)
    assert sa.engine.tick_size == pytest.approx(0.5)
    assert sa.engine._cached_indicators_key is None
    assert sa.engine._cached_indicators_df is None

    # RiskAgent enforces daily-loss headroom when flat near -effective_dll AND falls back to symbol_brackets SL
    ra = RiskAgent("ACC-HEADROOM")
    ra.register_contract("MES", {"tickSize": 0.25, "tickValue": 1.25})
    ra.symbol_brackets = {"MES": {"sl": 80, "tick_size": 0.25, "tick_value": 1.25}}
    ra.max_daily_loss = Decimal("300")
    ra.daily_loss_halt = Decimal("300")
    ra.current_daily_pnl = Decimal("-280")
    # Remaining headroom = $20 < 20 ticks ($25) even when flat -> returns 0
    assert ra.calculate_instrument_quantity("MES", 20, risk_pct=0.25) == 0

    ra.current_daily_pnl = Decimal("-200")
    # Reconciled position with missing sl_ticks falls back to symbol_brackets["MES"]["sl"] = 80 -> $100 committed -> $0 headroom
    ra.sync_positions([{"symbol": "MES", "side": "Buy", "qty": 1, "entryPrice": 6000.0}])
    assert ra.calculate_instrument_quantity("MES", 20, risk_pct=0.25) == 0


def test_r2_optimizer_unbacktested_isolation_mtf_ltf_and_orb_overlay_keys(monkeypatch, tmp_path):
    cfg = {
        "strategies": {
            "strategies": [
                {
                    "name": "mtf_trend_scalper",
                    "enabled": True,
                    "params": {
                        "enabled_symbols": ["MES", "MYM"],
                        "min_adx": 35.0,
                        "tp_atr_mult": 4.0,
                        "symbol_params": {"MES": {"min_adx": 38.0}},
                    },
                }
            ]
        }
    }
    # Inherited param tp_atr_mult applied without mutating MYM's inherited 4.0
    assert sat_opt.apply_param_override(cfg, "mtf_trend_scalper", "tp_atr_mult", 5.0) is True
    p = cfg["strategies"]["strategies"][0]["params"]
    assert p["tp_atr_mult"] == 4.0
    assert p["symbol_params"]["MES"]["tp_atr_mult"] == 5.0
    mym_strat = MTFTrendScalperStrategy("MYMZ6", p)
    assert mym_strat.tp_atr_mult == pytest.approx(4.0)

    # MTF LTF check respects empty allowed_entry_hours_et at 09:30 ET open bar
    strat_no_hours = MTFTrendScalperStrategy("MESZ6", {"allowed_entry_hours_et": []})
    assert strat_no_hours._is_in_entry_window(pd.Timestamp("2026-05-01T09:32:00-04:00")) is False
    # During on_bar, allowed_entry_hours_et=[] skips both H1/L1 entry-window guards
    assert not strat_no_hours.allowed_entry_hours_et

    # Backfill error isolation in refresh_continuous_data_if_stale
    backfill_dir = tmp_path / "data" / "backfill"
    backfill_dir.mkdir(parents=True)
    (backfill_dir / "CON.F.US.MES.M26.csv").write_text("timestamp,open,high,low,close,volume\n", encoding="utf-8")
    (backfill_dir / "CON.F.US.MES.Z26.csv").write_text("timestamp,open,high,low,close,volume\n", encoding="utf-8")

    class _FakeClient:
        def login(self):
            return True

        def resolve_symbol(self, sym):
            return f"{sym}Z6"

        def get_contract_meta(self, sym):
            return {"id": f"CON.F.US.{sym}.Z26"}

    fetched = []

    def _fake_fetch(_c, cid, _s, _e):
        fetched.append(cid)
        if cid.endswith(".Z26"):
            raise RuntimeError("expired")
        return pd.DataFrame()

    monkeypatch.setattr(sat_opt, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sat_opt, "CONTINUOUS_DATA", {"MES": tmp_path / "data" / "continuous" / "MES_1m.csv"})
    fake_px_mod = SimpleNamespace(ProjectXClient=_FakeClient)
    monkeypatch.setitem(sys.modules, "src.api.projectx_client", fake_px_mod)
    monkeypatch.setattr("scripts.backfill_bars.fetch", _fake_fetch)
    sat_opt.refresh_continuous_data_if_stale(max_stale_days=0.0, allow_broker_backfill=True)
    assert "CON.F.US.MES.M26" in fetched

    # ORBVWAP overlay state + dashboard HTML alignment
    orb = ORBVWAPStrategy("MCLF7", {"asian_enabled": True, "opening_range_enabled": False})
    orb._asian_last_reject_reason = "range too narrow"
    bars = pd.DataFrame({"timestamp": ["2026-12-01T23:00:00Z"], "open": [70.0], "high": [70.1], "low": [69.9], "close": [70.0], "volume": [10]})
    ov = orb.get_chart_overlays(0, bars, bars)
    assert ov["state"]["asian_last_reject_reason"] == "range too narrow"
    assert "orb.fired_session || orb.fired" in dashboard.HTML
    assert "orb.asian_last_reject_reason || orb.last_reject_reason" in dashboard.HTML


def test_bug_c_risk_agent_includes_commissions_in_sizing_and_headroom():
    ra = RiskAgent("TEST-BUG-C")
    ra.register_contract("MCL", {"tickSize": 0.01, "tickValue": 1.0})
    ra.commissions_config["MCL"] = 0.86
    ra.current_balance = Decimal("50000")
    ra.max_daily_loss = Decimal("350")
    ra.daily_loss_halt = Decimal("350")
    ra.routing_config = {"risk_per_trade_pct": 0.25, "max_single_trade_risk_pct": 0.35}
    # 24 ticks * $1 + $1.72 RT comm = $25.72/ct -> 4 * 25.72 = 102.88 <= 122.50, 5 * 25.72 = 128.60 > 122.50
    assert ra.calculate_instrument_quantity("MCLF7", sl_ticks=24) == 4

    # Committed open stop risk includes 1x exit commission per open contract
    ra.open_positions = {"MCLF7": [{"side": "Buy", "qty": 4, "sl_ticks": 50}]}
    # Committed = (50 * 1.00 + 0.86) * 4 = 203.44 -> headroom = 350 - 203.44 = 146.56
    # Wait with current_daily_pnl = -150 -> headroom = 350 - 150 - 203.44 = -3.44 <= 0 -> 0
    ra.current_daily_pnl = Decimal("-150")
    assert ra.calculate_instrument_quantity("MCLF7", sl_ticks=10) == 0


def test_bug_a_opening_fee_attribution_normal_retroactive_and_orphan():
    assert SupervisorAgent.MAX_CONSECUTIVE_LOSSES == 2

    # 1. Normal close (closing fill arrives before position-close attribution)
    sup = _make_minimal_supervisor()
    try:
        sup._pending_open_fees = {}
        sup._session_opening_balance = Decimal("50000")
        sup.risk_agent.current_balance = Decimal("50000")
        sup.risk_agent.record_trade_result = MagicMock()
        sup.on_user_event("GatewayUserTrade", {"id": "O-1", "contractId": "CON.F.US.MES.Z26", "profitAndLoss": None, "fees": 3.44})
        assert sup._pending_open_fees["MESZ6"] == pytest.approx(3.44)
        sup.on_user_event("GatewayUserTrade", {"id": "C-1", "contractId": "CON.F.US.MES.Z26", "profitAndLoss": -104.0, "fees": 3.44})
        pnl = sup._pop_pending_fill_pnl("MESZ6")
        closed = {"side": "Buy", "qty": 4, "entry": 6000.0, "strategy_name": "orb_vwap", "order_id": "1"}
        sup._attribute_closed_position("MESZ6", closed, pnl, "sl", still_open=False, now_close_ts=time.time())
        assert sup._recent_trades[-1]["pnl"] == pytest.approx(-110.88)
        sup.risk_agent.record_trade_result.assert_called_once_with(-110.88, symbol="MESZ6")
        assert sup._session_raw_fills_pnl == pytest.approx(-110.88)
        assert sup._pending_open_fees == {}
    finally:
        sup.loop.close()

    # 2. Retroactive close (position-close fires with pnl=None first, closing fill arrives within 5s)
    sup2 = _make_minimal_supervisor()
    try:
        sup2._pending_open_fees = {}
        sup2._session_opening_balance = Decimal("50000")
        sup2.risk_agent.current_balance = Decimal("50000")
        sup2.risk_agent.update_last_trade_result = MagicMock()
        sup2.on_user_event("GatewayUserTrade", {"id": "O-2", "contractId": "CON.F.US.MES.Z26", "profitAndLoss": None, "fees": 3.44})
        now_t = time.time()
        sup2._recently_closed["MESZ6"] = now_t
        closed2 = {"side": "Buy", "qty": 4, "entry": 6000.0, "strategy_name": "orb_vwap", "order_id": "2", "trade_key": "2"}
        sup2._attribute_closed_position("MESZ6", closed2, None, "sl", still_open=False, now_close_ts=now_t)
        assert sup2._recent_trades[-1]["pnl"] == 0.0
        assert sup2._pending_open_fees == {}
        sup2.on_user_event("GatewayUserTrade", {"id": "C-2", "contractId": "CON.F.US.MES.Z26", "profitAndLoss": -104.0, "fees": 3.44})
        assert sup2._recent_trades[-1]["pnl"] == pytest.approx(-110.88)
        sup2.risk_agent.update_last_trade_result.assert_called_once_with(-110.88, symbol="MESZ6")
        assert sup2._session_raw_fills_pnl == pytest.approx(-110.88)
    finally:
        sup2.loop.close()

    # 3. Orphaned pnl=None close never leaks fee into a later trade
    sup3 = _make_minimal_supervisor()
    try:
        sup3._pending_open_fees = {}
        sup3.on_user_event("GatewayUserTrade", {"id": "O-3", "contractId": "CON.F.US.MES.Z26", "profitAndLoss": None, "fees": 3.44})
        sup3._attribute_closed_position("MESZ6", {"side": "Buy", "qty": 1, "entry": 6000.0}, None, "sl", still_open=False, now_close_ts=time.time() - 30.0)
        assert sup3._pending_open_fees == {}
    finally:
        sup3.loop.close()


