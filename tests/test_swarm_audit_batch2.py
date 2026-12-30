from __future__ import annotations

import asyncio
import concurrent.futures
import io
import json
import os
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

import dashboard
from src.agents.data_agent import DataAgent
from src.agents.risk_agent import RiskAgent
from src.agents.supervisor_agent import SupervisorAgent
from src.api.account_resolver import AccountResolver
from src.api.projectx_client import ProjectXClient
from src.optimization.combine_rules import _is_micro_symbol, _position_size_check
from src.optimization.experience_store import ExperienceStore
from src.persistence.database import DatabaseService
from src.strategies.indicators import prepare_indicator_frame
from src.strategies.lw_vol_breakout import LWVolBreakoutStrategy
from src.strategies.orb_vwap import ORBVWAPStrategy
from src.utils.backtester import Backtester


def _make_handler(method: str = "GET", path: str = "/", supervisor=None):
    h = dashboard.Handler.__new__(dashboard.Handler)
    h.path = path
    h.headers = {"Host": "127.0.0.1:8765", "Content-Type": "application/json"}
    h.supervisor = supervisor
    h.send_response = MagicMock()
    h.send_header = MagicMock()
    h.end_headers = MagicMock()
    h.wfile = io.BytesIO()
    return h


def _parse_json_body(handler) -> dict:
    return json.loads(handler.wfile.getvalue().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. LW Vol Breakout overlays + Dashboard readiness/MLL/flatten/healthz
# ---------------------------------------------------------------------------

def test_lw_vol_breakout_chart_overlays_and_dashboard_ui():
    strat = LWVolBreakoutStrategy("MESH7", {"tick_size": 0.25, "k_mult": 0.5})
    ts = pd.date_range("2026-12-29 14:30:00+00:00", periods=10, freq="1min")
    bars = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [7450.0] * 10,
            "high": [7455.0] * 10,
            "low": [7448.0] * 10,
            "close": [7452.0] * 10,
            "volume": [100.0] * 10,
        }
    )
    strat._prev_tr = 40.0
    strat._rth_open = 7450.0
    strat._rth_vwap = 7451.5

    overlays = strat.get_chart_overlays(9, bars, bars)
    level_ids = {lv["id"] for lv in overlays["levels"]}
    assert {"lw_upper", "lw_lower", "lw_rth_open", "lw_rth_vwap"} == level_ids
    assert overlays["state"]["enabled"] is True
    assert overlays["state"]["upper_level"] == 7470.0
    assert overlays["state"]["lower_level"] == 7430.0

    strat.enabled = False
    assert strat.get_chart_overlays(9, bars, bars) == {
        "lines": [],
        "levels": [],
        "markers": [],
        "events": [],
        "state": {},
    }

    assert "if (k === 'lw_vol_breakout') return 'LW Vol Breakout';" in dashboard.HTML
    assert "const lw = states.lw_vol_breakout;" in dashboard.HTML
    assert "const lw = details.lw_vol_breakout;" in dashboard.HTML
    assert "buffer = Math.max(0, netEquity - Number(minBal));" in dashboard.HTML


def test_dashboard_api_flatten_awaits_result_and_reports_outcome():
    async def _run(coro_result, exc=None):
        sup = SimpleNamespace(loop=MagicMock())
        fut = MagicMock()
        if exc is not None:
            fut.result.side_effect = exc
        else:
            fut.result.return_value = coro_result
        sup._flatten_all_emergency = MagicMock(return_value="coro")
        h = _make_handler("POST", "/api/flatten", supervisor=sup)
        with patch("dashboard.PASSWORD", ""), patch("asyncio.run_coroutine_threadsafe", return_value=fut):
            h.do_POST()
        return h

    h_ok = asyncio.run(_run(True))
    h_ok.send_response.assert_called_once_with(200)
    assert _parse_json_body(h_ok)["flattened"] is True

    h_fail = asyncio.run(_run(False))
    h_fail.send_response.assert_called_once_with(502)
    assert _parse_json_body(h_fail)["flattened"] is False

    h_to = asyncio.run(_run(None, exc=concurrent.futures.TimeoutError()))
    h_to.send_response.assert_called_once_with(504)
    assert _parse_json_body(h_to)["status"] == "timeout"


def test_dashboard_healthz_checks_supervisor_liveness():
    h_none = _make_handler("GET", "/healthz", supervisor=None)
    h_none.do_GET()
    h_none.send_response.assert_called_once_with(200)

    sup_ok = SimpleNamespace(running=True, _stopped=False, _last_status_write=time.time())
    h_ok = _make_handler("GET", "/healthz", supervisor=sup_ok)
    h_ok.do_GET()
    h_ok.send_response.assert_called_once_with(200)

    sup_stopped = SimpleNamespace(running=False, _stopped=True, _last_status_write=time.time())
    h_stopped = _make_handler("GET", "/healthz", supervisor=sup_stopped)
    h_stopped.do_GET()
    h_stopped.send_response.assert_called_once_with(503)

    sup_not_running = SimpleNamespace(running=False, _stopped=False, _init_ts=time.time() - 120.0, _last_status_write=0.0)
    h_nr = _make_handler("GET", "/healthz", supervisor=sup_not_running)
    h_nr.do_GET()
    h_nr.send_response.assert_called_once_with(503)

    sup_stalled = SimpleNamespace(running=True, _stopped=False, _last_status_write=time.time() - 250.0)
    h_st = _make_handler("GET", "/healthz", supervisor=sup_stalled)
    h_st.do_GET()
    h_st.send_response.assert_called_once_with(503)
    assert _parse_json_body(h_st)["reason"] == "status_write_stalled"


# ---------------------------------------------------------------------------
# 2. ORBVWAPStrategy: atr_scaled_sl, volume None fail-closed, >90m OR recompute
# ---------------------------------------------------------------------------

def test_orb_vwap_sets_atr_scaled_sl_for_ny_and_asian():
    # NY breakout
    ny_strat = ORBVWAPStrategy(
        "MESZ6",
        {
            "tick_size": 0.25,
            "opening_range_enabled": True,
            "asian_enabled": False,
            "opening_range_start_et": "09:30",
            "opening_range_end_et": "09:45",
            "trade_window_end_et": "10:30",
            "direction_mode": "breakout",
            "min_or_ticks": 4,
            "max_or_ticks": 20,
            "min_volume_ratio": 1.2,
        },
    )
    ts_ny = pd.date_range("2026-05-01 13:30:00+00:00", periods=16, freq="1min")
    bars_ny = pd.DataFrame(
        {
            "timestamp": ts_ny,
            "open": [100.0] * 16,
            "high": [101.0] * 16,
            "low": [99.0] * 16,
            "close": [100.0] * 16,
            "volume": [100.0] * 16,
        }
    )
    bars_ny.loc[15, ["open", "high", "low", "close", "volume"]] = [101.25, 104.25, 101.0, 104.0, 300.0]
    ind_ny = prepare_indicator_frame(bars_ny.copy(), tick_size=0.25)
    ny_sig = None
    for idx in range(len(bars_ny)):
        s = ny_strat.on_bar(idx, bars_ny, ind_ny)
        if s is not None:
            ny_sig = s
            break
    assert ny_sig is not None
    assert ny_sig.metadata["atr_scaled_sl"] is True

    # Asian fade
    as_strat = ORBVWAPStrategy(
        "MCLG7",
        {
            "tick_size": 0.01,
            "opening_range_enabled": False,
            "asian_enabled": True,
            "asian_opening_range_start_et": "18:00",
            "asian_opening_range_end_et": "18:10",
            "asian_trade_window_end_et": "20:30",
            "asian_direction_mode": "fade",
            "asian_min_or_ticks": 15,
            "asian_fade_reclaim_ticks": 2,
            "asian_min_volume_ratio": 2.0,
            "asian_htf_filter_minutes": 0,
        },
    )
    ts_as = pd.date_range("2026-12-14 23:00:00+00:00", periods=15, freq="1min")
    bars_as = pd.DataFrame(
        {
            "timestamp": ts_as,
            "open": [77.35] * 15,
            "high": [77.45] * 15,
            "low": [77.25] * 15,
            "close": [77.35] * 15,
            "volume": [20.0] * 15,
        }
    )
    bars_as.loc[12, ["open", "high", "low", "close", "volume"]] = [77.24, 77.30, 77.20, 77.29, 200.0]
    ind_as = prepare_indicator_frame(bars_as.copy(), tick_size=0.01)
    as_sig = None
    for idx in range(len(bars_as)):
        s = as_strat.on_bar(idx, bars_as, ind_as)
        if s is not None:
            as_sig = s
            break
    assert as_sig is not None
    assert as_sig.metadata["atr_scaled_sl"] is True


def test_orb_vwap_volume_ratio_none_fails_closed_and_widens_or_recompute():
    # Zero volume history causes _volume_ratio -> None; must reject when min_volume_ratio > 0
    strat_ny = ORBVWAPStrategy(
        "MESZ6",
        {
            "tick_size": 0.25,
            "opening_range_enabled": True,
            "asian_enabled": False,
            "min_or_ticks": 4,
            "max_or_ticks": 20,
            "min_volume_ratio": 1.5,
        },
    )
    ts_ny = pd.date_range("2026-05-01 13:30:00+00:00", periods=16, freq="1min")
    bars_ny = pd.DataFrame(
        {
            "timestamp": ts_ny,
            "open": [100.0] * 16,
            "high": [101.0] * 16,
            "low": [99.0] * 16,
            "close": [100.0] * 16,
            "volume": [0.0] * 16,
        }
    )
    bars_ny.loc[15, ["open", "high", "low", "close", "volume"]] = [101.25, 104.25, 101.0, 104.0, 50.0]
    ind_ny = prepare_indicator_frame(bars_ny.copy(), tick_size=0.25)
    sigs = [strat_ny.on_bar(i, bars_ny, ind_ny) for i in range(len(bars_ny))]
    assert all(s is None for s in sigs)
    assert strat_ny._last_reject_reason == "volume ratio unavailable"

    # Asian OR lock recompute >90 bars past 18:00 ET includes early 18:00-18:09 bars
    strat_as = ORBVWAPStrategy(
        "MCLG7",
        {
            "tick_size": 0.01,
            "opening_range_enabled": False,
            "asian_enabled": True,
            "asian_opening_range_start_et": "18:00",
            "asian_opening_range_end_et": "18:10",
            "asian_trade_window_end_et": "20:30",
            "asian_direction_mode": "fade",
            "asian_min_or_ticks": 10,
            "asian_max_or_ticks": 100,
            "asian_min_volume_ratio": 2.0,
            "asian_htf_filter_minutes": 0,
        },
    )
    ts_as = pd.date_range("2026-12-14 23:00:00+00:00", periods=100, freq="1min")
    bars_as = pd.DataFrame(
        {
            "timestamp": ts_as,
            "open": [77.35] * 100,
            "high": [77.40] * 100,
            "low": [77.30] * 100,
            "close": [77.35] * 100,
            "volume": [0.0] * 100,
        }
    )
    bars_as.loc[0, "high"] = 77.65  # 18:00 ET bar (>90 bars before index 95)
    bars_as.loc[1, "low"] = 77.15   # 18:01 ET bar
    ind_as = prepare_indicator_frame(bars_as.copy(), tick_size=0.01)
    strat_as.on_bar(95, bars_as, ind_as)
    assert strat_as._asian_range_locked is True
    assert strat_as._asian_or_high == 77.65
    assert strat_as._asian_or_low == 77.15

    # Zero volume history in Asian window also rejects cleanly
    bars_as.loc[96, ["open", "high", "low", "close", "volume"]] = [77.14, 77.20, 77.10, 77.19, 100.0]
    ind_as = prepare_indicator_frame(bars_as.copy(), tick_size=0.01)
    assert strat_as.on_bar(96, bars_as, ind_as) is None
    assert strat_as._asian_last_reject_reason == "asian volume ratio unavailable"


# ---------------------------------------------------------------------------
# 3. RiskAgent: EOD-only fallback MLL, zero-value guards, exact Decimal uPnL
# ---------------------------------------------------------------------------

def test_risk_agent_eod_mll_zero_guards_and_decimal_unrealized():
    agent = RiskAgent("TEST-ACC")
    agent.starting_balance = Decimal("50000.0")
    agent.max_drawdown = Decimal("2000.0")
    agent.minimum_balance = Decimal("48000.0")

    # Intraday spike $50K -> $51K -> $50.6K must NOT ratchet fallback MLL until EOD
    agent.update_account_state(51000.0, 1000.0, 0)
    assert agent.minimum_balance == Decimal("48000.0")
    agent.update_account_state(50600.0, 600.0, 0)
    assert agent.minimum_balance == Decimal("48000.0")
    agent.reset_session()
    assert agent.minimum_balance == Decimal("48600.0")

    # Zero-valued daily_loss_halt / daily_profit_target must NOT halt at $0.00
    agent.daily_loss_halt = Decimal("0")
    agent.daily_profit_target = Decimal("0")
    agent.current_daily_pnl = Decimal("0")
    hit, reason = agent.is_risk_limit_hit()
    assert hit is False, f"Unexpected halt at zero limit: {reason}"

    # update_unrealized_pnl handles numeric side '0'/'1' and exact fractional ticks
    agent.register_contract("MESZ6", {"tickSize": 0.25, "tickValue": 1.25})
    agent.open_positions = {
        "MESZ6": [{"side": "0", "qty": 1, "entry": Decimal("6000.125")}],
    }
    agent.update_unrealized_pnl({"MESZ6": 6000.25})
    # Exact: (0.125 / 0.25) * 1.25 = 0.625 (old round() turned 0.5t into 0t!)
    assert agent.unrealized_pnl == Decimal("0.625")

    # Missing price warns (throttled) and excludes symbol
    with patch.object(agent.logger, "warning") as mock_warn:
        agent.update_unrealized_pnl({})
        agent.update_unrealized_pnl({})
        assert mock_warn.call_count == 1
        assert agent.unrealized_pnl == Decimal("0.0")


# ---------------------------------------------------------------------------
# 4. Backtester: 1x entry commission deducted on open, exact net on close
# ---------------------------------------------------------------------------

def test_backtester_opening_commission_matches_live_accounting():
    bt = Backtester(
        symbol="MES",
        strategy_config={"strategies": []},
        initial_balance=50000.0,
    )
    bt.tick_size = 0.25
    bt.tick_value = 1.25
    bt.commission_per_contract = 0.61
    bt.slippage_ticks = 0
    bt._reset_state()

    ts = pd.Timestamp("2026-12-29 15:00:00+00:00")
    bt._execute_signal_at_bar(
        {
            "symbol": "MES",
            "strategy_name": "lw_vol_breakout",
            "side": "Buy",
            "quantity": 2,
            "sl_ticks": 40,
            "tp_ticks": 200,
            "metadata": {},
        },
        pd.Series({"open": 6000.0, "high": 6001.0, "low": 5999.0, "close": 6000.0, "timestamp": ts}),
        ts,
    )
    assert len(bt.active_trades) == 1
    trade = bt.active_trades[0]
    qty = int(trade["qty"])
    assert bt.balance == pytest.approx(50000.0 - qty * 0.61)

    exit_price = 6002.0  # +8 ticks * $1.25 * qty
    pnl = bt._calculate_final_pnl(trade, exit_price)
    assert pnl == pytest.approx(8 * 1.25 * qty - 2 * qty * 0.61)
    bt._record_trade(trade, exit_price, pnl, "TP", ts.isoformat())
    assert bt.balance == pytest.approx(50000.0 + pnl)


# ---------------------------------------------------------------------------
# 5. SupervisorAgent: preserved_meta, Bracket Guard live quote & escalation
# ---------------------------------------------------------------------------

def test_supervisor_position_open_update_preserves_partial_and_excursion_meta():
    sup = SupervisorAgent.__new__(SupervisorAgent)
    sup._lock = asyncio.Lock()
    sup._state_thread_lock = __import__("threading").RLock()
    sup.logger = MagicMock()
    sup.account_id = "31313443"
    sup.risk_agent = MagicMock()
    sup._close_in_flight = {}
    sup._latest_broker_positions_snapshot = {}
    sup._latest_broker_positions_at = 0.0
    sup.last_signal_time = {}
    sup._schedule_status_write = MagicMock()
    sup.clear_position = lambda s: sup.active_positions[s].pop(0) if sup.active_positions.get(s) else None
    sup.active_positions = {
        "MCLG7": [
            {
                "side": "Buy",
                "time": 1000.0,
                "qty": 1,
                "entry": 70.0,
                "strategy_name": "orb_vwap",
                "order_id": "ORD-1",
                "trade_key": "TK-1",
                "session": "ASIAN",
                "sl_ticks": 20,
                "tp_ticks": 20,
                "realized_partial_pnl": 42.5,
                "mfe_price": 70.35,
                "mae_price": 69.85,
                "news_be_moved": True,
            }
        ]
    }
    sup.risk_agent.pending_orders = set()

    asyncio.run(sup._handle_position_open_update("MCLG7", "Buy", 2, 70.05))
    pos = sup.active_positions["MCLG7"][0]
    assert pos["qty"] == 2
    assert pos["realized_partial_pnl"] == 42.5
    assert pos["mfe_price"] == 70.35
    assert pos["mae_price"] == 69.85
    assert pos["news_be_moved"] is True


def test_supervisor_bracket_guard_escalates_on_stop_rejection():
    async def _run():
        sup = SupervisorAgent.__new__(SupervisorAgent)
        sup._lock = asyncio.Lock()
        sup.loop = asyncio.get_running_loop()
        sup.logger = MagicMock()
        sup.stack_config = {"symbol_brackets": {"MES": {"sl": 40, "tick_size": 0.25}}}
        sup.risk_agent = MagicMock()
        sup.risk_agent.get_tick_size.return_value = 0.25
        sup.active_positions = {"MESH7": [{"side": "Buy", "qty": 1, "entry": 6000.0, "sl_ticks": 40}]}
        sup._close_in_flight = {}
        sup._close_in_flight_since = {}
        sup._recently_closed = {}
        sup._stop_placement_in_flight = {}
        sup._live_quote_prices = {"MESH7": (5999.0, time.time())}
        sup._resolve_symbol_from_payload = lambda bp: "MESH7"
        sup.client = MagicMock()
        sup.client._last_stop_coverage = {}
        sup.client.has_working_stop_order.return_value = False
        sup.client.place_order.return_value = {"status": "rejected", "success": False, "message": "stop past market"}
        sup.client.get_positions.return_value = [{"contractId": "MESH7", "size": 1}]
        sup.execution_agent = MagicMock()
        sup.execution_agent.mode = "live"
        sup.execution_agent.flatten_position.return_value = {"success": True}

        with patch.dict(
            os.environ,
            {"MODE": "live", "ACTUAL_LIVE_TRADING": "true", "USE_ORDER_BRACKETS": "true"},
        ):
            ok = await sup._ensure_protective_stop_for_position("MESH7", "Buy", 1, 6000.0, sl_ticks=40)
        assert ok is True
        sup.execution_agent.flatten_position.assert_called_once_with("MESH7", 1, "Buy")

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 6. DataAgent: <= guard blocks delayed tick from overwriting latest REST bar
# ---------------------------------------------------------------------------

def test_data_agent_rejects_delayed_tick_equal_to_last_rest_bar():
    agent = DataAgent("MCLG7", max_bars=100)
    bar_ts = pd.Timestamp("2026-12-30 23:09:00")
    agent.bars = pd.DataFrame(
        {
            "timestamp": [bar_ts],
            "open": [70.00],
            "high": [70.25],
            "low": [69.90],
            "close": [70.10],
            "volume": [150.0],
            "price": [70.10],
        }
    )
    agent.handle_market_data(
        {"symbol": "MCLG7", "price": 71.99, "volume": 1.0, "timestamp": "2026-12-30T23:09:30Z", "is_trade": True}
    )
    assert agent.current_bar is None
    assert float(agent.bars.iloc[-1]["high"]) == 70.25


# ---------------------------------------------------------------------------
# 7. ProjectXClient & AccountResolver hardening
# ---------------------------------------------------------------------------

def test_projectx_headers_429_cap_and_close_contract_timeout():
    client = ProjectXClient()
    client.api_key = "secret-key"
    client.username = "user"
    client.access_token = None
    assert "X-API-KEY" not in client._get_headers()

    with patch.object(client, "_ensure_token", return_value=False):
        with pytest.raises(RuntimeError, match="missing JWT token"):
            client._request_with_refresh(MagicMock(), "https://example.test/api")

    # 429 with huge Retry-After returns immediately without sleep
    client.access_token = "tok"
    resp_429 = MagicMock(status_code=429, headers={"Retry-After": "300"})
    with patch("time.sleep") as mock_sleep:
        out = client._request_with_refresh(lambda *a, **kw: resp_429, "https://example.test/api")
        assert out is resp_429
        mock_sleep.assert_not_called()

    # 429 on non-idempotent request returns immediately without sleep
    resp_429_short = MagicMock(status_code=429, headers={"Retry-After": "1"})
    with patch("time.sleep") as mock_sleep:
        out = client._request_with_refresh(
            lambda *a, **kw: resp_429_short, "https://example.test/order", allow_retry_on_timeout=False
        )
        assert out is resp_429_short
        mock_sleep.assert_not_called()

    # close_contract uses allow_retry_on_timeout=False, timeout=5
    client.account_id = 123
    ok_resp = MagicMock()
    ok_resp.json.return_value = {"success": True}
    with patch.object(client, "_request_with_refresh", return_value=ok_resp) as mock_req:
        client.close_contract("MESH7")
        assert mock_req.call_args.kwargs["allow_retry_on_timeout"] is False
        assert mock_req.call_args.kwargs["timeout"] == 5


def test_account_resolver_fails_closed_on_missing_live_id_and_sim_live_account():
    mock_client = MagicMock()
    mock_client.get_accounts.return_value = {
        "accounts": [
            {"id": 22222, "name": "Funded Live", "balance": 50000.0, "canTrade": True},
        ]
    }
    resolver = AccountResolver(mock_client)
    assert resolver.resolve_account(None, mode="live") is None
    assert resolver.resolve_account("", mode="live") is None
    assert resolver.resolve_account(None, mode="simulation") is None


# ---------------------------------------------------------------------------
# 8. DatabaseService, ExperienceStore, combine_rules & ops scripts
# ---------------------------------------------------------------------------

def test_database_index_and_sqlite_error_guards(tmp_path: Path):
    db = DatabaseService({"enabled": True, "backend": "sqlite", "path": str(tmp_path / "test.db")})
    assert db.connected is True
    idx_names = {
        r[1] for r in db._conn.execute("PRAGMA index_list('embeddings')").fetchall()
    }
    assert "idx_embeddings_ns_sym_created" in idx_names

    db._conn = MagicMock()
    db._conn.execute.side_effect = sqlite3.OperationalError("database is locked")
    assert db.list_llm_analysis() == []
    assert db.list_candidate_promotions() == []


def test_experience_store_caches_until_modified(tmp_path: Path):
    path = tmp_path / "exp.jsonl"
    store = ExperienceStore(str(path))
    store._append({"type": "trial", "run_id": "1"})
    first = store._read_all()
    assert len(first) == 1

    with patch("builtins.open", side_effect=AssertionError("should hit cache")):
        second = store._read_all()
    assert len(second) == 1

    store._append({"type": "trial", "run_id": "2"})
    third = store._read_all()
    assert len(third) == 2


def test_combine_rules_micro_normalization_and_close_before_open():
    assert _is_micro_symbol("CON.F.US.MES.Z26") is True
    assert _is_micro_symbol("MNK") is True
    assert _is_micro_symbol("ESZ6") is False

    # Same-timestamp close then open of 1 contract must see max_open=1, not 2
    t0 = "2026-12-29T15:00:00Z"
    t1 = "2026-12-29T15:05:00Z"
    t2 = "2026-12-29T15:10:00Z"
    res = _position_size_check(
        [
            {"symbol": "ES", "qty": 1, "time_open": t0, "time_close": t1},
            {"symbol": "ES", "qty": 1, "time_open": t1, "time_close": t2},
        ],
        {"max_contracts": 1},
    )
    assert res["ok"] is True
    assert res["max_open_contracts_seen"] == 1


def test_health_check_imports_cleanly_as_direct_script():
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib.util; s=importlib.util.spec_from_file_location('hc','scripts/health_check.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); assert callable(m.run_health_check)",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_devops_check_handles_none_daily_pnl():
    import scripts.devops_check as devops_check

    mock_client = MagicMock()
    mock_client.account_id = 12345
    mock_client.login.return_value = True
    mock_client.get_accounts.return_value = {"accounts": [{"id": 12345}]}
    mock_client.get_account_status.return_value = {"balance": 50000.0, "dailyPnL": None}
    mock_client.resolve_symbol.return_value = "MESH7"
    mock_client.get_contract_meta.return_value = {"tickSize": 0.25, "tickValue": 1.25, "id": "CON.F.US.MES.H27"}
    mock_client.retrieve_bars.return_value = {"bars": [{"c": 1}]}

    with patch.object(devops_check, "ProjectXClient", return_value=mock_client), patch(
        "requests.post", return_value=MagicMock(status_code=200, text="{}", json=lambda: {})
    ), patch.dict(os.environ, {"SYMBOL": "MES", "MODE": "simulation"}):
        ok = devops_check.main()
    assert ok is True
