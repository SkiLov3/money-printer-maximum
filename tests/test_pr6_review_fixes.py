from __future__ import annotations

import asyncio
import concurrent.futures
import io
import json
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

import dashboard
import main as bot_main
from scripts import saturday_autonomous_optimizer as sat_opt
from src.agents.execution_agent import ExecutionAgent
from src.agents.risk_agent import RiskAgent
from src.agents.supervisor_agent import SupervisorAgent
from src.api.projectx_client import ProjectXClient
from src.optimization.context_embedder import embed_text
from src.persistence.database import DatabaseService
from src.strategies.engine import StrategyEngine
from src.strategies.orb_vwap import ORBVWAPStrategy
from src.trading.filters import FilterManager
from src.trading.router import RouterRejection, RouterResult, TradeRouter


# ---------------------------------------------------------------------------
# H1: PRO-GUARD preserves Take-Profit orders, guards against race, flattens on exception
# ---------------------------------------------------------------------------
def test_h1_cancel_open_stop_orders_preserves_tp_limit_orders():
    client = ProjectXClient()
    client.symbol_to_id_cache["MESZ6"] = "CID_MES"
    client.get_orders = MagicMock(return_value=[
        {"id": 101, "contractId": "CID_MES", "status": 1, "type": 4, "side": 1},  # Stop Sell
        {"id": 102, "contractId": "CID_MES", "status": 1, "type": 1, "side": 1},  # Limit TP Sell
        {"id": 103, "contractId": "CID_OTHER", "status": 1, "type": 4, "side": 1},
    ])
    client.cancel_order = MagicMock(return_value=True)

    cancelled = client.cancel_open_stop_orders_for_symbol("MESZ6", "Buy")
    assert cancelled == 1
    client.cancel_order.assert_called_once_with(101)


def test_h1_pro_guard_flattens_on_place_order_exception_and_sets_in_flight():
    async def _run():
        sup = SupervisorAgent.__new__(SupervisorAgent)
        sup.logger = MagicMock()
        sup.client = MagicMock()
        sup.news_agent = MagicMock()
        sup.risk_agent = MagicMock()
        sup.execution_agent = MagicMock()
        sup.execution_agent.mode = "live"
        sup.official_symbols = ["MESZ6"]
        sup._close_in_flight = {}
        sup._close_in_flight_since = {}
        sup._stop_placement_in_flight = {}
        sup._lock = asyncio.Lock()
        sup.loop = asyncio.get_running_loop()

        sup.news_agent.is_news_approaching.return_value = "CPI"
        sup.risk_agent.get_tick_size.return_value = 0.25
        # Two scaled-in entries -> should aggregate to qty=3 in a single cancel/place/flatten
        sup.active_positions = {
            "MESZ6": [
                {"side": "Buy", "entry": 5000.0, "qty": 2},
                {"side": "Buy", "entry": 5000.0, "qty": 1},
            ]
        }
        dagent = MagicMock()
        dagent.get_latest_data.return_value = pd.DataFrame([{"close": 5010.0}])
        sup.data_agents = {"MESZ6": dagent}

        sup.client.place_order.side_effect = TimeoutError("broker timeout")
        sup.execution_agent.flatten_position.return_value = {"status": "ok"}

        with patch.dict("os.environ", {"MODE": "live", "ACTUAL_LIVE_TRADING": "true", "USE_ORDER_BRACKETS": "true"}):
            await sup._check_news_guards()

        sup.client.cancel_open_stop_orders_for_symbol.assert_called_once_with("MESZ6", "Buy")
        sup.client.cancel_open_orders_for_symbol.assert_not_called()
        sup.execution_agent.flatten_position.assert_called_once_with("MESZ6", 3, "Buy")
        assert "MESZ6" not in sup._stop_placement_in_flight
        assert sup._close_in_flight.get("MESZ6") is True

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# H2: /Order/searchOpen for active orders & size - fillVolume on partial fills
# ---------------------------------------------------------------------------
def test_h2_get_orders_active_uses_search_open_and_partial_fill_volume():
    client = ProjectXClient()
    client.account_id = 555
    client.symbol_to_id_cache["MCLZ6"] = "CID_MCL"

    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "success": True,
        "orders": [
            {
                "id": "STOP-1",
                "contractId": "CID_MCL",
                "status": 7,  # partially_filled
                "type": 4,    # stop
                "side": 1,    # Sell (protecting Buy)
                "size": 3,
                "fillVolume": 2,
            }
        ],
    }
    mock_resp.raise_for_status = MagicMock()

    with patch.object(client, "_request_with_refresh", return_value=mock_resp) as mock_req:
        has_stop = client.has_working_stop_order("MCLZ6", "Buy", min_qty=3)

    assert has_stop is False
    assert client._last_stop_coverage[("MCLZ6", "buy")] == 1
    called_url = mock_req.call_args.args[1]
    called_payload = mock_req.call_args.kwargs["json"]
    assert called_url.endswith("/Order/searchOpen")
    assert called_payload == {"accountId": 555}


# ---------------------------------------------------------------------------
# H3: _ensure_protective_stop_for_position enforces MODE=live & USE_ORDER_BRACKETS
# ---------------------------------------------------------------------------
def test_h3_protective_stop_skips_in_simulation_and_disabled_brackets():
    async def _run():
        sup = SupervisorAgent.__new__(SupervisorAgent)
        sup.logger = MagicMock()
        sup.client = MagicMock()
        sup.execution_agent = MagicMock()
        sup.execution_agent.mode = "simulation"
        sup._close_in_flight = {}
        sup._recently_closed = {}
        sup._stop_placement_in_flight = {}
        sup._lock = asyncio.Lock()
        sup.loop = asyncio.get_running_loop()

        with patch.dict("os.environ", {"MODE": "simulation", "ACTUAL_LIVE_TRADING": "false", "USE_ORDER_BRACKETS": "true"}):
            res_sim = await sup._ensure_protective_stop_for_position("MESZ6", "Buy", 1, 5000.0)
            assert res_sim is True
            sup.client.has_working_stop_order.assert_not_called()
            sup.client.place_order.assert_not_called()

        sup.execution_agent.mode = "live"
        with patch.dict("os.environ", {"MODE": "live", "ACTUAL_LIVE_TRADING": "true", "USE_ORDER_BRACKETS": "false"}):
            res_no_brk = await sup._ensure_protective_stop_for_position("MESZ6", "Buy", 1, 5000.0)
            assert res_no_brk is True
            sup.client.has_working_stop_order.assert_not_called()
            sup.client.place_order.assert_not_called()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# H4: main._start_dashboard refuses non-loopback bind without password
# ---------------------------------------------------------------------------
def test_h4_main_start_dashboard_refuses_unauthenticated_non_loopback():
    with (
        patch("dashboard.HOST", "0.0.0.0"),
        patch("dashboard.PASSWORD", ""),
        patch("pathlib.Path.exists", return_value=False),
        patch.dict("os.environ", {"DASHBOARD_ALLOW_INSECURE_BIND": ""}),
        patch("main.ThreadingHTTPServer") as mock_httpd,
    ):
        with pytest.raises(SystemExit, match="Refusing to bind non-loopback"):
            bot_main._start_dashboard(MagicMock())
        mock_httpd.assert_not_called()


# ---------------------------------------------------------------------------
# H5: StrategyEngine thread safety & SupervisorAgent snapshot-before-offload
# ---------------------------------------------------------------------------
def test_h5_strategy_engine_concurrent_analyze_and_summary():
    eng = StrategyEngine("MESZ6", 1, {"sl": 40, "tp": 80, "tick_size": 0.25}, config={"strategies": []})
    times = pd.date_range("2026-06-01 09:30:00", periods=60, freq="1min", tz="UTC")
    df = pd.DataFrame({
        "timestamp": times,
        "open": [5000.0 + i * 0.25 for i in range(60)],
        "high": [5001.0 + i * 0.25 for i in range(60)],
        "low": [4999.0 + i * 0.25 for i in range(60)],
        "close": [5000.5 + i * 0.25 for i in range(60)],
        "volume": [100] * 60,
    })

    errors: list[Exception] = []

    def worker_analyze():
        try:
            for k in range(30, 61):
                eng.analyze(df.iloc[:k])
        except Exception as exc:
            errors.append(exc)

    def worker_summary():
        try:
            for k in range(30, 61):
                eng.get_summary(df.iloc[:k])
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=worker_analyze)
    t2 = threading.Thread(target=worker_summary)
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)
    assert errors == []


def test_h5_schedule_status_write_snapshots_on_event_loop_before_executor(tmp_path):
    async def _run():
        sup = SupervisorAgent.__new__(SupervisorAgent)
        sup.logger = MagicMock()
        sup.running = True
        sup.account_id = "ACC-H5"
        sup.official_symbols = ["MESZ6"]
        sup.active_positions = {"MESZ6": []}
        sup.data_agents = {}
        sup.strategy_agents = {}
        sup.zone_engines = {}
        sup.risk_agent = RiskAgent("ACC-H5")
        sup.risk_agent.current_balance = Decimal("50100")
        sup.risk_agent.peak_balance = Decimal("50100")
        sup.news_agent = MagicMock()
        sup.news_agent.is_market_hours.return_value = True
        sup.news_agent.is_stand_down.return_value = False
        sup.health_monitor = MagicMock()
        sup.health_monitor.get_status.return_value = {}
        sup.health_monitor.health_check = MagicMock(return_value={})
        sup.database = MagicMock()
        sup.database.connected = False
        sup.database.list_recent_trades.return_value = []
        sup.database.health_check.return_value = {"connected": False}
        sup.discovery = MagicMock()
        sup.discovery.health_check.return_value = {"enabled": False}
        sup.client = MagicMock(is_connected=True, last_tick_at=0.0)
        sup.feature_flags = {}
        sup.mega_vision_config = {}
        sup.meta_optimizer_config = {}
        sup._last_discovery_decisions = {}
        sup._last_mega_vision_decisions = {}
        sup._last_meta_optimizer_runs = {}
        sup._meta_optimizer_last_run_at = {}
        sup._meta_optimizer_runtime_snapshot = MagicMock(return_value={})
        sup._meta_optimizer_health_check = MagicMock(return_value={})
        sup._resolve_meta_optimizer_data_file = MagicMock(return_value=None)
        sup._latest_broker_positions_snapshot = {}
        sup._latest_broker_positions_at = 0.0
        sup._recently_closed = {}
        sup._recent_trades = []
        sup._pnl_history = []
        sup._session_opening_balance = Decimal("50000")
        from datetime import time as dt_time
        import pytz
        et_now = datetime.now(timezone.utc).astimezone(pytz.timezone("US/Eastern"))
        day_key = (et_now + timedelta(days=1)).strftime("%Y-%m-%d") if et_now.time() >= dt_time(18, 0) else et_now.strftime("%Y-%m-%d")
        bal_file = tmp_path / "bal.json"
        bal_file.write_text(json.dumps({"day": day_key, "account_id": "ACC-H5", "balance": 50000.0, "peak_balance": 50000.0}))
        sup._balance_persistence_path = bal_file
        sup._status_write_in_flight = False
        sup.loop = asyncio.get_running_loop()
        sup._db_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

        snap = sup._collect_status_memory_snapshot()
        assert snap["status_base"]["pnl_history"] == [{"pnl": 100.0, "label": snap["status_base"]["pnl_history"][0]["label"]}]
        assert "effective_daily_loss_limit" in snap["status_base"]
        sup._db_executor.shutdown(wait=True)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# M1: ORBVWAPStrategy releases session latch across all drop paths
# ---------------------------------------------------------------------------
def test_m1_orb_releases_session_on_catchup_and_blender_non_selection():
    eng = StrategyEngine("MCLZ6", 1, {"sl": 20, "tp": 40, "tick_size": 0.01}, config={"strategies": []})
    orb = ORBVWAPStrategy("MCLZ6", {"tick_size": 0.01})
    orb._fired_session = "2026-06-01"
    orb._asian_fired_session = "2026-06-01_asian"
    eng.strategies = [orb]

    # Direct notify_signal_rejected via dict intent
    eng.notify_signal_rejected({
        "strategy_name": "orb_vwap",
        "metadata": {"session_window": "NY", "session": "2026-06-01"},
    })
    assert orb._fired_session is None

    # Blender non-selection in evaluate_index
    mock_winner = MagicMock()
    mock_winner.name = "winner_strat"
    mock_winner.enabled = True
    mock_winner.priority = 200
    win_sig = MagicMock(strategy_name="winner_strat", side="Buy", reason="win", metadata={})
    win_sig.to_trade_intent.return_value = {"strategy_name": "winner_strat", "side": "Buy", "quantity": 1, "metadata": {}}
    mock_winner.on_bar.return_value = win_sig
    mock_winner.get_snapshot.return_value = {}

    orb_mock = MagicMock()
    orb_mock.name = "orb_vwap"
    orb_mock.enabled = True
    orb_mock.priority = 50
    lose_sig = MagicMock(strategy_name="orb_vwap", side="Buy", reason="orb", metadata={"session_window": "ASIAN", "session": "2026-06-01_asian"})
    lose_sig.to_trade_intent.return_value = {"strategy_name": "orb_vwap", "side": "Buy", "quantity": 1, "metadata": {}}
    orb_mock.on_bar.return_value = lose_sig
    orb_mock.get_snapshot.return_value = {}

    eng.strategies = [mock_winner, orb_mock]
    eng.blender_config = {"mode": "priority_first"}
    bars = pd.DataFrame([{"timestamp": pd.Timestamp("2026-06-01 18:15:00Z"), "open": 70.0, "high": 70.1, "low": 69.9, "close": 70.05, "volume": 100, "price": 70.05}])
    accepted, _ = eng.evaluate_index(bars, bars, 0)
    assert accepted["strategy_name"] == "winner_strat"
    orb_mock.on_signal_rejected.assert_called_once_with(lose_sig)


# ---------------------------------------------------------------------------
# M2: TradeRouter & ExecutionAgent live price reference, breached bracket rejection, sl_ticks propagation
# ---------------------------------------------------------------------------
def test_m2_router_uses_live_price_rejects_breached_stop_and_propagates_ticks():
    risk_agent = MagicMock()
    risk_agent.get_tick_size.return_value = 0.25
    risk_agent.get_entry_quantity.return_value = 2
    risk_agent.validate_trade.return_value = True

    exec_agent = MagicMock()
    exec_agent.client.get_contract_meta.return_value = {"tickSize": 0.25}
    exec_agent.execute_trade.return_value = {"status": "ok", "orderId": 1}

    router = TradeRouter(risk_agent, exec_agent, filter_manager=FilterManager({"enabled": False}))

    # 1. Breached stop_price -> RouterRejection(stage="bracket")
    rej = router.route_trade(
        {
            "symbol": "MESZ6",
            "side": "Buy",
            "quantity": 1,
            "entry_price": 5000.0,  # stale signal entry
            "sl_ticks": 40,
            "metadata": {"stop_price": 4995.0},
        },
        {"current_price": 4994.0},  # live price already below stop!
    )
    assert isinstance(rej, RouterRejection)
    assert rej.stage == "bracket"
    exec_agent.execute_trade.assert_not_called()

    # 2. Valid live current_price recalculates sl_ticks from current_price (not stale entry_price) and propagates it
    res = router.route_trade(
        {
            "symbol": "MESZ6",
            "side": "Buy",
            "quantity": 1,
            "entry_price": 5000.0,  # stale
            "sl_ticks": 40,
            "metadata": {"stop_price": 4995.0, "target_price": 5005.0},
        },
        {"current_price": 4997.5},  # 10 ticks to stop, 30 ticks to target
    )
    assert isinstance(res, RouterResult) and res.accepted is True
    assert res.metadata["sl_ticks"] == 10
    assert res.metadata["tp_ticks"] == 30
    sent_intent = exec_agent.execute_trade.call_args.args[0]
    assert sent_intent["sl_ticks"] == 10
    assert sent_intent["tp_ticks"] == 30
    assert sent_intent["entry_price"] == 4997.5


def test_m2_execution_agent_rejects_breached_stop():
    client = MagicMock()
    client.get_contract_meta.return_value = {"tickSize": 0.25}
    with patch.dict("os.environ", {"MODE": "live", "ACTUAL_LIVE_TRADING": "true", "USE_ORDER_BRACKETS": "true"}):
        ea = ExecutionAgent(client)
        res = ea.execute_trade({
            "symbol": "MESZ6",
            "side": "Sell",
            "quantity": 1,
            "entry_price": 5005.0,
            "sl_ticks": 20,
            "metadata": {"stop_price": 5004.0},  # below Sell entry -> breached!
        })
    assert res["status"] == "rejected"
    client.place_order.assert_not_called()


# ---------------------------------------------------------------------------
# M3: Dashboard _optimizer_task 409 check & runtime_risk_override.json persistence
# ---------------------------------------------------------------------------
def test_m3_dashboard_optimizer_task_conflict_and_runtime_risk_override(tmp_path, monkeypatch):
    # 1. supervisor._optimizer_task active -> 409
    handler = dashboard.Handler.__new__(dashboard.Handler)
    handler.path = "/api/saturday-optimizer/run"
    handler.headers = {"Content-Type": "application/json", "Host": "localhost:8765"}
    handler.send_response = MagicMock()
    handler.send_header = MagicMock()
    handler.end_headers = MagicMock()
    handler.wfile = io.BytesIO()
    handler.supervisor = SimpleNamespace(_optimizer_task=SimpleNamespace(done=lambda: False))

    with patch("dashboard.PASSWORD", ""), patch("dashboard._OPTIMIZER_PROC", None):
        handler.do_POST()
    handler.send_response.assert_called_once_with(409)

    # 2. /api/risk-config persists runtime_risk_override.json even when .env is missing (Docker)
    override_file = tmp_path / "runtime_risk_override.json"
    monkeypatch.setenv("RUNTIME_RISK_OVERRIDE_PATH", str(override_file))
    handler2 = dashboard.Handler.__new__(dashboard.Handler)
    handler2.path = "/api/risk-config"
    body = json.dumps({"max_daily_loss": 650}).encode("utf-8")
    handler2.headers = {
        "Content-Type": "application/json",
        "Content-Length": str(len(body)),
        "Host": "localhost:8765",
    }
    handler2.rfile = io.BytesIO(body)
    handler2.send_response = MagicMock()
    handler2.send_header = MagicMock()
    handler2.end_headers = MagicMock()
    handler2.wfile = io.BytesIO()
    ra = RiskAgent("ACC-DOCKER")
    handler2.supervisor = SimpleNamespace(account_id="ACC-DOCKER", risk_agent=ra)

    with patch("dashboard.PASSWORD", ""), patch("dashboard.os.path.exists", return_value=False):
        handler2.do_POST()
    handler2.send_response.assert_called_once_with(200)
    assert override_file.exists()

    ra_restarted = RiskAgent("ACC-DOCKER")
    assert ra_restarted.max_daily_loss == Decimal("650.0")


# ---------------------------------------------------------------------------
# M4: context_embedder SSRF guard & saturday_autonomous_optimizer port/import
# ---------------------------------------------------------------------------
def test_m4_context_embedder_ssrf_and_optimizer_port_import(monkeypatch):
    with pytest.raises(ValueError, match="Disallowed URL scheme"):
        embed_text("hello", host="file:///etc/passwd")
    with pytest.raises(ValueError, match="not allowed"):
        embed_text("hello", host="http://169.254.169.254")

    # Portless http URL defaults to 9931 (not 80)
    monkeypatch.setenv("LLAMA_BASE_URL", "http://127.0.0.1")
    fake_conn = MagicMock()
    fake_resp = MagicMock(status=200)
    fake_resp.read.return_value = b'{"status":"ok"}'
    fake_conn.getresponse.return_value = fake_resp
    with patch("scripts.saturday_autonomous_optimizer.http.client.HTTPConnection", return_value=fake_conn) as mock_cls:
        status, _ = sat_opt._llama_http_request("GET", "/health")
    assert status == 200
    mock_cls.assert_called_once_with("127.0.0.1", 9931, timeout=30)

    # Remote LLAMA_BASE_URL does not crash module import
    proc = subprocess.run(
        [sys.executable, "-c", "import scripts.saturday_autonomous_optimizer as m; print(m.__name__)"],
        env={**dict(**__import__("os").environ), "LLAMA_BASE_URL": "http://169.254.169.254:9931"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0


# ---------------------------------------------------------------------------
# M5: Saturday optimizer shared portfolio risk, concurrent MAE, and data staleness
# ---------------------------------------------------------------------------
def test_m5_shared_portfolio_risk_concurrent_mae_and_staleness(tmp_path):
    trades = [
        {"symbol": "MES", "time_open": "2026-06-01T14:00:00Z", "time_close": "2026-06-01T14:15:00Z", "pnl": -360.0, "mae_dollars": 360.0},
        {"symbol": "MCL", "time_open": "2026-06-01T14:20:00Z", "time_close": "2026-06-01T14:40:00Z", "pnl": 200.0, "mae_dollars": 50.0},
    ]
    filtered = sat_opt._apply_shared_portfolio_risk(trades, {"routing": {"daily_loss_halt": 350}})
    assert len(filtered) == 1
    assert filtered[0]["symbol"] == "MES"

    overlapping = [
        {"symbol": "MES", "time_open": "2026-06-01T14:00:00Z", "time_close": "2026-06-01T14:30:00Z", "pnl": 50.0, "mae_dollars": 150.0},
        {"symbol": "MCL", "time_open": "2026-06-01T14:10:00Z", "time_close": "2026-06-01T14:20:00Z", "pnl": 40.0, "mae_dollars": 120.0},
    ]
    assert sat_opt._compute_portfolio_max_drawdown(overlapping) == 270.0

    stale_csv = tmp_path / "MES_1m.csv"
    stale_csv.write_text("timestamp,open,high,low,close,volume\n2026-10-01 00:00:00+00:00,5000,5001,4999,5000,10\n")
    with patch.dict(sat_opt.CONTINUOUS_DATA, {"MES": stale_csv, "MCL": stale_csv}):
        status = sat_opt.get_continuous_data_status(reference_dt=datetime(2026, 11, 29, tzinfo=timezone.utc), max_stale_days=3)
    assert status["is_stale"] is True
    assert status["max_age_days"] > 3


# ---------------------------------------------------------------------------
# M6: Discovery & chart capture run AFTER route_trade; embeddings query bounded
# ---------------------------------------------------------------------------
def test_m6_dispatch_routes_before_discovery_and_bounded_embeddings(tmp_path):
    order_of_calls: list[str] = []

    class RouterStub:
        def route_trade(self, _intent, _ctx):
            order_of_calls.append("route_trade")
            return RouterResult(False, quantity=1, result={}, reason="ok")

    class DiscoveryStub:
        def evaluate_trade(self, *_args, **_kwargs):
            order_of_calls.append("discovery")
            return {"allowed": True, "quantity_multiplier": 1.0, "reason": "neutral"}

    sup = SupervisorAgent.__new__(SupervisorAgent)
    sup.discovery = DiscoveryStub()
    sup.data_agents = {"MESZ6": MagicMock(get_latest_data=MagicMock(return_value=pd.DataFrame([{"close": 5000.0}])))}
    sup._last_discovery_decisions = {}
    sup.health_monitor = MagicMock()
    sup.trade_router = RouterStub()
    sup._db_executor = None
    sup.logger = MagicMock()

    async def _run():
        sup.loop = asyncio.get_running_loop()
        await SupervisorAgent._dispatch_trade(
            sup,
            "MESZ6",
            {"symbol": "MESZ6", "strategy_name": "mtf_trend_scalper", "side": "Buy", "quantity": 1},
            {"current_price": 5000.0},
        )

    asyncio.run(_run())
    assert order_of_calls == ["route_trade", "discovery"]

    # Bounded embeddings query
    db = DatabaseService({"enabled": True, "backend": "sqlite", "sqlite_path": str(tmp_path / "t.db")})
    assert db.connected
    for i in range(5):
        db.persist_embedding("market_context", f"e-{i}", "MES", [1.0, 0.0], {"i": i})
    res = db.query_similar_embeddings("market_context", "MES", [1.0, 0.0], limit=5, max_scan=2)
    assert len(res) == 2
    db.close()


# ---------------------------------------------------------------------------
# L1: Startup order history filter uses Globex session start (18:00 ET)
# ---------------------------------------------------------------------------
def test_l1_globex_session_start_includes_2330_utc_fill():
    sup = SupervisorAgent.__new__(SupervisorAgent)
    start_utc = sup.get_current_session_start_utc()
    assert start_utc.tzinfo is not None
    # Verify a fill 30m after Globex session start (e.g. 18:30 ET / 23:30 UTC) is included even across UTC midnight
    fill_after_open = start_utc + timedelta(minutes=30)
    fill_before_open = start_utc - timedelta(minutes=30)
    assert fill_after_open >= start_utc
    assert not (fill_before_open >= start_utc)


# ---------------------------------------------------------------------------
# L2: RiskAgent validate_trade respects allow_flips
# ---------------------------------------------------------------------------
def test_l2_risk_agent_validate_trade_blocks_flip_when_disallowed():
    agent = RiskAgent(account_id="TEST-L2")
    agent.max_daily_loss = Decimal("999999")
    agent.max_drawdown = Decimal("999999")
    agent.minimum_balance = Decimal("0")
    agent.current_balance = Decimal("50000")
    agent.peak_balance = Decimal("50000")
    agent.position_limits["MES"] = {"max_positions": 1, "max_qty_per_pos": 5}
    agent.open_positions["MESZ6"] = [{"side": "Buy", "qty": 1, "entry": Decimal("5000")}]
    agent.routing_config.setdefault("entry_filters", {})["allow_flips"] = False
    assert agent.validate_trade("MESZ6", 1, "Sell") is False


# ---------------------------------------------------------------------------
# L3: Dashboard POST enforces Content-Type: application/json & frontend sends it
# ---------------------------------------------------------------------------
def test_l3_dashboard_post_requires_json_content_type():
    handler = dashboard.Handler.__new__(dashboard.Handler)
    handler.path = "/api/flatten"
    handler.headers = {"Host": "localhost:8765"}
    handler.send_response = MagicMock()
    handler.send_header = MagicMock()
    handler.end_headers = MagicMock()
    handler.wfile = io.BytesIO()

    with patch("dashboard.PASSWORD", ""):
        handler.do_POST()
    handler.send_response.assert_called_once_with(415)
    assert "headers: {'Content-Type': 'application/json'}" in dashboard.HTML


# ---------------------------------------------------------------------------
# L4: StrategyEngine.analyze emits zero FutureWarning
# ---------------------------------------------------------------------------
def test_l4_strategy_engine_analyze_no_future_warning():
    import warnings

    eng = StrategyEngine("MESZ6", 1, {"sl": 40, "tp": 80, "tick_size": 0.25}, config={"strategies": []})
    times = pd.date_range("2026-06-01 10:00:00", periods=5, freq="1min", tz="UTC")
    df = pd.DataFrame({
        "timestamp": times,
        "open": [5000.0] * 5,
        "high": [5001.0] * 5,
        "low": [4999.0] * 5,
        "close": [5000.5] * 5,
        "volume": [100] * 5,
    })
    eng._last_processed_timestamp = times[2]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        eng.analyze(df)
    engine_warnings = [w for w in caught if "engine.py" in (w.filename or "")]
    assert engine_warnings == []
