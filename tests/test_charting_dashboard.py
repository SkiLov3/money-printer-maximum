from __future__ import annotations

import re
from types import SimpleNamespace

import pandas as pd
import pytest

from src.agents.data_agent import DataAgent
from src.agents.risk_agent import RiskAgent
from src.agents.strategy_agent import StrategyAgent
from src.agents.supervisor_agent import SupervisorAgent
from src.charting import bars_to_chart_records, resample_timeframe
from src.strategies.indicators import prepare_indicator_frame
from src.strategies.price_action_bs import PriceActionBSStrategy


def test_dashboard_chart_refresh_preserves_manual_zoom():
    from dashboard import HTML

    assert 'onclick="fitChartContent()"' in HTML
    assert 'onclick="jumpChartLatest()"' in HTML
    assert 'id="chart-zoom"' in HTML
    assert 'onclick="stepChartZoom(-1)"' in HTML
    assert 'onclick="stepChartZoom(1)"' in HTML
    assert "setChartZoomPercent(this.value)" in HTML
    assert "chartZoomPercents" in HTML
    assert "const chartFrames = ['1m','5m','15m','30m','1h','4h','1d']" in HTML
    assert "let activeChartFrame = '1m'" in HTML
    assert "'1000t'" not in HTML
    assert "'2000t'" not in HTML
    assert '<option value="2000">2000%</option>' in HTML
    assert "minBarSpacing: 0.1" in HTML
    assert "chartUserInteractingUntil" in HTML
    assert "Date.now() < chartUserInteractingUntil" in HTML
    assert "function formatChartTimestamp" in HTML
    assert "function diagnosticRows" in HTML
    assert "Swing High" in HTML
    assert "Swing Low" in HTML
    assert "event-time" in HTML
    assert "Last</span><span style=\"text-align:right\">P&L" in HTML
    assert "fmtPx(p.last_price)" in HTML
    assert "fmt$(p.open_pnl)" in HTML
    assert "setInterval(refresh, 1000)" in HTML
    assert "/api/chart/live" in HTML
    assert "candleSeries.update(bar)" in HTML
    assert "setInterval(() => refreshLiveChart(), 750)" in HTML
    assert "getVisibleLogicalRange()" in HTML
    assert "setVisibleLogicalRange(previousRange)" in HTML
    assert "scrollToRealTime" in HTML

    live_body = re.search(
        r"async function refreshLiveChart\(\) \{(?P<body>.*?)\n\}\n\nfunction renderChartDiagnostics",
        HTML,
        re.S,
    )
    assert live_body is not None
    assert "candleSeries.update(bar)" in live_body.group("body")
    assert "setVisibleLogicalRange" not in live_body.group("body")
    assert "scrollToRealTime" not in live_body.group("body")
    assert "applyPriceAutoscale" not in live_body.group("body")


def _bars(count=240):
    ts = pd.date_range("2026-04-30 14:00:00", periods=count, freq="1min")
    base = pd.Series(range(count), dtype="float64") * 0.25 + 100.0
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": base,
            "high": base + 0.5,
            "low": base - 0.5,
            "close": base + 0.25,
            "volume": [100] * count,
            "price": base + 0.25,
        }
    )


def test_resample_and_chart_records_are_lightweight_chart_ready():
    frame = resample_timeframe(_bars(60), "15m")
    records = bars_to_chart_records(frame, limit=10)

    assert len(records) == 4
    assert {"time", "open", "high", "low", "close", "volume"} <= set(records[0])
    assert isinstance(records[0]["time"], int)


def test_price_action_chart_overlays_include_visual_state():
    strategy = PriceActionBSStrategy("MNQM6", {"tick_size": 0.25})
    bars = _bars(120)
    indicators = prepare_indicator_frame(bars, tick_size=0.25)
    strategy.swing_highs = [{"index": 20, "price": 107.0}, {"index": 80, "price": 112.0}]
    strategy.swing_lows = [{"index": 25, "price": 101.0}, {"index": 90, "price": 106.0}]
    strategy._range_state = {"high": 112.0, "low": 106.0, "width_ticks": 24, "detected_index": 90}
    strategy._pending_candidates = [
        {
            "key": ("E-01", "Buy", 100),
            "setup_id": "E-01",
            "side": "Buy",
            "signal_index": 100,
            "entry_trigger": 110.25,
            "failure_trigger": 108.75,
        }
    ]
    strategy._append_chart_event(
        key=("test", 1),
        index=110,
        bars=bars,
        kind="failed",
        label="Failure bar invalid",
        price=109.0,
        setup_id="E-02",
    )

    overlays = strategy.get_chart_overlays(len(bars) - 1, bars, indicators)

    line_ids = {line["id"] for line in overlays["lines"]}
    level_ids = {level["id"] for level in overlays["levels"]}
    assert any(line["id"] == "ema21" for line in overlays["lines"])
    assert "swing_high_trendline" in line_ids
    assert "swing_low_trendline" in line_ids
    assert "visual_channel_upper" in line_ids
    assert "visual_channel_lower" in line_ids
    assert "range_high" in level_ids
    assert "range_mid" in level_ids
    assert any(level["id"].startswith("pending_entry") for level in overlays["levels"])
    assert len(next(line for line in overlays["lines"] if line["id"] == "swing_high_trendline")["points"]) >= 3
    assert any(marker["kind"] == "swing_high" for marker in overlays["markers"])
    assert overlays["events"][0]["kind"] == "failed"


def test_price_action_chart_overlays_emit_visual_range_without_validated_range():
    strategy = PriceActionBSStrategy("MNQM6", {"tick_size": 0.25})
    bars = _bars(160)
    indicators = prepare_indicator_frame(bars, tick_size=0.25)
    strategy.swing_highs = [{"index": 80, "price": 122.0}, {"index": 130, "price": 128.0}]
    strategy.swing_lows = [{"index": 85, "price": 110.0}, {"index": 135, "price": 116.0}]

    overlays = strategy.get_chart_overlays(len(bars) - 1, bars, indicators)

    level_ids = {level["id"] for level in overlays["levels"]}
    assert {"visual_range_high", "visual_range_mid", "visual_range_low"} <= level_ids
    assert any(line["id"] == "visual_channel_upper" for line in overlays["lines"])


def test_supervisor_chart_payload_is_observational_and_serializable():
    data_agent = DataAgent("MNQM6", max_bars=500)
    data_agent.load_historical_bars(_bars(240).to_dict(orient="records"))
    strategy_agent = StrategyAgent("MNQM6")
    risk_agent = RiskAgent("TEST")
    risk_agent.register_contract("MNQM6", {"tickSize": 0.25, "tickValue": 0.5, "description": "Micro NASDAQ"})

    supervisor = object.__new__(SupervisorAgent)
    supervisor.official_symbols = ["MNQM6"]
    supervisor.data_agents = {"MNQM6": data_agent}
    supervisor.strategy_agents = {"MNQM6": strategy_agent}
    supervisor.active_positions = {}
    supervisor._chart_trade_events = []
    supervisor.risk_agent = risk_agent

    payload = SupervisorAgent.get_chart_payload(supervisor, symbol="MNQM6", frame="5m", limit=100)

    assert payload["symbol"] == "MNQM6"
    assert payload["frame"] == "5m"
    assert payload["frames"] == ["1m", "5m", "15m", "30m", "1h", "4h", "1d"]
    assert payload["bars"]
    assert {"lines", "levels", "markers", "events", "state"} <= set(payload["overlays"])

    with pytest.raises(ValueError, match="Unsupported chart frame"):
        SupervisorAgent.get_chart_payload(supervisor, symbol="MNQM6", frame="1000t", limit=100)


def test_supervisor_live_chart_payload_returns_latest_forming_bar():
    data_agent = DataAgent("MNQM6", max_bars=500)
    data_agent.load_historical_bars(_bars(3).to_dict(orient="records"))
    data_agent.handle_market_data({"symbol": "MNQM6", "price": 101.5, "volume": 2})

    supervisor = object.__new__(SupervisorAgent)
    supervisor.official_symbols = ["MNQM6"]
    supervisor.data_agents = {"MNQM6": data_agent}
    supervisor.client = SimpleNamespace(last_tick_at=123.0, is_connected=True)  # type: ignore[assignment]

    payload = SupervisorAgent.get_chart_live_payload(supervisor, symbol="MNQM6", frame="1m")

    assert payload["symbol"] == "MNQM6"
    assert payload["frame"] == "1m"
    assert payload["bar"]["close"] == 101.5
    assert payload["last_price"] == 101.5
    assert payload["signalr_connected"] is True


def test_supervisor_position_status_entry_computes_live_open_pnl():
    supervisor = object.__new__(SupervisorAgent)
    supervisor.risk_agent = SimpleNamespace(  # type: ignore[assignment]
        contract_meta={"MCLM6": {"tickSize": 0.01, "tickValue": 1.0}}
    )

    item = SupervisorAgent._position_status_entry(
        supervisor,
        "MCLM6",
        side="Buy",
        qty=32,
        entry=105.48,
        time_text="(broker)",
        latest_prices={"MCLM6": 105.51},
    )

    assert item["last_price"] == 105.51
    assert item["open_ticks"] == 3
    assert item["open_pnl"] == 96.0


def test_dashboard_saturday_optimizer_widget_and_pruned_elements():
    from dashboard import HTML

    # Single Dedicated Optimizer Tab Elements
    assert 'id="sat-body-tab"' in HTML
    assert 'id="sat-phase-pill-tab"' in HTML
    assert 'id="sat-last-run-tab"' in HTML
    assert 'id="sat-run-btn-tab"' in HTML
    assert 'id="optimizer-tab"' in HTML
    assert 'id="optimizer-view"' in HTML
    from src.version import VERSION
    assert f"v{VERSION}" in HTML
    assert "function renderSaturdayOptimizer" in HTML
    assert "function triggerSaturdayOptimizer" in HTML
    assert "/api/saturday-optimizer/run" in HTML
    assert "Qwen3.8-27B" in HTML
    assert "Qwen 3.5 122B" not in HTML
    assert "getNextSaturdayET" in HTML
    assert "formatLastRunET" in HTML
    assert "LAST:" in HTML and "NEXT:" in HTML
    assert "latestStatus?.active_positions" in HTML

    # Verified Pruned Bloat & Duplicate Overview Elements
    assert 'id="sat-body"' not in HTML
    assert 'id="badge-sat-opt"' not in HTML
    assert 'id="card-unrealized"' not in HTML
    assert 'id="card-pos"' not in HTML
    assert 'id="mega-body"' not in HTML
    assert 'id="zone-count"' not in HTML
    assert 'id="discovery-body"' not in HTML
    assert 'id="validation-body"' not in HTML
    assert 'id="meta-body"' not in HTML
    assert 'id="meta-settings"' not in HTML
    assert 'id="health-body"' not in HTML
    assert 'id="subsystems-body"' not in HTML
    assert 'id="risk-dll"' not in HTML
    assert 'id="pnl-chart"' not in HTML
    assert 'id="session-trades-body"' not in HTML
    assert 'id="recent-trades-body"' not in HTML

    # Streamlined Trader Elements
    assert 'id="card-daily-risk"' in HTML
    assert 'id="daily-risk-bar"' in HTML
    assert 'id="trades-body"' in HTML
    assert 'id="trade-count"' in HTML
    assert 'id="trade-summary"' in HTML
    assert 'id="positions-body"' in HTML
    assert 'id="strategy-body"' in HTML
    assert "s === 'limit'" in HTML


def test_dashboard_saturday_optimizer_shows_disabled_by_default(monkeypatch, tmp_path):
    import io
    import json
    from email.message import Message
    from unittest.mock import MagicMock, patch

    import dashboard

    assert "DISABLED" in dashboard.HTML
    assert "Optimizer (Off)" in dashboard.HTML
    assert "Autonomous Saturday Optimizer Disabled" in dashboard.HTML

    status_file = tmp_path / "bot_status.json"
    status_file.write_text(json.dumps({"running": True, "active_positions": {}}), encoding="utf-8")

    def _call_status():
        handler = dashboard.Handler.__new__(dashboard.Handler)
        handler.path = "/api/status"
        hdrs = Message()
        hdrs["Host"] = "127.0.0.1:8765"
        handler.headers = hdrs
        handler.wfile = io.BytesIO()
        handler.supervisor = None
        handler.send_response = MagicMock()
        handler.send_header = MagicMock()
        handler.end_headers = MagicMock()
        with (
            patch("dashboard.PASSWORD", ""),
            patch("dashboard.STATUS_FILE", status_file),
            patch("dashboard._OPTIMIZER_PROC", None),
        ):
            handler.do_GET()
        handler.send_response.assert_called_with(200)
        return json.loads(handler.wfile.getvalue().decode("utf-8"))

    monkeypatch.delenv("SATURDAY_OPTIMIZER_ENABLED", raising=False)
    payload_off = _call_status()
    assert payload_off["saturday_optimizer"]["enabled"] is False

    monkeypatch.setenv("SATURDAY_OPTIMIZER_ENABLED", "true")
    payload_on = _call_status()
    assert payload_on["saturday_optimizer"]["enabled"] is True


def test_orb_vwap_disabled_snapshot_and_asian_chart_overlays():
    from src.strategies.orb_vwap import ORBVWAPStrategy

    disabled_strat = ORBVWAPStrategy(
        "MGCG7",
        {"enabled_symbols": ["MCL"], "asian_enabled": True, "opening_range_enabled": False},
    )
    bars = _bars(10)
    indicators = prepare_indicator_frame(bars, tick_size=0.1)
    assert disabled_strat.enabled is False
    assert disabled_strat.get_snapshot(len(bars) - 1, bars, indicators)["status"] == "disabled"
    assert disabled_strat.get_chart_overlays(len(bars) - 1, bars, indicators)["levels"] == []

    active_strat = ORBVWAPStrategy(
        "MCLF7",
        {
            "enabled_symbols": ["MCL"],
            "asian_enabled": True,
            "opening_range_enabled": False,
            "asian_min_or_ticks": 15,
            "tick_size": 0.01,
        },
    )
    active_strat._asian_or_high = 70.50
    active_strat._asian_or_low = 70.20
    active_strat._asian_range_locked = True
    snap = active_strat.get_snapshot(len(bars) - 1, bars, indicators)
    assert snap["enabled"] is True
    assert snap["asian_min_or_ticks"] == 15

    overlays = active_strat.get_chart_overlays(len(bars) - 1, bars, indicators)
    level_ids = {lv["id"] for lv in overlays["levels"]}
    assert {"asian_or_high", "asian_or_low"} <= level_ids
    assert overlays["state"]["asian_or_high"] == 70.50
    assert overlays["state"]["asian_or_low"] == 70.20


def test_mtf_trend_scalper_snapshot_metrics_and_chart_overlays():
    from src.strategies.mtf_trend_scalper import MTFTrendScalperStrategy

    bars = _bars(600)
    indicators = prepare_indicator_frame(bars, tick_size=0.25)

    disabled_strat = MTFTrendScalperStrategy("MGCG7", {"enabled_symbols": ["MES"]})
    assert disabled_strat.enabled is False
    assert disabled_strat.get_snapshot(len(bars) - 1, bars, indicators)["status"] == "disabled"
    assert disabled_strat.get_chart_overlays(len(bars) - 1, bars, indicators)["lines"] == []

    active_strat = MTFTrendScalperStrategy(
        "MESZ6",
        {
            "enabled_symbols": ["MES"],
            "min_adx": 38.0,
            "sl_atr_mult": 1.5,
            "tp_atr_mult": 4.0,
            "allowed_entry_hours_et": [9, 10, 13, 14],
        },
    )
    snap = active_strat.get_snapshot(len(bars) - 1, bars, indicators)
    assert snap["enabled"] is True
    assert snap["min_adx"] == 38.0
    assert snap["htf_bias"] in ("bullish", "bearish", "neutral", "warming")
    assert snap["ltf_adx"] is not None
    assert "in_entry_window" in snap

    overlays = active_strat.get_chart_overlays(len(bars) - 1, bars, indicators)
    line_ids = {ln["id"] for ln in overlays["lines"]}
    assert {"mtf_ltf_ema21", "mtf_htf_ema21", "mtf_htf_ema50"} <= line_ids
    assert overlays["state"]["min_adx"] == 38.0


def test_supervisor_position_status_includes_stop_target_and_strategy():
    supervisor = object.__new__(SupervisorAgent)
    supervisor.risk_agent = SimpleNamespace(  # type: ignore[assignment]
        contract_meta={"MESZ6": {"tickSize": 0.25, "tickValue": 1.25}}
    )
    item = SupervisorAgent._position_status_entry(
        supervisor,
        "MESZ6",
        side="Buy",
        qty=2,
        entry=6000.0,
        time_text="14:00:00",
        latest_prices={"MESZ6": 6002.0},
        sl_ticks=20,
        tp_ticks=40,
        strategy_name="mtf_trend_scalper",
    )
    assert item["strategy"] == "mtf_trend_scalper"
    assert item["stop_price"] == 5995.0
    assert item["target_price"] == 6010.0
    assert item["open_pnl"] == 20.0


def test_database_list_recent_trades_includes_strategy(tmp_path):
    from datetime import datetime, timezone

    from src.persistence.database import DatabaseService

    db = DatabaseService({"enabled": True, "backend": "sqlite", "sqlite_path": str(tmp_path / "trades.db")})
    db.persist_trade_outcome(
        trade_key="strat-col-test-1",  # gitleaks:allow
        symbol="MCLF7",
        order_id="101",
        account_id="28028758",
        session="ASIAN",
        pnl=150.0,
        close_type="limit",
        closed_at=datetime.now(timezone.utc).isoformat(),
        outcome={"closed_position": {"strategy_name": "orb_vwap", "side": "Buy", "qty": 1, "entry": 70.0}},
    )
    recent = db.list_recent_trades(5, account_id="28028758")
    db.close()
    assert len(recent) == 1
    assert recent[0]["strategy"] == "orb_vwap"


def test_dashboard_manual_optimizer_run_passes_reset_state():
    import io
    from email.message import Message
    from unittest.mock import MagicMock, patch

    import dashboard

    handler = dashboard.Handler.__new__(dashboard.Handler)
    handler.path = "/api/saturday-optimizer/run"
    hdrs = Message()
    hdrs["Host"] = "127.0.0.1:8765"
    hdrs["Content-Type"] = "application/json"
    handler.headers = hdrs
    handler.rfile = io.BytesIO(b"{}")
    handler.wfile = io.BytesIO()
    handler.supervisor = None
    handler.send_response = MagicMock()
    handler.send_header = MagicMock()
    handler.end_headers = MagicMock()

    fake_proc = MagicMock(pid=4242)
    fake_proc.poll.return_value = 0
    with (
        patch("dashboard.PASSWORD", ""),
        patch("dashboard._OPTIMIZER_PROC", None),
        patch("subprocess.Popen", return_value=fake_proc) as mock_popen,
    ):
        handler.do_POST()

    cmd = mock_popen.call_args.args[0]
    assert "--reset-state" in cmd
    assert "--dry-run" in cmd
    handler.send_response.assert_called_with(200)


def test_collect_status_snapshot_preserves_broker_position_metadata_and_risk_fields(tmp_path):
    import time
    from decimal import Decimal
    from unittest.mock import MagicMock

    sup = object.__new__(SupervisorAgent)
    sup.logger = MagicMock()
    sup.account_id = "28028758"
    sup.running = True
    sup.official_symbols = ["MESZ6"]
    sup.active_positions = {
        "MESZ6": [
            {
                "side": "Buy",
                "qty": 1,
                "entry": 6000.0,
                "time": 1795979000.0,
                "sl_ticks": 16,
                "tp_ticks": 40,
                "strategy_name": "mtf_trend_scalper",
                "stop_price": 5996.0,
                "target_price": 6010.0,
            }
        ]
    }
    sup._latest_broker_positions_at = time.time()
    sup._latest_broker_positions_snapshot = {"MESZ6": [{"side": "Buy", "qty": 1, "entry": 6000.0}]}
    sup._recently_closed = {}
    sup._latest_prices_snapshot = lambda: {"MESZ6": 6002.0}
    sup._balance_persistence_path = tmp_path / "session_bal.json"
    sup._balance_anchor_cache = None
    sup._session_opening_balance = Decimal("50000")
    sup._pnl_history = []
    sup._last_discovery_decisions = {}
    sup._last_mega_vision_decisions = {}
    sup._last_meta_optimizer_runs = {}
    sup._meta_optimizer_last_run_at = {}
    sup.meta_optimizer_config = {"max_recent_runs": 5}
    sup.mega_vision_config = {"mode": "shadow"}
    sup.feature_flags = {}
    sup.zone_engines = {}
    sup.strategy_agents = {}
    sup.client = SimpleNamespace(is_connected=True, last_tick_at=100.0)
    sup.news_agent = MagicMock()
    sup.news_agent.is_market_hours.return_value = True
    sup.news_agent.is_stand_down.return_value = False
    sup.health_monitor = MagicMock()
    sup.health_monitor.get_status.return_value = {}
    sup.get_current_session_trades = lambda: []
    sup._meta_optimizer_runtime_snapshot = lambda: {}
    sup._meta_optimizer_health_check = lambda: {}
    sup._resolve_meta_optimizer_data_file = lambda _s: ""
    sup._get_cached_status_indicators = lambda _s, _a: {}
    sup.risk_agent = SimpleNamespace(
        current_balance=Decimal("50050"),
        peak_balance=Decimal("50100"),
        minimum_balance=Decimal("48600"),
        current_daily_pnl=Decimal("50"),
        unrealized_pnl=Decimal("10"),
        max_drawdown=Decimal("1500"),
        max_daily_loss=Decimal("350"),
        daily_loss_halt=Decimal("350"),
        daily_profit_target=Decimal("1500"),
        consecutive_losses={"MESZ6": 1},
        max_consecutive_losses=0,
        contract_meta={"MESZ6": {"tickSize": 0.25, "tickValue": 1.25}},
        get_tick_size=lambda _s: 0.25,
        get_tick_value=lambda _s: 1.25,
    )

    snap = SupervisorAgent._collect_status_memory_snapshot(sup)
    sb = snap["status_base"]
    pos_row = sb["active_positions"]["MESZ6"][0]
    assert pos_row["strategy"] == "mtf_trend_scalper"
    assert pos_row["stop_price"] == 5996.0
    assert pos_row["target_price"] == 6010.0
    assert pos_row["time"].endswith("ET")
    assert sb["max_consecutive_losses"] == 0
    assert sb["consecutive_losses"] == {"MESZ6": 1}
    assert sb["daily_profit_target"] == 1500.0
    assert sb["session_regime"] in {"ASIAN", "LONDON", "NY PRE", "NY RTH", "GLOBEX", "POST CLOSE", "MAINTENANCE", "WEEKEND CLOSED"}


def test_mtf_observational_methods_do_not_mutate_signal_state():
    from src.strategies.mtf_trend_scalper import MTFTrendScalperStrategy

    bars = _bars(600)
    indicators = prepare_indicator_frame(bars, tick_size=0.25)
    strat = MTFTrendScalperStrategy("MESZ6", {"enabled_symbols": ["MES"], "min_adx": 38.0})
    strat._last_signal_index = "sentinel-idx"
    strat._last_evaluated_ltf_ts = "sentinel-ts"

    snap = strat.get_snapshot(len(bars) - 1, bars, indicators)
    overlays = strat.get_chart_overlays(len(bars) - 1, bars, indicators)
    assert snap["enabled"] is True
    assert overlays["lines"]
    assert strat._last_signal_index == "sentinel-idx"
    assert strat._last_evaluated_ltf_ts == "sentinel-ts"


def test_engine_get_summary_prefers_enabled_strategy_over_disabled_trend_following():
    from src.strategies.engine import StrategyEngine

    eng = StrategyEngine(
        "MCLF7",
        1,
        {"sl": 90, "tp": 220, "tick_size": 0.01},
        config={
            "strategies": [
                {"name": "orb_vwap", "enabled": True, "params": {"enabled_symbols": ["MCL"], "asian_enabled": True, "opening_range_enabled": False}},
            ]
        },
    )
    bars = _bars(30)
    summary = eng.get_summary(bars)
    assert summary["aggregate_indicators"]["strategy"] == "orb_vwap"
    assert summary["aggregate_indicators"]["enabled"] is True

    # Simulate a disabled trend_following entry stored alongside active orb_vwap
    orig_snapshot_fn = eng._snapshot
    def _fake_snapshot(*args, **kwargs):
        orig_snapshot_fn(*args, **kwargs)
        eng._last_snapshot = {
            "trend_following": {"status": "disabled", "enabled": False, "strategy": "trend_following"},
            "orb_vwap": {"status": "Active", "enabled": True, "strategy": "orb_vwap"},
        }
    eng._snapshot = _fake_snapshot
    summary2 = eng.get_summary(bars)
    assert summary2["aggregate_indicators"]["strategy"] == "orb_vwap"
    assert summary2["aggregate_indicators"]["enabled"] is True

    # If all strategies are disabled on the symbol, aggregate should report disabled
    eng_off = StrategyEngine(
        "MGCG7",
        1,
        {"sl": 60, "tp": 150, "tick_size": 0.1},
        config={
            "strategies": [
                {"name": "orb_vwap", "enabled": True, "params": {"enabled_symbols": ["MCL"], "asian_enabled": True, "opening_range_enabled": False}},
            ]
        },
    )
    summary_off = eng_off.get_summary(bars)
    assert summary_off["aggregate_indicators"]["status"] == "disabled"
    assert summary_off["aggregate_indicators"]["enabled"] is False


