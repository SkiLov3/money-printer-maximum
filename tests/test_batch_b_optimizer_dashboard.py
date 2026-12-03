"""Regression tests for Batch B fixes (Optimizer, DatasetCatalog, Charting, Dashboard, Strategies, Backtester)."""
from __future__ import annotations

import contextlib
import fcntl
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd
import pytest

import dashboard
import scripts.saturday_autonomous_optimizer as opt
from src.agents.supervisor_agent import SupervisorAgent
from src.charting import _normalize_bars, bars_to_chart_records
from src.data.catalog import DatasetCatalog
from src.strategies.engine import StrategyEngine
from src.strategies.mtf_trend_scalper import MTFTrendScalperStrategy
from src.strategies.orb_vwap import ORBVWAPStrategy
from src.utils.backtester import Backtester


def _ohlcv_df(n: int = 240, *, start: str = "2026-04-30T13:30:00Z", freq: str = "1min", base: float = 5500.0) -> pd.DataFrame:
    ts = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    closes = [base + 0.25 * (i % 5) for i in range(n)]
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": closes,
            "high": [c + 0.5 for c in closes],
            "low": [c - 0.5 for c in closes],
            "close": closes,
            "volume": [100 + (i % 7) * 10 for i in range(n)],
            "price": closes,
        }
    )


def test_dataset_catalog_concurrent_writes_are_atomic(tmp_path):
    cat_path = tmp_path / "dataset_catalog.json"
    cat = DatasetCatalog(path=str(cat_path))
    data_csv = tmp_path / "bars.csv"
    data_csv.write_text("timestamp,open,high,low,close,volume\n", encoding="utf-8")

    def _worker(i: int):
        cat.register_dataset(f"MES{i % 4}", str(data_csv), source="unit", metadata={"i": i})

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(24)))

    loaded = json.loads(cat_path.read_text(encoding="utf-8"))
    assert isinstance(loaded, list)
    assert len(loaded) == 4
    leftover = [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftover == []


def test_wait_for_gpu_free_timeout_aborts_call_llm_stage(monkeypatch):
    monkeypatch.setattr(opt, "get_loaded_models", lambda: ["other-model:7b"])
    monkeypatch.setattr(opt, "evict_model_from_gpu", lambda _m: None)
    monkeypatch.setattr(opt.time, "sleep", lambda _s: None)
    t_vals = iter([0.0, 5.0, 100.0])
    monkeypatch.setattr(opt.time, "time", lambda: next(t_vals, 200.0))

    assert opt.wait_for_gpu_free(timeout_s=10, allow_models={"qwen2.5-coder:14b"}) is False

    called = {"http": False}
    orig_req = opt._llama_http_request

    def _fail_if_called(*args, **kwargs):
        if len(args) >= 2 and args[1] == "/v1/chat/completions":
            called["http"] = True
        return orig_req(*args, **kwargs)

    monkeypatch.setattr(opt, "_llama_http_request", _fail_if_called)
    monkeypatch.setattr(opt, "wait_for_gpu_free", lambda *a, **k: False)
    assert opt.call_llm_stage("qwen2.5-coder:14b", "sys", "usr") is None
    assert called["http"] is False


def test_cross_param_violation_and_contract_certify_checks():
    assert opt._cross_param_violation("mtf_trend_scalper", "min_stop_ticks", 80.0, {"max_stop_ticks": 80}) is not None
    assert opt._cross_param_violation("mtf_trend_scalper", "sl_atr_mult", 3.5, {"tp_atr_mult": 3.0}) is not None

    base_cfg = {
        "strategies": {
            "strategies": [
                {
                    "name": "mtf_trend_scalper",
                    "enabled": True,
                    "params": {"sl_atr_mult": 1.5, "tp_atr_mult": 3.0, "min_stop_ticks": 16, "max_stop_ticks": 80},
                },
                {"name": "orb_vwap", "enabled": False, "params": {"asian_enabled": True}},
            ]
        }
    }
    bad_rel = opt.stage_contract_certify({"strategy": "mtf_trend_scalper", "parameter": "sl_atr_mult", "value": 3.5}, base_config=base_cfg)
    assert bad_rel["certified"] is False

    disabled_res = opt.stage_contract_certify({"strategy": "orb_vwap", "parameter": "asian_min_or_ticks", "value": 15}, base_config=base_cfg)
    assert disabled_res["certified"] is False

    non_numeric_res = opt.stage_contract_certify({"strategy": "mtf_trend_scalper", "parameter": "min_adx", "value": "bad"}, base_config=base_cfg)
    assert non_numeric_res["certified"] is False
    assert opt.stage_contract_certify({"strategy": "mtf_trend_scalper", "parameter": "min_adx", "value": "nan"}, base_config=base_cfg)["certified"] is False
    assert opt._cross_param_violation("orb_vwap", "asian_min_or_ticks", 50.0, {"asian_enabled": True, "opening_range_enabled": False, "max_or_ticks": 40}) is not None


def test_apply_param_override_scopes_symbol_params_and_preserves_asian_mirror():
    cfg = {
        "strategies": {
            "strategies": [
                {
                    "name": "orb_vwap",
                    "enabled": True,
                    "params": {
                        "enabled_symbols": ["MCL"],
                        "asian_enabled": True,
                        "opening_range_enabled": False,
                        "min_or_ticks": 12,
                        "asian_min_or_ticks": 12,
                        "symbol_params": {
                            "MCL": {"asian_min_or_ticks": 12, "min_or_ticks": 12},
                            "MES": {"asian_min_or_ticks": 12, "min_or_ticks": 12},
                        },
                    },
                }
            ]
        }
    }
    assert opt.apply_param_override(cfg, "orb_vwap", "asian_min_or_ticks", 18) is True
    p = cfg["strategies"]["strategies"][0]["params"]
    assert p["asian_min_or_ticks"] == 18
    assert p["min_or_ticks"] == 18
    assert p["symbol_params"]["MCL"]["asian_min_or_ticks"] == 18
    assert p["symbol_params"]["MCL"]["min_or_ticks"] == 18
    # Unenabled symbol MES must remain untouched
    assert p["symbol_params"]["MES"]["asian_min_or_ticks"] == 12


def test_refresh_continuous_data_resolves_symbol_before_meta(monkeypatch, tmp_path):
    calls: list[str] = []

    class _FakeClient:
        def login(self):
            calls.append("login")
            return True

        def resolve_symbol(self, sym: str):
            calls.append(f"resolve:{sym}")
            return f"{sym}Z6"

        def get_contract_meta(self, sym: str):
            calls.append(f"meta:{sym}")
            if sym == "MES":
                return None
            return {"id": "CON.F.US.MES.Z26"}

    monkeypatch.setattr(opt, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        opt,
        "get_continuous_data_status",
        lambda max_stale_days=3: {
            "is_stale": True,
            "max_age_days": 10.0,
            "symbols": {"MES": {"latest_ts": "2026-10-01T00:00:00Z", "path": str(tmp_path / "mes.csv")}},
        },
    )
    monkeypatch.setenv("PROJECTX_API_KEY", "test-key")
    monkeypatch.setenv("TOPSTEPX_USERNAME", "test-user")
    monkeypatch.setattr("src.api.projectx_client.ProjectXClient", _FakeClient)
    monkeypatch.setattr("scripts.backfill_bars.fetch", lambda *_a, **_k: pd.DataFrame())
    monkeypatch.setattr("scripts.build_continuous_bars.main", lambda: 0)

    opt.refresh_continuous_data_if_stale(max_stale_days=3, allow_broker_backfill=True)
    assert calls.index("resolve:MES") < calls.index("meta:MESZ6")


def test_run_optimizer_reset_state_does_not_unlink_when_flock_blocked(monkeypatch, tmp_path):
    state_file = tmp_path / "state.json"
    state_file.write_text('{"keep": true}', encoding="utf-8")
    lock_file = tmp_path / "opt.lock"

    monkeypatch.setattr(opt, "STATE_FILE", state_file)
    monkeypatch.setattr(opt, "LOCK_FILE", lock_file)
    monkeypatch.setattr(opt, "_run_optimizer_locked", lambda **_k: (_ for _ in ()).throw(AssertionError("should not run")))

    def _raise_locked(*_a, **_k):
        raise BlockingIOError("held")

    monkeypatch.setattr(fcntl, "flock", _raise_locked)
    opt.run_optimizer(reset_state=True)
    assert state_file.exists()


def test_charting_normalize_and_records_utc_dedup():
    df = pd.DataFrame(
        {
            "timestamp": ["2026-04-30T14:01:00", "2026-04-30T14:00:00Z", "2026-04-30T14:01:00+00:00"],
            "open": [100.0, 99.0, 100.5],
            "high": [101.0, 100.0, 102.0],
            "low": [99.5, 98.5, 100.0],
            "close": [100.2, 99.5, 101.5],
            "volume": [10, 5, 20],
        }
    )
    norm = _normalize_bars(df)
    assert str(norm["timestamp"].dt.tz) == "UTC"
    assert len(norm) == 2
    records = bars_to_chart_records(df, limit=10)
    assert [r["time"] for r in records] == sorted({r["time"] for r in records})
    assert records[-1]["close"] == pytest.approx(101.5)


def test_supervisor_chart_overlay_clamping_and_15s_indicator_bucket(monkeypatch):
    sup = SupervisorAgent.__new__(SupervisorAgent)
    bars_df = _ohlcv_df(60)
    times = [int(pd.Timestamp(t).timestamp()) for t in bars_df["timestamp"]]
    min_t, max_t = times[0], times[-1]

    fake_data_agent = SimpleNamespace(
        get_chart_frame=lambda _f, limit=500: bars_df,
        get_latest_data=lambda: bars_df,
    )
    fake_strategy_agent = SimpleNamespace(
        get_chart_overlays=lambda _d: {
            "lines": [
                {
                    "id": "ema",
                    "points": [
                        {"time": min_t - 300, "value": 5490.0},
                        {"time": min_t, "value": 5500.0},
                        {"time": max_t, "value": 5501.0},
                        {"time": max_t + 300, "value": 5502.0},
                    ],
                }
            ],
            "levels": [
                {"id": "lvl", "price": 5500.0, "start_time": min_t - 600, "end_time": max_t + 600}
            ],
            "markers": [],
            "events": [],
            "state": {},
        }
    )
    sup.official_symbols = ["MES"]
    sup.data_agents = {"MES": fake_data_agent}
    sup.strategy_agents = {"MES": fake_strategy_agent}
    sup.active_positions = {}
    sup._state_lock = contextlib.nullcontext()
    sup._state_thread_lock = threading.RLock()
    sup._chart_position_overlays = lambda *_a, **_k: {"lines": [], "levels": [], "markers": []}
    sup._chart_events_for_symbol = lambda *_a, **_k: []

    payload = sup.get_chart_payload("MES", frame="1m", limit=60)
    line_pts = payload["overlays"]["lines"][0]["points"]
    assert all(min_t <= pt["time"] <= max_t for pt in line_pts)
    lvl = payload["overlays"]["levels"][0]
    assert lvl["start_time"] == min_t
    assert lvl["end_time"] == max_t

    calls = {"count": 0}

    def _ind(_latest):
        calls["count"] += 1
        return {"n": calls["count"]}

    fake_strat = SimpleNamespace(get_latest_indicators=_ind)
    now_t = [150.0]
    monkeypatch.setattr("time.time", lambda: now_t[0])
    assert sup._get_cached_status_indicators("MES", fake_strat) == {"n": 1}
    now_t[0] = 160.0  # Same 15s bucket (150 // 15 == 10 == 160 // 15)
    assert sup._get_cached_status_indicators("MES", fake_strat) == {"n": 1}
    now_t[0] = 166.0  # Next 15s bucket (166 // 15 == 11)
    assert sup._get_cached_status_indicators("MES", fake_strat) == {"n": 2}

    # NaN / None close must not crash or bypass 15s cache
    nan_df = bars_df.copy()
    nan_df.loc[nan_df.index[-1], "close"] = float("nan")
    sup.data_agents["MES"] = SimpleNamespace(get_chart_frame=lambda _f, limit=500: nan_df, get_latest_data=lambda: nan_df)
    assert sup._get_cached_status_indicators("MES", fake_strat) == {"n": 3}
    assert sup._get_cached_status_indicators("MES", fake_strat) == {"n": 3}


def test_dashboard_sanitize_and_http_error_contracts(tmp_path, monkeypatch):
    cleaned = dashboard._sanitize_json_value({"a": float("nan"), "b": [float("inf"), float("-inf"), 1.5], "c": {"x": 2.0}})
    assert cleaned == {"a": None, "b": [None, None, 1.5], "c": {"x": 2.0}}
    json.dumps(cleaned, allow_nan=False)

    status_path = tmp_path / "bot_status.json"
    status_path.write_text('{"running": true, "balance": NaN, "pnl": 10.0}', encoding="utf-8")
    stale_time = time.time() - 120.0
    import os
    os.utime(status_path, (stale_time, stale_time))

    monkeypatch.setattr(dashboard, "STATUS_FILE", status_path)
    monkeypatch.setattr(dashboard, "PASSWORD", "")

    class _BadLoop:
        pass

    mock_sup = SimpleNamespace(
        loop=MagicMock(),
        _flatten_all_emergency=lambda: None,
        risk_agent=SimpleNamespace(max_daily_loss=1000.0, _lock=threading.RLock()),
        account_id="ACC-1",
    )

    def _broken_run_coro(coro, _loop):
        if hasattr(coro, "close"):
            coro.close()
        raise RuntimeError("loop stopped")

    monkeypatch.setattr("asyncio.run_coroutine_threadsafe", _broken_run_coro)

    class _TestHandler(dashboard.Handler):
        supervisor = mock_sup

    server = ThreadingHTTPServer(("127.0.0.1", 0), _TestHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"

        with urlopen(f"{base}/api/status") as resp:
            assert resp.status == 200
            raw_body = resp.read().decode("utf-8")
            assert "NaN" not in raw_body
            data = json.loads(raw_body)
            assert data["running"] is False
            assert data["balance"] is None
            assert data["status_age_seconds"] >= 100.0

        req_flat = Request(
            f"{base}/api/flatten",
            data=b"{}",
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(HTTPError) as exc_flat:
            urlopen(req_flat)
        assert exc_flat.value.code == 503

        req_risk = Request(
            f"{base}/api/risk-config",
            data=b"[1, 2, 3]",
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(HTTPError) as exc_risk:
            urlopen(req_risk)
        assert exc_risk.value.code == 400
    finally:
        server.shutdown()
        server.server_close()


def test_mtf_trend_scalper_overrides_none_hours_nonfinite_and_1m_key():
    strat = MTFTrendScalperStrategy(
        "MESZ6",
        {
            "allowed_entry_hours_et": None,
            "symbol_params": {
                "MES": {"min_adx": 30.0},
                "MESZ6": {"min_adx": 38.0},
            },
        },
    )
    assert strat.min_adx == 38.0
    assert strat.allowed_entry_hours_et == []

    bars = _ohlcv_df(200)
    ind = bars.assign(adx=40.0, atr=2.0, ema_21=bars["close"], vwap=bars["close"])

    snap = strat.get_snapshot(len(bars) - 1, bars, ind)
    overlays = strat.get_chart_overlays(len(bars) - 1, bars, ind)
    assert snap["allowed_entry_hours_et"] == []
    assert overlays["state"]["allowed_entry_hours_et"] == []

    # Inf close must return None cleanly in on_bar
    bad_ind = ind.copy()
    bad_ind.loc[bad_ind.index[-1], "close"] = float("inf")
    assert strat.on_bar(len(bars) - 1, bars, bad_ind) is None

    # ltf_minutes=1 rolling window: repeated index=199 with advancing timestamps must not block
    s_1m = MTFTrendScalperStrategy(
        "MES",
        {
            "ltf_minutes": 1,
            "htf_minutes": 15,
            "min_htf_bars": 5,
            "allowed_entry_hours_et": [],
            "min_adx": 20.0,
        },
    )
    # Build 200 bars rising steadily on 15m so HTF is bullish, with last bar touching EMA21 and closing bullish
    bars_1m = _ohlcv_df(200, start="2026-04-30T14:00:00Z", base=5500.0)
    for i in range(200):
        c = 5500.0 + i * 0.25
        bars_1m.loc[i, ["open", "high", "low", "close", "price"]] = [c - 0.5, c + 0.5, c - 0.75, c, c]
    ind_1m = bars_1m.assign(adx=35.0, atr=2.0, ema_21=bars_1m["close"], vwap=bars_1m["close"])

    sig1 = s_1m.on_bar(199, bars_1m, ind_1m)
    assert sig1 is not None

    # Advance timestamps by 1 minute keeping fixed rolling index=199
    bars_next = bars_1m.assign(timestamp=bars_1m["timestamp"] + pd.Timedelta(minutes=1))
    ind_next = ind_1m.assign(timestamp=ind_1m["timestamp"] + pd.Timedelta(minutes=1))
    sig2 = s_1m.on_bar(199, bars_next, ind_next)
    assert sig2 is not None


def test_orb_vwap_pre_super_overrides_nan_and_ny_overlay_state():
    strat = ORBVWAPStrategy(
        "MESZ6",
        {
            "enabled": True,
            "symbol_params": {
                "MES": {"enabled": True, "min_or_ticks": 12},
                "MESZ6": {"enabled": False, "min_or_ticks": 20},
            },
        },
    )
    assert strat.enabled is False
    assert strat.min_or_ticks == 20
    assert strat.get_snapshot(0, pd.DataFrame(), pd.DataFrame())["status"] == "disabled"

    # Active NY ORB with NaN high on one bar must not poison _or_high
    ny_strat = ORBVWAPStrategy("MES", {"enabled": True, "tick_size": 0.25, "opening_range_enabled": True})
    bars = pd.DataFrame(
        [
            {"timestamp": "2026-04-30T13:31:00Z", "open": 5500.0, "high": 5502.0, "low": 5499.0, "close": 5501.0, "volume": 100},
            {"timestamp": "2026-04-30T13:32:00Z", "open": 5501.0, "high": float("nan"), "low": 5498.5, "close": 5500.0, "volume": 100},
        ]
    )
    ind = bars.copy()
    ind["vwap"] = 5500.0
    ny_strat.on_bar(0, bars, ind)
    ny_strat.on_bar(1, bars, ind)
    assert ny_strat._or_high == 5502.0
    assert ny_strat._or_low == 5499.0

    overlays = ny_strat.get_chart_overlays(1, bars, ind)
    state = overlays["state"]
    for key in ("opening_range_enabled", "range_locked", "opening_range_high", "opening_range_low", "range_ticks", "min_or_ticks", "fired"):
        assert key in state


def test_strategy_engine_null_params_and_disabled_overlay_gating():
    bars = _ohlcv_df(30)
    eng = StrategyEngine(
        "MGCG7",
        1,
        {"sl": 60, "tp": 150, "tick_size": 0.1},
        config={
            "strategies": [
                {"name": "orb_vwap", "enabled": True, "params": None},
            ]
        },
    )
    assert len(eng.strategies) == 1
    eng.strategies[0].enabled = False
    overlays = eng.get_chart_overlays(bars)
    assert overlays["lines"] == []
    assert overlays["levels"] == []
    assert overlays["state"] == {}
    summary = eng.get_summary(bars)
    assert summary["aggregate_indicators"]["status"] == "disabled"


def test_backtester_symbol_id_utc_and_optimizer_fast_stop_price_parity():
    bt = Backtester("MESZ6", initial_balance=50000, telemetry_enabled=False, routing_mode="optimizer_fast")
    info = bt.risk_agent.contract_meta["MESZ6"]
    assert info["symbolId"] == "F.US.MES"

    # Naive timestamp row in run_dataframe is localized UTC without error
    naive_bars = _ohlcv_df(20).drop(columns=["price"])
    naive_bars = naive_bars.assign(timestamp=naive_bars["timestamp"].dt.tz_localize(None).astype(str))
    res = bt.run_dataframe(naive_bars)
    assert isinstance(res, dict)

    # optimizer_fast rejects breached stop_price and breached target_price with stage=="bracket"
    breached_rej = bt._route_signal(
        {"strategy_name": "test", "side": "Buy", "quantity": 1, "sl_ticks": 40, "metadata": {"stop_price": 5505.0}},
        {"active_count": 0, "max_positions": 2, "current_price": 5500.0},
    )
    assert getattr(breached_rej, "stage", None) == "bracket"

    breached_tp_rej = bt._route_signal(
        {"strategy_name": "test", "side": "Buy", "quantity": 1, "sl_ticks": 40, "tp_ticks": 80, "metadata": {"target_price": 5499.0}},
        {"active_count": 0, "max_positions": 2, "current_price": 5500.0},
    )
    assert getattr(breached_tp_rej, "stage", None) == "bracket"

    # Consistent PF '--' check in dashboard HTML
    assert "PF ${Number.isFinite(Number(base.profit_factor)) && base.profit_factor !== null ? Number(base.profit_factor).toFixed(2) : '--'}" in dashboard.HTML

    captured_sl: list[int | None] = []
    orig_get_qty = bt.risk_agent.get_entry_quantity

    def _spy_get_qty(*args, **kwargs):
        captured_sl.append(kwargs.get("sl_ticks"))
        return orig_get_qty(*args, **kwargs)

    bt.risk_agent.get_entry_quantity = _spy_get_qty
    accepted = bt._route_signal(
        {"strategy_name": "test", "side": "Buy", "quantity": 1, "sl_ticks": 80, "metadata": {"stop_price": 5495.0}},
        {"active_count": 0, "max_positions": 2, "current_price": 5500.0},
    )
    assert getattr(accepted, "accepted", False) is True
    # (5500.0 - 5495.0) / 0.25 == 20 ticks
    assert captured_sl == [20]
