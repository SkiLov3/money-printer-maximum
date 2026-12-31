import pandas as pd

from src.strategies.engine import StrategyEngine
from src.strategies.indicators import prepare_indicator_frame
from src.strategies.orb_vwap import ORBVWAPStrategy


def _orb_bars(signal_close=104.0, signal_volume=300, periods=18):
    timestamps = pd.date_range("2026-05-01 13:30:00", periods=periods, freq="1min")
    bars = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": [100.0] * periods,
            "high": [101.0] * periods,
            "low": [99.0] * periods,
            "close": [100.0] * periods,
            "price": [100.0] * periods,
            "volume": [100] * periods,
        }
    )
    bars.loc[15, ["open", "high", "low", "close", "price", "volume"]] = [
        101.25,
        signal_close + 0.25,
        101.0,
        signal_close,
        signal_close,
        signal_volume,
    ]
    if periods > 16:
        bars.loc[16, ["open", "high", "low", "close", "price", "volume"]] = [
            104.0,
            105.0,
            103.75,
            104.75,
            104.75,
            350,
        ]
    return bars


def _run_strategy(strategy, bars):
    indicators = prepare_indicator_frame(bars, tick_size=strategy.tick_size)
    signal = None
    for idx in range(len(bars)):
        current = strategy.on_bar(idx, bars, indicators)
        if current is not None:
            signal = current
            break
    return signal


def test_orb_vwap_breakout_emits_base_strategy_signal():
    strategy = ORBVWAPStrategy(
        "MNQM6",
        {
            "tick_size": 0.25,
            "quantity": 2,
            "opening_range_start_et": "09:30",
            "opening_range_end_et": "09:45",
            "trade_window_end_et": "10:30",
            "direction_mode": "breakout",
            "use_vwap_filter": True,
            "min_or_ticks": 4,
            "max_or_ticks": 20,
            "min_volume_ratio": 1.2,
            "target_mode": "risk_multiple",
            "risk_reward": 2.0,
        },
    )

    signal = _run_strategy(strategy, _orb_bars())

    assert signal is not None
    assert signal.strategy_name == "orb_vwap"
    assert signal.side == "Buy"
    assert signal.quantity == 2
    assert signal.sl_ticks == 9
    assert signal.tp_ticks == 18
    assert signal.metadata["setup_type"] == "breakout"
    assert signal.metadata["range_ticks"] == 8
    assert signal.metadata["volume_ratio"] >= 1.2


def test_orb_vwap_respects_volume_ratio_filter():
    strategy = ORBVWAPStrategy(
        "MNQM6",
        {
            "tick_size": 0.25,
            "min_or_ticks": 4,
            "max_or_ticks": 20,
            "min_volume_ratio": 2.0,
        },
    )

    bars = _orb_bars(signal_volume=100, periods=16)
    signal = _run_strategy(strategy, bars)

    assert signal is None
    indicators = prepare_indicator_frame(bars, 0.25)
    snapshot = strategy.get_snapshot(15, bars, indicators)
    assert snapshot["last_reject_reason"] == "volume ratio below threshold"


def test_orb_vwap_uses_symbol_range_overrides():
    strategy = ORBVWAPStrategy(
        "MNQM6",
        {
            "tick_size": 0.25,
            "min_or_ticks": 4,
            "max_or_ticks": 20,
            "min_volume_ratio": 1.0,
            "symbol_params": {"MNQ": {"min_or_ticks": 12, "max_or_ticks": 30}},
        },
    )

    signal = _run_strategy(strategy, _orb_bars())

    assert signal is None
    assert strategy.min_or_ticks == 12
    assert strategy.max_or_ticks == 30


def test_orb_vwap_allows_one_trade_per_session():
    strategy = ORBVWAPStrategy(
        "MNQM6",
        {
            "tick_size": 0.25,
            "min_or_ticks": 4,
            "max_or_ticks": 20,
            "min_volume_ratio": 1.0,
            "max_one_trade_per_session": True,
        },
    )
    bars = _orb_bars(periods=18)
    indicators = prepare_indicator_frame(bars, tick_size=0.25)
    signals = []

    for idx in range(len(bars)):
        signal = strategy.on_bar(idx, bars, indicators)
        if signal is not None:
            signals.append(signal)

    assert len(signals) == 1


def test_strategy_engine_registry_builds_orb_vwap():
    engine = StrategyEngine(
        symbol="MNQM6",
        default_qty=1,
        bracket={"sl": 40, "tp": 80, "tick_size": 0.25},
        config={
            "strategies": [
                {
                    "name": "orb_vwap",
                    "enabled": True,
                    "priority": 50,
                    "params": {"min_or_ticks": 4, "max_or_ticks": 20},
                }
            ]
        },
    )

    assert [strategy.name for strategy in engine.strategies] == ["orb_vwap"]


def test_orb_vwap_opening_range_disabled_emits_no_ny_signal():
    strategy = ORBVWAPStrategy(
        "MNQM6",
        {
            "tick_size": 0.25,
            "opening_range_enabled": False,
            "min_or_ticks": 4,
            "max_or_ticks": 20,
            "min_volume_ratio": 1.0,
        },
    )
    bars = _orb_bars()
    signal = _run_strategy(strategy, bars)
    assert signal is None
    assert strategy.opening_range_enabled is False


def test_orb_vwap_asian_symbol_overrides():
    params = {
        "asian_enabled": True,
        "symbol_params": {
            "MES": {"asian_enabled": False},
            "MCL": {"asian_enabled": True},
        },
    }
    strat_mes = ORBVWAPStrategy("MESZ6", params)
    assert strat_mes.asian_enabled is False

    strat_mcl = ORBVWAPStrategy("MCLX6", params)
    assert strat_mcl.asian_enabled is True


def test_orb_vwap_asian_or_lock_reconciles_backfilled_bars():
    strat = ORBVWAPStrategy(
        "MCLF7",
        {
            "tick_size": 0.01,
            "opening_range_enabled": False,
            "asian_enabled": True,
            "asian_opening_range_start_et": "18:00",
            "asian_opening_range_end_et": "18:10",
            "asian_trade_window_end_et": "20:30",
            "asian_min_or_ticks": 10,
            "asian_max_or_ticks": 100,
        },
    )
    # 18:00-18:10 ET (EST = UTC-5 -> 23:00-23:10 UTC)
    ts = pd.date_range("2026-12-14 23:00:00+00:00", periods=11, freq="1min")
    bars = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [77.30] * 11,
            "high": [77.40] * 11,
            "low": [77.25] * 11,
            "close": [77.32] * 11,
            "volume": [20] * 11,
        }
    )
    ind = prepare_indicator_frame(bars.copy(), tick_size=0.01)
    for idx in range(10):
        strat.on_bar(idx, bars, ind)
    assert strat._asian_or_high == 77.40
    assert strat._asian_range_locked is False

    # Simulate REST backfill updating throttled 18:00 ET opening bar high before 18:10 lock bar
    bars.loc[0, "high"] = 77.55
    ind.loc[0, "high"] = 77.55
    strat.on_bar(10, bars, ind)
    assert strat._asian_range_locked is True
    assert strat._asian_or_high == 77.55
    assert strat._asian_or_low == 77.25


def test_orb_vwap_asian_htf_filter_causal_60m_strict():
    # Build 60 hours of downtrending 1m bars leading into 2026-12-15 01:01 UTC (20:01 ET)
    start_ts = pd.Timestamp("2026-12-12 10:00:00+00:00")
    ts = pd.date_range(start_ts, pd.Timestamp("2026-12-15 01:01:00+00:00"), freq="1min")
    n = len(ts)
    # Monotonic downtrend so completed 60m close < ema21 < ema50
    closes = [82.0 - 0.0012 * i for i in range(n)]
    opens = closes[:]
    highs = [c + 0.02 for c in closes]
    lows = [c - 0.02 for c in closes]
    vols = [20.0] * n
    bars = pd.DataFrame(
        {"timestamp": ts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}
    )

    # Set Asian OR 18:00-18:09 ET (2026-12-14 23:00-23:09 UTC): [low=77.25, high=77.48]
    or_mask = (bars["timestamp"] >= pd.Timestamp("2026-12-14 23:00:00+00:00")) & (
        bars["timestamp"] < pd.Timestamp("2026-12-14 23:10:00+00:00")
    )
    bars.loc[or_mask, "open"] = 77.36
    bars.loc[or_mask, "high"] = 77.48
    bars.loc[or_mask, "low"] = 77.25
    bars.loc[or_mask, "close"] = 77.36

    # Set Buy fade reclaim signal at 20:01 ET (2026-12-15 01:01 UTC) with volume ratio > 2.0
    sig_mask = bars["timestamp"] == pd.Timestamp("2026-12-15 01:01:00+00:00")
    bars.loc[sig_mask, ["open", "high", "low", "close", "volume"]] = [77.24, 77.30, 77.20, 77.29, 250.0]

    # Also test zero lookahead: spike forming 01:00 bucket extreme high (would invert trend if leaked!)
    bars.loc[bars["timestamp"] == pd.Timestamp("2026-12-15 01:00:00+00:00"), "close"] = 99.0

    ind = prepare_indicator_frame(bars.copy(), tick_size=0.01)
    base_params = {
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
    }

    # With HTF filter enabled (60m): Buy fade blocked against bearish 60m trend, _asian_fired_session stays unset
    strat_h60 = ORBVWAPStrategy("MCLF7", {**base_params, "asian_htf_filter_minutes": 60})
    sig_idx = int(bars.index[sig_mask][0])
    for idx in range(sig_idx + 1):
        out = strat_h60.on_bar(idx, bars, ind)
        assert out is None
    assert strat_h60._asian_last_reject_reason == "asian buy blocked by bearish 60m HTF trend"
    assert strat_h60._asian_fired_session is None

    # Default (0 = disabled) still fires the Buy fade
    strat_off = ORBVWAPStrategy("MCLF7", {**base_params, "asian_htf_filter_minutes": 0})
    sigs = [strat_off.on_bar(idx, bars, ind) for idx in range(sig_idx + 1)]
    assert any(s is not None and s.side == "Buy" for s in sigs)

    # Sell fade in bearish 60m trend is NOT blocked
    bars_sell = bars.copy()
    bars_sell.loc[sig_mask, ["open", "high", "low", "close", "volume"]] = [77.49, 77.52, 77.42, 77.44, 250.0]
    ind_sell = prepare_indicator_frame(bars_sell.copy(), tick_size=0.01)
    strat_sell = ORBVWAPStrategy("MCLF7", {**base_params, "asian_htf_filter_minutes": 60})
    sigs_sell = [strat_sell.on_bar(idx, bars_sell, ind_sell) for idx in range(sig_idx + 1)]
    assert any(s is not None and s.side == "Sell" for s in sigs_sell)


