from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import pandas as pd

from src.agents.risk_agent import RiskAgent
from src.strategies.engine import StrategyEngine
from src.strategies.lw_vol_breakout import LWVolBreakoutStrategy

ET = ZoneInfo("America/New_York")


def _make_rth_day(
    day_str: str,
    *,
    open_price: float = 7000.0,
    high_offset: float = 20.0,
    low_offset: float = 20.0,
    close_price: float = 7000.0,
    n_bars: int = 390,
    volume: float = 100.0,
    bar_overrides: dict[int, tuple[float, float, float, float, float]] | None = None,
) -> list[dict]:
    """Generate 1m bars from 09:30 ET onward for a single RTH session."""
    start_et = datetime.fromisoformat(f"{day_str}T09:30:00").replace(tzinfo=ET)
    rows: list[dict] = []
    overrides = bar_overrides or {}
    for m in range(n_bars):
        dt_utc = (start_et + timedelta(minutes=m)).astimezone(timezone.utc)
        if m in overrides:
            o, h, l, c, v = overrides[m]
        else:
            o = open_price
            h = open_price + (high_offset if m == 100 else 1.0)
            l = open_price - (low_offset if m == 200 else 1.0)
            c = close_price if m == n_bars - 1 else open_price
            v = volume
        rows.append(
            {
                "timestamp": pd.Timestamp(dt_utc),
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
                "price": c,
            }
        )
    return rows


def _run_bars(strat: LWVolBreakoutStrategy, df: pd.DataFrame) -> list[tuple[int, object]]:
    sigs = []
    for i in range(len(df)):
        s = strat.on_bar(i, df, df)
        if s is not None:
            sigs.append((i, s))
    return sigs


def test_prev_tr_causal_and_gap_and_partial_day_guards():
    # Day 1 (Mon): 390 bars, range 40.0 (6980..7020), close 7005
    d1 = _make_rth_day("2026-12-07", open_price=7000.0, high_offset=20.0, low_offset=20.0, close_price=7005.0)
    # Day 2 (Tue): 390 bars, opens 7010, range 6990..7030 (rng=40, |H-prevC|=25, |L-prevC|=15 -> TR=40)
    d2 = _make_rth_day(
        "2026-12-08",
        open_price=7010.0,
        high_offset=20.0,
        low_offset=20.0,
        close_price=7015.0,
        bar_overrides={
            # Break above 7010 + 0.5*40 = 7030 on completed 5m bar 09:34 (m=4)
            4: (7025.0, 7035.0, 7024.0, 7033.0, 5000.0),
        },
    )
    # Day 3 (Wed): partial day (< 290 bars) should invalidate prior anchor
    d3 = _make_rth_day("2026-12-09", open_price=7020.0, n_bars=120)
    # Day 4 (Thu): after sparse day, prev_tr must be None -> no breakout allowed
    d4 = _make_rth_day(
        "2026-12-10",
        open_price=7020.0,
        bar_overrides={9: (7020.0, 7090.0, 7019.0, 7085.0, 5000.0)},
    )
    # Day 5 (next Thu, +7d gap > 4): also no prev_tr
    d5 = _make_rth_day(
        "2026-12-17",
        open_price=7020.0,
        bar_overrides={9: (7020.0, 7090.0, 7019.0, 7085.0, 5000.0)},
    )

    df = pd.DataFrame(d1 + d2 + d3 + d4 + d5)
    strat = LWVolBreakoutStrategy("MESH7", {"tick_size": 0.25, "k_mult": 0.5, "warmup_bars": 100})
    sigs = _run_bars(strat, df)

    assert len(sigs) == 1
    idx, sig = sigs[0]
    assert idx == len(d1) + 4
    assert sig.side == "Buy"
    assert sig.metadata["tday"] == "2026-12-08"
    assert sig.metadata["prev_tr"] == 40.0
    assert sig.metadata["breakout_level"] == 7030.0
    assert sig.metadata["atr_scaled_sl"] is True


def test_completed_5m_only_vwap_alignment_and_window_cutoff():
    d1 = _make_rth_day("2026-12-07", open_price=7000.0, high_offset=20.0, low_offset=20.0, close_price=7000.0)
    # PrevTR = 40 -> upper = 7020, lower = 6980
    d2 = _make_rth_day(
        "2026-12-08",
        open_price=7000.0,
        bar_overrides={
            # Non-5m bar (m=5 -> 09:35) above upper & VWAP -> must NOT fire
            5: (7015.0, 7030.0, 7014.0, 7025.0, 5000.0),
            # Heavy volume spike high at m=6 pushes VWAP well above 7020
            6: (7060.0, 7070.0, 7050.0, 7060.0, 100000.0),
            # Completed 5m bar m=9 (09:39) closes above upper 7020 BUT below VWAP -> must NOT fire
            9: (7021.0, 7024.0, 7020.0, 7022.0, 100.0),
            # Completed 5m bar m=274 (14:04 ET >= 14:00 cutoff) closes below lower & VWAP -> must NOT fire
            274: (6970.0, 6975.0, 6960.0, 6965.0, 500000.0),
        },
    )
    df = pd.DataFrame(d1 + d2)
    strat = LWVolBreakoutStrategy("MESH7", {"tick_size": 0.25, "k_mult": 0.5, "warmup_bars": 100})
    assert _run_bars(strat, df) == []

    # Now trigger a clean short breakout inside the window (m=14 -> 09:44 ET)
    d2_short = _make_rth_day(
        "2026-12-08",
        open_price=7000.0,
        bar_overrides={14: (6985.0, 6986.0, 6970.0, 6972.0, 5000.0)},
    )
    df_s = pd.DataFrame(d1 + d2_short)
    strat_s = LWVolBreakoutStrategy("MESH7", {"tick_size": 0.25, "k_mult": 0.5, "warmup_bars": 100})
    sigs = _run_bars(strat_s, df_s)
    assert len(sigs) == 1
    assert sigs[0][1].side == "Sell"


def test_once_per_day_lock_and_priming_retention_on_reject():
    d1 = _make_rth_day("2026-12-07", open_price=7000.0, high_offset=20.0, low_offset=20.0)
    d2 = _make_rth_day(
        "2026-12-08",
        open_price=7000.0,
        bar_overrides={
            9: (7020.0, 7030.0, 7019.0, 7025.0, 5000.0),
            14: (7025.0, 7035.0, 7024.0, 7032.0, 5000.0),
            19: (7030.0, 7040.0, 7029.0, 7038.0, 5000.0),
        },
    )
    df = pd.DataFrame(d1 + d2)

    # Live rejection (is_priming=False) unlocks retry on next completed 5m bar
    strat = LWVolBreakoutStrategy("MESH7", {"tick_size": 0.25, "k_mult": 0.5, "warmup_bars": 100})
    first_sig = None
    for i in range(len(d1) + 10):
        s = strat.on_bar(i, df, df)
        if s is not None:
            first_sig = s
    assert first_sig is not None
    strat.is_priming = False
    strat.on_signal_rejected(first_sig)
    # Next 5m bar (m=14) retries and fires
    retry_sigs = [strat.on_bar(i, df, df) for i in range(len(d1) + 10, len(d1) + 15)]
    retry_sigs = [s for s in retry_sigs if s is not None]
    assert len(retry_sigs) == 1

    # Priming rejection (is_priming=True) MUST KEEP _fired_day locked (no restart re-fire)
    strat_p = LWVolBreakoutStrategy("MESH7", {"tick_size": 0.25, "k_mult": 0.5, "warmup_bars": 100})
    strat_p.is_priming = True
    primed_sig = None
    for i in range(len(d1) + 10):
        s = strat_p.on_bar(i, df, df)
        if s is not None:
            primed_sig = s
            strat_p.on_signal_rejected(s)
    assert primed_sig is not None
    assert strat_p._fired_day == "2026-12-08"
    strat_p.is_priming = False
    later = [strat_p.on_bar(i, df, df) for i in range(len(d1) + 10, len(df))]
    assert all(s is None for s in later)


def test_stop_formula_wide_tp_and_15m_atr_convergence():
    # Two full days give >50 completed 15m bars (>14 required for Wilder ATR seed)
    d1 = _make_rth_day("2026-12-07", open_price=7000.0, high_offset=40.0, low_offset=40.0, close_price=7000.0)
    # PrevTR = 80.0 -> 0.5 * PrevTR = 40.0 pts (160t). 15m ATR is tiny (~2-6 pts) -> 2.5 * ATR dominates!
    d2 = _make_rth_day(
        "2026-12-08",
        open_price=7000.0,
        high_offset=2.0,
        low_offset=2.0,
        bar_overrides={9: (7042.0, 7046.0, 7041.0, 7045.0, 5000.0)},
    )
    df = pd.DataFrame(d1 + d2)
    strat = LWVolBreakoutStrategy(
        "MESH7",
        {
            "tick_size": 0.25,
            "k_mult": 0.5,
            "stop_prev_tr_mult": 0.5,
            "stop_atr_mult": 2.5,
            "min_stop_ticks": 10,
            "max_stop_ticks": 250,
            "tp_r_mult": 10.0,
            "min_tp_ticks": 1200,
            "warmup_bars": 100,
        },
    )
    sigs = _run_bars(strat, df)
    assert len(sigs) == 1
    sig = sigs[0][1]
    assert sig.metadata["atr_15m"] > 0
    expected_dist = min(0.5 * 80.0, 2.5 * sig.metadata["atr_15m"])
    expected_sl = max(10, min(250, int(-(-round(expected_dist / 0.25, 6) // 1))))
    assert sig.sl_ticks == expected_sl
    assert sig.tp_ticks == max(1200, int(round(expected_sl * 10.0)))
    assert sig.metadata["atr_scaled_sl"] is True

    snap = strat.get_snapshot(len(df) - 1, df, df)
    assert snap["strategy"] == "lw_vol_breakout"
    assert snap["prev_tr"] == 80.0
    assert snap["fired_today"] is True
    assert snap["atr_15m"] is not None


def test_engine_registry_and_risk_agent_t15_sizing():
    cfg = {
        "blender": {"mode": "priority_first", "multi_agree_bonus": 0.0},
        "direction_filters": {"lw_vol_breakout": ["buy", "sell"]},
        "strategies": [
            {
                "name": "lw_vol_breakout",
                "enabled": True,
                "priority": 150,
                "params": {
                    "enabled_symbols": ["MES", "MYM"],
                    "k_mult": 0.5,
                    "symbol_params": {
                        "MES": {"tick_size": 0.25, "max_stop_ticks": 250, "min_tp_ticks": 1200},
                        "MYM": {"tick_size": 1.0, "max_stop_ticks": 500, "min_tp_ticks": 2000},
                    },
                },
            }
        ],
    }
    eng_mes = StrategyEngine("MESH7", 1, {"sl": 40, "tp": 100, "tick_size": 0.25}, config=cfg)
    assert [s.name for s in eng_mes.strategies] == ["lw_vol_breakout"]
    assert eng_mes.strategies[0].enabled is True

    eng_mcl = StrategyEngine("MCLG7", 1, {"sl": 90, "tp": 220, "tick_size": 0.01}, config=cfg)
    assert eng_mcl.strategies[0].enabled is False

    ra = RiskAgent("31313443")
    ra.routing_config = {
        "risk_per_trade_pct": 0.5,
        "max_single_trade_risk_pct": 0.4,
        "daily_loss_halt": 650,
        "mll_scale_start_headroom": 1800,
        "mll_scale_min_mult": 0.45,
    }
    ra.max_daily_loss = Decimal("650")
    ra.daily_loss_halt = Decimal("650")
    ra.starting_balance = Decimal("50000")
    ra.minimum_balance = Decimal("48000")
    ra.current_balance = Decimal("49805.18")
    ra.unrealized_pnl = Decimal("0")
    ra.current_daily_pnl = Decimal("0")
    ra.commissions_config = {"MES": 0.61, "MYM": 0.61, "MCL": 0.86, "micro": 0.62}
    ra.register_contract("MESH7", {"tickSize": 0.25, "tickValue": 1.25, "description": "Micro E-mini S&P"})
    ra.register_contract("MYMH7", {"tickSize": 1.0, "tickValue": 0.50, "description": "Micro E-mini Dow"})

    # MES sl=166 -> $208.72/contract; at 0.50% of $49,805 ($249 budget, headroom $1755 -> 0.975x = $242.8) -> 1 contract
    assert ra.calculate_instrument_quantity("MESH7", sl_ticks=166, atr_scaled_sl=True) == 1
    # MYM sl=321 -> $161.72/contract -> 1 contract
    assert ra.calculate_instrument_quantity("MYMH7", sl_ticks=321, atr_scaled_sl=True) == 1
