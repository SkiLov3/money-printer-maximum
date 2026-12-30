from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from .base import BaseStrategy, StrategySignal

_ET_TZ = ZoneInfo("America/New_York")


class LWVolBreakoutStrategy(BaseStrategy):
    """Larry Williams / Toby Crabel Volatility Expansion Breakout.

    Once per Globex session during RTH on a completed 5-minute bar:
      - Upper breakout level = RTH_Open + k_mult * PrevTR
      - Lower breakout level = RTH_Open - k_mult * PrevTR
      - Long  if 5m Close > Upper AND 5m Close > RTH_VWAP
      - Short if 5m Close < Lower AND 5m Close < RTH_VWAP
      - Stop distance = min(stop_prev_tr_mult * PrevTR, stop_atr_mult * ATR_15m)
      - Wide TP bracket (tp_r_mult * sl_ticks, floored at min_tp_ticks) so trades
        normally ride to the supervisor's proactive EOD flatten (15:53 ET).

    All state (PrevTR, RTH VWAP, 15m Wilder ATR(14)) is strictly causal, gap-guarded,
    and updated incrementally in O(1) per completed 1m bar.
    """

    name = "lw_vol_breakout"
    warmup_bars = 300

    def __init__(self, symbol: str, params: dict[str, Any] | None = None):
        super().__init__(symbol, params)
        self.tick_size = float(self.params.get("tick_size", 0.25))
        self.quantity = int(self.params.get("quantity", 1))
        self.k_mult = float(self.params.get("k_mult", 0.5))
        self.rth_start_et = str(self.params.get("rth_start_et", "09:30"))
        self.rth_end_et = str(self.params.get("rth_end_et", "16:00"))
        self.entry_start_offset_minutes = int(self.params.get("entry_start_offset_minutes", 5))
        self.last_entry_et = str(self.params.get("last_entry_et", "14:00"))
        self.min_rth_bars_prev_day = int(self.params.get("min_rth_bars_prev_day", 290))
        self.max_gap_days = int(self.params.get("max_gap_days", 4))
        self.open_tolerance_minutes = int(self.params.get("open_tolerance_minutes", 5))
        self.stop_prev_tr_mult = float(self.params.get("stop_prev_tr_mult", 0.5))
        self.stop_atr_mult = float(self.params.get("stop_atr_mult", 2.5))
        self.min_stop_ticks = int(self.params.get("min_stop_ticks", 10))
        self.max_stop_ticks = int(self.params.get("max_stop_ticks", 250))
        self.tp_r_mult = float(self.params.get("tp_r_mult", 10.0))
        self.min_tp_ticks = int(self.params.get("min_tp_ticks", 1200))
        raw_sides = self.params.get("allowed_sides") or ["buy", "sell"]
        self.allowed_sides = {str(s).strip().lower() for s in raw_sides}

        self._rth_start_min = self._parse_hhmm(self.rth_start_et)
        self._rth_end_min = self._parse_hhmm(self.rth_end_et)
        self._last_entry_min = self._parse_hhmm(self.last_entry_et)
        self.reset()

    @staticmethod
    def _parse_hhmm(raw: str) -> int:
        parts = str(raw).strip().split(":")
        return int(parts[0]) * 60 + int(parts[1])

    @staticmethod
    def _to_utc_datetime(value: Any) -> datetime | None:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return None
        try:
            if isinstance(value, pd.Timestamp):
                if pd.isna(value):
                    return None
                dt = value.to_pydatetime()
            elif isinstance(value, datetime):
                dt = value
            else:
                ts = pd.to_datetime(value, utc=True, errors="coerce")
                if pd.isna(ts):
                    return None
                dt = ts.to_pydatetime()
            if dt.tzinfo is None:
                return dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            return None

    @staticmethod
    def _safe_float(value: Any, default: float | None = None) -> float | None:
        if value is None:
            return default
        try:
            fval = float(value)
        except (TypeError, ValueError):
            return default
        return fval if math.isfinite(fval) else default

    def reset(self) -> None:
        self._last_processed_ts: datetime | None = None
        # Daily / RTH state
        self._cur_tday_date: date | None = None
        self._cur_tday_str: str | None = None
        self._cur_day_total_bars: int = 0
        self._prior_rth: dict[str, Any] | None = None
        self._prev_tr: float | None = None
        self._rth_open: float | None = None
        self._rth_high: float | None = None
        self._rth_low: float | None = None
        self._rth_close: float | None = None
        self._rth_bars: int = 0
        self._vwap_cum_pv: float = 0.0
        self._vwap_cum_v: float = 0.0
        self._rth_vwap: float | None = None
        self._last_close: float | None = None
        self._fired_day: str | None = None
        self._last_reject_reason: str | None = None
        # Incremental 15m Wilder ATR(14) state
        self._cur_15m_bucket: int | None = None
        self._last_closed_15m_bucket: int | None = None
        self._b15_open: float | None = None
        self._b15_high: float | None = None
        self._b15_low: float | None = None
        self._b15_close: float | None = None
        self._prev_15m_close: float | None = None
        self._tr15_seed: list[float] = []
        self._atr_15m: float | None = None

    def get_description(self) -> str:
        return (
            f"LW Volatility Expansion Breakout ({self.symbol}) - "
            f"RTH Open +/- {self.k_mult}x PrevTR + VWAP, "
            f"Stop min({self.stop_prev_tr_mult}x PrevTR, {self.stop_atr_mult}x 15m ATR), "
            f"window {self.rth_start_et}+{self.entry_start_offset_minutes}m..{self.last_entry_et} ET"
        )

    def _finalize_15m_bucket(self) -> None:
        if (
            self._cur_15m_bucket is None
            or self._cur_15m_bucket == self._last_closed_15m_bucket
            or self._b15_high is None
            or self._b15_low is None
            or self._b15_close is None
        ):
            return
        rng = self._b15_high - self._b15_low
        if self._prev_15m_close is not None:
            tr = max(
                rng,
                abs(self._b15_high - self._prev_15m_close),
                abs(self._b15_low - self._prev_15m_close),
            )
        else:
            tr = rng
        if self._atr_15m is None:
            self._tr15_seed.append(tr)
            if len(self._tr15_seed) >= 14:
                self._atr_15m = sum(self._tr15_seed[-14:]) / 14.0
        else:
            self._atr_15m = self._atr_15m * (13.0 / 14.0) + tr * (1.0 / 14.0)
        self._prev_15m_close = self._b15_close
        self._last_closed_15m_bucket = self._cur_15m_bucket

    def _roll_day(self, new_date: date) -> None:
        if self._cur_tday_date is not None:
            if (
                self._rth_bars >= self.min_rth_bars_prev_day
                and self._rth_open is not None
                and self._rth_high is not None
                and self._rth_low is not None
                and self._rth_close is not None
            ):
                rng = self._rth_high - self._rth_low
                if (
                    self._prior_rth is not None
                    and (self._cur_tday_date - self._prior_rth["date"]).days <= self.max_gap_days
                ):
                    prev_c = self._prior_rth["close"]
                    tr = max(rng, abs(self._rth_high - prev_c), abs(self._rth_low - prev_c))
                else:
                    tr = rng
                self._prior_rth = {
                    "date": self._cur_tday_date,
                    "tr": tr,
                    "close": self._rth_close,
                    "high": self._rth_high,
                    "low": self._rth_low,
                }
            elif self._cur_day_total_bars >= 60:
                # Sparse/corrupted day invalidates prior-day anchor to avoid bridging stale TR.
                self._prior_rth = None

        self._cur_tday_date = new_date
        self._cur_tday_str = new_date.isoformat()
        self._cur_day_total_bars = 0
        self._rth_open = None
        self._rth_high = None
        self._rth_low = None
        self._rth_close = None
        self._rth_bars = 0
        self._vwap_cum_pv = 0.0
        self._vwap_cum_v = 0.0
        self._rth_vwap = None

        if (
            self._prior_rth is not None
            and (new_date - self._prior_rth["date"]).days <= self.max_gap_days
        ):
            self._prev_tr = float(self._prior_rth["tr"])
        else:
            self._prev_tr = None

    def _ingest_bar(self, row: Any) -> tuple[datetime, datetime, int] | None:
        raw_ts = row.get("timestamp") if hasattr(row, "get") else None
        utc_dt = self._to_utc_datetime(raw_ts)
        if utc_dt is None:
            return None
        op = self._safe_float(row.get("open"))
        hi = self._safe_float(row.get("high"))
        lo = self._safe_float(row.get("low"))
        cl = self._safe_float(row.get("close", row.get("price")))
        vol = self._safe_float(row.get("volume"), 0.0) or 0.0
        if op is None or hi is None or lo is None or cl is None:
            return None
        vol = max(0.0, vol)

        et_dt = utc_dt.astimezone(_ET_TZ)
        et_min = et_dt.hour * 60 + et_dt.minute
        tday_date = (et_dt + timedelta(hours=6)).date()

        # 1. Roll Globex day if needed (finalizes completed prior RTH day)
        if self._cur_tday_date is None or tday_date != self._cur_tday_date:
            self._roll_day(tday_date)
        self._cur_day_total_bars += 1

        # 2. Update incremental 15m Wilder ATR(14) (completed buckets only)
        bucket_id = int(utc_dt.timestamp()) // 900
        if self._cur_15m_bucket is None:
            self._cur_15m_bucket = bucket_id
            self._b15_open = op
            self._b15_high = hi
            self._b15_low = lo
            self._b15_close = cl
        elif bucket_id != self._cur_15m_bucket:
            self._finalize_15m_bucket()
            self._cur_15m_bucket = bucket_id
            self._b15_open = op
            self._b15_high = hi
            self._b15_low = lo
            self._b15_close = cl
        else:
            self._b15_high = max(self._b15_high if self._b15_high is not None else hi, hi)
            self._b15_low = min(self._b15_low if self._b15_low is not None else lo, lo)
            self._b15_close = cl

        if et_dt.minute % 15 == 14:
            self._finalize_15m_bucket()

        # 3. Update RTH OHLC & causal running RTH VWAP
        if self._rth_start_min <= et_min < self._rth_end_min:
            if self._rth_open is None and (et_min - self._rth_start_min) <= self.open_tolerance_minutes:
                self._rth_open = op
            self._rth_high = hi if self._rth_high is None else max(self._rth_high, hi)
            self._rth_low = lo if self._rth_low is None else min(self._rth_low, lo)
            self._rth_close = cl
            self._rth_bars += 1

            tp = (hi + lo + cl) / 3.0
            self._vwap_cum_pv += tp * vol
            self._vwap_cum_v += vol
            if self._vwap_cum_v > 0:
                self._rth_vwap = self._vwap_cum_pv / self._vwap_cum_v

        self._last_close = cl
        self._last_processed_ts = utc_dt
        return utc_dt, et_dt, et_min

    def _rebuild_prefix(self, bars: pd.DataFrame, end_exclusive: int) -> None:
        prev_fired_day = self._fired_day
        self.reset()
        for i in range(max(0, end_exclusive)):
            self._ingest_bar(bars.iloc[i])
        if prev_fired_day is not None and prev_fired_day == self._cur_tday_str:
            self._fired_day = prev_fired_day

    def sync_from_bars(self, bars: pd.DataFrame) -> None:
        """Rebuild causal RTH/15m-ATR state after REST backfill while preserving daily fire lock."""
        if bars is None or bars.empty:
            return
        self._rebuild_prefix(bars, len(bars))

    def _current_levels(self) -> tuple[float | None, float | None]:
        if self._rth_open is None or self._prev_tr is None or self._prev_tr <= 0:
            return None, None
        return (
            self._rth_open + self.k_mult * self._prev_tr,
            self._rth_open - self.k_mult * self._prev_tr,
        )

    def _estimated_stop_ticks(self) -> int | None:
        if self._prev_tr is None or self._prev_tr <= 0 or self.tick_size <= 0:
            return None
        prev_tr_stop = self.stop_prev_tr_mult * self._prev_tr
        if self._atr_15m is not None and math.isfinite(self._atr_15m) and self._atr_15m > 0:
            stop_dist = min(prev_tr_stop, self.stop_atr_mult * self._atr_15m)
        else:
            stop_dist = prev_tr_stop
        return max(
            self.min_stop_ticks,
            min(self.max_stop_ticks, int(math.ceil(round(stop_dist / self.tick_size, 6)))),
        )

    def on_bar(self, index, bars, indicators) -> StrategySignal | None:
        if not self.enabled or bars is None or bars.empty or self.tick_size <= 0:
            return None
        if index < 0 or index >= len(bars):
            return None

        row = bars.iloc[index]
        cur_ts = self._to_utc_datetime(row.get("timestamp") if hasattr(row, "get") else None)
        if cur_ts is None:
            return None

        if self._last_processed_ts is not None:
            if cur_ts == self._last_processed_ts:
                return None
            if cur_ts < self._last_processed_ts:
                self._rebuild_prefix(bars, index)
        elif index > 0:
            # Cold single-bar call without prior prime: replay prior bars silently for state.
            self._rebuild_prefix(bars, index)

        ingested = self._ingest_bar(row)
        if ingested is None:
            return None
        _, _, et_min = ingested

        if index < self.warmup_bars:
            self._last_reject_reason = "warming up"
            return None

        # Evaluate strictly on completed 5-minute RTH bars inside entry window
        first_bar_min = self._rth_start_min + self.entry_start_offset_minutes - 1
        if et_min < first_bar_min or et_min >= self._last_entry_min:
            self._last_reject_reason = "outside entry window"
            return None
        if et_min % 5 != 4:
            return None
        if self._fired_day == self._cur_tday_str:
            self._last_reject_reason = "already fired today"
            return None
        if self._prev_tr is None or self._prev_tr <= 0:
            self._last_reject_reason = "prev_tr unavailable"
            return None
        if self._rth_open is None:
            self._last_reject_reason = "rth_open unavailable"
            return None
        if self._rth_vwap is None or self._last_close is None:
            self._last_reject_reason = "rth_vwap unavailable"
            return None

        upper_lvl, lower_lvl = self._current_levels()
        if upper_lvl is None or lower_lvl is None:
            return None

        close = self._last_close
        vwap = self._rth_vwap
        side: str | None = None
        if close > upper_lvl and close > vwap and "buy" in self.allowed_sides:
            side = "Buy"
        elif close < lower_lvl and close < vwap and "sell" in self.allowed_sides:
            side = "Sell"

        if side is None:
            self._last_reject_reason = "no breakout with vwap alignment"
            return None

        sl_ticks = self._estimated_stop_ticks()
        if sl_ticks is None or sl_ticks <= 0:
            self._last_reject_reason = "invalid stop ticks"
            return None
        tp_ticks = max(self.min_tp_ticks, int(round(sl_ticks * self.tp_r_mult)))

        breakout_level = upper_lvl if side == "Buy" else lower_lvl
        self._fired_day = self._cur_tday_str
        self._last_reject_reason = None

        return StrategySignal(
            strategy_name=self.name,
            side=side,
            quantity=self.quantity,
            sl_ticks=sl_ticks,
            tp_ticks=tp_ticks,
            confidence=0.75,
            reason=(
                f"LW VB {side}: close {close:.2f} {'above' if side == 'Buy' else 'below'} "
                f"{breakout_level:.2f} (open {self._rth_open:.2f} +/- {self.k_mult}x PrevTR {self._prev_tr:.2f}) "
                f"& VWAP {vwap:.2f}, SL={sl_ticks}t, TP={tp_ticks}t"
            ),
            metadata={
                "tday": self._cur_tday_str,
                "prev_tr": round(self._prev_tr, 4),
                "rth_open": round(self._rth_open, 4),
                "breakout_level": round(breakout_level, 4),
                "rth_vwap": round(vwap, 4),
                "atr_15m": round(self._atr_15m or 0.0, 4),
                "atr_scaled_sl": True,
                "session_window": "NY",
            },
        )

    def on_signal_rejected(self, signal: Any) -> None:
        """Unlock daily flag only for live rejections (never during priming replay)."""
        if self.is_priming:
            return
        metadata = (signal.metadata if hasattr(signal, "metadata") else signal.get("metadata")) or {}
        if metadata.get("tday") == self._fired_day:
            self._fired_day = None

    def get_snapshot(self, index, bars, indicators) -> dict[str, Any]:
        upper_lvl, lower_lvl = self._current_levels()
        est_sl = self._estimated_stop_ticks()
        in_window = False
        if bars is not None and not bars.empty and 0 <= index < len(bars):
            utc_dt = self._to_utc_datetime(bars.iloc[index].get("timestamp"))
            if utc_dt is not None:
                et_dt = utc_dt.astimezone(_ET_TZ)
                et_min = et_dt.hour * 60 + et_dt.minute
                first_bar_min = self._rth_start_min + self.entry_start_offset_minutes - 1
                in_window = first_bar_min <= et_min < self._last_entry_min
        return {
            "status": "Active" if self.enabled else "disabled",
            "enabled": self.enabled,
            "strategy": self.name,
            "k_mult": self.k_mult,
            "tday": self._cur_tday_str,
            "prev_tr": round(self._prev_tr, 4) if self._prev_tr is not None else None,
            "rth_open": round(self._rth_open, 4) if self._rth_open is not None else None,
            "upper_level": round(upper_lvl, 4) if upper_lvl is not None else None,
            "lower_level": round(lower_lvl, 4) if lower_lvl is not None else None,
            "rth_vwap": round(self._rth_vwap, 4) if self._rth_vwap is not None else None,
            "atr_15m": round(self._atr_15m, 4) if self._atr_15m is not None else None,
            "est_stop_ticks": est_sl,
            "fired_today": self._fired_day == self._cur_tday_str and self._cur_tday_str is not None,
            "fired_day": self._fired_day,
            "in_entry_window": in_window,
            "rth_bars_today": self._rth_bars,
            "entry_window": f"{self.rth_start_et}+{self.entry_start_offset_minutes}m..{self.last_entry_et} ET",
            "last_reject_reason": self._last_reject_reason,
        }

    def get_chart_overlays(self, index, bars, indicators) -> dict[str, Any]:
        if not self.enabled or bars is None or bars.empty:
            return {"lines": [], "levels": [], "markers": [], "events": [], "state": {}}
        from src.charting import chart_time

        safe_idx = min(int(index), len(bars) - 1)
        start_time = chart_time(bars.iloc[0].get("timestamp"))
        end_time = chart_time(bars.iloc[safe_idx].get("timestamp"))
        upper_lvl, lower_lvl = self._current_levels()
        levels: list[dict[str, Any]] = []

        if upper_lvl is not None:
            levels.append(
                {
                    "id": "lw_upper",
                    "label": f"LW Upper ({self.k_mult}x)",
                    "price": float(upper_lvl),
                    "start_time": start_time,
                    "end_time": end_time,
                    "color": "#22c55e",
                    "style": "dashed",
                    "width": 2,
                }
            )
        if lower_lvl is not None:
            levels.append(
                {
                    "id": "lw_lower",
                    "label": f"LW Lower ({self.k_mult}x)",
                    "price": float(lower_lvl),
                    "start_time": start_time,
                    "end_time": end_time,
                    "color": "#ef4444",
                    "style": "dashed",
                    "width": 2,
                }
            )
        if self._rth_open is not None:
            levels.append(
                {
                    "id": "lw_rth_open",
                    "label": "RTH Open",
                    "price": float(self._rth_open),
                    "start_time": start_time,
                    "end_time": end_time,
                    "color": "#94a3b8",
                    "style": "dotted",
                    "width": 1,
                }
            )
        if self._rth_vwap is not None:
            levels.append(
                {
                    "id": "lw_rth_vwap",
                    "label": "RTH VWAP",
                    "price": float(self._rth_vwap),
                    "start_time": start_time,
                    "end_time": end_time,
                    "color": "#38bdf8",
                    "style": "solid",
                    "width": 2,
                }
            )

        return {
            "lines": [],
            "levels": levels,
            "markers": [],
            "events": [],
            "state": self.get_snapshot(safe_idx, bars, indicators),
        }
