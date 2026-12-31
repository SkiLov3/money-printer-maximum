from __future__ import annotations

import math
import zoneinfo
from datetime import time, timedelta, timezone
from typing import Any

import pandas as pd

from .base import BaseStrategy, StrategySignal


class ORBVWAPStrategy(BaseStrategy):
    name = "orb_vwap"
    warmup_bars = 0

    def __init__(self, symbol: str, params: dict[str, Any] | None = None):
        super().__init__(symbol, self._apply_symbol_overrides_for_symbol(symbol, params or {}))
        self.warmup_bars = int(self.params.get("warmup_bars", 0))
        self.tick_size = float(self.params.get("tick_size", 0.25))
        self.quantity = int(self.params.get("quantity", 1))
        self.base_sl_ticks = int(self.params.get("sl_ticks", 40))
        self.base_tp_ticks = int(self.params.get("tp_ticks", 80))

        # ── NY Session Parameters ──
        self.opening_range_enabled = bool(self.params.get("opening_range_enabled", True))
        self.opening_range_start = self._parse_et_time(self.params.get("opening_range_start_et", "09:30"))
        self.opening_range_end = self._parse_et_time(self.params.get("opening_range_end_et", "09:45"))
        self.trade_window_end = self._parse_et_time(self.params.get("trade_window_end_et", "11:00"))
        self.direction_mode = str(self.params.get("direction_mode", "breakout")).strip().lower()
        if self.direction_mode not in {"breakout", "fade", "both"}:
            self.direction_mode = "breakout"
        self.use_vwap_filter = bool(self.params.get("use_vwap_filter", True))
        self.use_ema200_filter = bool(self.params.get("use_ema200_filter", False))
        self.min_or_ticks = int(self.params.get("min_or_ticks", 8))
        self.max_or_ticks = int(self.params.get("max_or_ticks", 120))
        self.volume_lookback_bars = int(self.params.get("volume_lookback_bars", 20))
        self.min_volume_ratio = float(self.params.get("min_volume_ratio", 1.0))
        self.breakout_buffer_ticks = int(self.params.get("breakout_buffer_ticks", 1))
        self.fade_reclaim_ticks = int(self.params.get("fade_reclaim_ticks", 0))
        self.stop_buffer_ticks = int(self.params.get("stop_buffer_ticks", self.breakout_buffer_ticks))
        self.target_mode = str(self.params.get("target_mode", "risk_multiple")).strip().lower()
        self.risk_reward = float(self.params.get("risk_reward", self.params.get("target_r_multiple", 2.0)))
        self.fixed_target_ticks = int(self.params.get("fixed_target_ticks", self.params.get("target_ticks", self.base_tp_ticks)))
        self.min_target_ticks = int(self.params.get("min_target_ticks", 1))
        self.max_target_ticks = int(self.params.get("max_target_ticks", 0) or 0)
        self.max_one_trade_per_session = bool(self.params.get("max_one_trade_per_session", True))
        self.holiday_standdown_dates = set(self.params.get("holiday_standdown_dates", []))

        # ── Asian Session Parameters ──
        self.asian_enabled = bool(self.params.get("asian_enabled", False))
        self.asian_or_start = self._parse_et_time(self.params.get("asian_opening_range_start_et", "18:00"))
        self.asian_or_end = self._parse_et_time(self.params.get("asian_opening_range_end_et", "18:10"))
        self.asian_trade_end = self._parse_et_time(self.params.get("asian_trade_window_end_et", "23:00"))
        asian_dir = str(self.params.get("asian_direction_mode", self.direction_mode)).strip().lower()
        self.asian_direction_mode = asian_dir if asian_dir in {"breakout", "fade", "both"} else self.direction_mode
        self.asian_risk_reward = float(self.params.get("asian_risk_reward", self.risk_reward))
        self.asian_min_or_ticks = int(self.params.get("asian_min_or_ticks", self.min_or_ticks))
        self.asian_max_or_ticks = int(self.params.get("asian_max_or_ticks", self.max_or_ticks))
        self.asian_min_volume_ratio = float(self.params.get("asian_min_volume_ratio", self.min_volume_ratio))
        self.asian_stop_buffer_ticks = int(self.params.get("asian_stop_buffer_ticks", self.stop_buffer_ticks))
        self.asian_breakout_buffer_ticks = int(self.params.get("asian_breakout_buffer_ticks", self.breakout_buffer_ticks))
        self.asian_fade_reclaim_ticks = int(self.params.get("asian_fade_reclaim_ticks", self.fade_reclaim_ticks))
        self.asian_use_vwap_filter = bool(self.params.get("asian_use_vwap_filter", False))
        self.asian_use_ema200_filter = bool(self.params.get("asian_use_ema200_filter", False))
        self.asian_htf_filter_minutes = max(0, int(self.params.get("asian_htf_filter_minutes", 0) or 0))
        self.asian_htf_ema_fast = max(1, int(self.params.get("asian_htf_ema_fast", 21) or 21))
        self.asian_htf_ema_slow = max(
            self.asian_htf_ema_fast + 1,
            int(self.params.get("asian_htf_ema_slow", 50) or 50),
        )

        self.reset()

    @classmethod
    def _apply_symbol_overrides_for_symbol(cls, symbol: str, params: dict[str, Any]) -> dict[str, Any]:
        return cls._merge_symbol_params(symbol, params)

    def _apply_symbol_overrides(self, params: dict[str, Any]) -> dict[str, Any]:
        return self._apply_symbol_overrides_for_symbol(self.symbol, params)

    def _parse_et_time(self, value: Any) -> time:
        if isinstance(value, time):
            return value
        parts = str(value).strip().split(":")
        if len(parts) < 2:
            raise ValueError(f"Expected HH:MM ET time, got {value!r}")
        return time(hour=int(parts[0]), minute=int(parts[1]))

    def reset(self) -> None:
        # NY state
        self._session_key: str | None = None
        self._or_high: float | None = None
        self._or_low: float | None = None
        self._range_locked = False
        self._fired_session: str | None = None
        self._last_reject_reason: str | None = None
        # Asian state
        self._asian_session_key: str | None = None
        self._asian_or_high: float | None = None
        self._asian_or_low: float | None = None
        self._asian_range_locked = False
        self._asian_fired_session: str | None = None
        self._asian_last_reject_reason: str | None = None

    def get_description(self) -> str:
        desc = (
            "Opening Range Breakout/VWAP: build the ET opening range, then take one "
            f"{self.direction_mode} setup before {self.trade_window_end.strftime('%H:%M')} ET "
            "when range, VWAP/EMA, and volume filters align."
        )
        if self.asian_enabled:
            desc += (
                f" Asian session: {self.asian_direction_mode} mode, "
                f"{self.asian_or_start.strftime('%H:%M')}-{self.asian_trade_end.strftime('%H:%M')} ET."
            )
        return desc

    # ── Timestamp Helpers ──

    def _timestamp_et(self, value) -> pd.Timestamp | None:
        if value is None or pd.isna(value):
            return None
        try:
            val = None
            try:
                val = float(value)
            except (ValueError, TypeError):
                pass
            if val is not None:
                if val > 1e16:
                    ts = pd.to_datetime(val, unit='ns', utc=True)
                elif val > 1e13:
                    ts = pd.to_datetime(val, unit='us', utc=True)
                elif val > 1e10:
                    ts = pd.to_datetime(val, unit='ms', utc=True)
                elif val > 1e8:
                    ts = pd.to_datetime(val, unit='s', utc=True)
                else:
                    return None
            else:
                ts = pd.to_datetime(value)
                if ts is None or pd.isna(ts):
                    return None
                if ts.tzinfo is None:
                    ts = ts.tz_localize("UTC")
                else:
                    ts = ts.tz_convert("UTC")
            return ts.tz_convert("America/New_York")
        except (TypeError, ValueError, OverflowError):
            return None

    def _session_for_timestamp(self, et: pd.Timestamp) -> str:
        return et.date().isoformat()

    def _asian_session_for_timestamp(self, et: pd.Timestamp) -> str:
        """Asian session key that groups evening + early morning into one session.
        Bars at 18:00+ ET use current date; bars before 06:00 ET use previous date."""
        if et.hour < 6:
            return (et.date() - timedelta(days=1)).isoformat() + "_asian"
        return et.date().isoformat() + "_asian"

    def _get_session_regime(self, row) -> str:
        """Determine the current session regime from a bar's timestamp."""
        raw_ts = row.get("timestamp")
        if raw_ts is None or pd.isna(raw_ts):
            return "OUT"
        try:
            val = None
            try:
                val = float(raw_ts)
            except (ValueError, TypeError):
                pass
            if val is not None:
                if val > 1e16:
                    ts = pd.to_datetime(val, unit='ns', utc=True)
                elif val > 1e13:
                    ts = pd.to_datetime(val, unit='us', utc=True)
                elif val > 1e10:
                    ts = pd.to_datetime(val, unit='ms', utc=True)
                elif val > 1e8:
                    ts = pd.to_datetime(val, unit='s', utc=True)
                else:
                    return "OUT"
            else:
                ts = pd.to_datetime(raw_ts)
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            et = ts.astimezone(zoneinfo.ZoneInfo("America/New_York"))
            if et.year < 2000:
                return "OUT"
            mins = et.hour * 60 + et.minute
            # NY Window: 08:00 - 15:30 ET
            if 480 <= mins < 930:
                return "NY"
            # Asian Window: dynamic check based on strategy configuration
            if self.asian_enabled:
                current_time = et.time()
                if self.asian_or_start <= self.asian_trade_end:
                    if self.asian_or_start <= current_time < self.asian_trade_end:
                        return "ASIAN"
                else:
                    if current_time >= self.asian_or_start or current_time < self.asian_trade_end:
                        return "ASIAN"
            return "OUT"
        except (TypeError, ValueError, OverflowError):
            return "OUT"

    # ── NY Session Time Checks ──

    def _in_opening_range(self, et: pd.Timestamp) -> bool:
        current = et.time()
        return self.opening_range_start <= current < self.opening_range_end

    def _in_trade_window(self, et: pd.Timestamp) -> bool:
        current = et.time()
        return self.opening_range_end <= current < self.trade_window_end

    # ── Asian Session Time Checks ──

    def _in_asian_opening_range(self, et: pd.Timestamp) -> bool:
        current = et.time()
        if self.asian_or_start <= self.asian_or_end:
            return self.asian_or_start <= current < self.asian_or_end
        return current >= self.asian_or_start or current < self.asian_or_end

    def _in_asian_trade_window(self, et: pd.Timestamp) -> bool:
        current = et.time()
        if self.asian_or_end <= self.asian_trade_end:
            return self.asian_or_end <= current < self.asian_trade_end
        return current >= self.asian_or_end or current < self.asian_trade_end

    # ── Range Helpers ──

    def _range_ticks(self) -> int | None:
        if self._or_high is None or self._or_low is None or self.tick_size <= 0:
            return None
        return int(round((self._or_high - self._or_low) / self.tick_size))

    def _asian_range_ticks(self) -> int | None:
        if self._asian_or_high is None or self._asian_or_low is None or self.tick_size <= 0:
            return None
        return int(round((self._asian_or_high - self._asian_or_low) / self.tick_size))

    def _volume_ratio(self, index: int, bars: pd.DataFrame, asian_session_key: str | None = None) -> float | None:
        if self.volume_lookback_bars <= 0 or "volume" not in bars.columns:
            return None
        start = max(0, index - self.volume_lookback_bars)
        window_df = bars.iloc[start:index]

        if asian_session_key and "timestamp" in window_df.columns:
            # Filter rows in window_df where bar_et is in the same asian session
            # We use _timestamp_et and _asian_session_for_timestamp
            def is_same_session(ts):
                et = self._timestamp_et(ts)
                return (
                    et is not None
                    and self._asian_session_for_timestamp(et) == asian_session_key
                    and (self._in_asian_opening_range(et) or self._in_asian_trade_window(et))
                )

            mask = window_df["timestamp"].apply(is_same_session)
            session_bars = window_df[mask]
            if len(session_bars) >= 3:
                history = session_bars["volume"].astype(float)
            else:
                history = window_df["volume"].astype(float)
        else:
            history = window_df["volume"].astype(float)

        if history.empty:
            return None
        avg_volume = float(pd.to_numeric(history, errors="coerce").dropna().mean())
        if not math.isfinite(avg_volume) or avg_volume <= 0:
            return None
        raw_cur = bars.iloc[index].get("volume", 0.0)
        if raw_cur is None or pd.isna(raw_cur):
            return None
        cur_vol = float(raw_cur)
        if not math.isfinite(cur_vol):
            return None
        return cur_vol / avg_volume

    def _passes_bias_filters(self, side: str, row, indicators_row,
                              use_vwap: bool = True, use_ema200: bool = False) -> tuple[bool, str | None]:
        close = float(row.get("close", row.get("price", 0.0)))
        if use_vwap:
            vwap = indicators_row.get("vwap")
            if vwap is not None and not pd.isna(vwap):
                if side == "Buy" and close < float(vwap):
                    return False, "buy below VWAP"
                if side == "Sell" and close > float(vwap):
                    return False, "sell above VWAP"
        if use_ema200:
            ema200 = indicators_row.get("ema_200")
            if ema200 is not None and not pd.isna(ema200):
                if side == "Buy" and close < float(ema200):
                    return False, "buy below EMA200"
                if side == "Sell" and close > float(ema200):
                    return False, "sell above EMA200"
        return True, None

    def _passes_asian_htf_filter(
        self,
        side: str,
        index: int,
        cur_et: pd.Timestamp,
        bars: pd.DataFrame,
    ) -> tuple[bool, str | None]:
        """Causal HTF trend guard: block Asian fades aligned against a strict HTF EMA21/50 trend."""
        if self.asian_htf_filter_minutes <= 0:
            return True, None
        if bars is None or bars.empty or "timestamp" not in bars.columns or "close" not in bars.columns:
            return True, None

        sub = bars.iloc[max(0, index - 12000) : index + 1]
        ts_col = sub["timestamp"]
        if pd.api.types.is_numeric_dtype(ts_col):
            valid_nums = pd.to_numeric(ts_col, errors="coerce").dropna()
            if valid_nums.empty:
                return True, None
            sample_val = float(valid_nums.iloc[-1])
            if sample_val > 1e16:
                unit = "ns"
            elif sample_val > 1e13:
                unit = "us"
            elif sample_val > 1e10:
                unit = "ms"
            elif sample_val > 1e8:
                unit = "s"
            else:
                return True, None
            ts_utc = pd.to_datetime(ts_col, unit=unit, utc=True, errors="coerce")
        else:
            ts_utc = pd.to_datetime(ts_col, format="mixed", utc=True, errors="coerce")

        close_s = pd.to_numeric(sub["close"], errors="coerce")
        valid_mask = ts_utc.notna() & close_s.notna()
        if not bool(valid_mask.any()):
            return True, None

        close_series = pd.Series(
            close_s[valid_mask].astype(float).to_numpy(),
            index=pd.DatetimeIndex(ts_utc[valid_mask]),
        ).sort_index()
        if close_series.empty:
            return True, None

        resampled = (
            close_series.resample(f"{self.asian_htf_filter_minutes}min", closed="left", label="left")
            .last()
            .dropna()
        )
        cur_ts_utc = cur_et.tz_convert("UTC")
        bucket_delta = pd.Timedelta(minutes=self.asian_htf_filter_minutes)
        completed = resampled[(resampled.index + bucket_delta) <= cur_ts_utc]
        if len(completed) < 2:
            return True, None

        c = float(completed.iloc[-1])
        e_fast = float(completed.ewm(span=self.asian_htf_ema_fast, adjust=False).mean().iloc[-1])
        e_slow = float(completed.ewm(span=self.asian_htf_ema_slow, adjust=False).mean().iloc[-1])
        if not (math.isfinite(c) and math.isfinite(e_fast) and math.isfinite(e_slow)):
            return True, None

        if side == "Buy" and c < e_fast < e_slow:
            return False, f"asian buy blocked by bearish {self.asian_htf_filter_minutes}m HTF trend"
        if side == "Sell" and c > e_fast > e_slow:
            return False, f"asian sell blocked by bullish {self.asian_htf_filter_minutes}m HTF trend"
        return True, None

    def _target_ticks(self, sl_ticks: int, rr_override: float | None = None) -> int:
        rr = rr_override if rr_override is not None else self.risk_reward
        if self.target_mode in {"fixed", "fixed_ticks"}:
            target = self.fixed_target_ticks
        else:
            target = int(round(sl_ticks * rr))
        target = max(self.min_target_ticks, target)
        if self.max_target_ticks > 0:
            target = min(self.max_target_ticks, target)
        return max(1, target)

    # ── Candidate Detection ──

    def _candidate(self, row, or_high: float, or_low: float,
                   direction_mode: str, breakout_buffer_ticks: int,
                   fade_reclaim_ticks: int) -> tuple[str | None, str | None, str | None]:
        """Evaluate whether the current bar triggers a trade candidate."""
        close = float(row.get("close", row.get("price", 0.0)))
        high = float(row.get("high", close))
        low = float(row.get("low", close))
        breakout_buffer = breakout_buffer_ticks * self.tick_size
        fade_reclaim = fade_reclaim_ticks * self.tick_size

        if direction_mode in {"breakout", "both"}:
            if close > or_high + breakout_buffer:
                return "Buy", "breakout", "Opening range breakout above high"
            if close < or_low - breakout_buffer:
                return "Sell", "breakout", "Opening range breakout below low"

        if direction_mode in {"fade", "both"}:
            buy_fade = low < or_low - breakout_buffer and close > or_low + fade_reclaim
            sell_fade = high > or_high + breakout_buffer and close < or_high - fade_reclaim
            if buy_fade and sell_fade:
                open_p = float(row.get("open", close))
                if close > open_p:
                    return "Buy", "fade", "Opening range low reclaim fade"
                if close < open_p:
                    return "Sell", "fade", "Opening range high rejection fade"
                return None, None, None
            if buy_fade:
                return "Buy", "fade", "Opening range low reclaim fade"
            if sell_fade:
                return "Sell", "fade", "Opening range high rejection fade"

        return None, None, None

    def on_signal_rejected(self, signal):
        """Hook called when a signal is rejected downstream (e.g. by direction filters)."""
        metadata = (signal.metadata if hasattr(signal, "metadata") else signal.get("metadata")) or {}
        session_window = metadata.get("session_window")
        session_key = metadata.get("session")
        if session_window == "NY" and self._fired_session == session_key:
            self._fired_session = None
        if session_window == "ASIAN" and self._asian_fired_session == session_key:
            self._asian_fired_session = None

    # ── Snapshot ──

    def get_snapshot(self, index, bars, indicators) -> dict[str, Any]:
        if bars is None or bars.empty or index < 0 or index >= len(bars):
            return {
                "status": "disabled" if not self.enabled else "idle",
                "enabled": self.enabled,
                "strategy": self.name,
                "session_regime": "OUT",
            }
        row = bars.iloc[index]
        et = self._timestamp_et(row.get("timestamp")) if "timestamp" in row else None
        session_regime = self._get_session_regime(row)
        if not self.enabled:
            return {
                "status": "disabled",
                "enabled": False,
                "strategy": self.name,
                "session_regime": session_regime,
            }
        snap: dict[str, Any] = {
            "status": "Active" if index + 1 >= self.warmup_bars else f"Warming up ({index + 1}/{self.warmup_bars})",
            "enabled": True,
            "strategy": self.name,
            "session": self._session_key,
            "session_regime": session_regime,
            "timestamp_et": et.isoformat() if et is not None else None,
            "opening_range_high": self._or_high,
            "opening_range_low": self._or_low,
            "range_locked": self._range_locked,
            "range_ticks": self._range_ticks(),
            "fired_session": self._fired_session,
            "direction_mode": self.direction_mode,
            "opening_range_enabled": self.opening_range_enabled,
            "min_or_ticks": self.min_or_ticks,
            "max_or_ticks": self.max_or_ticks,
            "min_volume_ratio": self.min_volume_ratio,
            "opening_range_window": f"{self.opening_range_start.strftime('%H:%M')}-{self.opening_range_end.strftime('%H:%M')} ET",
            "trade_window": f"{self.opening_range_end.strftime('%H:%M')}-{self.trade_window_end.strftime('%H:%M')} ET",
            "in_or_window": bool(et is not None and self._in_opening_range(et)),
            "in_trade_window": bool(et is not None and self._in_trade_window(et)),
            "last_reject_reason": self._last_reject_reason,
        }
        if self.asian_enabled:
            snap.update({
                "asian_enabled": True,
                "asian_session": self._asian_session_key,
                "asian_opening_range_high": self._asian_or_high,
                "asian_opening_range_low": self._asian_or_low,
                "asian_range_locked": self._asian_range_locked,
                "asian_range_ticks": self._asian_range_ticks(),
                "asian_fired_session": self._asian_fired_session,
                "asian_direction_mode": self.asian_direction_mode,
                "asian_last_reject_reason": self._asian_last_reject_reason,
                "asian_min_or_ticks": self.asian_min_or_ticks,
                "asian_max_or_ticks": self.asian_max_or_ticks,
                "asian_min_volume_ratio": self.asian_min_volume_ratio,
                "asian_or_window": f"{self.asian_or_start.strftime('%H:%M')}-{self.asian_or_end.strftime('%H:%M')} ET",
                "asian_trade_window": f"{self.asian_or_end.strftime('%H:%M')}-{self.asian_trade_end.strftime('%H:%M')} ET",
                "in_asian_or_window": bool(et is not None and self._in_asian_opening_range(et)),
                "in_asian_trade_window": bool(et is not None and self._in_asian_trade_window(et)),
            })
        return snap

    def get_chart_overlays(self, index, bars, indicators) -> dict[str, Any]:
        if not self.enabled or bars is None or bars.empty:
            return {"lines": [], "levels": [], "markers": [], "events": [], "state": {}}
        from src.charting import chart_time

        safe_idx = min(int(index), len(bars) - 1)
        start_time = chart_time(bars.iloc[0].get("timestamp"))
        end_time = chart_time(bars.iloc[safe_idx].get("timestamp"))
        levels: list[dict[str, Any]] = []

        if self.asian_enabled and self._asian_or_high is not None and self._asian_or_low is not None:
            range_t = self._asian_range_ticks() or 0
            levels.extend(
                [
                    {
                        "id": "asian_or_high",
                        "label": f"Asian OR High ({range_t}t)",
                        "price": float(self._asian_or_high),
                        "start_time": start_time,
                        "end_time": end_time,
                        "color": "#a855f7",
                        "style": "dashed",
                        "width": 2,
                    },
                    {
                        "id": "asian_or_low",
                        "label": "Asian OR Low",
                        "price": float(self._asian_or_low),
                        "start_time": start_time,
                        "end_time": end_time,
                        "color": "#a855f7",
                        "style": "dashed",
                        "width": 2,
                    },
                ]
            )

        if self.opening_range_enabled and self._or_high is not None and self._or_low is not None:
            levels.extend(
                [
                    {
                        "id": "ny_or_high",
                        "label": f"NY OR High ({self._range_ticks() or 0}t)",
                        "price": float(self._or_high),
                        "start_time": start_time,
                        "end_time": end_time,
                        "color": "#3b82f6",
                        "style": "dashed",
                        "width": 2,
                    },
                    {
                        "id": "ny_or_low",
                        "label": "NY OR Low",
                        "price": float(self._or_low),
                        "start_time": start_time,
                        "end_time": end_time,
                        "color": "#3b82f6",
                        "style": "dashed",
                        "width": 2,
                    },
                ]
            )

        return {
            "lines": [],
            "levels": levels,
            "markers": [],
            "events": [],
            "state": {
                "enabled": True,
                "opening_range_enabled": self.opening_range_enabled,
                "range_locked": self._range_locked,
                "opening_range_high": self._or_high,
                "opening_range_low": self._or_low,
                "range_ticks": self._range_ticks(),
                "min_or_ticks": self.min_or_ticks,
                "fired": bool(self._fired_session),
                "direction_mode": self.direction_mode,
                "asian_enabled": self.asian_enabled,
                "asian_range_locked": self._asian_range_locked,
                "asian_or_high": self._asian_or_high,
                "asian_or_low": self._asian_or_low,
                "asian_range_ticks": self._asian_range_ticks(),
                "asian_min_or_ticks": self.asian_min_or_ticks,
                "asian_fired": bool(self._asian_fired_session),
                "asian_direction_mode": self.asian_direction_mode,
                "asian_last_reject_reason": self._asian_last_reject_reason,
                "last_reject_reason": self._last_reject_reason or self._asian_last_reject_reason,
            },
        }

    # ── Main Bar Handler ──

    def on_bar(self, index, bars, indicators):
        if not self.enabled:
            return None
        row = bars.iloc[index]
        indicators_row = indicators.iloc[index]
        et = self._timestamp_et(row.get("timestamp")) if "timestamp" in row else None
        if et is None:
            return None

        # ── NY Session ──
        if self.opening_range_enabled:
            ny_signal = self._process_ny(et, index, row, indicators_row, bars)
            if ny_signal is not None:
                return ny_signal

        # ── Asian Session ──
        if self.asian_enabled:
            asian_signal = self._process_asian(et, index, row, indicators_row, bars)
            if asian_signal is not None:
                return asian_signal

        return None

    def _process_ny(self, et, index, row, indicators_row, bars):
        """Process the NY session opening range logic."""
        session_key = self._session_for_timestamp(et)
        if session_key != self._session_key:
            self._session_key = session_key
            self._or_high = None
            self._or_low = None
            self._range_locked = False
            self._fired_session = None
            self._last_reject_reason = None

        if self._in_opening_range(et):
            high = float(row.get("high", row.get("close", 0.0)))
            low = float(row.get("low", row.get("close", 0.0)))
            if math.isfinite(high) and math.isfinite(low):
                self._or_high = high if self._or_high is None else max(self._or_high, high)
                self._or_low = low if self._or_low is None else min(self._or_low, low)
            return None

        if not self._range_locked and et.time() >= self.opening_range_end and self._or_high is not None and self._or_low is not None:
            self._range_locked = True

        if not self._range_locked or not self._in_trade_window(et) or index + 1 < self.warmup_bars:
            return None
        if self.max_one_trade_per_session and self._fired_session == session_key:
            return None

        range_ticks = self._range_ticks()
        if range_ticks is None or range_ticks < self.min_or_ticks or range_ticks > self.max_or_ticks:
            self._last_reject_reason = "opening range outside configured tick bounds"
            return None

        if self._or_high is None or self._or_low is None:
            return None

        date_str = et.strftime("%Y-%m-%d")
        is_holiday = date_str in self.holiday_standdown_dates
        dir_mode = "fade" if is_holiday else self.direction_mode

        side, setup_type, reason = self._candidate(
            row, self._or_high, self._or_low,
            dir_mode, self.breakout_buffer_ticks, self.fade_reclaim_ticks,
        )
        if side is not None and is_holiday:
            reason = f"[HOLIDAY FADE] {reason}"
        if side is None:
            return None

        volume_ratio = self._volume_ratio(index, bars)
        if self.min_volume_ratio > 0:
            if volume_ratio is None:
                if bars is not None and "volume" in bars.columns:
                    self._last_reject_reason = "volume ratio unavailable"
                    return None
            elif volume_ratio < self.min_volume_ratio:
                self._last_reject_reason = "volume ratio below threshold"
                return None

        passes_bias, reject_reason = self._passes_bias_filters(
            side, row, indicators_row, self.use_vwap_filter, self.use_ema200_filter,
        )
        if not passes_bias:
            self._last_reject_reason = reject_reason
            return None

        self._fired_session = session_key
        sl_ticks = max(1, range_ticks + self.stop_buffer_ticks)
        tp_ticks = self._target_ticks(sl_ticks)
        confidence = min(0.92, 0.50 + min(0.25, (volume_ratio or 1.0) * 0.08) + (0.08 if self.use_vwap_filter else 0.0))
        self._last_reject_reason = None

        return StrategySignal(
            strategy_name=self.name,
            side=side,
            quantity=self.quantity,
            sl_ticks=sl_ticks,
            tp_ticks=tp_ticks,
            confidence=confidence,
            reason=reason or "Opening range setup",
            metadata={
                "session": session_key,
                "session_window": "NY",
                "setup_type": setup_type,
                "opening_range_high": self._or_high,
                "opening_range_low": self._or_low,
                "range_ticks": range_ticks,
                "volume_ratio": volume_ratio,
                "vwap_filter": self.use_vwap_filter,
                "ema200_filter": self.use_ema200_filter,
                "target_mode": self.target_mode,
                "trade_time_et": et.isoformat(),
                "atr": self._safe_atr_value(indicators_row),
                "atr_scaled_sl": True,
            },
        )

    @staticmethod
    def _safe_atr_value(indicators_row: Any) -> float:
        raw_atr = indicators_row.get("atr") if hasattr(indicators_row, "get") else None
        if raw_atr is None or pd.isna(raw_atr):
            return 0.0
        try:
            val = float(raw_atr)
            return val if math.isfinite(val) else 0.0
        except (TypeError, ValueError):
            return 0.0

    def _process_asian(self, et, index, row, indicators_row, bars):
        """Process the Asian session opening range logic."""
        asian_key = self._asian_session_for_timestamp(et)
        if asian_key != self._asian_session_key:
            self._asian_session_key = asian_key
            self._asian_or_high = None
            self._asian_or_low = None
            self._asian_range_locked = False
            self._asian_fired_session = None
            self._asian_last_reject_reason = None

        if self._in_asian_opening_range(et):
            high = float(row.get("high", row.get("close", 0.0)))
            low = float(row.get("low", row.get("close", 0.0)))
            if math.isfinite(high) and math.isfinite(low):
                self._asian_or_high = high if self._asian_or_high is None else max(self._asian_or_high, high)
                self._asian_or_low = low if self._asian_or_low is None else min(self._asian_or_low, low)
            return None

        current_t = et.time()
        if self.asian_or_start <= self.asian_or_end:
            passed_end = current_t >= self.asian_or_end or (self.asian_trade_end < self.asian_or_end and current_t < self.asian_trade_end)
        else:
            passed_end = current_t >= self.asian_or_end and current_t < self.asian_or_start
        if not self._asian_range_locked and passed_end:
            if bars is not None and "timestamp" in bars.columns and index > 0:
                scan_floor = max(0, index - 400)
                rec_high: float | None = None
                rec_low: float | None = None
                for b_idx in range(index - 1, scan_floor - 1, -1):
                    b_row = bars.iloc[b_idx]
                    b_et = self._timestamp_et(b_row.get("timestamp"))
                    if b_et is None:
                        continue
                    if self._asian_session_for_timestamp(b_et) != asian_key:
                        break
                    if self._in_asian_opening_range(b_et):
                        bh = float(b_row.get("high", b_row.get("close", 0.0)))
                        bl = float(b_row.get("low", b_row.get("close", 0.0)))
                        if math.isfinite(bh) and math.isfinite(bl):
                            rec_high = bh if rec_high is None else max(rec_high, bh)
                            rec_low = bl if rec_low is None else min(rec_low, bl)
                if rec_high is not None and rec_low is not None:
                    self._asian_or_high = rec_high
                    self._asian_or_low = rec_low
            if self._asian_or_high is not None and self._asian_or_low is not None:
                self._asian_range_locked = True

        if not self._asian_range_locked or not self._in_asian_trade_window(et) or index + 1 < self.warmup_bars:
            return None
        if self.max_one_trade_per_session and self._asian_fired_session == asian_key:
            return None

        range_ticks = self._asian_range_ticks()
        if range_ticks is None or range_ticks < self.asian_min_or_ticks or range_ticks > self.asian_max_or_ticks:
            self._asian_last_reject_reason = "asian opening range outside configured tick bounds"
            return None

        if self._asian_or_high is None or self._asian_or_low is None:
            return None

        date_str = asian_key.removesuffix("_asian")
        is_holiday = date_str in self.holiday_standdown_dates
        asian_dir = "fade" if is_holiday else self.asian_direction_mode

        side, setup_type, reason = self._candidate(
            row, self._asian_or_high, self._asian_or_low,
            asian_dir, self.asian_breakout_buffer_ticks, self.asian_fade_reclaim_ticks,
        )
        if side is not None and is_holiday:
            reason = f"[HOLIDAY FADE] {reason}"
        if side is None:
            return None

        volume_ratio = self._volume_ratio(index, bars, asian_session_key=asian_key)
        if self.asian_min_volume_ratio > 0:
            if volume_ratio is None:
                if bars is not None and "volume" in bars.columns:
                    self._asian_last_reject_reason = "asian volume ratio unavailable"
                    return None
            elif volume_ratio < self.asian_min_volume_ratio:
                self._asian_last_reject_reason = "asian volume ratio below threshold"
                return None

        passes_bias, reject_reason = self._passes_bias_filters(
            side, row, indicators_row, self.asian_use_vwap_filter, self.asian_use_ema200_filter,
        )
        if not passes_bias:
            self._asian_last_reject_reason = reject_reason
            return None

        passes_htf, htf_reason = self._passes_asian_htf_filter(side, index, et, bars)
        if not passes_htf:
            self._asian_last_reject_reason = htf_reason
            return None

        self._asian_fired_session = asian_key
        sl_ticks = max(1, range_ticks + self.asian_stop_buffer_ticks)
        tp_ticks = self._target_ticks(sl_ticks, rr_override=self.asian_risk_reward)
        confidence = min(0.88, 0.45 + min(0.20, (volume_ratio or 1.0) * 0.06))
        self._asian_last_reject_reason = None

        return StrategySignal(
            strategy_name=self.name,
            side=side,
            quantity=self.quantity,
            sl_ticks=sl_ticks,
            tp_ticks=tp_ticks,
            confidence=confidence,
            reason=f"[ASIAN] {reason}" if reason else "Asian opening range setup",
            metadata={
                "session": asian_key,
                "session_window": "ASIAN",
                "setup_type": setup_type,
                "opening_range_high": self._asian_or_high,
                "opening_range_low": self._asian_or_low,
                "range_ticks": range_ticks,
                "volume_ratio": volume_ratio,
                "vwap_filter": self.asian_use_vwap_filter,
                "ema200_filter": self.asian_use_ema200_filter,
                "asian_htf_filter_minutes": self.asian_htf_filter_minutes,
                "target_mode": self.target_mode,
                "trade_time_et": et.isoformat(),
                "atr": self._safe_atr_value(indicators_row),
                "atr_scaled_sl": True,
            },
        )
