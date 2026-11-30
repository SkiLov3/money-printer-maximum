from __future__ import annotations

import logging
import math
import time
from typing import Any

import numpy as np
import pandas as pd

from .base import BaseStrategy, StrategySignal

logger = logging.getLogger(__name__)


class MTFTrendScalperStrategy(BaseStrategy):
    """Institutional 5-Minute Multi-Timeframe (MTF) Trend & VWAP Reversion System.
    
    Architecture:
    1. 15-Minute Macro Bias: Requires 15m Close > 15m EMA 21 > 15m EMA 50 for Longs (inverse for Shorts).
    2. 5-Minute Execution: Requires 5m ADX >= 20 and a 5m pullback to 5m EMA 21 / VWAP value zone.
    3. ATR Volatility Normalization: Dynamic SL = 1.5 * 5m ATR(14), TP = 3.0 * 5m ATR(14) (2:1 R:R minimum).
    """

    name = "mtf_trend_scalper"
    warmup_bars = 180

    def __init__(self, symbol: str, params: dict[str, Any] | None = None):
        super().__init__(symbol, self._apply_symbol_overrides_for_symbol(symbol, params or {}))
        self.tick_size = float(self.params.get("tick_size", 0.25))
        self.quantity = int(self.params.get("quantity", 1))
        self.htf_minutes = int(self.params.get("htf_minutes", 15))
        self.ltf_minutes = int(self.params.get("ltf_minutes", 5))
        self.min_adx = float(self.params.get("min_adx", 20.0))
        self.sl_atr_mult = float(self.params.get("sl_atr_mult", 1.5))
        self.tp_atr_mult = float(self.params.get("tp_atr_mult", 3.0))
        self.min_stop_ticks = int(self.params.get("min_stop_ticks", 16))
        self.max_stop_ticks = int(self.params.get("max_stop_ticks", 80))
        raw_hours = self.params.get("allowed_entry_hours_et", [9, 10, 11, 12, 13, 14, 15])
        self.allowed_entry_hours_et = [int(h) for h in raw_hours] if raw_hours is not None else []
        self.allowed_sides = [str(s).lower() for s in (self.params.get("allowed_sides") or ["buy", "sell"])]
        self.min_htf_bars = int(self.params.get("min_htf_bars", 15))
        self.skip_open_minutes = int(self.params.get("skip_open_minutes", 5))
        self.skip_close_minutes = int(self.params.get("skip_close_minutes", 15))
        self._last_signal_index: Any = None
        self._last_evaluated_ltf_ts: Any = None
        self._snap_metrics_cache: tuple[int, Any, float, dict[str, Any]] | None = None

    @classmethod
    def _apply_symbol_overrides_for_symbol(cls, symbol: str, params: dict[str, Any]) -> dict[str, Any]:
        return cls._merge_symbol_params(symbol, params)

    @staticmethod
    def _safe_finite(value: Any, default: float | None = None) -> float | None:
        if value is None or pd.isna(value):
            return default
        try:
            fval = float(value)
        except (TypeError, ValueError):
            return default
        return fval if math.isfinite(fval) else default

    def reset(self) -> None:
        self._last_signal_index = None
        self._last_evaluated_ltf_ts = None
        self._snap_metrics_cache = None

    def get_description(self) -> str:
        return (
            f"MTF 5m/15m Trend Scalper ({self.symbol}) - "
            f"HTF: {self.htf_minutes}m EMA 21/50, LTF: {self.ltf_minutes}m ADX>={self.min_adx}, "
            f"SL: {self.sl_atr_mult}x ATR, TP: {self.tp_atr_mult}x ATR"
        )

    def _compute_mtf_snapshot_metrics(
        self,
        index: int,
        bars: pd.DataFrame,
        *,
        include_frames: bool = False,
    ) -> dict[str, Any]:
        """Strictly observational helper to compute 15m/5m MTF metrics for status & chart overlays."""
        if bars is None or bars.empty or "timestamp" not in bars.columns:
            return {}
        try:
            safe_idx = min(max(0, int(index)), len(bars) - 1)
            last_ts_val = bars.iloc[safe_idx].get("timestamp")
            now_mono = time.monotonic()
            cached = self._snap_metrics_cache
            if (
                not include_frames
                and cached is not None
                and cached[0] == safe_idx
                and cached[1] == last_ts_val
                and (now_mono - cached[2]) < 5.0
            ):
                return dict(cached[3])
            lookback_1m = max(0, safe_idx - 1500)
            trailing_df = bars.iloc[lookback_1m : safe_idx + 1].copy()
            trailing_df = trailing_df.assign(dt=pd.to_datetime(trailing_df["timestamp"], utc=True))
            trailing_df = trailing_df.dropna(subset=["dt"]).set_index("dt")
            if trailing_df.empty:
                return {}

            df_htf = trailing_df.resample(f"{self.htf_minutes}min", closed="left", label="left").agg({
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
            }).dropna()
            if df_htf.empty:
                return {}
            df_htf = df_htf.assign(
                ema_21=df_htf["close"].ewm(span=21, adjust=False).mean(),
                ema_50=df_htf["close"].ewm(span=50, adjust=False).mean(),
            )

            df_ltf = trailing_df.resample(f"{self.ltf_minutes}min", closed="left", label="left").agg({
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
            }).dropna()

            htf_last = df_htf.iloc[-1]
            htf_close = float(htf_last["close"])
            htf_ema21 = float(htf_last["ema_21"])
            htf_ema50 = float(htf_last["ema_50"])
            if len(df_htf) >= self.min_htf_bars:
                if htf_close > htf_ema21 > htf_ema50:
                    htf_bias = "bullish"
                elif htf_close < htf_ema21 < htf_ema50:
                    htf_bias = "bearish"
                else:
                    htf_bias = "neutral"
            else:
                htf_bias = "warming"

            ltf_ema21 = None
            ltf_adx = None
            ltf_atr = None
            est_stop_ticks = None
            est_target_ticks = None
            if len(df_ltf) >= 2:
                df_ltf = df_ltf.assign(ema_21=df_ltf["close"].ewm(span=21, adjust=False).mean())
                tr1 = df_ltf["high"] - df_ltf["low"]
                tr2 = (df_ltf["high"] - df_ltf["close"].shift(1)).abs()
                tr3 = (df_ltf["low"] - df_ltf["close"].shift(1)).abs()
                tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
                df_ltf = df_ltf.assign(atr=tr.rolling(14).mean())

                up_move = df_ltf["high"] - df_ltf["high"].shift(1)
                down_move = df_ltf["low"].shift(1) - df_ltf["low"]
                plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
                minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
                tr_s = tr.ewm(alpha=1 / 14, adjust=False).mean()
                pdm_s = pd.Series(plus_dm, index=df_ltf.index).ewm(alpha=1 / 14, adjust=False).mean()
                mdm_s = pd.Series(minus_dm, index=df_ltf.index).ewm(alpha=1 / 14, adjust=False).mean()
                plus_di = pd.Series(100 * (pdm_s / (tr_s + 1e-9)))
                minus_di = pd.Series(100 * (mdm_s / (tr_s + 1e-9)))
                dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
                df_ltf = df_ltf.assign(adx=dx.ewm(alpha=1 / 14, adjust=False).mean())

                ltf_last = df_ltf.iloc[-1]
                raw_ema21 = float(ltf_last["ema_21"])
                raw_adx = float(ltf_last["adx"])
                raw_atr = float(ltf_last["atr"])
                ltf_ema21 = None if math.isnan(raw_ema21) else round(raw_ema21, 4)
                if len(df_ltf) >= 20 and not math.isnan(raw_adx):
                    ltf_adx = round(raw_adx, 2)
                if not math.isnan(raw_atr) and raw_atr > 0:
                    ltf_atr = round(raw_atr, 4)
                    if self.tick_size > 0:
                        stop_ticks = max(
                            self.min_stop_ticks,
                            min(self.max_stop_ticks, int(math.ceil(round((self.sl_atr_mult * raw_atr) / self.tick_size, 4)))),
                        )
                        rr = self.tp_atr_mult / max(self.sl_atr_mult, 1e-9)
                        est_stop_ticks = stop_ticks
                        est_target_ticks = max(1, int(round(stop_ticks * rr)))

            out: dict[str, Any] = {
                "htf_bias": htf_bias,
                "htf_ema21": None if math.isnan(htf_ema21) else round(htf_ema21, 4),
                "htf_ema50": None if math.isnan(htf_ema50) else round(htf_ema50, 4),
                "ltf_ema21": ltf_ema21,
                "ltf_adx": ltf_adx,
                "ltf_atr": ltf_atr,
                "adx_ready": bool(ltf_adx is not None and ltf_adx >= self.min_adx),
                "est_stop_ticks": est_stop_ticks,
                "est_target_ticks": est_target_ticks,
            }
            if not include_frames:
                self._snap_metrics_cache = (safe_idx, last_ts_val, time.monotonic(), dict(out))
            else:
                self._snap_metrics_cache = (safe_idx, last_ts_val, time.monotonic(), dict(out))
                out["_df_htf"] = df_htf
                out["_df_ltf"] = df_ltf
            return out
        except Exception:
            return {}

    def _parse_snapshot_et(self, raw_ts: Any):
        if raw_ts is None or pd.isna(raw_ts):
            return None
        try:
            import datetime
            import zoneinfo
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
                    return None
            else:
                ts = pd.to_datetime(raw_ts)
            if ts is not None and not pd.isna(ts):
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=datetime.timezone.utc)
                return ts.astimezone(zoneinfo.ZoneInfo("America/New_York"))
        except Exception:
            return None
        return None

    def _is_in_entry_window(self, et: Any) -> bool:
        if et is None or getattr(et, "year", 0) < 2000:
            return False
        if self.allowed_entry_hours_et and et.hour not in self.allowed_entry_hours_et:
            return False
        skip_open = self.skip_open_minutes > 0 and et.hour == 9 and et.minute < (30 + self.skip_open_minutes)
        skip_close = self.skip_close_minutes > 0 and et.hour == 15 and et.minute >= (60 - self.skip_close_minutes)
        return not skip_open and not skip_close

    def get_snapshot(self, index: int, bars: pd.DataFrame, indicators: pd.DataFrame) -> dict[str, Any]:
        row = indicators.iloc[index] if index < len(indicators) else {}
        raw_ts = row.get("timestamp") if hasattr(row, "get") else None
        session_regime = "UNKNOWN"
        et = self._parse_snapshot_et(raw_ts)
        if et is not None and getattr(et, "year", 0) >= 2000:
            mins = et.hour * 60 + et.minute
            if 570 <= mins < 960:
                session_regime = "NY RTH"
            elif 480 <= mins < 570:
                session_regime = "NY PRE"
            elif 1080 <= mins or mins < 120:
                session_regime = "ASIAN"
            else:
                session_regime = "GLOBEX"

        if not self.enabled:
            return {
                "status": "disabled",
                "enabled": False,
                "strategy": self.name,
                "session_regime": session_regime,
            }

        in_entry_window = self._is_in_entry_window(et)
        metrics = self._compute_mtf_snapshot_metrics(index, bars)
        snap = {
            "status": "active",
            "enabled": True,
            "strategy": self.name,
            "session_regime": session_regime,
            "min_adx": self.min_adx,
            "sl_atr_mult": self.sl_atr_mult,
            "tp_atr_mult": self.tp_atr_mult,
            "htf_minutes": self.htf_minutes,
            "ltf_minutes": self.ltf_minutes,
            "allowed_entry_hours_et": list(self.allowed_entry_hours_et or []),
            "in_entry_window": in_entry_window,
        }
        snap.update(metrics)
        return snap

    def get_chart_overlays(self, index: int, bars: pd.DataFrame, indicators: pd.DataFrame) -> dict[str, Any]:
        if not self.enabled or bars is None or bars.empty:
            return {"lines": [], "levels": [], "markers": [], "events": [], "state": {}}
        from src.charting import chart_time

        metrics = self._compute_mtf_snapshot_metrics(index, bars, include_frames=True)
        df_htf = metrics.pop("_df_htf", None)
        df_ltf = metrics.pop("_df_ltf", None)
        lines: list[dict[str, Any]] = []

        def _series_points(df: pd.DataFrame | None, col: str, max_pts: int = 200) -> list[dict[str, Any]]:
            if df is None or df.empty or col not in df.columns:
                return []
            pts: list[dict[str, Any]] = []
            for ts_idx, val in df[col].iloc[-max_pts:].items():
                f_val = self._safe_finite(val)
                if f_val is not None:
                    t_sec = chart_time(ts_idx)
                    if t_sec > 0:
                        pts.append({"time": t_sec, "value": f_val})
            return pts

        for lid, label, df_src, col, color, style in (
            ("mtf_ltf_ema21", f"{self.ltf_minutes}m EMA 21", df_ltf, "ema_21", "#38bdf8", "solid"),
            ("mtf_htf_ema21", f"{self.htf_minutes}m EMA 21", df_htf, "ema_21", "#f59e0b", "dashed"),
            ("mtf_htf_ema50", f"{self.htf_minutes}m EMA 50", df_htf, "ema_50", "#a855f7", "dotted"),
        ):
            pts = _series_points(df_src, col)
            if len(pts) >= 2:
                lines.append({"id": lid, "label": label, "color": color, "style": style, "width": 2, "points": pts})

        safe_idx = min(max(0, int(index)), len(bars) - 1)
        et = self._parse_snapshot_et(bars.iloc[safe_idx].get("timestamp"))
        state = {
            "enabled": True,
            "htf_bias": metrics.get("htf_bias"),
            "ltf_adx": metrics.get("ltf_adx"),
            "min_adx": self.min_adx,
            "adx_ready": metrics.get("adx_ready"),
            "ltf_atr": metrics.get("ltf_atr"),
            "est_stop_ticks": metrics.get("est_stop_ticks"),
            "est_target_ticks": metrics.get("est_target_ticks"),
            "in_entry_window": self._is_in_entry_window(et),
            "allowed_entry_hours_et": list(self.allowed_entry_hours_et or []),
        }
        return {"lines": lines, "levels": [], "markers": [], "events": [], "state": state}

    def on_bar(self, index: int, bars: pd.DataFrame, indicators: pd.DataFrame) -> StrategySignal | None:
        if not self.enabled or index < self.warmup_bars:
            return None

        row = indicators.iloc[index]
        close = self._safe_finite(row.get("close"))
        if close is None:
            return None
        open_ = self._safe_finite(row.get("open"), close)
        high = self._safe_finite(row.get("high"), close)
        low = self._safe_finite(row.get("low"), close)
        if open_ is None or high is None or low is None:
            return None
        ts = row.get("timestamp")

        dt_et = None
        if ts is not None and not pd.isna(ts):
            try:
                val = None
                try:
                    val = float(ts)
                except (ValueError, TypeError):
                    pass
                if val is not None:
                    if val > 1e16:
                        dt_et = pd.to_datetime(val, unit='ns', utc=True).tz_convert("America/New_York")
                    elif val > 1e13:
                        dt_et = pd.to_datetime(val, unit='us', utc=True).tz_convert("America/New_York")
                    elif val > 1e10:
                        dt_et = pd.to_datetime(val, unit='ms', utc=True).tz_convert("America/New_York")
                    elif val > 1e8:
                        dt_et = pd.to_datetime(val, unit='s', utc=True).tz_convert("America/New_York")
                else:
                    dt_et = pd.to_datetime(ts, utc=True).tz_convert("America/New_York")
            except Exception:
                dt_et = None

        # 1. RTH Time Filter
        if self.allowed_entry_hours_et:
            if dt_et is None:
                return None
            if dt_et.hour not in self.allowed_entry_hours_et:
                return None
            # Skip first N mins of market open (09:30 - 09:35 ET) and last M mins (15:45 - 16:00 ET)
            if self.skip_open_minutes > 0 and dt_et.hour == 9 and dt_et.minute < (30 + self.skip_open_minutes):
                return None
            if self.skip_close_minutes > 0 and dt_et.hour == 15 and dt_et.minute >= (60 - self.skip_close_minutes):
                return None

        if self.tick_size <= 0:
            return None

        # Fast path: if LTF > 1m and this 1m bar is not the closing minute of an LTF bar,
        # skip expensive resampling when the prior LTF bucket has already been evaluated.
        is_ltf_closing_min = (dt_et is not None) and ((dt_et.minute + 1) % self.ltf_minutes == 0)
        is_htf_closing_min = (dt_et is not None) and ((dt_et.minute + 1) % self.htf_minutes == 0)
        if self.ltf_minutes > 1 and dt_et is not None and not is_ltf_closing_min and self._last_evaluated_ltf_ts is not None:
            dt_utc = dt_et.tz_convert("UTC")
            prev_ltf_bucket = dt_utc.floor(f"{self.ltf_minutes}min") - pd.Timedelta(minutes=self.ltf_minutes)
            if self._last_evaluated_ltf_ts >= prev_ltf_bucket:
                return None

        # 2. Resample trailing bars for HTF (15m) bias and LTF (5m) execution
        lookback_1m = max(0, index - 2000)
        trailing_df = bars.iloc[lookback_1m : index + 1].copy()
        if "timestamp" not in trailing_df.columns:
            return None

        trailing_df = trailing_df.assign(dt=pd.to_datetime(trailing_df["timestamp"], utc=True))
        trailing_df = trailing_df.set_index("dt")

        # 2a. HTF (15m) Trend Bias
        rule_htf = f"{self.htf_minutes}min"
        df_htf = trailing_df.resample(rule_htf, closed="left", label="left").agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last"
        }).dropna()

        if len(df_htf) < self.min_htf_bars:
            return None

        df_htf = df_htf.assign(
            ema_21=df_htf["close"].ewm(span=21, adjust=False).mean(),
            ema_50=df_htf["close"].ewm(span=50, adjust=False).mean(),
        )

        htf_idx = -1 if (is_htf_closing_min or len(df_htf) < 2) else -2
        htf_last = df_htf.iloc[htf_idx]
        htf_close = self._safe_finite(htf_last["close"])
        htf_ema21 = self._safe_finite(htf_last["ema_21"])
        htf_ema50 = self._safe_finite(htf_last["ema_50"])
        if htf_close is None or htf_ema21 is None or htf_ema50 is None:
            return None

        htf_bullish = (htf_close > htf_ema21 > htf_ema50)
        htf_bearish = (htf_close < htf_ema21 < htf_ema50)

        # 2b. LTF (5m) Execution Frame
        if self.ltf_minutes > 1:
            rule_ltf = f"{self.ltf_minutes}min"
            df_ltf = trailing_df.resample(rule_ltf, closed="left", label="left").agg({
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last"
            }).dropna()

            if len(df_ltf) < 20:
                return None

            df_ltf = df_ltf.assign(ema_21=df_ltf["close"].ewm(span=21, adjust=False).mean())

            tr1 = df_ltf["high"] - df_ltf["low"]
            tr2 = (df_ltf["high"] - df_ltf["close"].shift(1)).abs()
            tr3 = (df_ltf["low"] - df_ltf["close"].shift(1)).abs()
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            df_ltf = df_ltf.assign(atr=tr.rolling(14).mean())

            up_move = df_ltf["high"] - df_ltf["high"].shift(1)
            down_move = df_ltf["low"].shift(1) - df_ltf["low"]
            plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
            minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
            tr_s = tr.ewm(alpha=1 / 14, adjust=False).mean()
            pdm_s = pd.Series(plus_dm, index=df_ltf.index).ewm(alpha=1 / 14, adjust=False).mean()
            mdm_s = pd.Series(minus_dm, index=df_ltf.index).ewm(alpha=1 / 14, adjust=False).mean()
            plus_di = pd.Series(100 * (pdm_s / (tr_s + 1e-9)))
            minus_di = pd.Series(100 * (mdm_s / (tr_s + 1e-9)))
            dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
            df_ltf = df_ltf.assign(adx=dx.ewm(alpha=1 / 14, adjust=False).mean())

            ltf_idx = -1 if (is_ltf_closing_min or len(df_ltf) < 2) else -2
            ltf_last = df_ltf.iloc[ltf_idx]
            ltf_bar_ts = df_ltf.index[ltf_idx]

            # Guard against evaluating the skipped 09:30-09:34 opening bar when clock reaches 09:35
            try:
                ltf_et = ltf_bar_ts.tz_convert("America/New_York")
                if self.allowed_entry_hours_et and ltf_et.hour not in self.allowed_entry_hours_et:
                    self._last_evaluated_ltf_ts = ltf_bar_ts
                    return None
                if self.skip_open_minutes > 0 and ltf_et.hour == 9 and 30 <= ltf_et.minute < (30 + self.skip_open_minutes):
                    self._last_evaluated_ltf_ts = ltf_bar_ts
                    return None
            except Exception:
                return None

            if self._last_signal_index == ltf_bar_ts:
                return None
            if self._last_evaluated_ltf_ts == ltf_bar_ts:
                return None
            self._last_evaluated_ltf_ts = ltf_bar_ts

            adx = self._safe_finite(ltf_last.get("adx"))
            atr = self._safe_finite(ltf_last.get("atr"))
            close_eval = self._safe_finite(ltf_last.get("close"))
            open_eval = self._safe_finite(ltf_last.get("open"))
            high_eval = self._safe_finite(ltf_last.get("high"))
            low_eval = self._safe_finite(ltf_last.get("low"))
            ema21_eval = self._safe_finite(ltf_last.get("ema_21"))

            # Align VWAP to the evaluated LTF bar when using -2 lookback
            if ltf_idx == -2 and "vwap" in indicators.columns:
                try:
                    ltf_end_ts = ltf_bar_ts + pd.Timedelta(minutes=self.ltf_minutes)
                    vwap_slice = indicators.iloc[lookback_1m : index + 1]
                    vwap_ts = pd.to_datetime(vwap_slice["timestamp"], utc=True)
                    mask = (vwap_ts >= ltf_bar_ts) & (vwap_ts < ltf_end_ts)
                    valid_vwaps = vwap_slice.loc[mask, "vwap"].dropna()
                    if not valid_vwaps.empty:
                        vwap_eval = self._safe_finite(valid_vwaps.iloc[-1], close_eval)
                    else:
                        vwap_eval = self._safe_finite(row.get("vwap"), close_eval)
                except Exception:
                    vwap_eval = self._safe_finite(row.get("vwap"), close_eval)
            else:
                vwap_eval = self._safe_finite(row.get("vwap"), close_eval)

            signal_key = ltf_bar_ts
        else:
            signal_key = dt_et if dt_et is not None else (ts if ts is not None and not pd.isna(ts) else index)
            if self._last_signal_index == signal_key:
                return None
            adx = self._safe_finite(row.get("adx"), 0.0)
            atr = self._safe_finite(row.get("atr_14", row.get("atr")), 0.0)
            close_eval = close
            open_eval = open_
            high_eval = high
            low_eval = low
            ema21_eval = self._safe_finite(row.get("ema_21"), close)
            vwap_eval = self._safe_finite(row.get("vwap"), close)

        if (
            adx is None
            or atr is None
            or close_eval is None
            or open_eval is None
            or high_eval is None
            or low_eval is None
            or ema21_eval is None
            or vwap_eval is None
            or adx < self.min_adx
            or atr <= 0
        ):
            return None

        # Calculate ATR-based Stop & Target in Ticks with float precision rounding
        stop_ticks = max(self.min_stop_ticks, min(self.max_stop_ticks, int(math.ceil(round((self.sl_atr_mult * atr) / self.tick_size, 4)))))
        rr = self.tp_atr_mult / max(self.sl_atr_mult, 1e-9)
        target_ticks = max(1, int(round(stop_ticks * rr)))

        raw_1m_atr = self._safe_finite(row.get("atr"), 0.0)
        atr_1m = raw_1m_atr if (raw_1m_atr is not None and raw_1m_atr > 0) else atr
        touch_tol = max(self.tick_size * 2.0, 0.20 * atr)

        # Long Trigger: HTF Bullish, LTF price pulled back to EMA21 or VWAP and reclaimed it, LTF bar is bullish
        if htf_bullish and "buy" in self.allowed_sides:
            touched_ema = (low_eval <= ema21_eval + touch_tol) and (close_eval >= ema21_eval)
            touched_vwap = (low_eval <= vwap_eval + touch_tol) and (close_eval >= vwap_eval)
            bullish_close = (close_eval > open_eval) and (close_eval >= ema21_eval)
            if (touched_ema or touched_vwap) and bullish_close:
                self._last_signal_index = signal_key
                return StrategySignal(
                    strategy_name=self.name,
                    side="Buy",
                    quantity=self.quantity,
                    sl_ticks=stop_ticks,
                    tp_ticks=target_ticks,
                    confidence=0.85,
                    reason=f"{self.ltf_minutes}m MTF Long: {self.htf_minutes}m Bullish, {self.ltf_minutes}m Pullback to EMA/VWAP, ATR SL={stop_ticks}t, TP={target_ticks}t",
                    metadata={"htf_bias": "bullish", "adx": adx, "atr": atr_1m, "ltf_atr": atr, "atr_scaled_sl": True}
                )

        # Short Trigger: HTF Bearish, LTF price rallied to EMA21 or VWAP and rejected it, LTF bar is bearish
        if htf_bearish and "sell" in self.allowed_sides:
            touched_ema = (high_eval >= ema21_eval - touch_tol) and (close_eval <= ema21_eval)
            touched_vwap = (high_eval >= vwap_eval - touch_tol) and (close_eval <= vwap_eval)
            bearish_close = (close_eval < open_eval) and (close_eval <= ema21_eval)
            if (touched_ema or touched_vwap) and bearish_close:
                self._last_signal_index = signal_key
                return StrategySignal(
                    strategy_name=self.name,
                    side="Sell",
                    quantity=self.quantity,
                    sl_ticks=stop_ticks,
                    tp_ticks=target_ticks,
                    confidence=0.85,
                    reason=f"{self.ltf_minutes}m MTF Short: {self.htf_minutes}m Bearish, {self.ltf_minutes}m Rally to EMA/VWAP, ATR SL={stop_ticks}t, TP={target_ticks}t",
                    metadata={"htf_bias": "bearish", "adx": adx, "atr": atr_1m, "ltf_atr": atr, "atr_scaled_sl": True}
                )

        return None
