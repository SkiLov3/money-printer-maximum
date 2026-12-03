import logging
import math
from typing import Any

import pandas as pd

from src.config.instruments import DEFAULT_TICK_SIZES, MICRO_PREFIXES, extract_base_symbol
from src.config.settings import get_symbol_brackets, load_stack_config
from src.strategies.engine import StrategyEngine
from src.strategies.indicators import prepare_indicator_frame
from src.telemetry.store import TelemetryStore


class StrategyAgent:
    MICRO_PREFIXES = set(MICRO_PREFIXES)

    def __init__(self, symbol: str, strategy_config: dict[str, Any] | None = None, telemetry: TelemetryStore | None = None):
        self.symbol = symbol
        self.logger = logging.getLogger(f"StrategyAgent-{symbol}")
        
        # FIX: Dynamically load brackets from YAML instead of hardcoded dict
        stack_config = load_stack_config()
        self.all_brackets = get_symbol_brackets(stack_config)
        self.base_symbol = self._extract_base(symbol)
        bracket = self.all_brackets.get(self.base_symbol, {})

        self.sl_ticks = bracket.get("sl", 40)
        self.tp_ticks = bracket.get("tp", 80)
        self.min_atr = bracket.get("min_atr", 1.0)
        self.max_atr = bracket.get("max_atr", 100.0)
        self.tick_size = bracket.get("tick_size") or DEFAULT_TICK_SIZES.get(self.base_symbol, 0.25)

        self.is_micro = self.base_symbol in self.MICRO_PREFIXES or any(
            self.base_symbol.startswith(prefix) for prefix in self.MICRO_PREFIXES
        )
        self.default_qty = 3 if self.is_micro else 1
        self.telemetry = telemetry or TelemetryStore()
        self.engine = StrategyEngine(
            symbol=self.symbol,
            default_qty=self.default_qty,
            bracket=bracket,
            telemetry=self.telemetry,
            config=strategy_config,
        )

        self.logger.info(
            f"Strategy engine initialized for {symbol} (base={self.base_symbol}, "
            f"micro={self.is_micro}, qty={self.default_qty}, strategies={len(self.engine.strategies)})"
        )

    def update_tick_size(self, tick_size: float | int | None) -> None:
        """Synchronize resolved broker tickSize into StrategyAgent, StrategyEngine, and child strategies."""
        try:
            ts = float(tick_size) if tick_size is not None else 0.0
        except (TypeError, ValueError):
            return
        if not math.isfinite(ts) or ts <= 0.0:
            return
        self.tick_size = ts
        engine = getattr(self, "engine", None)
        if engine is not None:
            acquire_lock = getattr(engine, "_acquire_lock", None)
            lock_ctx = acquire_lock() if callable(acquire_lock) else None
            if lock_ctx is not None:
                with lock_ctx:
                    if isinstance(getattr(engine, "bracket", None), dict):
                        engine.bracket["tick_size"] = ts
                    if hasattr(engine, "tick_size"):
                        engine.tick_size = ts
                    if hasattr(engine, "_cached_indicators_key"):
                        engine._cached_indicators_key = None
                        engine._cached_indicators_df = None
            else:
                if isinstance(getattr(engine, "bracket", None), dict):
                    engine.bracket["tick_size"] = ts
                if hasattr(engine, "tick_size"):
                    engine.tick_size = ts
                if hasattr(engine, "_cached_indicators_key"):
                    engine._cached_indicators_key = None
                    engine._cached_indicators_df = None
        for strat in getattr(engine, "strategies", []) or []:
            if hasattr(strat, "tick_size"):
                strat.tick_size = ts

    @staticmethod
    def _extract_base_static(symbol: str) -> str:
        from src.config.settings import get_symbol_brackets, load_stack_config

        brackets = get_symbol_brackets(load_stack_config())
        return extract_base_symbol(symbol, known_symbols=brackets.keys())

    def _extract_base(self, symbol: str) -> str:
        return extract_base_symbol(symbol, known_symbols=self.all_brackets.keys())

    def _calculate_indicators(self, df):
        return prepare_indicator_frame(df.copy(), self.tick_size)

    def reset(self):
        self.engine.reset()

    def analyze(self, data: pd.DataFrame):
        if data is None or data.empty or not {"high", "low", "close"}.issubset(set(data.columns)):
            return None
        enabled_warmups = [
            int(getattr(s, "warmup_bars", 0) or 0)
            for s in getattr(self.engine, "strategies", []) or []
            if getattr(s, "enabled", True)
        ]
        required_warmup = min(enabled_warmups) if enabled_warmups else 200
        if len(data) < required_warmup:
            if len(data) % 20 == 0:  # Log every 20 bars to avoid spam
                self.logger.info(f"Warming up indicators: {len(data)}/{required_warmup} bars collected...")
            return None
        return self.engine.analyze(data)

    def get_strategy_description(self):
        return self.engine.get_strategy_description()

    def get_latest_indicators(self, data: pd.DataFrame):
        if len(data) == 0:
            return {"status": "Waiting for data..."}
        summary = self.engine.get_summary(data)
        aggregate = summary.get("aggregate_indicators", {})
        aggregate["strategy_details"] = summary.get("strategy_details", {})
        aggregate["blender"] = summary.get("blender", {})
        aggregate["status"] = aggregate.get("status", "Active")
        return aggregate

    def get_chart_overlays(self, data: pd.DataFrame):
        return self.engine.get_chart_overlays(data)
