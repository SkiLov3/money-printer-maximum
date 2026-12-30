from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from src.trading.filters import FilterManager, TradingFilterContext


@dataclass
class RouterRejection:
    reason: str
    stage: str
    filter_name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RouterResult:
    accepted: bool
    quantity: int = 0
    result: dict[str, Any] | None = None
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class TradeRouter:
    def __init__(self, risk_agent, execution_agent, telemetry=None, filter_manager: FilterManager | None = None):
        self.risk_agent = risk_agent
        self.execution_agent = execution_agent
        self.telemetry = telemetry
        self.filter_manager = filter_manager or FilterManager()

    def route_trade(self, trade_intent: dict[str, Any], route_context: dict[str, Any]) -> RouterResult | RouterRejection:
        now_dt = route_context.get("now_dt") or datetime.now(timezone.utc)
        filter_context = TradingFilterContext(
            symbol=trade_intent["symbol"],
            now_dt=now_dt,
            trade_intent=trade_intent,
            market_open=bool(route_context.get("market_open", True)),
            news_standdown=bool(route_context.get("news_standdown", False)),
            near_close=bool(route_context.get("near_close", False)),
            active_count=int(route_context.get("active_count", 0)),
            max_positions=int(route_context.get("max_positions", 1)),
            pending_order=bool(route_context.get("pending_order", False)),
            last_signal_time=float(route_context.get("last_signal_time", 0.0)),
            cooldown_seconds=int(route_context.get("cooldown_seconds", 0)),
            existing_side=str(route_context.get("existing_side", "") or ""),
        )
        allowed, decisions = self.filter_manager.evaluate_entry(filter_context)
        if not allowed:
            blocker = decisions[-1]
            return RouterRejection(blocker.reason, "filter", blocker.name, {"decisions": [d.__dict__ for d in decisions]})

        metadata = trade_intent.get("metadata") or {}
        if not isinstance(metadata, dict):
            metadata = {}

        order_type = str(trade_intent.get("order_type") or "Market").strip().lower()
        effective_sl_ticks = trade_intent.get("sl_ticks")
        effective_tp_ticks = trade_intent.get("tp_ticks")

        if order_type == "market":
            cur_price = route_context.get("current_price")
            ep_raw = cur_price if (cur_price is not None and float(cur_price) > 0) else trade_intent.get("entry_price")
        else:
            ep_raw = (
                trade_intent.get("limit_price")
                or trade_intent.get("stop_price")
                or trade_intent.get("entry_price")
                or route_context.get("current_price")
            )

        has_bracket_prices = (
            metadata.get("stop_price") is not None
            or metadata.get("target_price") is not None
            or metadata.get("target_r_multiple") is not None
        )
        if has_bracket_prices and ep_raw is not None:
            meta_fn = getattr(getattr(self.execution_agent, "client", None), "get_contract_meta", None)
            c_meta = meta_fn(trade_intent["symbol"]) if callable(meta_fn) else None
            tick_sz = float(c_meta.get("tickSize") or 0.0) if isinstance(c_meta, dict) else 0.0
            if tick_sz <= 0.0 and hasattr(self.risk_agent, "get_tick_size"):
                tick_sz = float(self.risk_agent.get_tick_size(trade_intent["symbol"]) or 0.0)

            if tick_sz > 0:
                try:
                    ep = float(ep_raw)
                except (ValueError, TypeError):
                    ep = 0.0
                if math.isfinite(ep) and ep > 0:
                    side_norm = str(trade_intent.get("side") or "").strip().lower()
                    is_buy = side_norm in ("buy", "long", "0")
                    is_sell = side_norm in ("sell", "short", "1")

                    if metadata.get("stop_price") is not None:
                        try:
                            sp = float(metadata["stop_price"])
                        except (ValueError, TypeError):
                            sp = None
                        if sp is not None and math.isfinite(sp):
                            if (is_buy and sp >= ep) or (is_sell and sp <= ep):
                                return RouterRejection(
                                    f"stop_price ({sp}) already breached by entry price ({ep})",
                                    "bracket",
                                )
                            if is_buy:
                                effective_sl_ticks = max(1, int(math.ceil(round((ep - sp) / tick_sz, 6))))
                            elif is_sell:
                                effective_sl_ticks = max(1, int(math.ceil(round((sp - ep) / tick_sz, 6))))

                    if metadata.get("target_price") is not None:
                        try:
                            tp = float(metadata["target_price"])
                        except (ValueError, TypeError):
                            tp = None
                        if tp is not None and math.isfinite(tp):
                            if (is_buy and tp <= ep) or (is_sell and tp >= ep):
                                return RouterRejection(
                                    f"target_price ({tp}) already breached by entry price ({ep})",
                                    "bracket",
                                )
                            if is_buy:
                                effective_tp_ticks = max(1, int(math.floor(round((tp - ep) / tick_sz, 6))))
                            elif is_sell:
                                effective_tp_ticks = max(1, int(math.floor(round((ep - tp) / tick_sz, 6))))
                    elif metadata.get("target_r_multiple") is not None and effective_sl_ticks:
                        try:
                            tr_f = float(metadata["target_r_multiple"])
                            if math.isfinite(tr_f) and tr_f > 0:
                                effective_tp_ticks = max(1, round(int(effective_sl_ticks) * tr_f))
                        except (ValueError, TypeError):
                            pass

        try:
            quantity = self.risk_agent.get_entry_quantity(
                trade_intent["symbol"],
                int(trade_intent["quantity"]),
                sl_ticks=effective_sl_ticks,
                current_price=route_context.get("current_price"),
                current_atr=metadata.get("atr"),
                atr_scaled_sl=bool(metadata.get("atr_scaled_sl", False)),
            )
        except TypeError:
            # Fallback for mock risk_agent in tests that doesn't accept atr_scaled_sl
            quantity = self.risk_agent.get_entry_quantity(
                trade_intent["symbol"],
                int(trade_intent["quantity"]),
                sl_ticks=effective_sl_ticks,
                current_price=route_context.get("current_price"),
                current_atr=metadata.get("atr"),
            )
        if quantity <= 0:
            return RouterRejection("quantity sizing returned 0", "size")

        if not self.risk_agent.validate_trade(trade_intent["symbol"], quantity, trade_intent["side"]):
            return RouterRejection("risk validation rejected trade", "risk")

        routed_intent = dict(trade_intent)
        routed_intent["quantity"] = quantity
        if ep_raw is not None:
            try:
                ep_val = float(ep_raw)
                if math.isfinite(ep_val) and ep_val > 0:
                    routed_intent["entry_price"] = ep_val
            except (ValueError, TypeError):
                pass
        if routed_intent.get("entry_price") is None and route_context.get("current_price"):
            routed_intent["entry_price"] = route_context.get("current_price")
        if effective_sl_ticks is not None:
            routed_intent["sl_ticks"] = effective_sl_ticks
        if effective_tp_ticks is not None:
            routed_intent["tp_ticks"] = effective_tp_ticks
        self.risk_agent.set_pending(trade_intent["symbol"], True)
        try:
            result = self.execution_agent.execute_trade(routed_intent)
        except Exception as exc:
            self.risk_agent.set_pending(trade_intent["symbol"], False)
            return RouterRejection(f"execution exception: {exc}", "execution")

        if not isinstance(result, dict):
            self.risk_agent.set_pending(trade_intent["symbol"], False)
            return RouterRejection("execution rejected", "execution")

        if result.get("status") == "timeout_unknown" or result.get("ambiguous"):
            # Fail closed: keep pending_orders=True until SupervisorAgent reconciles via REST.
            return RouterRejection(
                result.get("message", "execution transport timeout"),
                "execution_ambiguous",
                metadata={"ambiguous": True},
            )

        if result.get("status") in ("rejected", "error"):
            self.risk_agent.set_pending(trade_intent["symbol"], False)
            return RouterRejection(result.get("message", "execution rejected"), "execution")

        if self.telemetry:
            self.telemetry.record_signal(
                trade_intent["symbol"],
                trade_intent.get("strategy_name", "unknown"),
                "router_accepted",
                trade_intent.get("side"),
                now_dt,
                route_context.get("current_price"),
                metadata={"quantity": quantity, "source": trade_intent.get("source", "strategy")},
            )
        return RouterResult(
            True,
            quantity,
            result=result,
            reason="accepted",
            metadata={"sl_ticks": effective_sl_ticks, "tp_ticks": effective_tp_ticks},
        )
