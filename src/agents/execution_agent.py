import contextlib
import logging
import os

from src.api.projectx_client import ProjectXClient


class ExecutionAgent:
    def __init__(self, client: ProjectXClient):
        self.client = client
        self.logger = logging.getLogger(__name__)
        self.mode = os.getenv("MODE", "simulation").strip().lower()
        self.simulated_session_pnl = 0.0

    def execute_trade(self, trade_intent):
        """Places an order with ProjectX, including SL/TP brackets."""
        symbol = trade_intent['symbol']
        side = trade_intent['side']
        quantity = trade_intent['quantity']
        sl_ticks = trade_intent.get('sl_ticks')
        tp_ticks = trade_intent.get('tp_ticks')

        # FIX: Support for disabling order brackets if the account uses "Position Brackets"
        # which are incompatible with API-sent SL/TP brackets.
        use_brackets = os.getenv("USE_ORDER_BRACKETS", "true").strip().lower() == "true"
        if not use_brackets:
            self.logger.info(f"USE_ORDER_BRACKETS is false. Stripping brackets from {symbol} order.")
            sl_ticks = None
            tp_ticks = None
        else:
            metadata = trade_intent.get("metadata") or {}
            if isinstance(metadata, dict) and (
                metadata.get("stop_price") is not None
                or metadata.get("target_price") is not None
                or metadata.get("target_r_multiple") is not None
            ):
                import math
                order_type_norm = str(trade_intent.get("order_type") or "Market").strip().lower()
                if order_type_norm == "market":
                    entry_ref = trade_intent.get("entry_price")
                else:
                    entry_ref = (
                        trade_intent.get("limit_price")
                        or trade_intent.get("stop_price")
                        or trade_intent.get("entry_price")
                    )
                meta_fn = getattr(self.client, "get_contract_meta", None)
                c_meta = meta_fn(symbol) if callable(meta_fn) else None
                tick_sz = float(c_meta.get("tickSize") or 0.0) if isinstance(c_meta, dict) else 0.0
                if tick_sz <= 0:
                    from src.agents.strategy_agent import StrategyAgent
                    from src.config.settings import (
                        get_symbol_brackets,
                        load_stack_config,
                    )
                    base_sym = StrategyAgent._extract_base_static(symbol)
                    tick_sz = float(get_symbol_brackets(load_stack_config()).get(base_sym, {}).get("tick_size", 0.0) or 0.0)
                side_norm = str(side or "").strip().lower()
                is_buy = side_norm in ("buy", "long", "0")
                is_sell = side_norm in ("sell", "short", "1")
                if entry_ref is not None and tick_sz > 0:
                    try:
                        ep = float(entry_ref)
                        if math.isfinite(ep) and ep > 0:
                            sp = metadata.get("stop_price")
                            if sp is not None:
                                sp_f = float(sp)
                                if math.isfinite(sp_f):
                                    if (is_buy and sp_f >= ep) or (is_sell and sp_f <= ep):
                                        msg = f"stop_price ({sp_f}) already breached by entry_price ({ep})"
                                        self.logger.warning(f"Execution REJECTED for {symbol}: {msg}")
                                        return {"status": "rejected", "message": msg}
                                    if is_buy:
                                        sl_ticks = max(1, int(math.ceil(round((ep - sp_f) / tick_sz, 6))))
                                    elif is_sell:
                                        sl_ticks = max(1, int(math.ceil(round((sp_f - ep) / tick_sz, 6))))
                            tp = metadata.get("target_price")
                            tr_mult = metadata.get("target_r_multiple")
                            if tp is not None:
                                tp_f = float(tp)
                                if math.isfinite(tp_f):
                                    if (is_buy and tp_f <= ep) or (is_sell and tp_f >= ep):
                                        msg = f"target_price ({tp_f}) already breached by entry_price ({ep})"
                                        self.logger.warning(f"Execution REJECTED for {symbol}: {msg}")
                                        return {"status": "rejected", "message": msg}
                                    if is_buy:
                                        tp_ticks = max(1, int(math.floor(round((tp_f - ep) / tick_sz, 6))))
                                    elif is_sell:
                                        tp_ticks = max(1, int(math.floor(round((ep - tp_f) / tick_sz, 6))))
                            elif tr_mult is not None and sl_ticks:
                                tr_f = float(tr_mult)
                                if math.isfinite(tr_f) and tr_f > 0:
                                    tp_ticks = max(1, round(int(sl_ticks) * tr_f))
                    except (ValueError, TypeError) as meta_err:
                        self.logger.debug(f"Metadata bracket override skipped for {symbol}: {meta_err}")

        # Log that we are sending a simulated order and INTERCEPT it
        if self.mode != "live":
            self.logger.info(f"SIMULATION [{symbol}]: Dispatching paper trade to broker API -> {side} {quantity} (SL:{sl_ticks}, TP:{tp_ticks})")
            # HARD INTERCEPT: Return a fake success payload instantly
            import uuid
            return {
                "success": True, 
                "orderId": f"MOCK-{uuid.uuid4().hex[:8]}", 
                "status": "simulation_fill"
            }

        # EXTRA SAFETY SWITCH for LIVE mode
        live_switch = os.getenv("ACTUAL_LIVE_TRADING", "false").strip().lower()
        if live_switch != "true":
            self.logger.critical(f"LIVE MODE BLOCK: Bot is in live mode but ACTUAL_LIVE_TRADING is not 'true'. Intercepting order for {symbol}.")
            return {"status": "error", "message": "Live trading switch is OFF."}

        try:
            # Call ProjectX API via client with brackets and order type parameters
            response = self.client.place_order(
                symbol=symbol,
                quantity=quantity,
                side=side,
                order_type=trade_intent.get('order_type', 'Market'),
                limit_price=trade_intent.get('limit_price'),
                stop_price=trade_intent.get('stop_price'),
                sl_ticks=sl_ticks,
                tp_ticks=tp_ticks,
            )
            
            # FIX #15: Verify order success before reporting
            if isinstance(response, dict):
                if response.get("ambiguous") is True:
                    error_msg = response.get("errorMessage") or response.get("message") or "Ambiguous transport error"
                    self.logger.error(f"Order execution ambiguous (transport error): {error_msg}")
                    return {"status": "timeout_unknown", "ambiguous": True, "message": error_msg}

                if response.get("status") in ("error", "rejected") or response.get("success") is False:
                    error_msg = response.get("errorMessage") or response.get("message") or "Unknown order error"

                    # PROACTIVE HELP: Detect TopstepX bracket conflict
                    if "Position Brackets" in str(error_msg):
                        self.logger.critical(
                            "TOPSTEPX BRACKET CONFLICT DETECTED: Your account has 'Position Brackets' enabled. "
                            "Either disable 'Position Brackets' in TopstepX dashboard, or set USE_ORDER_BRACKETS=false in your .env."
                        )

                    self.logger.error(f"Order REJECTED by broker: {error_msg}")
                    return {"status": "rejected", "message": error_msg}

                order_id = response.get("orderId") or response.get("id")
                self.logger.info(f"LIVE Order CONFIRMED: {side} {quantity}x {symbol} (ID: {order_id})")
            else:
                self.logger.warning(f"Unexpected response type from broker: {type(response)}")
            
            return response
        except Exception as e:
            self.logger.error(f"Execution failed: {e}")
            return {"status": "error", "message": str(e)}

    def flatten_position(self, symbol, quantity, current_side):
        """FIX #4: Closes a specific position for a symbol (market order opposite side)."""
        if self.mode != "live":
            self.logger.info(f"SIMULATION: Dispatching paper flatten to broker API -> {symbol} {quantity}x {current_side}")
            import uuid
            return {
                "success": True, 
                "orderId": f"MOCK-FLAT-{uuid.uuid4().hex[:8]}", 
                "status": "simulation_fill"
            }
        
        # EXTRA SAFETY SWITCH for LIVE mode
        live_switch = os.getenv("ACTUAL_LIVE_TRADING", "false").strip().lower()
        if live_switch != "true":
            self.logger.critical(f"LIVE MODE BLOCK (Flatten): Intercepting order for {symbol}.")
            return {"status": "error", "message": "Live trading switch is OFF."}

        if quantity <= 0:
            self.logger.info(f"Position for {symbol} already flat (quantity={quantity}).")
            return {"status": "noop", "message": f"Position already flat (quantity={quantity})"}
        
        try:
            # [STRICT GATE] Cancel any open SL/TP bracket orders for this symbol BEFORE sending
            # the closing market order. Even if sweeping fails or times out, we MUST PROCEED
            # with closing the position to guarantee emergency liquidation and avoid catastrophic runaway risk.
            try:
                cancelled = self.client.cancel_open_orders_for_symbol(symbol)
                self.logger.info(f"Pre-flatten: cancelled {cancelled} open bracket order(s) for {symbol}")
            except Exception as ce:
                self.logger.error(
                    f"Pre-flatten bracket cancel warning for {symbol}: {ce}. "
                    "Proceeding with market flatten order to guarantee position liquidation."
                )

            # Try atomic server-side closeContract first (avoids flipping into a naked reverse
            # position if a protective SL/TP filled milliseconds before cancel ran).
            close_fn = getattr(self.client, "close_contract", None)
            if callable(close_fn):
                try:
                    close_res = close_fn(symbol)
                    if isinstance(close_res, dict) and close_res.get("success") is True:
                        self.logger.info(f"Atomic close_contract succeeded for {symbol}")
                        try:
                            self.client.cancel_open_orders_for_symbol(symbol)
                        except Exception:
                            pass
                        return close_res
                except Exception as cc_exc:
                    self.logger.warning(f"Atomic close_contract fallback check for {symbol}: {cc_exc}")

            # Verify whether the broker already shows flat before sending a naked opposite Market order
            get_pos_fn = getattr(self.client, "get_positions", None)
            if callable(get_pos_fn):
                try:
                    live_positions = get_pos_fn()
                    if isinstance(live_positions, list):
                        sym_cache = None
                        c_cache = None
                        get_snaps = getattr(self.client, "get_symbol_cache_snapshots", None)
                        if callable(get_snaps):
                            raw_snaps = get_snaps()
                            if (
                                isinstance(raw_snaps, tuple)
                                and len(raw_snaps) == 2
                                and isinstance(raw_snaps[0], dict)
                                and isinstance(raw_snaps[1], dict)
                            ):
                                sym_cache, c_cache = raw_snaps
                        if sym_cache is None or c_cache is None:
                            raw_lock = getattr(self.client, "_symbol_cache_lock", None)
                            use_lock = (
                                raw_lock
                                if hasattr(raw_lock, "__enter__") and type(raw_lock).__module__ != "unittest.mock"
                                else contextlib.nullcontext()
                            )
                            with use_lock:
                                sym_cache = dict(getattr(self.client, "symbol_to_id_cache", {}) or {})
                                c_cache = dict(getattr(self.client, "contract_cache", {}) or {})
                        target_cid = str(
                            sym_cache.get(symbol)
                            or (c_cache.get(symbol) or {}).get("id")
                            or (symbol if str(symbol).startswith("CON.") else "")
                        )
                        live_qty = 0
                        live_side = None
                        for p in live_positions:
                            if not isinstance(p, dict):
                                continue
                            pcid = str(p.get("contractId") or "")
                            psym = str(p.get("symbol") or p.get("contractDisplayName") or "")
                            pqty = int(abs(float(p.get("size") or p.get("qty") or 0)))
                            if pqty > 0 and ((target_cid and pcid == target_cid) or psym == symbol or pcid == symbol):
                                live_qty += pqty
                                ptype = p.get("type")
                                if ptype in (1, "1"):
                                    live_side = "Buy"
                                elif ptype in (2, "2"):
                                    live_side = "Sell"
                                elif p.get("side") is not None:
                                    live_side = p.get("side")
                        if live_qty <= 0:
                            self.logger.info(f"Broker already confirms flat for {symbol}; skipping fallback Market flatten.")
                            try:
                                self.client.cancel_open_orders_for_symbol(symbol)
                            except Exception:
                                pass
                            return {"status": "noop", "success": True, "message": "Already flat at broker"}
                        quantity = live_qty
                        if live_side is not None:
                            current_side = live_side
                except Exception as pos_exc:
                    self.logger.debug(f"Pre-market-flatten position check failed for {symbol}: {pos_exc}")

            # Determine opposite side (case-insensitive and type-safe)
            if isinstance(current_side, int):
                close_side = "Sell" if current_side == 0 else "Buy"
            else:
                side_norm = str(current_side).strip().lower()
                close_side = "Sell" if side_norm in ("0", "buy", "long", "bid") else "Buy"

            # Place a market order to close
            response = self.client.place_order(
                symbol=symbol,
                quantity=quantity,
                side=close_side,
                order_type="Market"
            )
            
            if isinstance(response, dict) and (response.get('success') is False or response.get('status') in ('error', 'rejected')):
                error_msg = response.get('errorMessage') or response.get('message') or 'Unknown flatten error'
                self.logger.error(f"Flatten FAILED for {symbol}: {error_msg}")
                return {"status": "rejected", "success": False, "message": error_msg}

            self.logger.info(f"Flatten order ({close_side} {quantity}) sent for {symbol}")

            # Post-flatten sweep: ensure no lingering orphaned bracket orders remain
            try:
                self.client.cancel_open_orders_for_symbol(symbol)
            except Exception:
                pass
            
            return response
        except Exception as e:
            self.logger.error(f"Flatten execution failed for {symbol}: {e}")
            return {"status": "error", "message": str(e)}
