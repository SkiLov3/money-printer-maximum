from decimal import Decimal


from src.agents.risk_agent import RiskAgent


def _make_agent(daily_profit_target=None, daily_loss_halt=None):
    agent = RiskAgent(account_id="TEST")
    # Override config-derived halts for deterministic tests.
    agent.daily_profit_target = (
        Decimal(str(daily_profit_target)) if daily_profit_target is not None else None
    )
    agent.daily_loss_halt = (
        Decimal(str(daily_loss_halt)) if daily_loss_halt is not None else None
    )
    # Ensure neither MLL nor legacy daily-loss false-positives during halt tests.
    agent.max_daily_loss = Decimal("999999")
    agent.max_drawdown = Decimal("999999")
    agent.minimum_balance = Decimal("0")
    agent.current_balance = Decimal("50000")
    agent.peak_balance = Decimal("50000")
    return agent


def test_validate_trade_allows_opposite_side_flip_at_max_positions():
    agent = _make_agent()
    agent.routing_config.setdefault("entry_filters", {})["allow_flips"] = True
    sym = "MNQM6"
    agent.position_limits["MNQ"] = {"max_positions": 1}
    agent.open_positions[sym] = [{"side": "Buy", "qty": 1, "entry": Decimal("20000")}]
    # An opposite-side intent against an existing position is a flip — must pass.
    assert agent.validate_trade(sym, 1, "Sell") is True


def test_validate_trade_rejects_same_side_at_max_positions():
    agent = _make_agent()
    sym = "MNQM6"
    agent.position_limits["MNQ"] = {"max_positions": 1}
    agent.open_positions[sym] = [{"side": "Buy", "qty": 1, "entry": Decimal("20000")}]
    # Same-side intent should still be blocked by max-positions.
    assert agent.validate_trade(sym, 1, "Buy") is False


def test_validate_trade_allows_first_entry_when_flat():
    agent = _make_agent()
    sym = "MNQM6"
    agent.position_limits["MNQ"] = {"max_positions": 1}
    agent.open_positions[sym] = []
    assert agent.validate_trade(sym, 1, "Buy") is True


def test_is_risk_limit_hit_fires_on_daily_profit_target():
    agent = _make_agent(daily_profit_target=1400)
    agent.current_daily_pnl = Decimal("1401")
    hit, reason = agent.is_risk_limit_hit()
    assert hit is True
    assert "Daily profit target reached" in reason


def test_is_risk_limit_hit_fires_on_daily_loss_halt():
    agent = _make_agent(daily_loss_halt=900)
    agent.current_daily_pnl = Decimal("-901")
    hit, reason = agent.is_risk_limit_hit()
    assert hit is True
    assert "Daily loss halt" in reason


def test_is_risk_limit_hit_not_fired_within_thresholds():
    agent = _make_agent(daily_profit_target=1400, daily_loss_halt=900)
    agent.current_daily_pnl = Decimal("1399")
    hit, _ = agent.is_risk_limit_hit()
    assert hit is False
    agent.current_daily_pnl = Decimal("-899")
    hit, _ = agent.is_risk_limit_hit()
    assert hit is False


def test_volatility_sizing_scales_quantity():
    agent = _make_agent()
    agent.feature_flags["instrument_sizing_enabled"] = True
    agent.feature_flags["volatility_sizing_enabled"] = True
    agent.routing_config["risk_per_trade_pct"] = 1.0  # 1% risk per trade
    agent.current_balance = Decimal("10000")
    # Equity = 10000, 1% = 100 risk budget
    
    agent.contract_meta["MESU6"] = {"tickSize": 0.25, "tickValue": 1.25}
    agent.symbol_brackets["MES"] = {"min_atr": 1.0, "max_atr": 3.0} # typical = 2.0
    agent.commissions_config["MES"] = 0.0  # isolate volatility scaling from commission cost
    
    # Cost per contract with 40 tick stop: 40 * 1.25 = 50.
    # Without volatility scaling: contracts = int(100 / 50) = 2.
    
    # 1. Volatility is equal to typical ATR (2.0) -> Multiplier = 1.0
    qty = agent.get_entry_quantity("MESU6", 10, sl_ticks=40, current_atr=2.0)
    assert qty == 2
    
    # 2. Volatility is higher (4.0) -> typical/atr = 2.0/4.0 = 0.5 -> Scaled budget = 50
    # contracts = int(50 / 50) = 1.
    qty_high_vol = agent.get_entry_quantity("MESU6", 10, sl_ticks=40, current_atr=4.0)
    assert qty_high_vol == 1
    
    # 3. Volatility is lower (1.0) -> typical/atr = 2.0/1.0 = 2.0 -> capped at 1.0 -> Scaled budget = 100
    # contracts = int(100 / 50) = 2.
    qty_low_vol = agent.get_entry_quantity("MESU6", 10, sl_ticks=40, current_atr=1.0)
    assert qty_low_vol == 2


def _make_mll_agent(balance: str, minimum_balance: str = "48000", start_headroom=1800, min_mult=0.45):
    agent = _make_agent(daily_loss_halt=550)
    agent.max_daily_loss = Decimal("550")
    agent.minimum_balance = Decimal(minimum_balance)
    agent.current_balance = Decimal(balance)
    agent.peak_balance = Decimal("50000")
    agent.routing_config["risk_per_trade_pct"] = 0.40
    agent.routing_config["max_single_trade_risk_pct"] = 0.40
    if start_headroom is not None:
        agent.routing_config["mll_scale_start_headroom"] = start_headroom
    else:
        agent.routing_config.pop("mll_scale_start_headroom", None)
    agent.routing_config["mll_scale_min_mult"] = min_mult
    agent.register_contract("MES", {"tickSize": 0.25, "tickValue": 1.25})
    agent.commissions_config["MES"] = 0.61
    # MES sl_ticks=40 -> 40 * $1.25 + $1.22 RT comm = $51.22/ct
    # MES sl_ticks=20 -> 20 * $1.25 + $1.22 RT comm = $26.22/ct
    return agent


def test_mll_headroom_scaling_fresh_mid_deep_and_floor():
    # Fresh $50,000 (headroom=$1,950 >= $1,800): mult=1.0, budget=$200 -> 200 // 51.22 = 3
    fresh = _make_mll_agent("50000")
    assert fresh.calculate_instrument_quantity("MES", sl_ticks=40) == 3

    # Mid-drawdown $49,000 (headroom=$950 < $1,800): mult=950/1800=0.5278, budget=$103.44 -> 2
    mid = _make_mll_agent("49000")
    assert mid.calculate_instrument_quantity("MES", sl_ticks=40) == 2

    # Deep drawdown $48,500 (headroom=$450, ratio 0.25 < floor 0.45): clamps at 0.45, budget=$87.30 -> 1
    deep = _make_mll_agent("48500")
    assert deep.calculate_instrument_quantity("MES", sl_ticks=40) == 1

    # Near-MLL $48,100 (headroom=$50 < 0.45 * $192.40): hard-caps budget at $50
    near = _make_mll_agent("48100")
    assert near.calculate_instrument_quantity("MES", sl_ticks=40) == 0  # $51.22 > $50
    assert near.calculate_instrument_quantity("MES", sl_ticks=20) == 1  # $26.22 <= $50

    # At/below MLL+$50 ($48,050): returns 0
    at_floor = _make_mll_agent("48050")
    assert at_floor.calculate_instrument_quantity("MES", sl_ticks=20) == 0
    below_floor = _make_mll_agent("48000")
    assert below_floor.calculate_instrument_quantity("MES", sl_ticks=20) == 0


def test_mll_headroom_caps_with_committed_open_stop_risk():
    # Balance $48,100 -> mll_headroom=$50; open 1 MES w/ 25t SL commits 25*1.25 + 0.61 = $31.86
    # Remaining MLL headroom = $18.14 < 20t MES ($26.22) -> returns 0
    near = _make_mll_agent("48100")
    near.record_position_open("MES", "Buy", 1, 6000.0, sl_ticks=25)
    assert near.calculate_instrument_quantity("MES", sl_ticks=20) == 0

    # When effective_dll is 0 (unlimited), MLL remaining still caps open risk
    near_no_dll = _make_mll_agent("48100")
    near_no_dll.max_daily_loss = Decimal("0")
    near_no_dll.daily_loss_halt = None
    near_no_dll.record_position_open("MES", "Buy", 1, 6000.0, sl_ticks=25)
    assert near_no_dll.calculate_instrument_quantity("MES", sl_ticks=20) == 0


def test_mll_headroom_scaling_disabled_when_unset_or_zero_floor():
    unset = _make_mll_agent("48500", start_headroom=None)
    # 0.40% of $48,500 = $194 -> 194 // 51.22 = 3 (no scaling)
    assert unset.calculate_instrument_quantity("MES", sl_ticks=40) == 3

    zero_floor = _make_mll_agent("48500", minimum_balance="0")
    assert zero_floor.calculate_instrument_quantity("MES", sl_ticks=40) == 3
