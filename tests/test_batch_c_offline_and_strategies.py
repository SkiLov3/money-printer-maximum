"""Regression tests for Batch C fixes (Offline Optimization, Learning/Vision, Scripts, BaseStrategy & Sibling Strategies)."""
from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

import scripts.backfill_bars as backfill_bars
import scripts.backfill_broker_trades as backfill_broker
import scripts.build_continuous_bars as continuous_bars
import scripts.optimize_portfolio_mix as portfolio_mix
import scripts.promote_best_config as promote_cfg
from src.mega_vision.agent import MegaStrategyAgent, MegaVisionConfig
from src.optimization.adaptive_runner import AdaptiveOptimizerRunner
from src.optimization.context_embedder import _safe_float, embed_market, embed_params
from src.optimization.experience_store import ExperienceStore
from src.optimization.guardrails import check_consecutive_passes, check_permutation_significance
from src.optimization.llm_analysis_builder import AnalysisBuilder
from src.optimization.llm_analyst import LLMAnalyst
from src.strategies.always_in_15m_ema200 import AlwaysIn15mEMA200Strategy
from src.strategies.always_in_vote import AlwaysInVoteStrategy
from src.strategies.base import BaseStrategy, StrategySignal
from src.strategies.golden_zone_scalper import GoldenZoneScalperStrategy
from src.strategies.htf_level_retest import HTFLevelRetestStrategy
from src.strategies.otz_continuation import OTZContinuationStrategy
from src.strategies.previous_bar_breakout import PreviousBarBreakoutStrategy
from src.strategies.trend_following import TrendFollowingStrategy


def _bars(n: int = 80, *, start: str = "2026-04-30T13:30:00Z", freq: str = "1min", base: float = 5500.0) -> pd.DataFrame:
    ts = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    closes = [base + 0.25 * (i % 7) for i in range(n)]
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": closes,
            "high": [c + 0.5 for c in closes],
            "low": [c - 0.5 for c in closes],
            "close": closes,
            "volume": [100 for _ in range(n)],
            "price": closes,
        }
    )


def test_guardrails_consecutive_passes_and_permutation_failures():
    df = _bars(100)
    res = check_consecutive_passes(
        data=df,
        config={},
        backtest_fn=lambda _w, _c: {"combine_evaluation": {"passed": True}},
        n_required=3,
        offset_days=[0, 1, 2],
        bars_per_day=80,
        min_bars=50,
    )
    # Offset 1 (len=20 < 50) and offset 2 (len=0 < 50) must NOT silently fall back to full data
    assert res["all_passed"] is False
    assert res["passes"] == [True, False, False]
    assert res["attempts"][1]["reason"] == "insufficient_bars_for_offset"

    perm_none = check_permutation_significance(
        real_return=500.0,
        data=df,
        config={},
        backtest_fn=lambda _d, _c: None,
        n_permutations=5,
    )
    assert perm_none["significant"] is False
    assert perm_none["p_value"] == 1.0


def test_adaptive_runner_dotted_value_bounds_and_cache_cap(tmp_path):
    csv_path = tmp_path / "data.csv"
    df = _bars(20)
    df.to_csv(csv_path, index=False)

    runner = AdaptiveOptimizerRunner(
        "MES",
        str(csv_path),
        experience_path=str(tmp_path / "exp.jsonl"),
        checkpoint_path=str(tmp_path / "cp.json"),
        reports_dir=str(tmp_path / "reports"),
    )
    target = {"strategies": [{"params": {}}]}
    runner._set_dotted_value(target, "strategies.999999.params.x", 1)
    assert len(target["strategies"]) == 1
    runner._set_dotted_value(target, "strategies.notanint.params.x", 1)
    assert len(target["strategies"]) == 1

    # Fingerprint ignores id(df), caps cache to 16 entries, distinguishes permuted OHLC with identical endpoints
    from src.optimization.guardrails import _permute_ohlc

    for idx in range(20):
        part = _bars(10, start=f"2026-05-{(idx % 20) + 1:02d}T13:30:00Z", base=5000.0 + idx)
        runner._prepared_indicators(part, "optimizer_fast", {})
    assert len(runner._prepared_cache) == 16

    same_copy = _bars(10, start="2026-05-20T13:30:00Z", base=5000.0 + 19)
    before_keys = list(runner._prepared_cache.keys())
    cached = runner._prepared_indicators(same_copy, "optimizer_fast", {})
    assert runner._prepared_indicators(same_copy, "optimizer_fast", {}) is cached
    assert list(runner._prepared_cache.keys()) == before_keys

    perm_a = _permute_ohlc(same_copy, seed=1)
    perm_b = _permute_ohlc(same_copy, seed=2)
    ind_a = runner._prepared_indicators(perm_a, "optimizer_fast", {})
    ind_b = runner._prepared_indicators(perm_b, "optimizer_fast", {})
    assert ind_a is not ind_b


def test_experience_store_bare_filename_and_corrupt_line(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = ExperienceStore("bare_exp.jsonl")
    with open(tmp_path / "bare_exp.jsonl", "w", encoding="utf-8") as fh:
        fh.write('{"type": "trial", "outcome": {"total_pnl": 10}}\n')
        fh.write("corrupt-json-line\n")
        fh.write("[1, 2, 3]\n")
    rows = store._read_all()
    assert len(rows) == 1
    assert rows[0]["type"] == "trial"


def test_context_embedder_nan_empty_and_bool_safety():
    assert _safe_float(float("nan"), default=3.0) == 3.0
    assert _safe_float(float("inf"), default=3.0) == 3.0
    assert embed_market(pd.DataFrame()) == [0.0] * 7
    emb = embed_params({"strategies": [{"enabled": True, "priority": 100, "params": {"flag": True, "x": 10, "y": None}}]})
    # bool True must not add 0.01; only x=10 contributes 0.1 + 1.0(enabled) + 1.0(priority/100)
    assert emb[0] == pytest.approx(2.1)


def test_llm_analyst_and_builder_edge_cases(tmp_path):
    analyst = LLMAnalyst(database=SimpleNamespace(connected=False), config={"reports_dir": str(tmp_path)})
    parsed = analyst._parse('```json\n[1, 2, 3]\n```\n```json\n{"config_changes": {"a": 1}, "code_patches": "bad"}\n```')
    assert parsed.config_changes == {"a": 1}
    assert parsed.code_patches == []

    builder = AnalysisBuilder(reports_dir=str(tmp_path))
    sec = builder._build_trial_summary(
        {
            "status": {},
            "trials": [{"trial": 1, "score": None, "summary": {"total_pnl": 10}}],
        }
    )
    assert "trial=1" in sec
    prior = builder._build_prior_analysis([{"epoch": 1, "reasoning": "ok", "config_changes": None, "code_patches": None}])
    assert "config_changes=0" in prior


def test_mega_vision_parse_response_and_sdk_forwarding(monkeypatch):
    agent = MegaStrategyAgent(MegaVisionConfig(mode="shadow", external_calls_enabled=True))
    signals = [{"strategy_name": "mtf_trend_scalper", "side": "Buy", "confidence": 0.5}]

    # Text with stray {braces} before fenced JSON must still extract the valid dict
    parsed = agent._parse_response('Here are notes {not json} ```json\n{"strategy_name": "mtf_trend_scalper", "confidence": "nan", "reasoning": "ok"}\n```', signals)
    assert parsed is not None
    assert parsed["strategy_name"] == "mtf_trend_scalper"
    assert parsed["confidence"] == 0.0

    # _query_sdk forwards candidate_signals
    async def _fake_query(**_kwargs):
        yield SimpleNamespace(text='{"strategy_name": "mtf_trend_scalper", "confidence": 0.9, "reasoning": "sdk"}')

    monkeypatch.setattr("src.mega_vision.agent._HAS_SDK", True)
    monkeypatch.setattr("src.mega_vision.agent.ClaudeAgentOptions", lambda **kw: kw)
    monkeypatch.setattr("src.mega_vision.agent.query", _fake_query)
    monkeypatch.setattr(agent, "_load_system_prompt", lambda: "sys")
    monkeypatch.setattr(agent, "_render_prompt", lambda *_a: "prompt")

    res = asyncio.run(agent.decide(datetime.now(timezone.utc), signals, {}))
    assert res["side"] == "Buy"
    assert res["confidence"] == pytest.approx(0.9)


def test_scripts_promote_backfill_continuous_broker_and_portfolio(tmp_path, monkeypatch):
    # promote_best_config handles full-stack dict, strategy dict, and raw list without double nesting
    base_cfg = tmp_path / "base.yaml"
    base_cfg.write_text("symbol: MES\nstrategies: {}\n", encoding="utf-8")
    for idx, cfg_obj in enumerate(
        [
            {"strategies": {"strategies": [{"name": "mtf_trend_scalper", "enabled": True}]}},
            {"strategies": [{"name": "mtf_trend_scalper", "enabled": True}]},
            [{"name": "mtf_trend_scalper", "enabled": True}],
        ]
    ):
        rep_path = tmp_path / f"report_{idx}.json"
        rep_path.write_text(json.dumps({"best_trial": {"config": cfg_obj}}), encoding="utf-8")
        out_cfg = tmp_path / f"out_{idx}.yaml"
        monkeypatch.setattr(sys, "argv", ["promote_best_config.py", "--report", str(rep_path), "--base-config", str(base_cfg), "--output", str(out_cfg)])
        assert promote_cfg.main() == 0
        promoted = yaml.safe_load(out_cfg.read_text(encoding="utf-8"))
        assert isinstance(promoted["strategies"]["strategies"], list)
        assert promoted["strategies"]["strategies"][0]["name"] == "mtf_trend_scalper"

    # backfill_bars._parse_utc preserves timezone offsets cleanly
    parsed_et = backfill_bars._parse_utc("2026-04-30T10:00:00-04:00")
    assert parsed_et.tzinfo == timezone.utc
    assert parsed_et.hour == 14

    # build_continuous_bars: 0-volume day keeps current contract & 4-day holiday basis works
    monkeypatch.setattr(continuous_bars, "ROOT", tmp_path)
    monkeypatch.setattr(continuous_bars, "OUT", tmp_path / "continuous")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    d_m = pd.DataFrame(
        [
            {"timestamp": "2026-04-02T14:00:00Z", "open": 100, "high": 101, "low": 99, "close": 100, "volume": 500},
            {"timestamp": "2026-04-03T14:00:00Z", "open": 100, "high": 100, "low": 100, "close": 100, "volume": 0},
        ]
    )
    d_z = pd.DataFrame(
        [
            {"timestamp": "2026-04-03T14:00:00Z", "open": 105, "high": 105, "low": 105, "close": 105, "volume": 0},
            {"timestamp": "2026-04-06T14:00:00Z", "open": 105, "high": 106, "low": 104, "close": 105, "volume": 900},
        ]
    )
    d_m.to_csv(data_dir / "mesm6_1m_test.csv", index=False)
    d_z.to_csv(data_dir / "mesz6_1m_test.csv", index=False)
    sel, report = continuous_bars.build("MES")
    assert sel is not None
    # On zero-volume day (2026-04-03), kept MESM6 instead of flipping to MESZ6
    day3 = sel[sel["timestamp"].dt.strftime("%Y-%m-%d") == "2026-04-03"]
    assert list(day3["contract"].unique()) == ["MESM6"]
    # 3-day holiday gap (Apr 3 -> Apr 6) preserved roll basis (+5.0)
    assert report["rolls"][0]["basis"] == 5.0

    # backfill_broker_trades: single exit closing two FIFO entries
    fills = [
        {"contractId": "CON.F.US.MES.Z26", "creationTimestamp": "2026-04-30T14:00:00Z", "side": 0, "size": 1, "price": 5500.0, "fees": 0.6, "orderId": "E1", "profitAndLoss": None},
        {"contractId": "CON.F.US.MES.Z26", "creationTimestamp": "2026-04-30T14:01:00Z", "side": 0, "size": 1, "price": 5501.0, "fees": 0.6, "orderId": "E2", "profitAndLoss": None},
        {"contractId": "CON.F.US.MES.Z26", "creationTimestamp": "2026-04-30T14:05:00Z", "side": 1, "size": 2, "price": 5502.0, "fees": 1.2, "orderId": "X1", "profitAndLoss": 20.0},
    ]
    trips = backfill_broker.pair_round_trips(fills)
    assert len(trips) == 2
    assert sum(t["pnl"] for t in trips) == pytest.approx(20.0)
    assert sum(t["fees"] for t in trips) == pytest.approx(2.4)

    # optimize_portfolio_mix: otz_continuation_candidates preserves both trigger_zone_modes & normalize_portfolio_trade avoids extra deduction
    otz_cands = portfolio_mix.otz_continuation_candidates()
    assert any("wick_touch_any_close" in c["candidate_id"] for c in otz_cands)
    assert any("close_inside" in c["candidate_id"] for c in otz_cands)
    norm_trade = portfolio_mix.normalize_portfolio_trade({"pnl": 100.0, "qty": 2}, "MES", 0.62)
    assert norm_trade["entry_commission_adjustment"] == 0.0
    assert norm_trade["pnl"] == 100.0


def test_base_strategy_pre_super_merge_and_sibling_strategies_edge_cases():
    class _Dummy(BaseStrategy):
        name = "dummy"
        warmup_bars = 10

        def get_description(self) -> str:
            return "dummy"

        def on_bar(self, index, bars, indicators) -> StrategySignal | None:
            return None

    strat = _Dummy(
        "MESZ6",
        {
            "enabled": True,
            "warmup_bars": 5,
            "priority": 1,
            "symbol_params": {
                "MES": {"warmup_bars": 25, "priority": 2, "enabled": True},
                "MESZ6": {"warmup_bars": 40, "priority": 9, "enabled": False},
            },
        },
    )
    assert strat.warmup_bars == 40
    assert strat.priority == 9
    assert strat.enabled is False

    # Empty enabled_symbols=[] treats strategy as enabled on all symbols; SimpleMarketMetricsStrategy works cleanly
    from src.strategies.simple_market_metrics import SimpleMarketMetricsStrategy

    smm = SimpleMarketMetricsStrategy("MNQ", {"enabled_symbols": ["MNQ"]})
    assert smm.enabled is True
    htf_all = HTFLevelRetestStrategy("MNQM6", {"enabled_symbols": []})
    assert htf_all.enabled is True

    # Rolling window timestamp cooldown on sibling strategy (constant index=35, advancing timestamp, 5m bar advancing index, epoch seconds, rewind)
    pbb = PreviousBarBreakoutStrategy("MES", {"min_signal_gap_bars": 5, "warmup_bars": 12, "lookback": 10})
    b0 = _bars(40)
    pbb._last_signal_index = 35
    pbb._last_signal_ts = pd.Timestamp(b0["timestamp"].iloc[35]).tz_convert("UTC")
    assert pbb._in_signal_cooldown(35, b0.iloc[35], pbb._last_signal_index, pbb._last_signal_ts, 5) is True
    b_later = _bars(40, start="2026-04-30T13:36:00Z")
    assert pbb._in_signal_cooldown(35, b_later.iloc[35], pbb._last_signal_index, pbb._last_signal_ts, 5) is False
    # Advancing index on 5m bars still waits min_gap_bars=5 bars (36 is blocked, 40 allowed)
    b_5m = _bars(45, freq="5min")
    assert pbb._in_signal_cooldown(36, b_5m.iloc[36], pbb._last_signal_index, pbb._last_signal_ts, 5) is True
    assert pbb._in_signal_cooldown(40, b_5m.iloc[40], pbb._last_signal_index, pbb._last_signal_ts, 5) is False
    # Rewound timestamp at same index never wedges permanently
    b_earlier = _bars(40, start="2026-04-30T12:00:00Z")
    assert pbb._in_signal_cooldown(35, b_earlier.iloc[35], pbb._last_signal_index, pbb._last_signal_ts, 5) is False
    # Numeric epoch seconds parse accurately
    parsed_epoch = pbb._parse_utc_ts(1_777_560_000)
    assert parsed_epoch is not None and parsed_epoch.year >= 2026

    # AlwaysInVoteStrategy handles NaN ADX in get_snapshot without TypeError
    vote = AlwaysInVoteStrategy("MES", {})
    nan_df = _bars(10).assign(adx=float("nan"), ema_21=5500.0, ema_50=5490.0)
    snap_vote = vote.get_snapshot(len(nan_df) - 1, nan_df, nan_df)
    assert snap_vote["adx_value"] is None
    assert snap_vote["is_chop"] is False

    # TrendFollowingStrategy handles NaN senkou_b without TypeError or false cloud pass
    tf = TrendFollowingStrategy("MES", {})
    tf_ind = _bars(205).assign(
        atr=2.0, adx=25.0, rsi=50.0, ema_9=5510.0, ema_21=5505.0, ema_200=5490.0, vwap=5500.0, senkou_a=5495.0, senkou_b=float("nan")
    )
    assert tf.on_bar(204, tf_ind, tf_ind) is None

    # GoldenZoneScalperStrategy fails closed on missing timestamp & index < 5
    gz = GoldenZoneScalperStrategy("MES", {"warmup_bars": 0, "lookback": 1, "allowed_entry_hours_et": [10]})
    gz_bars = _bars(10)
    assert gz.on_bar(2, gz_bars, gz_bars) is None
    no_ts = gz_bars.drop(columns=["timestamp"]).assign(adx=30.0, ema_21=5500.0, ema_50=5495.0)
    assert gz.on_bar(6, no_ts, no_ts) is None

    # AlwaysIn15mEMA200Strategy handles NaN atr cleanly
    ai15 = AlwaysIn15mEMA200Strategy("MES", {"ema_period": 2})
    assert ai15.on_bar(0, tf_ind.assign(atr=float("nan")), tf_ind.assign(atr=float("nan"))) is None

    # HTFLevelRetestStrategy & OTZContinuationStrategy bound _htf_cache <= 64
    htf_strat = HTFLevelRetestStrategy("MES", {})
    otz_strat = OTZContinuationStrategy("MES", {})
    for m in range(75):
        sub = _bars(10, start=(pd.Timestamp("2026-04-30T00:00:00Z") + pd.Timedelta(minutes=15 * m)).isoformat())
        htf_strat._completed_htf(sub)
        otz_strat._completed_htf(sub)
    assert len(htf_strat._htf_cache) <= 64
    assert len(otz_strat._htf_cache) <= 64
