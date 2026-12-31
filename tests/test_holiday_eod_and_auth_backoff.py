from __future__ import annotations

import asyncio
import logging
import threading
import time
from datetime import date, datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest
import pytz
import requests

from src.agents.news_agent import NewsAgent
from src.agents.supervisor_agent import SupervisorAgent
from src.api.projectx_client import ProjectXClient

ET = pytz.timezone("US/Eastern")


def _utc(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> datetime:
    return ET.localize(datetime(year, month, day, hour, minute, second)).astimezone(timezone.utc)


class TestNewsAgentEodAndHolidays:
    def test_standard_topstepx_eod_cutoff_wednesday(self):
        na = NewsAgent()
        assert na.STANDARD_FLAT_DEADLINE_ET.hour == 16 and na.STANDARD_FLAT_DEADLINE_ET.minute == 8

        # Wed 2026-12-23
        assert na.is_near_close(_utc(2026, 12, 23, 15, 52), lead_minutes=15) is False
        assert na.is_near_close(_utc(2026, 12, 23, 15, 53), lead_minutes=15) is True
        assert na.is_near_close(_utc(2026, 12, 23, 16, 7), lead_minutes=0) is False
        assert na.is_near_close(_utc(2026, 12, 23, 16, 8), lead_minutes=0) is True
        assert na.is_near_close(_utc(2026, 12, 23, 18, 0), lead_minutes=15) is False
        assert na.get_eod_cutoff_label(_utc(2026, 12, 23, 10, 0)) == "4:08 PM ET"

    def test_standard_topstepx_eod_cutoff_friday(self):
        na = NewsAgent()
        # Fri 2026-12-18
        assert na.is_near_close(_utc(2026, 12, 18, 15, 53), lead_minutes=15) is True
        assert na.is_near_close(_utc(2026, 12, 18, 16, 8), lead_minutes=0) is True
        assert na.is_near_close(_utc(2026, 12, 18, 19, 0), lead_minutes=0) is True

    def test_dst_spring_forward_safety(self):
        na = NewsAgent()
        dst_morning = datetime(2026, 3, 8, 6, 30, tzinfo=timezone.utc)  # 01:30 EST
        assert na.is_near_close(dst_morning) is False

    def test_christmas_eve_2026_early_close_and_no_evening_session(self):
        na = NewsAgent()
        # Thu 2026-12-24: early close 13:15 ET, flat deadline 12:58 ET, no 18:00 ET session
        assert na.is_market_hours(_utc(2026, 12, 24, 12, 42)) is True
        assert na.is_near_close(_utc(2026, 12, 24, 12, 42), lead_minutes=15) is False
        assert na.is_near_close(_utc(2026, 12, 24, 12, 43), lead_minutes=15) is True
        assert na.is_near_close(_utc(2026, 12, 24, 12, 58), lead_minutes=0) is True
        assert na.get_eod_cutoff_label(_utc(2026, 12, 24, 12, 58)) == "12:58 PM ET (Christmas Eve)"

        for hour, minute in ((13, 15), (15, 30), (19, 0)):
            dt = _utc(2026, 12, 24, hour, minute)
            assert na.is_market_hours(dt) is False
            assert na.is_near_close(dt, lead_minutes=0) is True
            assert na.get_holiday_closure_reason(dt) in ("Christmas Eve", "Christmas Day")

        assert SupervisorAgent._seconds_until_next_globex_open(_utc(2026, 12, 24, 17, 58, 30)) is None

    def test_christmas_day_2026_and_sunday_reopen(self):
        na = NewsAgent()
        for hour in (0, 9, 14, 19):
            dt = _utc(2026, 12, 25, hour, 0)
            assert na.is_market_hours(dt) is False
            assert na.is_near_close(dt, lead_minutes=0) is True
            assert SupervisorAgent._seconds_until_next_globex_open(dt) is None
        assert na.get_eod_cutoff_label(_utc(2026, 12, 25, 10, 0)) == "Holiday Closed (Christmas Day)"

        sun_pre = _utc(2026, 12, 27, 17, 58, 30)
        assert SupervisorAgent._seconds_until_next_globex_open(sun_pre) == 90.0
        assert na.is_market_hours(_utc(2026, 12, 27, 18, 0)) is True

    def test_new_years_eve_2026_and_day_2027(self):
        na = NewsAgent()
        # Thu 2026-12-31 regular day session, no 18:00 ET session because Fri 2027-01-01 is closed
        assert na.is_market_hours(_utc(2026, 12, 31, 15, 0)) is True
        assert na.is_near_close(_utc(2026, 12, 31, 16, 8), lead_minutes=0) is True
        assert SupervisorAgent._seconds_until_next_globex_open(_utc(2026, 12, 31, 17, 58, 30)) is None
        assert na.is_market_hours(_utc(2026, 12, 31, 19, 0)) is False
        assert na.is_near_close(_utc(2026, 12, 31, 19, 0), lead_minutes=0) is True

        # Fri 2027-01-01 closed all day
        assert na.is_market_hours(_utc(2027, 1, 1, 10, 0)) is False
        assert na.is_near_close(_utc(2027, 1, 1, 10, 0), lead_minutes=0) is True

    def test_weekday_full_holiday_followed_by_open_day(self):
        na = NewsAgent()
        # Thu 2026-01-01 closed during day, reopens at 18:00 ET for Fri 2026-01-02
        assert na.is_market_hours(_utc(2026, 1, 1, 10, 0)) is False
        assert na.is_near_close(_utc(2026, 1, 1, 10, 0), lead_minutes=0) is True
        assert SupervisorAgent._seconds_until_next_globex_open(_utc(2026, 1, 1, 17, 58, 30)) == 90.0
        assert na.is_market_hours(_utc(2026, 1, 1, 18, 0)) is True
        assert na.is_near_close(_utc(2026, 1, 1, 18, 0), lead_minutes=0) is False

    def test_monday_early_close_mlk_2027(self):
        na = NewsAgent()
        # Mon 2027-01-18: early close 13:00 ET, flat deadline 12:43 ET, reopens 18:00 ET
        assert na.is_near_close(_utc(2027, 1, 18, 12, 27), lead_minutes=15) is False
        assert na.is_near_close(_utc(2027, 1, 18, 12, 28), lead_minutes=15) is True
        assert na.is_near_close(_utc(2027, 1, 18, 12, 43), lead_minutes=0) is True
        assert na.is_market_hours(_utc(2027, 1, 18, 13, 0)) is False
        assert SupervisorAgent._seconds_until_next_globex_open(_utc(2027, 1, 18, 17, 58, 30)) == 90.0
        assert na.is_market_hours(_utc(2027, 1, 18, 18, 0)) is True

    def test_good_friday_2026_and_2027_and_prior_evenings(self):
        na = NewsAgent()
        for gf, prior_thu in (
            (date(2026, 4, 3), date(2026, 4, 2)),
            (date(2027, 3, 26), date(2027, 3, 25)),
        ):
            assert na.is_market_hours(_utc(prior_thu.year, prior_thu.month, prior_thu.day, 19, 0)) is False
            assert SupervisorAgent._seconds_until_next_globex_open(
                _utc(prior_thu.year, prior_thu.month, prior_thu.day, 17, 58, 30)
            ) is None
            assert na.is_market_hours(_utc(gf.year, gf.month, gf.day, 10, 0)) is False
            assert na.is_near_close(_utc(gf.year, gf.month, gf.day, 10, 0), lead_minutes=0) is True


class TestSupervisorCloseTypeAndHolidayRegime:
    def _make_sup(self, *, near_close: bool, eod_triggered: bool = False):
        sup = SupervisorAgent.__new__(SupervisorAgent)
        sup.logger = logging.getLogger("test_sup_close_type")
        sup._pending_fill_pnl = {"MCLG7": 18.0}
        sup._pending_fill_pnl_ts = {}
        sup._last_market_exit_ts = {}
        sup._close_in_flight = {}
        sup._close_in_flight_since = {}
        sup._drain_queued = {}
        sup._eod_triggered = eod_triggered
        sup.active_positions = {"MCLG7": [{"side": "Buy", "qty": 2, "entry": 80.92}]}
        sup.risk_agent = MagicMock()
        sup.risk_agent.pending_orders = set()
        sup.news_agent = MagicMock()
        sup.news_agent.is_near_close.return_value = near_close
        sup._resolve_symbol_from_payload = lambda _p: "MCLG7"
        sup._notify_strategy_stop_exit = MagicMock()
        sup._recorded_close = []

        async def _fake_close(symbol, close_type, pnl, drain=False, qty=None, is_partial_order=False):
            sup._recorded_close.append((symbol, close_type, pnl, drain))

        sup._handle_position_close_update = _fake_close
        return sup

    def test_opposing_market_fill_near_close_records_eod_close_type(self):
        async def _run():
            sup = self._make_sup(near_close=True, eod_triggered=False)
            # Case B: opposing market sell fill (type=2, side=1, status=2)
            sup.on_order_update({"id": 3909178500, "status": 2, "type": 2, "side": 1, "size": 2, "fillVolume": 2, "filledPrice": 81.01})
            # Case A: netSize=0 follows
            sup.on_order_update({"netSize": 0})
            await asyncio.sleep(0)

            assert len(sup._recorded_close) == 1
            assert sup._recorded_close[0][1] == "eod"
            assert sup._recorded_close[0][3] is True

        asyncio.run(_run())

    def test_opposing_market_fill_outside_near_close_records_market_close_type(self):
        async def _run():
            sup = self._make_sup(near_close=False, eod_triggered=False)
            sup.on_order_update({"id": 123, "status": 2, "type": 2, "side": 1, "size": 2, "fillVolume": 2, "filledPrice": 81.01})
            sup.on_order_update({"netSize": 0})
            await asyncio.sleep(0)

            assert len(sup._recorded_close) == 1
            assert sup._recorded_close[0][1] == "market"

        asyncio.run(_run())

    def test_regular_netsize_zero_keeps_tp_sl_scratch(self):
        async def _run():
            for pnl_val, expected in ((25.0, "tp"), (-25.0, "sl"), (0.0, "scratch")):
                sup = self._make_sup(near_close=False, eod_triggered=False)
                sup._pending_fill_pnl = {"MCLG7": pnl_val}
                sup.on_order_update({"netSize": 0})
                await asyncio.sleep(0)
                assert sup._recorded_close[0][1] == expected

        asyncio.run(_run())

    def test_status_snapshot_reports_holiday_closed_on_christmas_eve_afternoon(self):
        sup = SupervisorAgent.__new__(SupervisorAgent)
        sup._lock = asyncio.Lock()
        sup._state_thread_lock = threading.RLock()
        sup._status_file_lock = threading.Lock()
        sup.official_symbols = ["MCLG7"]
        sup.strategy_agents = {}
        sup.zone_engines = {}
        sup.active_positions = {}
        sup._latest_broker_positions_snapshot = {}
        sup._last_meta_optimizer_runs = {}
        sup._meta_optimizer_last_run_at = {}
        sup._resolve_meta_optimizer_data_file = lambda _s: None
        sup.meta_optimizer_config = {"max_recent_runs": 5}
        sup._session_opening_balance = 50000.0
        sup._pnl_history = []
        sup._recent_trades = []
        sup._last_discovery_decisions = {}
        sup._validation_history = {}
        sup.feature_flags = {}
        sup.database = MagicMock(connected=False)
        sup.logger = logging.getLogger("test_supervisor_status")
        sup._balance_persistence_path = MagicMock(exists=MagicMock(return_value=False))
        sup._balance_anchor_cache = {
            "day": "2026-12-24",
            "account_id": "28028758",
            "balance": 50000.0,
            "peak_balance": 51199.35,
        }
        sup._latest_prices_snapshot = lambda: {}
        sup._latest_broker_positions_at = 0.0
        sup._recently_closed = {}
        sup._last_mega_vision_decisions = {}
        sup._meta_optimizer_runtime_snapshot = lambda: {}
        sup._meta_optimizer_health_check = lambda: {}
        sup.mega_vision_config = {"mode": "disabled"}
        sup.discovery_engine = None
        sup.health_monitor = MagicMock(get_status=MagicMock(return_value={}))
        sup.mega_vision = None
        sup.news_agent = NewsAgent()
        sup.client = MagicMock(is_connected=False, user_is_connected=False, last_tick_at=0.0)
        sup.risk_agent = MagicMock(
            current_balance=Decimal("50408.39"),
            current_daily_pnl=229.68,
            unrealized_pnl=0.0,
            max_daily_loss=750.0,
            daily_loss_halt=750.0,
            daily_profit_target=1450.0,
            consecutive_losses={},
            max_consecutive_losses=2,
            peak_balance=Decimal("51199.35"),
            minimum_balance=Decimal("49199.35"),
            max_drawdown=2000.0,
        )
        sup.risk_agent._effective_daily_loss_limit.return_value = 750.0
        sup.get_current_session_trades = lambda: []
        sup.running = True
        sup.mode = "LIVE"
        sup.account_id = "28028758"
        sup.live_mode = True
        sup._risk_halt = False
        sup._last_tick_time = None
        sup.symbol_map = {"MCL": "MCLG7"}
        sup._resolve_account_label = lambda: "28028758"

        dec24_afternoon = _utc(2026, 12, 24, 15, 30)
        with patch("src.agents.supervisor_agent.datetime") as mock_dt:
            mock_dt.now.return_value = dec24_afternoon
            mock_dt.side_effect = lambda *args, **kw: datetime(*args, **kw)
            snap = sup._collect_status_memory_snapshot()

        assert snap["status_base"]["market_open"] is False
        assert snap["status_base"]["session_regime"] == "HOLIDAY CLOSED"


class TestProjectXClientAuthBackoff:
    def _make_client(self) -> ProjectXClient:
        with patch.dict("os.environ", {"PROJECTX_API_KEY": "k", "TOPSTEPX_USERNAME": "u"}):
            c = ProjectXClient()
        c.api_key = "k"
        c.username = "u"
        return c

    def test_agreement_error_triggers_backoff_and_suppresses_double_login(self):
        c = self._make_client()
        agree_resp = MagicMock(status_code=200)
        agree_resp.json.return_value = {
            "success": False,
            "errorMessage": "Please log into the ProjectX platform and complete the required agreements",
        }
        with patch("src.api.projectx_client.requests.post", return_value=agree_resp) as mock_post:
            assert c.login() is False
            assert mock_post.call_count == 1
            assert c._auth_fail_count == 1
            assert 25.0 <= (c._auth_backoff_until - time.time()) <= 31.0

            # Immediate retry via login(), _ensure_token(), and 401 refresh must NOT hit /Auth/loginKey
            assert c.login() is False
            assert c._ensure_token() is False
            assert mock_post.call_count == 1

            unauth_resp = MagicMock(status_code=401, headers={})
            c.access_token = "stale"
            c.token_acquired_at = time.time() - 100.0
            res = c._request_with_refresh(lambda *a, **kw: unauth_resp, "https://example.test/api")
            assert res is unauth_resp
            assert mock_post.call_count == 1

    def test_non_transient_backoff_escalates_and_caps_at_300s(self):
        c = self._make_client()
        fail_resp = MagicMock(status_code=200)
        fail_resp.json.return_value = {"success": False, "errorMessage": "Invalid credentials"}
        expected_delays = [30.0, 60.0, 120.0, 240.0, 300.0, 300.0]

        with patch("src.api.projectx_client.requests.post", return_value=fail_resp):
            for idx, exp in enumerate(expected_delays, 1):
                c._auth_backoff_until = 0.0
                t0 = time.time()
                assert c.login() is False
                assert c._auth_fail_count == idx
                actual_delay = c._auth_backoff_until - t0
                assert exp - 2.0 <= actual_delay <= exp + 2.0

    def test_transient_timeout_uses_shorter_backoff_and_force_success_resets(self):
        c = self._make_client()
        with patch("src.api.projectx_client.requests.post", side_effect=requests.exceptions.ReadTimeout("timeout")):
            t0 = time.time()
            assert c.login() is False
            assert c._auth_fail_count == 1
            assert 3.0 <= (c._auth_backoff_until - t0) <= 6.5

            c._auth_backoff_until = 0.0
            t1 = time.time()
            assert c.login() is False
            assert c._auth_fail_count == 2
            assert 8.0 <= (c._auth_backoff_until - t1) <= 11.5

        ok_resp = MagicMock(status_code=200)
        ok_resp.json.return_value = {"success": True, "token": "fresh-jwt"}
        with patch("src.api.projectx_client.requests.post", return_value=ok_resp):
            assert c.login(force=True) is True
            assert c._auth_fail_count == 0
            assert c._auth_backoff_until == 0.0
            assert c._last_auth_error is None
