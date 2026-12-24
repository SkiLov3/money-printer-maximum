from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from signalrcore.transport.sockets.base_socket_client import BaseSocketClient

from src.agents.supervisor_agent import SupervisorAgent
from src.api.projectx_client import ProjectXClient


def _make_mock_conn(sock=None):
    conn = MagicMock()
    transport = MagicMock()
    transport.manually_closing = False
    transport.url = "wss://rtc.topstepx.com/hubs/market?access_token=jwt_1"
    transport.headers = {"Authorization": "Bearer jwt_1"}
    handler = MagicMock()
    handler.reconnecting = True
    transport.reconnection_handler = handler
    checker = MagicMock()
    checker.running = True
    transport.connection_checker = checker
    ws_client = MagicMock()
    ws_client.running = True
    ws_client.sock = sock if sock is not None else MagicMock()
    ws_client.recv_thread = None
    transport._client = ws_client
    conn.transport = transport
    return conn, transport, ws_client


def _capture_handlers(fake_builder):
    handlers = {}

    def _on(event_name, cb):
        handlers[event_name] = cb

    fake_conn = fake_builder.return_value.with_url.return_value.with_automatic_reconnect.return_value.build.return_value
    fake_conn.on.side_effect = _on
    return fake_conn, handlers


class TestGatewayMarketDataReplaced:
    def test_setup_signalr_registers_market_data_replaced_and_reconnects_market_only(self):
        client = ProjectXClient()
        client.access_token = "valid_jwt"
        client.token_acquired_at = 1e12
        client.symbol_to_id_cache = {"MESZ6": "CON.F.US.MES.Z26"}
        client.contract_id_to_symbol = {"CON.F.US.MES.Z26": "MESZ6"}
        client.login = MagicMock(return_value=True)

        user_sock = MagicMock()
        user_conn, user_transport, _ = _make_mock_conn(sock=user_sock)
        client.user_connection = user_conn
        client.user_is_connected = True

        mkt_sock = MagicMock()
        with patch("src.api.projectx_client.HubConnectionBuilder") as builder:
            old_mkt_conn, handlers = _capture_handlers(builder)
            old_transport = MagicMock()
            old_transport.manually_closing = False
            old_transport.reconnection_handler = MagicMock(reconnecting=True)
            old_checker = MagicMock()
            old_checker.running = True
            old_transport.connection_checker = old_checker
            old_ws = MagicMock(running=True, sock=mkt_sock, recv_thread=None)
            old_transport._client = old_ws
            old_mkt_conn.transport = old_transport

            client.setup_signalr(on_market_data=MagicMock())
            client.is_connected = True

            assert "GatewayMarketDataReplaced" in handlers
            handlers["GatewayMarketDataReplaced"]([])

        # Case 1: MarketHub closes non-blocking without destroying JWT or UserHub
        assert client.is_connected is False
        assert client.market_data_replaced is True
        assert client.session_revoked is False
        assert client.access_token == "valid_jwt"
        assert old_transport.manually_closing is True
        assert old_transport.reconnection_handler.reconnecting is False
        mkt_sock.close.assert_called_once()
        assert client.user_is_connected is True
        assert user_transport.manually_closing is False
        user_sock.close.assert_not_called()

        # Reconnect MarketHub only and re-subscribe without login() or stopping UserHub
        new_conn = MagicMock()
        client.stop_user_streaming = MagicMock()
        client._send_market_data_subscriptions = MagicMock(return_value=True)

        def _fake_start(force=False):
            client.connection = new_conn
            client.is_connected = True
            client.market_data_replaced = False
            return True

        client.start_streaming = MagicMock(side_effect=_fake_start)
        with patch("time.sleep", return_value=None):
            ok = client.reconnect_market_stream(force=True)

        assert ok is True
        client.login.assert_not_called()
        client.stop_user_streaming.assert_not_called()
        client.start_streaming.assert_called_once_with(force=True)
        assert "MESZ6" in client.active_subscriptions
        client._send_market_data_subscriptions.assert_called_once()

    def test_market_data_replaced_backoff_escalates_and_resets_on_tick(self):
        client = ProjectXClient()
        expected = [2.0, 5.0, 15.0, 30.0, 60.0, 60.0]
        for exp in expected:
            client._handle_market_data_replaced([])
            assert client._market_replaced_backoff_secs == exp

        # Receiving a valid GatewayQuote tick resets replacement backoff
        client.on_message_callback = MagicMock()
        client._handle_message(["CON.F.US.MES.Z26", {"lastPrice": 6050.25, "volume": 10}])
        assert client._market_replaced_backoff_secs == 0.0
        assert client._market_replaced_until == 0.0
        client.on_message_callback.assert_called_once()


class TestConnectionLimitAndSocketCleanup:
    def test_start_streaming_429_cleans_up_socket_and_enforces_exponential_cooldown(self):
        client = ProjectXClient()
        client._ensure_token = MagicMock(return_value=True)

        leaked_sock = MagicMock()
        leaked_conn, _, _ = _make_mock_conn(sock=leaked_sock)
        leaked_conn.start.side_effect = RuntimeError("Handshake failed: HTTP/1.1 429 Too Many Requests")

        def _fake_setup(**_kwargs):
            client.connection = leaked_conn

        client.setup_signalr = MagicMock(side_effect=_fake_setup)

        with patch("time.time", return_value=1000.0):
            assert client.start_streaming(force=True) is False
        assert client.connection is None
        assert client.is_connected is False
        leaked_sock.close.assert_called_once()
        assert client._market_429_backoff_secs == 30.0
        assert client._market_429_until == 1030.0

        # Blocked while inside 429 cooldown
        client.setup_signalr.reset_mock()
        with patch("time.time", return_value=1010.0):
            assert client.start_streaming(force=True) is False
        client.setup_signalr.assert_not_called()

        # After cooldown expires, second 429 doubles cooldown to 60s
        with patch("time.time", return_value=1031.0):
            assert client.start_streaming(force=True) is False
        assert client._market_429_backoff_secs == 60.0
        assert client._market_429_until == 1091.0

    def test_start_user_streaming_429_cleans_up_socket_and_backs_off(self):
        client = ProjectXClient()
        client._ensure_token = MagicMock(return_value=True)

        leaked_sock = MagicMock()
        leaked_conn, _, _ = _make_mock_conn(sock=leaked_sock)
        leaked_conn.start.side_effect = RuntimeError("429 connection limit reached")

        def _fake_setup(**_kwargs):
            client.user_connection = leaked_conn

        client.setup_user_hub_signalr = MagicMock(side_effect=_fake_setup)

        with patch("time.time", return_value=2000.0):
            assert client.start_user_streaming(force=True) is False
        assert client.user_connection is None
        assert client.user_is_connected is False
        leaked_sock.close.assert_called_once()
        assert client._user_429_backoff_secs == 30.0
        assert client._user_429_until == 2030.0

        client.setup_user_hub_signalr.reset_mock()
        with patch("time.time", return_value=2005.0):
            assert client.start_user_streaming(force=True) is False
        client.setup_user_hub_signalr.assert_not_called()

    def test_market_error_handler_triggers_429_cooldown_and_closes_socket(self):
        client = ProjectXClient()
        client._ensure_token = MagicMock(return_value=True)

        error_cb = {}
        with patch("src.api.projectx_client.HubConnectionBuilder") as builder:
            conn = builder.return_value.with_url.return_value.with_automatic_reconnect.return_value.build.return_value
            conn.on_error.side_effect = lambda cb: error_cb.__setitem__("cb", cb)
            sock = MagicMock()
            _, transport, ws_client = _make_mock_conn(sock=sock)
            conn.transport = transport
            client.setup_signalr(on_market_data=MagicMock())
            client.is_connected = True

            with patch("time.time", return_value=500.0):
                error_cb["cb"]("HubError: 429 Too Many Requests")

        assert client.is_connected is False
        assert transport.manually_closing is True
        assert ws_client.running is False
        sock.close.assert_called_once()
        assert client._market_429_backoff_secs == 30.0
        assert client._market_429_until == 530.0

    def test_stop_streaming_closes_leaked_socket_even_when_stop_raises(self):
        client = ProjectXClient()
        sock = MagicMock()
        bad_conn, transport, ws_client = _make_mock_conn(sock=sock)
        bad_conn.stop.side_effect = RuntimeError("stop failed")
        client.connection = bad_conn
        client.is_connected = True

        client.stop_streaming()

        assert client.connection is None
        assert client.is_connected is False
        assert transport.manually_closing is True
        assert ws_client.running is False
        sock.close.assert_called_once()

    def test_setup_signalr_and_user_hub_stop_prior_connections_before_replacing(self):
        client = ProjectXClient()
        client._ensure_token = MagicMock(return_value=True)
        prior_mkt_sock = MagicMock()
        prior_usr_sock = MagicMock()
        prior_mkt, _, _ = _make_mock_conn(sock=prior_mkt_sock)
        prior_usr, _, _ = _make_mock_conn(sock=prior_usr_sock)
        client.connection = prior_mkt
        client.user_connection = prior_usr
        client.account_id = 12345

        with patch("src.api.projectx_client.HubConnectionBuilder"):
            client.setup_signalr(on_market_data=MagicMock())
            client.setup_user_hub_signalr(on_user_event=MagicMock())

        prior_mkt.stop.assert_called_once()
        prior_usr.stop.assert_called_once()
        prior_mkt_sock.close.assert_called_once()
        prior_usr_sock.close.assert_called_once()

    def test_base_socket_client_connect_patch_closes_socket_on_429_handshake(self):
        mock_sock = MagicMock()
        mock_sock.recv.return_value = b"HTTP/1.1 429 Too Many Requests\r\nContent-Length: 0\r\n\r\n"

        bs = BaseSocketClient(
            thread_name="TestWS",
            success_status_code=b"101",
            url="wss://rtc.topstepx.com/hubs/market",
        )
        bs.get_socket_headers = lambda: ["GET /hubs/market HTTP/1.1", "Host: rtc.topstepx.com"]
        bs.create_socket = MagicMock(return_value=mock_sock)

        with pytest.raises(Exception, match="429"):
            bs.connect()

        mock_sock.close.assert_called_once()
        assert bs.sock is None


class TestGatewayLogoutSessionRevoked:
    @pytest.mark.parametrize("hub_source", ["MarketHub", "UserHub"])
    def test_gateway_logout_invalidates_token_and_closes_both_hubs(self, hub_source):
        client = ProjectXClient()
        client._ensure_token = MagicMock(return_value=True)
        client.access_token = "old_jwt"
        client.token_acquired_at = 12345.0
        client.account_id = 999

        mkt_sock = MagicMock()
        usr_sock = MagicMock()
        mkt_conn, mkt_transport, mkt_ws = _make_mock_conn(sock=mkt_sock)
        usr_conn, usr_transport, usr_ws = _make_mock_conn(sock=usr_sock)
        client.connection = mkt_conn
        client.user_connection = usr_conn
        client.is_connected = True
        client.user_is_connected = True

        client._handle_gateway_logout(hub_source, [])

        assert client.session_revoked is True
        assert client.access_token is None
        assert client.token_acquired_at == 0
        assert client.is_connected is False
        assert client.user_is_connected is False
        assert mkt_transport.manually_closing is True
        assert usr_transport.manually_closing is True
        assert mkt_transport.reconnection_handler.reconnecting is False
        assert usr_transport.reconnection_handler.reconnecting is False
        assert mkt_ws.running is False
        assert usr_ws.running is False
        mkt_sock.close.assert_called_once()
        usr_sock.close.assert_called_once()

    def test_reconnect_all_streams_aborts_if_reauth_fails_after_logout(self):
        client = ProjectXClient()
        client.session_revoked = True
        client.stop_streaming = MagicMock()
        client.stop_user_streaming = MagicMock()
        client.login = MagicMock(return_value=False)
        client.start_streaming = MagicMock()
        client.start_user_streaming = MagicMock()

        with patch("time.sleep", return_value=None):
            ok = client.reconnect_all_streams(force=True)

        assert ok is False
        client.login.assert_called_once()
        client.start_streaming.assert_not_called()
        client.start_user_streaming.assert_not_called()
        assert client.session_revoked is True

    def test_start_streaming_reauthenticates_before_connecting_after_logout(self):
        client = ProjectXClient()
        client.session_revoked = True
        client.access_token = "stale_jwt"
        call_order = []

        def _fake_login():
            call_order.append("login")
            client.access_token = "fresh_jwt"
            return True

        client.login = MagicMock(side_effect=_fake_login)
        fake_conn = MagicMock()

        def _fake_setup(**_kwargs):
            call_order.append(f"setup:{client.access_token}")
            client.connection = fake_conn

        client.setup_signalr = MagicMock(side_effect=_fake_setup)

        assert client.start_streaming(force=False) is True
        assert call_order == ["login", "setup:fresh_jwt"]
        assert client.session_revoked is False
        fake_conn.start.assert_called_once()


class TestSupervisorRealtimeRecoveryRouting:
    def _build_minimal_supervisor(self):
        sup = SupervisorAgent.__new__(SupervisorAgent)
        sup.logger = MagicMock()
        sup.client = MagicMock()
        sup.client.last_tick_at = 1000.0
        sup.client._market_429_until = 0.0
        sup.client._user_429_until = 0.0
        sup.client._market_replaced_until = 0.0
        sup.client.session_revoked = False
        sup.client.market_data_replaced = False
        sup.client.is_connected = True
        sup.client.user_is_connected = True
        sup.news_agent = MagicMock()
        sup.news_agent.is_market_hours.return_value = True
        sup.news_agent.is_near_close.return_value = False
        sup.risk_agent = MagicMock()
        sup.risk_agent.is_risk_limit_hit.return_value = (False, None)
        sup._risk_halt = False
        sup._lock = asyncio.Lock()
        sup.active_positions = {}
        sup.official_symbols = ["MESZ6"]
        sup.data_agents = {}
        sup._close_in_flight = {}
        sup._close_in_flight_since = {}
        sup._last_stall_reconnect_at = 0.0
        sup._next_reconnect_at = 0.0
        sup._reconnect_backoff_secs = 10.0
        sup.loop = MagicMock()

        async def _run_exec(_executor, func, *args):
            return func(*args) if callable(func) else None

        sup.loop.run_in_executor = _run_exec
        sup._refresh_recent_bars = AsyncMock()
        return sup

    @pytest.mark.anyio
    async def test_data_watchdog_respects_429_cooldown(self):
        sup = self._build_minimal_supervisor()
        sup.client.last_tick_at = 1000.0
        sup.client._market_429_until = 1200.0  # Active 429 cooldown past now_ts=1100

        await sup._check_high_frequency_guards(1100.0)

        sup.client.reconnect_all_streams.assert_not_called()
        sup._refresh_recent_bars.assert_not_called()

    @pytest.mark.anyio
    async def test_supervisor_run_routes_market_replaced_vs_session_revoked(self):
        sup = self._build_minimal_supervisor()
        sup.running = True
        sup._session_reset_done = False
        sup._last_status_write = 1e12
        sup._last_account_poll = 1e12
        sup._eod_triggered = False
        sup._schedule_status_write = MagicMock()
        sup._run_meta_optimizer_cycle = AsyncMock()
        sup._check_high_frequency_guards = AsyncMock()
        sup._check_news_guards = AsyncMock()
        sup._smart_sleep = AsyncMock()

        # Case 1: GatewayMarketDataReplaced -> MarketHub-only reconnect, UserHub untouched
        sup.client.market_data_replaced = True
        sup.client.is_connected = False
        sup.client.user_is_connected = True
        sup.client.session_revoked = False

        def _fake_mkt_reconnect(force=False):
            sup.client.is_connected = True
            sup.client.market_data_replaced = False
            sup.running = False
            return True

        sup.client.reconnect_market_stream.side_effect = _fake_mkt_reconnect
        sup.data_agents = {"MESZ6": MagicMock(get_bar_count=MagicMock(return_value=10))}

        with patch("src.agents.supervisor_agent.datetime") as mock_dt:
            mock_dt.now.return_value = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)
            await sup.run()

        sup.client.reconnect_market_stream.assert_called_once_with(force=True)
        sup.client.reconnect_all_streams.assert_not_called()

        # Case 3: GatewayLogout -> full re-auth + reconnect_all_streams(force=True)
        sup = self._build_minimal_supervisor()
        sup.running = True
        sup._session_reset_done = False
        sup._last_status_write = 1e12
        sup._last_account_poll = 1e12
        sup._eod_triggered = False
        sup._schedule_status_write = MagicMock()
        sup._run_meta_optimizer_cycle = AsyncMock()
        sup._check_high_frequency_guards = AsyncMock()
        sup._check_news_guards = AsyncMock()
        sup._smart_sleep = AsyncMock()
        sup.client.session_revoked = True
        sup.client.is_connected = False
        sup.client.user_is_connected = False

        def _fake_all_reconnect(force=True):
            sup.client.is_connected = True
            sup.client.user_is_connected = True
            sup.client.session_revoked = False
            sup.running = False
            return True

        sup.client.reconnect_all_streams.side_effect = _fake_all_reconnect
        sup.data_agents = {"MESZ6": MagicMock(get_bar_count=MagicMock(return_value=10))}

        with patch("src.agents.supervisor_agent.datetime") as mock_dt:
            mock_dt.now.return_value = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)
            await sup.run()

        sup.client.reconnect_all_streams.assert_called_once_with(force=True)
