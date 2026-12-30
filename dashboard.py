#!/usr/bin/env python3
"""
TopstepX Trading Swarm — Live Dashboard
Run alongside the bot: python dashboard.py
Then open: http://localhost:8765  (or http://<droplet-ip>:8765 remotely)

ENV VARS:
  DASHBOARD_PORT      Port to bind (default: 8765)
  DASHBOARD_HOST      Host to bind (default: 127.0.0.1 — use DASHBOARD_ALLOWED_HOSTS if exposing via reverse proxy)
  DASHBOARD_PASSWORD  Set this on a public droplet! Browser will prompt for password.
"""
import base64
import concurrent.futures
import contextlib
import json
import logging
import math
import os
import signal
import tempfile
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("dashboard")
_ENV_WRITE_LOCK = threading.Lock()
_OPTIMIZER_PROC_LOCK = threading.Lock()
_OPTIMIZER_PROC = None
_DASHBOARD_STARTED_AT = time.time()
_HTTP_SERVER = None
_HTTP_SERVER_LOCK = threading.Lock()
RUNTIME_RISK_OVERRIDE_PATH = Path("logs/runtime_risk_override.json")


def register_http_server(server: Any) -> None:
    """Register the live ThreadingHTTPServer so SIGTERM shutdown can close it cleanly."""
    global _HTTP_SERVER
    with _HTTP_SERVER_LOCK:
        _HTTP_SERVER = server


def shutdown_dashboard() -> None:
    """Stop any detached optimizer subprocess and close the dashboard HTTP server cleanly."""
    global _OPTIMIZER_PROC, _HTTP_SERVER
    with _OPTIMIZER_PROC_LOCK:
        proc = _OPTIMIZER_PROC
        _OPTIMIZER_PROC = None
    if proc is not None and proc.poll() is None:
        try:
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
        except Exception:
            with contextlib.suppress(Exception):
                proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except Exception:
            with contextlib.suppress(Exception):
                if hasattr(os, "killpg"):
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
    with _HTTP_SERVER_LOCK:
        srv = _HTTP_SERVER
        _HTTP_SERVER = None
    if srv is not None:
        with contextlib.suppress(Exception):
            srv.shutdown()
        with contextlib.suppress(Exception):
            srv.server_close()


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to None so strict json.dumps(allow_nan=False) never crashes."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _persist_runtime_risk_override(max_daily_loss: float, account_id: str | None = None) -> None:
    """Persist runtime max_daily_loss override to mounted logs/ directory for Docker restarts."""
    override_path = Path(os.getenv("RUNTIME_RISK_OVERRIDE_PATH") or str(RUNTIME_RISK_OVERRIDE_PATH))
    override_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = override_path.with_suffix(".tmp")
    payload = {
        "max_daily_loss": float(max_daily_loss),
        "account_id": str(account_id or ""),
        "env_max_daily_loss": os.getenv("MAX_DAILY_LOSS"),
    }
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(override_path)


def _is_allowed_host(host_header: str) -> bool:
    """DNS Rebinding Protection: Verify Host header against allowed list."""
    if not host_header:
        return True  # Callers on HTTP/1.1 reject empty Host in _check_host_header; allow HTTP/1.0/stubs here.

    cleaned = host_header.strip()
    if any(ch in cleaned for ch in ("@", "/", "\\", " ", "\t", "\r", "\n")) or "://" in cleaned:
        return False

    try:
        # urlparse requires a scheme to parse netloc correctly
        parsed = urlparse(f"http://{cleaned}")
        hostname = parsed.hostname
    except Exception:
        return False

    if not hostname or parsed.username is not None or parsed.password is not None or (parsed.path not in ("", "/")):
        return False

    hostname = hostname.lower()
    allowed = {"127.0.0.1", "localhost", "::1"}

    # Add HOST if it is a specific loopback or local address
    host_lower = (HOST or "").lower()
    try:
        import ipaddress
        if not ipaddress.ip_address(host_lower).is_unspecified:
            allowed.add(host_lower)
    except ValueError:
        if host_lower:
            allowed.add(host_lower)

    # Add from environment (normalize optional :port suffix)
    extra = os.getenv("DASHBOARD_ALLOWED_HOSTS", "")
    if extra:
        for h in extra.split(","):
            h = h.strip().lower()
            if not h:
                continue
            try:
                parsed_extra = urlparse(f"http://{h}")
                if parsed_extra.hostname:
                    allowed.add(parsed_extra.hostname.lower())
                    continue
            except Exception:
                pass
            allowed.add(h)

    return hostname in allowed

STATUS_FILE = Path("logs/bot_status.json")
try:
    from src.version import VERSION
except ImportError:
    VERSION = "2.5.3"
PORT        = int(os.getenv("DASHBOARD_PORT", "8765"))
HOST        = os.getenv("DASHBOARD_HOST", "127.0.0.1")
PASSWORD    = os.getenv("DASHBOARD_PASSWORD", "")       # empty = no auth (local dev)

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate"/>
<meta http-equiv="Pragma" content="no-cache"/>
<meta http-equiv="Expires" content="0"/>
<title>TopstepX Swarm — Live Dashboard</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet"/>
<script src="https://unpkg.com/lightweight-charts@4.2.3/dist/lightweight-charts.standalone.production.js" integrity="sha384-stKllnUqA9AD0gsKCuUtf5XlqAW7PwIgDagoNsTWkjkBmJ/GZ/uHTgEBxdLV2VSK" crossorigin="anonymous"></script>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --bg:       #0a0d14;
    --surface:  #111827;
    --surface2: #1a2235;
    --border:   #1e2d45;
    --text:     #e2e8f0;
    --muted:    #64748b;
    --green:    #10b981;
    --red:      #ef4444;
    --amber:    #f59e0b;
    --blue:     #3b82f6;
    --red-hover: #dc2626;
    --mono:     'JetBrains Mono', monospace;
  }

  body { font-family: 'Inter', sans-serif; background: var(--bg); color: var(--text); min-height: 100vh; overflow-x: hidden; }

  /* HEADER */
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 18px 32px; background: var(--surface);
    border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 100;
  }
  .logo { display: flex; align-items: center; gap: 10px; }
  .logo-icon {
    width: 36px; height: 36px; border-radius: 8px;
    background: linear-gradient(135deg, var(--green), var(--blue));
    display: flex; align-items: center; justify-content: center; font-size: 18px;
  }
  .logo-text { font-size: 16px; font-weight: 700; letter-spacing: -0.3px; }
  .logo-sub  { font-size: 11px; color: var(--muted); margin-top: 1px; }
  .header-badges { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; justify-content: flex-end; }
  .badge {
    display: flex; align-items: center; gap: 6px;
    padding: 5px 12px; border-radius: 20px; font-size: 12px; font-weight: 600;
    border: 1px solid transparent; transition: all .3s;
  }
  .badge-green { background: rgba(16,185,129,.15); border-color: rgba(16,185,129,.4); color: var(--green); }
  .badge-red   { background: rgba(239,68,68,.15);  border-color: rgba(239,68,68,.4);  color: var(--red); }
  .badge-amber { background: rgba(245,158,11,.15); border-color: rgba(245,158,11,.4); color: var(--amber); }
  .badge-blue  { background: rgba(59,130,246,.15); border-color: rgba(59,130,246,.4); color: var(--blue); }
  .badge-muted { background: rgba(100,116,139,.15);border-color: rgba(100,116,139,.4);color: var(--muted); }
  .dot { width: 7px; height: 7px; border-radius: 50%; }
  .dot-green { background: var(--green); box-shadow: 0 0 6px var(--green); animation: pulse 2s infinite; }
  .dot-red   { background: var(--red);   box-shadow: 0 0 6px var(--red); }
  .dot-amber { background: var(--amber); box-shadow: 0 0 6px var(--amber); animation: pulse 1.5s infinite; }
  .dot-muted { background: var(--muted); }
  @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:.4; } }
  .last-update { font-size: 11px; color: var(--muted); font-family: 'JetBrains Mono', monospace; }

  /* MAIN */
  main { padding: 28px 32px; max-width: 1600px; margin: 0 auto; }
  .tabs { display:flex; gap:8px; margin-bottom:20px; border-bottom:1px solid var(--border); }
  .tab-btn { background: transparent; color: var(--muted); border: none; border-bottom: 2px solid transparent; padding: 0 4px 12px; font-weight: 700; cursor: pointer; }
  .tab-btn.active { color: var(--text); border-bottom-color: var(--blue); }
  .view { display:none; }
  .view.active { display:block; }

  /* STAT CARDS */
  .cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 24px; }
  @media (max-width: 1100px) { .cards { grid-template-columns: repeat(2,1fr); } }
  @media (max-width:  600px)  { .cards { grid-template-columns: 1fr; } }
  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 16px;
    padding: 22px 24px; position: relative; overflow: hidden; transition: border-color .3s, box-shadow .3s;
  }
  .card:hover { border-color: #2d4165; box-shadow: 0 4px 32px rgba(0,0,0,.3); }
  .card::before {
    content: ''; position: absolute; inset: 0;
    background: radial-gradient(ellipse at top right, rgba(59,130,246,.05), transparent 60%);
    pointer-events: none;
  }
  .card-label { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; color: var(--muted); margin-bottom: 10px; }
  .card-value { font-size: 32px; font-weight: 700; line-height: 1; letter-spacing: -1px; font-family: 'JetBrains Mono', monospace; }
  .card-sub   { font-size: 12px; color: var(--muted); margin-top: 8px; }
  .card-icon  { position: absolute; right: 20px; top: 20px; font-size: 28px; opacity: .15; }
  .positive { color: var(--green); }
  .negative { color: var(--red); }
  .neutral  { color: var(--text); }

  /* DRAWDOWN BAR */
  .dd-bar-wrap { margin-top: 12px; }
  .dd-bar-track { height: 6px; border-radius: 99px; background: var(--surface2); overflow: hidden; }
  .dd-bar-fill  { height: 100%; border-radius: 99px; background: linear-gradient(90deg, var(--green), var(--amber), var(--red)); transition: width .8s ease; }
  .dd-labels { display: flex; justify-content: space-between; margin-top: 4px; font-size: 10px; color: var(--muted); }

  /* PANELS */
  .panel { background: var(--surface); border: 1px solid var(--border); border-radius: 16px; overflow: hidden; }
  .panel-header {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
    padding: 14px 16px; border-bottom: 1px solid var(--border); font-size: 13px; font-weight: 600;
  }
  .panel-header .count { background: var(--surface2); border-radius: 99px; padding: 2px 10px; font-size: 11px; color: var(--muted); }

  /* POSITIONS & TRADE LOG */
  .pos-flat-bar { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 11px 16px; font-size: 12px; color: var(--muted); }
  .pos-flat-left { display: flex; align-items: center; gap: 8px; }
  .panel-table-wrap { overflow-x: auto; overflow-y: hidden; -webkit-overflow-scrolling: touch; scrollbar-width: thin; width: 100%; box-sizing: border-box; }
  .grid-row { display: grid; padding: 8px 12px; border-bottom: 1px solid var(--border); font-size: 12px; align-items: center; transition: background .2s; box-sizing: border-box; }
  .grid-row:hover { background: var(--surface2); }
  .grid-row:last-child { border-bottom: none; }
  .grid-hdr { display: grid; padding: 8px 12px; font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted); border-bottom: 1px solid var(--border); background: var(--surface2); box-sizing: border-box; align-items: center; }
  .pos-cols { display: grid; grid-template-columns: minmax(90px, 1.1fr) minmax(90px, 1fr) minmax(55px, 0.7fr) minmax(40px, 0.5fr) minmax(80px, 0.9fr) minmax(115px, 1.2fr) minmax(80px, 0.9fr) minmax(85px, 1fr); gap: 8px; width: 100%; box-sizing: border-box; }
  .trade-cols { display: grid; grid-template-columns: minmax(115px, 1.2fr) minmax(80px, 0.85fr) minmax(70px, 0.75fr) minmax(95px, 1fr) minmax(55px, 0.65fr) minmax(70px, 0.8fr) minmax(85px, 1fr); gap: 8px; width: 100%; align-items: center; box-sizing: border-box; }
  .badge-session { display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 10px; font-weight: 700; letter-spacing: 0.03em; text-transform: uppercase; white-space: nowrap; line-height: 1.3; }
  .session-rth { background: rgba(59, 130, 246, 0.18); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.35); }
  .session-pre { background: rgba(245, 158, 11, 0.18); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.35); }
  .session-asian { background: rgba(168, 85, 247, 0.18); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.35); }
  .session-london { background: rgba(16, 185, 129, 0.18); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.35); }
  .session-globex { background: rgba(107, 114, 128, 0.18); color: #9ca3af; border: 1px solid rgba(107, 114, 128, 0.35); }

  .grid-cell-truncate { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; }
  .side-buy  { color: var(--green); font-weight: 700; }
  .side-sell { color: var(--red);   font-weight: 700; }
  .mono { font-family: 'JetBrains Mono', monospace; font-size: 11px; }
  .trade-pnl-pos { color: var(--green); font-weight: 600; font-family: 'JetBrains Mono', monospace; white-space: nowrap; text-align: right; }
  .trade-pnl-neg { color: var(--red);   font-weight: 600; font-family: 'JetBrains Mono', monospace; white-space: nowrap; text-align: right; }
  .no-trades { padding: 36px 20px; text-align: center; color: var(--muted); font-size: 13px; }
  .trade-summary-strip { display: flex; align-items: center; gap: 12px; font-size: 11px; color: var(--muted); font-family: 'JetBrains Mono', monospace; flex-wrap: wrap; }
  .strat-card { background: var(--surface2); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin-bottom: 12px; }
  .strat-card:last-child { margin-bottom: 0; }
  .strat-hdr { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; border-bottom: 1px solid var(--border); padding-bottom: 10px; }
  .strat-metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; }
  .strat-box { background: var(--surface); padding: 10px 12px; border-radius: 6px; border: 1px solid var(--border); }
  .strat-box-lbl { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }
  .strat-box-val { font-size: 13px; font-weight: 700; margin-top: 4px; font-family: 'JetBrains Mono', monospace; }
  .strat-box-sub { font-size: 11px; margin-top: 3px; line-height: 1.35; }
  .mini-bar-track { height: 4px; border-radius: 99px; background: var(--surface2); overflow: hidden; margin-top: 6px; }
  .mini-bar-fill { height: 100%; border-radius: 99px; background: var(--blue); transition: width .5s ease; }
  .inactive-footer { font-size: 11px; color: var(--muted); padding-top: 8px; }

  /* CHART */
  .chart-toolbar { display:flex; flex-wrap:wrap; gap:12px; align-items:center; padding:14px 16px; background: var(--surface); border:1px solid var(--border); border-radius: 16px; margin-bottom: 14px; }
  .chart-select, .frame-btn, .chart-action-btn, .chart-icon-btn { background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:8px 10px; font-weight:700; }
  .frame-btn, .chart-action-btn, .chart-icon-btn { cursor:pointer; font-size:12px; }
  .frame-btn.active { border-color: var(--blue); color: var(--blue); background: rgba(59,130,246,.12); }
  .chart-actions { display:flex; gap:8px; align-items:center; }
  .chart-action-btn:hover, .chart-icon-btn:hover { border-color: var(--blue); color: var(--blue); }
  .chart-zoom { display:flex; gap:6px; align-items:center; }
  .chart-zoom-select { min-width:84px; }
  .chart-icon-btn { width:36px; height:36px; padding:0; display:inline-flex; align-items:center; justify-content:center; }
  .chart-icon-btn svg { width:18px; height:18px; stroke:currentColor; fill:none; stroke-width:2; stroke-linecap:round; stroke-linejoin:round; }
  .chart-grid { display:grid; grid-template-columns: minmax(0, 1fr) 360px; gap:16px; }
  @media (max-width: 1100px) { .chart-grid { grid-template-columns: 1fr; } }
  .tv-chart { height: 680px; background: var(--surface); border:1px solid var(--border); border-radius:16px; overflow:hidden; touch-action:none; }
  .diagnostics-body { max-height: 680px; overflow:auto; }
  .event-row { padding:10px 12px; border-bottom:1px solid rgba(255,255,255,.05); display:grid; gap:4px; }
  .event-row:last-child { border-bottom:none; }
  .event-title { display:grid; grid-template-columns:minmax(0, 1fr) auto; align-items:center; gap:10px; font-size:12px; font-weight:700; }
  .event-title-text { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .event-meta { display:flex; align-items:center; justify-content:flex-end; gap:6px; min-width:0; }
  .event-time { color:var(--muted); font-family:'JetBrains Mono', monospace; font-size:10px; white-space:nowrap; }
  .event-detail { color: var(--muted); font-size:11px; line-height:1.4; }
  .ops-body { padding: 16px 20px; font-size: 13px; }
  .ops-item { background: var(--surface2); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; }
  .ops-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 6px; }
  .ops-title { font-weight: 700; color: var(--text); }
  .ops-pill { padding: 2px 8px; border-radius: 999px; font-size: 10px; font-weight: 700; text-transform: uppercase; }
  .pill-green { background: rgba(16,185,129,.15); color: var(--green); }
  .pill-red { background: rgba(239,68,68,.15); color: var(--red); }
  .pill-amber { background: rgba(245,158,11,.15); color: var(--amber); }
  .pill-blue { background: rgba(59,130,246,.15); color: var(--blue); }
  .pill-muted { background: rgba(100,116,139,.15); color: var(--muted); }
  .kv { display: flex; justify-content: space-between; gap: 12px; font-size: 12px; padding: 4px 0; border-bottom: 1px solid rgba(255,255,255,.04); }
  .kv:last-child { border-bottom: none; }
  .kv-label { color: var(--muted); }
  .kv-value { color: var(--text); font-family: 'JetBrains Mono', monospace; text-align: right; }
  .sat-table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 10px; }
  .sat-table th { background: var(--surface2); color: var(--muted); padding: 8px 10px; text-align: left; font-size: 10px; text-transform: uppercase; letter-spacing: 0.5px; border-bottom: 1px solid var(--border); }
  .sat-table td { padding: 8px 10px; border-bottom: 1px solid var(--border); }
  .sat-table tr:hover { background: rgba(255,255,255,.02); }
  .sat-winner-row { background: rgba(16,185,129,.08) !important; border-left: 3px solid var(--green); }

  /* OFFLINE */
  #offline { display: none; position: fixed; inset: 0; z-index: 9999; background: rgba(10,13,20,.92); align-items: center; justify-content: center; flex-direction: column; gap: 12px; }
  #offline.show { display: flex; }
  #offline h2 { color: var(--red); font-size: 22px; }
  #offline p  { color: var(--muted); font-size: 14px; }
</style>
</head>
<body>

<div id="offline">
  <div style="font-size:48px">⚠️</div>
  <h2>Bot Status File Not Found</h2>
  <p>Start the bot with <code style="color:var(--amber)">python main.py</code> — dashboard will connect automatically.</p>
</div>

<header>
  <div class="logo">
    <div class="logo-icon">⚡</div>
    <div>
      <div class="logo-text">TopstepX Swarm <span style="font-size: 11px; font-weight: normal; color: var(--muted); vertical-align: middle; margin-left: 4px;" id="dashboard-version">v__APP_VERSION__</span></div>
      <div class="logo-sub">Account & Strategy Monitor</div>
    </div>
  </div>
  <div class="header-badges">
    <div class="badge" id="badge-running"><div class="dot dot-muted"></div>Offline</div>
    <div class="badge" style="font-size: 13px; padding: 6px 14px; border-radius: 6px;" id="badge-mode">--</div>
    <div class="badge" id="badge-market">--</div>
    <div class="badge badge-amber" id="badge-news" style="display:none;"><div class="dot dot-amber"></div>NEWS STAND-DOWN</div>
    <div class="badge" id="badge-signalr">--</div>
    <button id="flatten-btn" onclick="confirmFlatten()" style="background: var(--red); color: white; border: none; padding: 6px 14px; border-radius: 6px; font-weight: 700; cursor: pointer; display: flex; align-items: center; gap: 6px; font-size: 12px; transition: background .2s, transform .1s;">
      <span>🔥</span> FLATTEN ALL
    </button>
  </div>
  <div class="last-update" id="last-update">Connecting…</div>
</header>

<main>
  <div class="tabs">
    <button class="tab-btn active" id="overview-tab" onclick="showTab('overview')">Overview</button>
    <button class="tab-btn" id="charts-tab" onclick="showTab('charts')">Charts</button>
    <button class="tab-btn" id="optimizer-tab" onclick="showTab('optimizer')">Optimizer</button>
  </div>

  <section id="overview-view" class="view active">
  <div class="cards">
    <div class="card">
      <div class="card-icon">🏦</div>
      <div class="card-label">Account Equity</div>
      <div class="card-value neutral" id="card-balance">--</div>
      <div class="card-sub" id="card-balance-sub">Cash: -- | Peak: --</div>
    </div>
    <div class="card" style="border-left: 4px solid var(--blue);">
      <div class="card-icon">💰</div>
      <div class="card-label">Session P&L</div>
      <div class="card-value neutral" id="card-pnl">--</div>
      <div class="card-sub" id="card-pnl-sub">Realized: -- | Open: --</div>
    </div>
    <div class="card">
      <div class="card-icon">🛡️</div>
      <div class="card-label">Daily Risk Guard</div>
      <div class="card-value neutral" id="card-daily-risk">--</div>
      <div class="card-sub" id="card-daily-risk-sub">Buffer: -- | Consec. Losses: 0 / 2</div>
      <div class="dd-bar-wrap">
        <div class="dd-bar-track"><div class="dd-bar-fill" id="daily-risk-bar" style="width:0%"></div></div>
        <div class="dd-labels"><span>$0 loss</span><span id="daily-risk-limit">--</span></div>
      </div>
    </div>
    <div class="card">
      <div class="card-icon">📉</div>
      <div class="card-label">Trailing Drawdown (MLL)</div>
      <div class="card-value" id="card-dd">--</div>
      <div class="card-sub" id="card-dd-sub">Floor: -- | Buffer: --</div>
      <div class="dd-bar-wrap">
        <div class="dd-bar-track"><div class="dd-bar-fill" id="dd-bar" style="width:0%"></div></div>
        <div class="dd-labels"><span>$0</span><span id="dd-limit">--</span></div>
      </div>
    </div>
  </div>

  <!-- ACTIVE POSITIONS -->
  <div class="panel" style="margin-bottom: 16px;">
    <div class="panel-header">
      <div style="display:flex; align-items:center; gap:8px;">
        <span>🟢 Active Positions</span>
        <span class="count" id="pos-count">0</span>
      </div>
      <div style="font-size: 11px; color: var(--muted);" id="pos-header-sub">Live Stop & Target Brackets</div>
    </div>
    <div id="positions-body" class="panel-table-wrap">
      <div class="pos-flat-bar"><div class="pos-flat-left"><span>⚪ Flat — no open positions</span></div></div>
    </div>
  </div>

  <!-- STRATEGY READINESS -->
  <div class="panel" style="margin-bottom: 16px;">
    <div class="panel-header">
      <div style="display:flex; align-items:center; gap:8px;">
        <span>🎯 Strategy Readiness</span>
      </div>
      <div style="font-size: 11px; color: var(--muted);">Active Strategy Filters & Entry Windows (ET)</div>
    </div>
    <div id="strategy-body" style="padding: 14px 16px;">
      <div class="no-trades">Awaiting strategy telemetry...</div>
    </div>
  </div>

  <!-- CONSOLIDATED CLOSED TRADES LOG -->
  <div class="panel" style="margin-bottom: 20px;">
    <div class="panel-header">
      <div style="display:flex; align-items:center; gap:8px;">
        <span>📜 Trade Execution History</span>
        <span class="count" id="trade-count">0 trades</span>
      </div>
      <div class="trade-summary-strip" id="trade-summary">No closed trades recorded</div>
    </div>
    <div id="trades-body" class="panel-table-wrap">
      <div class="no-trades">No historical trades stored</div>
    </div>
  </div>
  </section>

  <section id="charts-view" class="view">
    <div class="chart-toolbar">
      <select class="chart-select" id="chart-symbol" onchange="refreshChart(true)"></select>
      <div id="frame-buttons" style="display:flex; flex-wrap:wrap; gap:8px;"></div>
      <div class="chart-actions">
        <button class="chart-action-btn" onclick="fitChartContent()" title="Fit all loaded bars">Fit</button>
        <button class="chart-action-btn" onclick="jumpChartLatest()" title="Jump to latest bar">Latest</button>
      </div>
      <div class="chart-zoom">
        <button class="chart-icon-btn" onclick="stepChartZoom(-1)" aria-label="Zoom out price action" title="Zoom out price action">
          <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10" cy="10" r="6"></circle><path d="m14.5 14.5 5 5"></path><path d="M7.5 10h5"></path></svg>
        </button>
        <select class="chart-select chart-zoom-select" id="chart-zoom" onchange="setChartZoomPercent(this.value)" title="Price action zoom percentage">
          <option value="25">25%</option>
          <option value="50">50%</option>
          <option value="75">75%</option>
          <option value="100" selected>100%</option>
          <option value="125">125%</option>
          <option value="150">150%</option>
          <option value="200">200%</option>
          <option value="300">300%</option>
          <option value="400">400%</option>
          <option value="600">600%</option>
          <option value="800">800%</option>
          <option value="1000">1000%</option>
          <option value="2000">2000%</option>
        </select>
        <button class="chart-icon-btn" onclick="stepChartZoom(1)" aria-label="Zoom in price action" title="Zoom in price action">
          <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10" cy="10" r="6"></circle><path d="m14.5 14.5 5 5"></path><path d="M7.5 10h5"></path><path d="M10 7.5v5"></path></svg>
        </button>
      </div>
      <span class="last-update" id="chart-status">Chart waiting for bot data</span>
    </div>
    <div class="chart-grid">
      <div class="tv-chart" id="tv-chart"></div>
      <div class="panel">
        <div class="panel-header"><span>Strategy Overlays & Diagnostics</span><span class="count" id="diag-count">0</span></div>
        <div class="ops-body diagnostics-body" id="chart-diagnostics"><div class="no-trades">Open the Charts tab to load overlays & diagnostics.</div></div>
      </div>
    </div>
  </section>

  <section id="optimizer-view" class="view">
    <div class="panel" style="margin-bottom: 20px;">
      <div class="panel-header">
        <div style="display:flex; align-items:center; gap:10px;">
          <span id="sat-title-tab">🤖 Saturday Autonomous Optimizer (Qwen3.8-27B)</span>
          <span class="ops-pill pill-muted" id="sat-phase-pill-tab">DISABLED</span>
        </div>
        <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
          <span class="count" id="sat-last-run-tab" style="font-family: var(--mono); font-size: 11px;">LAST: -- | NEXT: Disabled</span>
          <button id="sat-run-btn-tab" onclick="triggerSaturdayOptimizer()" style="background: linear-gradient(135deg, var(--green), var(--blue)); color: white; border: none; padding: 6px 14px; border-radius: 6px; font-weight: 700; cursor: pointer; font-size: 11px; transition: opacity .2s;">⚡ Run Dry-Run</button>
        </div>
      </div>
      <div class="ops-body" id="sat-body-tab" style="padding:16px 20px;">
        <div class="no-trades">Autonomous Saturday optimizer is disabled. Set SATURDAY_OPTIMIZER_ENABLED=true in .env to re-enable weekly scheduling.</div>
      </div>
    </div>
  </section>
</main>

<script>
const $ = id => document.getElementById(id);
const esc = s => (s === null || s === undefined) ? '' : String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
const fmt$ = v => (v === null || v === undefined || isNaN(v)) ? '--' : (Number(v) < 0 ? '-$' : '+$') + Math.abs(Number(v)).toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:2});
const fmtB = v => (v === null || v === undefined || isNaN(v)) ? '--' : (Number(v) < 0 ? '-$' : '$') + Math.abs(Number(v)).toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:2});
const fmtPx = v => (v === null || v === undefined || !Number.isFinite(Number(v))) ? '--' : Number(v).toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:2});
const cleanTradeType = t => {
  if (!t) return '--';
  const s = String(t).toLowerCase();
  if (s === 'sl' || s === 'stop' || s.includes('stop_loss')) return 'Stop';
  if (s === 'tp' || s === 'limit' || s === 'target' || s.includes('take_profit')) return 'Target';
  if (s.includes('reconcile') || s.includes('flip')) return 'Reconcile';
  if (s.includes('flatten')) return 'Flatten';
  return s.charAt(0).toUpperCase() + s.slice(1);
};
const cleanStrategyName = s => {
  if (!s) return '--';
  const k = String(s).trim().toLowerCase();
  if (k === 'mtf_trend_scalper') return 'MTF Scalper';
  if (k === 'lw_vol_breakout') return 'LW Vol Breakout';
  if (k === 'orb_vwap') return 'Asian ORB';
  if (k === 'price_action_bs') return 'Price Action';
  if (k === 'position_update_sync' || k === 'unknown') return 'Synced';
  return String(s).replace(/_/g, ' ');
};
const fmtTimeET = (isoStr, fallback) => {
  if (!isoStr) return fallback || '--';
  try {
    const d = new Date(isoStr);
    if (isNaN(d.getTime())) return fallback || '--';
    return d.toLocaleString('en-US', {
      timeZone: 'America/New_York',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      hourCycle: 'h23',
    }) + ' ET';
  } catch (e) {
    return fallback || '--';
  }
};
const fmtLastUpdatedET = (isoOrFallback, fallbackStr) => {
  try {
    const raw = isoOrFallback || fallbackStr;
    if (raw) {
      const parsed = new Date(raw);
      if (!isNaN(parsed.getTime())) {
        return parsed.toLocaleTimeString('en-US', {
          timeZone: 'America/New_York',
          hour: '2-digit',
          minute: '2-digit',
          second: '2-digit',
          hourCycle: 'h23',
        }) + ' ET';
      }
      if (fallbackStr) return String(fallbackStr);
    }
    return '--';
  } catch (e) {
    return fallbackStr || '--';
  }
};
const sessionBadge = sess => {
  if (!sess) return '<span class="badge-session session-globex">--</span>';
  const s = String(sess).trim().toUpperCase();
  let cls = 'session-globex';
  if (s.includes('RTH') || s === 'NY') cls = 'session-rth';
  else if (s.includes('PRE')) cls = 'session-pre';
  else if (s.includes('ASIAN') || s.includes('ASIA')) cls = 'session-asian';
  else if (s.includes('LONDON') || s.includes('LDN')) cls = 'session-london';
  return `<span class="badge-session ${cls}">${esc(s)}</span>`;
};

const chartFrames = ['1m','5m','15m','30m','1h','4h','1d'];
const chartZoomPercents = [25, 50, 75, 100, 125, 150, 200, 300, 400, 600, 800, 1000, 2000];
let latestStatus = null;
let activeTab = 'overview';
let activeChartFrame = '1m';
let activeChartSymbol = '';
let tvChart = null, candleSeries = null;
let overlaySeries = [], priceLines = [];
let chartContextKey = '';
let chartHadData = false;
let chartLastBarCount = 0;
let chartZoomBaseBars = 0;
let activeChartZoomPercent = 100;
let chartLastBarTime = 0;
let chartFullRefreshInFlight = false;
let chartLiveInFlight = false;
let chartRequestSeq = 0;
let chartFetchController = null;
let chartLastFullRefreshAt = 0;
let chartUserInteractingUntil = 0;
const chartOverlayRefreshMs = 10000;

function setBadge(id, cls, dotCls, text) {
  const el = $(id); el.className = 'badge ' + cls;
  el.innerHTML = `<div class="dot ${esc(dotCls)}"></div>${esc(text)}`;
}

function showTab(name) {
  activeTab = name;
  $('overview-tab')?.classList.toggle('active', name === 'overview');
  $('charts-tab')?.classList.toggle('active', name === 'charts');
  $('optimizer-tab')?.classList.toggle('active', name === 'optimizer');
  $('overview-view')?.classList.toggle('active', name === 'overview');
  $('charts-view')?.classList.toggle('active', name === 'charts');
  $('optimizer-view')?.classList.toggle('active', name === 'optimizer');
  if (name === 'charts') {
    ensureChart();
    refreshChart(true);
    setTimeout(() => tvChart && tvChart.resize($('tv-chart').clientWidth, $('tv-chart').clientHeight), 50);
  }
}

function setupFrameButtons() {
  const wrap = $('frame-buttons');
  if (wrap.dataset.ready === '1') return;
  wrap.dataset.ready = '1';
  wrap.innerHTML = chartFrames.map(frame => `<button class="frame-btn ${frame === activeChartFrame ? 'active' : ''}" id="frame-${frame}" onclick="setChartFrame('${frame}')">${frame.toUpperCase()}</button>`).join('');
}

function setChartFrame(frame) {
  activeChartFrame = frame;
  for (const item of chartFrames) $('frame-' + item)?.classList.toggle('active', item === frame);
  refreshChart(true);
}

function updateChartSymbols(symbols) {
  const select = $('chart-symbol');
  if (!Array.isArray(symbols) || symbols.length === 0) return;
  const current = select.value || activeChartSymbol || symbols[0];
  const nextHtml = symbols.map(sym => `<option value="${esc(sym)}">${esc(sym)}</option>`).join('');
  if (select.innerHTML !== nextHtml) select.innerHTML = nextHtml;
  activeChartSymbol = symbols.includes(current) ? current : symbols[0];
  select.value = activeChartSymbol;
  setupFrameButtons();
}

function ensureChart() {
  setupFrameButtons();
  if (tvChart || !window.LightweightCharts) return;
  tvChart = LightweightCharts.createChart($('tv-chart'), {
    layout: { background: { color: '#111827' }, textColor: '#cbd5e1' },
    grid: { vertLines: { color: 'rgba(148,163,184,.08)' }, horzLines: { color: 'rgba(148,163,184,.08)' } },
    crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
    handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: true },
    handleScale: { axisPressedMouseMove: true, mouseWheel: true, pinch: true },
    kineticScroll: { mouse: true, touch: true },
    rightPriceScale: { borderColor: '#334155', autoScale: true, scaleMargins: { top: 0.12, bottom: 0.12 } },
    localization: {
      timeFormatter: (t) => new Date(Number(t) * 1000).toLocaleString('en-US', { timeZone: 'America/New_York', month: 'short', day: '2-digit', hour: '2-digit', minute: '2-digit', hourCycle: 'h23' }) + ' ET',
    },
    timeScale: {
      borderColor: '#334155',
      timeVisible: true,
      secondsVisible: false,
      rightOffset: 8,
      barSpacing: 8,
      minBarSpacing: 0.1,
      lockVisibleTimeRangeOnResize: true,
      fixLeftEdge: false,
      fixRightEdge: false,
      tickMarkFormatter: (t, tickMarkType) => {
        const d = new Date(Number(t) * 1000);
        if (tickMarkType != null && Number(tickMarkType) <= 2) {
          return d.toLocaleDateString('en-US', { timeZone: 'America/New_York', month: '2-digit', day: '2-digit' });
        }
        return d.toLocaleTimeString('en-US', { timeZone: 'America/New_York', hour: '2-digit', minute: '2-digit', hourCycle: 'h23' });
      },
    },
  });
  candleSeries = tvChart.addCandlestickSeries({
    upColor: '#10b981',
    downColor: '#ef4444',
    borderUpColor: '#10b981',
    borderDownColor: '#ef4444',
    wickUpColor: '#10b981',
    wickDownColor: '#ef4444',
  });
  window.addEventListener('resize', () => {
    if (tvChart) tvChart.resize($('tv-chart').clientWidth, $('tv-chart').clientHeight);
  });
  const chartEl = $('tv-chart');
  const noteInteraction = () => { chartUserInteractingUntil = Date.now() + 1500; };
  ['wheel', 'pointerdown', 'pointermove', 'touchstart', 'touchmove'].forEach(eventName => {
    chartEl.addEventListener(eventName, noteInteraction, { passive: true });
  });
}

function applyPriceAutoscale() {
  try { tvChart.priceScale('right').applyOptions({ autoScale: true }); } catch(e) {}
}

function syncChartZoomSelect() {
  const select = $('chart-zoom');
  if (select) select.value = String(activeChartZoomPercent);
}

function fitChartContent() {
  if (!tvChart) return;
  activeChartZoomPercent = 100;
  chartZoomBaseBars = Math.max(chartLastBarCount, 1);
  syncChartZoomSelect();
  tvChart.timeScale().fitContent();
  applyPriceAutoscale();
}

function jumpChartLatest() {
  if (!tvChart) return;
  const scale = tvChart.timeScale();
  if (typeof scale.scrollToRealTime === 'function') {
    scale.scrollToRealTime();
  } else {
    scale.scrollToPosition(0, false);
  }
  applyPriceAutoscale();
}

function setChartZoomPercent(value, anchor='center') {
  const percent = Number(value);
  if (!Number.isFinite(percent) || percent <= 0) return;
  activeChartZoomPercent = percent;
  syncChartZoomSelect();
  if (!tvChart || !chartLastBarCount) return;
  const scale = tvChart.timeScale();
  const range = scale.getVisibleLogicalRange();
  const baseBars = Math.max(chartZoomBaseBars || chartLastBarCount, 1);
  const visibleBars = Math.max(2, Math.round(baseBars * (100 / percent)));
  const maxIndex = Math.max(chartLastBarCount - 1, 0);
  const rightPadding = 8;
  let center = anchor === 'latest' || !range
    ? maxIndex - (Math.min(visibleBars, chartLastBarCount) / 2) + (rightPadding / 2)
    : (Number(range.from) + Number(range.to)) / 2;
  if (!Number.isFinite(center)) center = maxIndex;
  let from = center - (visibleBars / 2);
  let to = center + (visibleBars / 2);
  const maxTo = maxIndex + rightPadding;
  if (to > maxTo) {
    from -= to - maxTo;
    to = maxTo;
  }
  if (from < 0) {
    to += -from;
    from = 0;
  }
  scale.setVisibleLogicalRange({ from, to });
  applyPriceAutoscale();
}

function stepChartZoom(direction) {
  const nearest = chartZoomPercents.reduce((best, value, index) => (
    Math.abs(value - activeChartZoomPercent) < Math.abs(chartZoomPercents[best] - activeChartZoomPercent) ? index : best
  ), 0);
  const nextIndex = Math.max(0, Math.min(chartZoomPercents.length - 1, nearest + direction));
  setChartZoomPercent(chartZoomPercents[nextIndex]);
}

function clearChartOverlays() {
  for (const series of overlaySeries) {
    try { tvChart.removeSeries(series); } catch(e) {}
  }
  overlaySeries = [];
  for (const line of priceLines) {
    try { candleSeries.removePriceLine(line); } catch(e) {}
  }
  priceLines = [];
}

function lineStyle(style) {
  if (style === 'dashed') return LightweightCharts.LineStyle.Dashed;
  if (style === 'dotted') return LightweightCharts.LineStyle.Dotted;
  return LightweightCharts.LineStyle.Solid;
}

function drawLine(points, color, style='solid', width=2) {
  if (!points || points.length < 2) return;
  const byTime = new Map();
  for (const p of points) {
    if (p && p.time && p.value !== null && p.value !== undefined && Number.isFinite(Number(p.value))) {
      byTime.set(Number(p.time), { time: Number(p.time), value: Number(p.value) });
    }
  }
  const cleanPoints = Array.from(byTime.values()).sort((a, b) => a.time - b.time);
  if (cleanPoints.length < 2) return;
  const series = tvChart.addLineSeries({ color, lineWidth: width, lineStyle: lineStyle(style), priceLineVisible: false, lastValueVisible: false });
  series.setData(cleanPoints);
  overlaySeries.push(series);
}

function markerFromItem(item) {
  const isBuy = item.side === 'Buy';
  const kind = item.kind || '';
  if (kind === 'swing_high') return { time: item.time, position: 'aboveBar', color: '#ef4444', shape: 'circle', text: item.label || 'SH' };
  if (kind === 'swing_low') return { time: item.time, position: 'belowBar', color: '#10b981', shape: 'circle', text: item.label || 'SL' };
  if (kind === 'failed') return { time: item.time, position: 'aboveBar', color: '#f59e0b', shape: 'square', text: item.setup_id || 'FAIL' };
  if (kind === 'pending') return { time: item.time, position: isBuy ? 'belowBar' : 'aboveBar', color: '#3b82f6', shape: isBuy ? 'arrowUp' : 'arrowDown', text: item.setup_id || 'ARM' };
  if (kind === 'signal' || kind === 'entry' || kind === 'active_position') return { time: item.time, position: isBuy ? 'belowBar' : 'aboveBar', color: isBuy ? '#10b981' : '#ef4444', shape: isBuy ? 'arrowUp' : 'arrowDown', text: item.setup_id || item.label || 'ENTRY' };
  if (kind === 'exit') return { time: item.time, position: 'aboveBar', color: (item.pnl ?? 0) >= 0 ? '#10b981' : '#ef4444', shape: 'square', text: `${item.order_type || 'EXIT'} ${fmt$(item.pnl ?? 0)}` };
  return null;
}

function formatChartTimestamp(value) {
  const seconds = Number(value);
  if (!Number.isFinite(seconds) || seconds <= 0) return '--';
  return new Date(seconds * 1000).toLocaleString('en-US', {
    timeZone: 'America/New_York',
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hourCycle: 'h23',
  }) + ' ET';
}

function diagnosticRows(overlays) {
  const eventRows = (overlays.events || []).map(item => ({...item, row_type: 'event'}));
  const swingRows = (overlays.markers || [])
    .filter(item => item.kind === 'swing_high' || item.kind === 'swing_low')
    .map(item => ({
      ...item,
      row_type: 'marker',
      label: item.kind === 'swing_high' ? 'Swing High' : 'Swing Low',
      setup_id: item.kind === 'swing_high' ? 'SH' : 'SL',
      detail: 'chart marker',
    }));
  return [...eventRows, ...swingRows]
    .filter(item => item.time)
    .sort((a, b) => Number(b.time || 0) - Number(a.time || 0))
    .slice(0, 60);
}

async function refreshChart(force=false) {
  if (activeTab !== 'charts' && !force) return;
  ensureChart();
  if (!tvChart || !candleSeries) {
    $('chart-status').textContent = 'Chart library unavailable';
    return;
  }
  if (!force && chartFullRefreshInFlight) return;
  if (!force && Date.now() < chartUserInteractingUntil) return;
  const symbol = $('chart-symbol').value || activeChartSymbol;
  if (!symbol) return;
  if (force && chartFetchController) {
    try { chartFetchController.abort(); } catch(e) {}
  }
  const reqSeq = ++chartRequestSeq;
  const controller = new AbortController();
  chartFetchController = controller;
  const requestedContextKey = `${symbol}|${activeChartFrame}`;
  const contextChanged = chartContextKey !== requestedContextKey;
  if (contextChanged) {
    activeChartSymbol = symbol;
    chartHadData = false;
    chartLastBarTime = 0;
  }
  chartFullRefreshInFlight = true;
  try {
    const scale = tvChart.timeScale();
    const previousRange = contextChanged || !chartHadData ? null : scale.getVisibleLogicalRange();
    const wasAtLatest = typeof scale.scrollPosition === 'function' ? Math.abs(scale.scrollPosition()) < 0.5 : false;
    const r = await fetch(`/api/chart?symbol=${encodeURIComponent(symbol)}&frame=${encodeURIComponent(activeChartFrame)}&limit=800&ts=${Date.now()}`, { signal: controller.signal });
    if (!r.ok) throw new Error(await r.text());
    const payload = await r.json();
    if (reqSeq !== chartRequestSeq) return;
    const bars = payload.bars || [];
    activeChartSymbol = payload.symbol;
    const nextContextKey = `${payload.symbol}|${payload.frame}`;
    chartLastBarCount = bars.length;
    chartLastBarTime = bars.length ? Number(bars[bars.length - 1].time || 0) : 0;
    if (contextChanged || !chartZoomBaseBars) chartZoomBaseBars = Math.max(bars.length, 1);
    candleSeries.setData(bars);
    clearChartOverlays();
    const overlays = payload.overlays || {};
    for (const line of overlays.lines || []) drawLine(line.points || [], line.color || '#3b82f6', line.style || 'solid', line.width || 2);
    for (const level of overlays.levels || []) {
      const levelWidth = level.width || 1;
      drawLine([{time: level.start_time, value: level.price}, {time: level.end_time, value: level.price}], level.color || '#94a3b8', level.style || 'dashed', levelWidth);
      try {
        priceLines.push(candleSeries.createPriceLine({ price: level.price, color: level.color || '#94a3b8', lineWidth: levelWidth, lineStyle: lineStyle(level.style), axisLabelVisible: true, title: level.label || '' }));
      } catch(e) {}
    }
    const markerItems = [...(overlays.markers || []), ...(overlays.events || [])];
    const markers = markerItems.map(markerFromItem).filter(Boolean).filter(m => m.time).sort((a, b) => a.time - b.time);
    candleSeries.setMarkers(markers);
    if (bars.length) {
      if (contextChanged || !chartHadData) {
        if (activeChartZoomPercent === 100) {
          scale.fitContent();
        } else {
          setChartZoomPercent(activeChartZoomPercent, 'latest');
        }
      } else if (previousRange && !wasAtLatest) {
        scale.setVisibleLogicalRange(previousRange);
      }
      if (contextChanged || !chartHadData) applyPriceAutoscale();
    }
    chartContextKey = nextContextKey;
    chartHadData = bars.length > 0;
    chartLastFullRefreshAt = Date.now();
    $('chart-status').textContent = `${payload.symbol} ${payload.frame.toUpperCase()} / ${bars.length} bars / ${markerItems.length} annotations`;
    renderChartDiagnostics(payload);
  } catch(e) {
    if (e && e.name === 'AbortError') return;
    $('chart-status').textContent = 'Chart load failed: ' + e.message;
  } finally {
    if (reqSeq === chartRequestSeq) chartFullRefreshInFlight = false;
  }
}

async function refreshLiveChart() {
  if (activeTab !== 'charts' || chartLiveInFlight || chartFullRefreshInFlight) return;
  ensureChart();
  if (!tvChart || !candleSeries) return;
  const symbol = $('chart-symbol').value || activeChartSymbol;
  if (!symbol || !chartHadData) return;
  chartLiveInFlight = true;
  try {
    const r = await fetch(`/api/chart/live?symbol=${encodeURIComponent(symbol)}&frame=${encodeURIComponent(activeChartFrame)}&ts=${Date.now()}`);
    if (!r.ok) throw new Error(await r.text());
    const payload = await r.json();
    const bar = payload.bar;
    const expectedKey = `${payload.symbol}|${payload.frame}`;
    if (!bar || chartFullRefreshInFlight || expectedKey !== chartContextKey || payload.symbol !== activeChartSymbol || payload.frame !== activeChartFrame) return;
    const nextTime = Number(bar.time || 0);
    if (!Number.isFinite(nextTime) || nextTime < chartLastBarTime) return;
    const isNewBar = chartLastBarTime > 0 && nextTime > chartLastBarTime;
    candleSeries.update(bar);
    if (isNewBar) chartLastBarCount = Math.min(chartLastBarCount + 1, 800);
    chartLastBarTime = Math.max(chartLastBarTime, nextTime);
    const livePrice = Number(payload.last_price ?? bar.close);
    const priceText = Number.isFinite(livePrice) ? ` / live ${livePrice.toFixed(2)}` : '';
    $('chart-status').textContent = `${payload.symbol} ${payload.frame.toUpperCase()} / ${chartLastBarCount} bars${priceText}`;
    if (isNewBar || Date.now() - chartLastFullRefreshAt > chartOverlayRefreshMs) {
      refreshChart(false);
    }
  } catch(e) {
    $('chart-status').textContent = 'Live chart update failed: ' + e.message;
  } finally {
    chartLiveInFlight = false;
  }
}

function renderChartDiagnostics(payload) {
  const body = $('chart-diagnostics');
  const overlays = payload.overlays || {};
  const rows = diagnosticRows(overlays);
  $('diag-count').textContent = rows.length.toString();
  const states = overlays.state || {};
  let html = '';

  const mtf = states.mtf_trend_scalper;
  if (mtf && mtf.enabled) {
    const bias = String(mtf.htf_bias || 'neutral').toUpperCase();
    const biasPill = mtf.htf_bias === 'bullish' ? 'pill-green' : mtf.htf_bias === 'bearish' ? 'pill-red' : 'pill-muted';
    const adxVal = mtf.ltf_adx != null ? Number(mtf.ltf_adx).toFixed(1) : '--';
    html += `<div class="ops-item" style="margin-bottom:12px;">
      <div class="ops-head"><div class="ops-title">${esc(payload.symbol)} · MTF Scalper</div><div class="ops-pill ${biasPill}">15m ${esc(bias)}</div></div>
      <div class="kv"><div class="kv-label">Entry Window (ET)</div><div class="kv-value">${mtf.in_entry_window ? 'Open' : 'Outside Hours'}</div></div>
      <div class="kv"><div class="kv-label">5m ADX / Min</div><div class="kv-value">${esc(adxVal)} / ${esc(mtf.min_adx ?? '--')}</div></div>
      <div class="kv"><div class="kv-label">5m ATR</div><div class="kv-value">${mtf.ltf_atr != null ? Number(mtf.ltf_atr).toFixed(2) : '--'}</div></div>
      <div class="kv"><div class="kv-label">Est. Brackets</div><div class="kv-value">${mtf.est_stop_ticks ? `${esc(mtf.est_stop_ticks)}t SL / ${esc(mtf.est_target_ticks)}t TP` : '--'}</div></div>
    </div>`;
  }

  const lw = states.lw_vol_breakout;
  if (lw && lw.enabled) {
    const lwPillCls = lw.fired_today ? 'pill-blue' : lw.in_entry_window ? 'pill-green' : 'pill-amber';
    const lwStatus = lw.fired_today ? 'Fired Today' : lw.in_entry_window ? 'Window Open' : 'Awaiting RTH';
    const lwBand = (lw.lower_level != null && lw.upper_level != null)
      ? `${fmtPx(lw.lower_level)} - ${fmtPx(lw.upper_level)}`
      : 'Pending 09:30 ET';
    html += `<div class="ops-item" style="margin-bottom:12px;">
      <div class="ops-head"><div class="ops-title">${esc(payload.symbol)} · LW Vol Breakout</div><div class="ops-pill ${lwPillCls}">${lwStatus}</div></div>
      <div class="kv"><div class="kv-label">Breakout Band</div><div class="kv-value">${esc(lwBand)}</div></div>
      <div class="kv"><div class="kv-label">RTH Open / VWAP</div><div class="kv-value">${fmtPx(lw.rth_open)} / ${fmtPx(lw.rth_vwap)}</div></div>
      <div class="kv"><div class="kv-label">PrevTR / 15m ATR</div><div class="kv-value">${fmtPx(lw.prev_tr)} / ${fmtPx(lw.atr_15m)}</div></div>
      <div class="kv"><div class="kv-label">Est. Stop</div><div class="kv-value">${lw.est_stop_ticks ? `${esc(lw.est_stop_ticks)}t SL` : '--'}</div></div>
      <div class="kv"><div class="kv-label">Last Filter Note</div><div class="kv-value">${esc(lw.last_reject_reason || 'None')}</div></div>
    </div>`;
  }

  const orb = states.orb_vwap;
  if (orb && orb.enabled) {
    const showAsian = !!orb.asian_enabled;
    const showNy = !!orb.opening_range_enabled || !showAsian;
    if (showAsian) {
      const aRangeTxt = (orb.asian_or_high != null && orb.asian_or_low != null)
        ? `${fmtPx(orb.asian_or_low)} - ${fmtPx(orb.asian_or_high)} (${orb.asian_range_ticks ?? 0}t)`
        : 'Awaiting 18:00 ET';
      const aStatus = orb.asian_fired ? 'Fired Today' : orb.asian_range_locked ? 'OR Locked' : 'Building/Wait';
      const aPillCls = orb.asian_fired ? 'pill-blue' : orb.asian_range_locked ? 'pill-green' : 'pill-amber';
      html += `<div class="ops-item" style="margin-bottom:12px;">
        <div class="ops-head"><div class="ops-title">${esc(payload.symbol)} · Asian ORB</div><div class="ops-pill ${aPillCls}">${aStatus}</div></div>
        <div class="kv"><div class="kv-label">Asian OR</div><div class="kv-value">${esc(aRangeTxt)}</div></div>
        <div class="kv"><div class="kv-label">Min OR Width</div><div class="kv-value">&gt;= ${esc(orb.asian_min_or_ticks ?? '--')}t</div></div>
        <div class="kv"><div class="kv-label">Last Filter Note</div><div class="kv-value">${esc(orb.asian_last_reject_reason || orb.last_reject_reason || 'None')}</div></div>
      </div>`;
    }
    if (showNy) {
      const nyHigh = orb.opening_range_high;
      const nyLow = orb.opening_range_low;
      const nyRangeTxt = (nyHigh != null && nyLow != null) ? `${fmtPx(nyLow)} - ${fmtPx(nyHigh)} (${orb.range_ticks ?? 0}t)` : 'Awaiting 09:30 ET';
      const nyFired = Boolean(orb.fired_session || orb.fired);
      const nyStatus = nyFired ? 'Fired Today' : orb.range_locked ? 'OR Locked' : 'Building/Wait';
      const nyPillCls = nyFired ? 'pill-blue' : orb.range_locked ? 'pill-green' : 'pill-amber';
      html += `<div class="ops-item" style="margin-bottom:12px;">
        <div class="ops-head"><div class="ops-title">${esc(payload.symbol)} · NY ORB / VWAP</div><div class="ops-pill ${nyPillCls}">${nyStatus}</div></div>
        <div class="kv"><div class="kv-label">Opening Range</div><div class="kv-value">${esc(nyRangeTxt)}</div></div>
        <div class="kv"><div class="kv-label">Min OR Width</div><div class="kv-value">&gt;= ${esc(orb.min_or_ticks ?? '--')}t</div></div>
        <div class="kv"><div class="kv-label">Last Filter Note</div><div class="kv-value">${esc(orb.last_reject_reason || 'None')}</div></div>
      </div>`;
    }
  }

  const pa = states.price_action_bs;
  if (pa) {
    html += `<div class="ops-item" style="margin-bottom:12px;">
      <div class="ops-head"><div class="ops-title">${esc(payload.symbol)} ${esc(String(payload.frame || '').toUpperCase())}</div><div class="ops-pill pill-blue">${esc(pa.main_bias || 'neutral')}</div></div>
      <div class="kv"><div class="kv-label">Pending</div><div class="kv-value">${esc(pa.pending_candidates ?? 0)}</div></div>
      <div class="kv"><div class="kv-label">Vol Cooldown</div><div class="kv-value">${pa.volatility_cooldown_active ? 'yes' : 'no'}</div></div>
      <div class="kv"><div class="kv-label">Range</div><div class="kv-value">${pa.range_state?.high ? `${Number(pa.range_state.low).toFixed(2)}-${Number(pa.range_state.high).toFixed(2)}` : '--'}</div></div>
    </div>`;
  }

  if (!html) {
    html = `<div class="ops-item" style="margin-bottom:12px;"><div class="ops-head"><div class="ops-title">${esc(payload.symbol)} ${esc(String(payload.frame || '').toUpperCase())}</div><div class="ops-pill pill-muted">No Active Strategy</div></div><div class="kv"><div class="kv-label">Overlays</div><div class="kv-value">Disabled for symbol</div></div></div>`;
  }

  if (!rows.length) {
    body.innerHTML = html + '<div class="no-trades">No trade events or markers on loaded bars yet</div>';
    return;
  }
  for (const event of rows) {
    const pill = event.kind === 'failed' ? 'pill-amber'
      : event.kind === 'signal' || event.kind === 'entry' ? 'pill-green'
      : event.kind === 'swing_high' ? 'pill-red'
      : event.kind === 'swing_low' ? 'pill-green'
      : 'pill-blue';
    html += `<div class="event-row">
      <div class="event-title">
        <span class="event-title-text">${esc(event.label || event.kind)}</span>
        <span class="event-meta"><span class="event-time">${esc(formatChartTimestamp(event.time))}</span><span class="ops-pill ${pill}">${esc(event.setup_id || event.kind)}</span></span>
      </div>
      <div class="event-detail">${esc(event.side || '')} ${event.price ? '@ ' + Number(event.price).toFixed(2) : ''}</div>
      <div class="event-detail">${esc(event.detail || event.reason || '')}</div>
    </div>`;
  }
  body.innerHTML = html;
}

async function confirmFlatten() {
  const btn = $('flatten-btn');
  const originalHtml = btn.innerHTML;
  if (confirm("🚨 EMERGENCY FLATTEN: Close all positions and cancel all pending orders immediately?")) {
    try {
      btn.disabled = true;
      btn.style.opacity = '0.5';
      btn.innerHTML = 'FLATTENING...';
      const r = await fetch('/api/flatten', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: '{}',
      });
      const resp = await r.json().catch(() => ({}));
      if (r.ok) {
        alert("Emergency Flatten Complete: Broker confirmed all positions flat.");
      } else {
        alert("Error: " + (resp.error || "Command failed to flatten all positions. Check bot logs."));
      }
    } catch(e) {
      alert("Error: Website could not connect to bot.");
    } finally {
      btn.disabled = false;
      btn.style.opacity = '1';
      btn.innerHTML = originalHtml;
    }
  }
}

async function triggerSaturdayOptimizer() {
  const btnTab = $('sat-run-btn-tab');
  const originalText = btnTab?.textContent || '⚡ Run Dry-Run';
  const activePos = latestStatus?.active_positions ?? {};
  const hasPositions = Object.values(activePos).some(arr => Array.isArray(arr) && arr.length > 0);
  if (hasPositions) {
    alert("Cannot run optimizer: open positions currently detected.");
    return;
  }
  if (!confirm("Run Saturday Autonomous Optimizer now in dry-run mode? (Diagnoses trades via Qwen3.8-27B and backtests candidate hypotheses)")) return;
  try {
    if (btnTab) { btnTab.disabled = true; btnTab.textContent = 'Starting...'; btnTab.style.opacity = '0.5'; }
    const r = await fetch('/api/saturday-optimizer/run', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: '{}',
    });
    if (r.ok) {
      alert("Saturday Optimizer dry-run started! Watch progress in the Optimizer tab.");
    } else {
      const err = await r.json().catch(() => ({}));
      alert("Failed to start: " + (err.error || "Unknown error"));
    }
  } catch (e) {
    alert("Could not connect to server: " + e.message);
  } finally {
    if (btnTab) { btnTab.disabled = false; btnTab.textContent = originalText; btnTab.style.opacity = '1'; }
  }
}

async function refresh() {
  try {
    const r = await fetch('/api/status?' + Date.now());
    if (!r.ok) throw new Error();
    const d = await r.json();
    latestStatus = d;
    $('offline').classList.remove('show');

    setBadge('badge-running', d.running ? 'badge-green' : 'badge-red', d.running ? 'dot-green' : 'dot-red', d.running ? 'RUNNING' : 'STOPPED');

    // Mode Badge
    const isLive = d.mode === 'LIVE';
    const modeBadge = $('badge-mode');
    modeBadge.className = 'badge ' + (isLive ? 'badge-red' : 'badge-blue');
    modeBadge.innerHTML = `<div class="dot ${isLive ? 'dot-red' : 'dot-muted'}"></div>${isLive ? 'LIVE TRADING' : 'SIMULATION'}`;
    modeBadge.style.boxShadow = isLive ? '0 0 15px rgba(239, 68, 68, 0.4)' : 'none';
    modeBadge.style.borderWidth = isLive ? '2px' : '1px';

    // Globex Session Badge
    const sess = String(d.session_regime || '').toUpperCase();
    const isWeekendOrMaint = sess.includes('CLOSED') || sess.includes('MAINT');
    if (sess) {
      const sessCls = isWeekendOrMaint ? 'badge-muted' : (sess.includes('RTH') || sess.includes('ASIAN') || sess.includes('LONDON')) ? 'badge-green' : 'badge-amber';
      const sessDot = isWeekendOrMaint ? 'dot-muted' : sessCls === 'badge-green' ? 'dot-green' : 'dot-amber';
      const sessLabel = isWeekendOrMaint ? sess : `${sess} SESSION`;
      setBadge('badge-market', sessCls, sessDot, sessLabel);
    } else {
      setBadge('badge-market', d.market_open ? 'badge-green' : 'badge-amber', d.market_open ? 'dot-green' : 'dot-amber', d.market_open ? 'RTH OPEN' : 'MARKET CLOSED');
    }

    // News badge (shown only during active stand-down)
    const newsBadge = $('badge-news');
    if (newsBadge) {
      if (d.news_standdown) {
        newsBadge.style.display = 'flex';
        setBadge('badge-news', 'badge-amber', 'dot-amber', 'NEWS STAND-DOWN');
      } else {
        newsBadge.style.display = 'none';
      }
    }

    // Human-readable broker feed status
    if (d.signalr_connected) {
      setBadge('badge-signalr', 'badge-green', 'dot-green', 'Feed: Live');
    } else if (isWeekendOrMaint || !d.market_open) {
      setBadge('badge-signalr', 'badge-muted', 'dot-muted', 'Feed: Standby');
    } else {
      setBadge('badge-signalr', 'badge-red', 'dot-red', 'Feed: Reconnecting');
    }
    $('last-update').textContent = 'Updated: ' + fmtLastUpdatedET(d.last_updated_utc, d.last_updated);

    // Card 1: Account Equity
    const hasBalance = d.balance !== null && d.balance !== undefined && Number.isFinite(Number(d.balance));
    const unrealized = d.unrealized_pnl ?? 0;
    const netEquity = d.net_equity !== undefined ? d.net_equity : ((d.balance ?? 0) + unrealized);
    $('card-balance').textContent = hasBalance ? fmtB(netEquity) : '--';
    $('card-balance-sub').textContent = 'Cash: ' + (hasBalance ? fmtB(d.balance) : '--') + ' | Peak: ' + (d.peak_balance !== null && d.peak_balance !== undefined ? fmtB(d.peak_balance) : '--');

    // Card 2: Session P&L (Realized + Open)
    const realized = d.session_pnl ?? 0;
    const totalPnl = realized + unrealized;
    const pnlEl = $('card-pnl');
    pnlEl.textContent = totalPnl === 0 ? '$0.00' : fmt$(totalPnl);
    pnlEl.className = 'card-value ' + (totalPnl > 0 ? 'positive' : totalPnl < 0 ? 'negative' : 'neutral');
    $('card-pnl-sub').textContent = `Realized: ${realized === 0 ? '$0.00' : fmt$(realized)} | Open: ${unrealized === 0 ? '$0.00' : fmt$(unrealized)}`;

    // Card 3: Daily Risk Guard
    const dllLimit = Number(d.effective_daily_loss_limit ?? d.max_daily_loss ?? 350);
    const dailyLossUsed = Math.max(0, -totalPnl);
    const dllPct = dllLimit > 0 ? Math.min(100, (dailyLossUsed / dllLimit) * 100) : 0;
    const dllBuffer = Math.max(0, dllLimit - dailyLossUsed);
    const consecMap = d.consecutive_losses || {};
    const maxConsec = Number(d.max_consecutive_losses ?? 2);
    const activeConsec = Object.values(consecMap).reduce((mx, v) => Math.max(mx, Number(v || 0)), 0);
    const drEl = $('card-daily-risk');
    drEl.textContent = `${fmtB(dailyLossUsed)} / ${fmtB(dllLimit)}`;
    drEl.className = 'card-value ' + (dllPct >= 85 ? 'negative' : dllPct >= 50 ? 'neutral' : 'positive');
    const drBar = $('daily-risk-bar');
    if (drBar) drBar.style.width = dllPct + '%';
    $('daily-risk-limit').textContent = fmtB(dllLimit);
    $('card-daily-risk-sub').textContent = `Buffer: ${fmtB(dllBuffer)} | Consec. Losses: ${activeConsec} / ${maxConsec}`;

    // Card 4: Trailing Drawdown (MLL)
    const dd = d.drawdown ?? 0, ddMax = d.max_drawdown ?? 1500;
    const minBal = d.minimum_balance;
    let buffer, ddPct;
    if (minBal != null && Number(minBal) > 0) {
      buffer = Math.max(0, netEquity - Number(minBal));
      const ddUsed = Math.max(0, ddMax - buffer);
      ddPct = ddMax > 0 ? Math.min(100, (ddUsed / ddMax) * 100) : 0;
    } else {
      buffer = Math.max(0, ddMax - dd);
      ddPct = ddMax > 0 ? Math.min(100, (dd / ddMax) * 100) : 0;
    }
    $('card-dd').textContent = fmtB(dd);
    $('card-dd').className = 'card-value ' + (dd > 0 ? 'negative' : 'neutral');
    $('dd-bar').style.width = ddPct + '%';
    $('dd-limit').textContent = fmtB(ddMax);
    if ($('card-dd-sub')) {
      $('card-dd-sub').textContent = (minBal ? 'Floor: ' + fmtB(minBal) : 'MLL limit') + ' | Buffer: ' + fmtB(buffer);
    }

    // Active Positions
    const allPos = d.active_positions ?? {};
    let totalPos = 0; const syms = [];
    for (const [s, list] of Object.entries(allPos)) { totalPos += list.length; if (list.length) syms.push(s); }
    $('pos-count').textContent = totalPos;
    updateChartSymbols(d.symbols || Object.keys(allPos));

    const posBody = $('positions-body');
    if (totalPos === 0) {
      const activeList = (d.symbols || []).join(', ');
      posBody.innerHTML = `<div class="pos-flat-bar"><div class="pos-flat-left"><span>⚪ Flat — no open positions</span></div><span class="mono">${activeList ? 'Watching: ' + esc(activeList) : ''}</span></div>`;
    } else {
      let h = '<div class="grid-hdr pos-cols"><span>Symbol</span><span>Strategy</span><span>Side</span><span>Qty</span><span>Entry</span><span>Stop / Target</span><span>Last</span><span style="text-align:right">P&L</span></div>';
      for (const [s, list] of Object.entries(allPos)) {
        for (const p of list) {
          const timeStr = p.time && p.time !== '(broker)' ? p.time : (p.time === '(broker)' ? 'broker' : '');
          const slStr = p.stop_price !== undefined ? fmtPx(p.stop_price) : '--';
          const tpStr = p.target_price !== undefined ? fmtPx(p.target_price) : '--';
          h += `<div class="grid-row pos-cols">` +
               `<div style="min-width:0; overflow:hidden;"><div class="grid-cell-truncate" style="font-weight:600">${esc(s)}</div>${timeStr ? `<div class="mono" style="font-size:10px; color:var(--muted); line-height:1.1;">${esc(timeStr)}</div>` : ''}</div>` +
               `<span class="grid-cell-truncate" style="color:var(--muted)">${esc(cleanStrategyName(p.strategy))}</span>` +
               `<span class="${p.side==='Buy'?'side-buy':'side-sell'}" style="white-space:nowrap;">${esc(p.side ? p.side.toUpperCase() : '')}</span>` +
               `<span>${esc(p.qty)}</span>` +
               `<span class="mono">${fmtPx(p.entry)}</span>` +
               `<span class="mono" style="font-size:11px; color:var(--muted)">${slStr} / ${tpStr}</span>` +
               `<span class="mono">${fmtPx(p.last_price)}</span>` +
               `<span class="${(p.open_pnl ?? 0)>=0?'trade-pnl-pos':'trade-pnl-neg'}" style="text-align:right; justify-self:end; font-variant-numeric:tabular-nums;">${p.open_pnl === undefined ? '--' : fmt$(p.open_pnl)}</span>` +
               `</div>`;
        }
      }
      posBody.innerHTML = h;
    }

    // Consolidated Trade Execution History (deduplicate by trade_key first, falling back to 1m bucket for legacy rows)
    const seenTrades = new Set();
    const tradeList = [];
    const rawTrades = [...(d.session_trades || []), ...(d.recent_trades || [])];
    for (const t of rawTrades) {
      if (!t) continue;
      let key = '';
      if (t.trade_key) {
        key = `tk:${t.trade_key}`;
      } else {
        const parsedMs = t.timestamp ? Date.parse(t.timestamp) : NaN;
        const timeBucket = Number.isFinite(parsedMs) ? String(Math.floor(parsedMs / 60000)) : String(t.time || '');
        key = `${timeBucket}|${t.symbol || ''}|${String(t.side || '').toUpperCase()}|${cleanTradeType(t.type)}|${Number(t.pnl ?? 0).toFixed(2)}`;
      }
      if (!seenTrades.has(key)) {
        seenTrades.add(key);
        tradeList.push(t);
      }
    }
    const tradeCountEl = $('trade-count');
    if (tradeCountEl) tradeCountEl.textContent = tradeList.length + ' trades';
    const tradeSummaryEl = $('trade-summary');
    if (tradeSummaryEl) {
      if (tradeList.length === 0) {
        tradeSummaryEl.textContent = 'No closed trades recorded';
      } else {
        const wins = tradeList.filter(t => Number(t.pnl ?? 0) > 0).length;
        const losses = tradeList.filter(t => Number(t.pnl ?? 0) < 0).length;
        const net = tradeList.reduce((acc, t) => acc + Number(t.pnl ?? 0), 0);
        const wr = Math.round((wins / tradeList.length) * 100);
        const netColor = net > 0 ? 'var(--green)' : net < 0 ? 'var(--red)' : 'var(--text)';
        tradeSummaryEl.innerHTML = `<span>${wins}W-${losses}L (${wr}% WR)</span><span style="font-weight:700; color:${netColor}">Net: ${fmt$(net)}</span>`;
      }
    }
    const tradesBody = $('trades-body');
    if (tradesBody) {
      if (tradeList.length === 0) {
        tradesBody.innerHTML = '<div class="no-trades">No closed trades recorded yet</div>';
      } else {
        let h = '<div class="grid-hdr trade-cols"><span>Time (ET)</span><span>Session</span><span>Symbol</span><span>Strategy</span><span>Side</span><span>Exit Type</span><span style="text-align:right; justify-self:end;">P&L</span></div>';
        for (const t of tradeList) {
          const dispTime = fmtTimeET(t.timestamp, t.time);
          h += `<div class="grid-row trade-cols">` +
               `<span class="mono grid-cell-truncate" style="color:var(--muted)">${esc(dispTime)}</span>` +
               `<span>${sessionBadge(t.session)}</span>` +
               `<span class="grid-cell-truncate" style="font-weight:600">${esc(t.symbol || '--')}</span>` +
               `<span class="grid-cell-truncate" style="color:var(--muted)">${esc(cleanStrategyName(t.strategy || t.strategy_name))}</span>` +
               `<span class="${t.side === 'Buy' ? 'side-buy' : 'side-sell'}" style="white-space:nowrap;">${esc(t.side ? t.side.toUpperCase() : '--')}</span>` +
               `<span class="grid-cell-truncate" style="color:var(--muted); text-transform:capitalize;" title="${esc(t.type || '')}">${esc(cleanTradeType(t.type))}</span>` +
               `<span class="${(t.pnl ?? 0) >= 0 ? 'trade-pnl-pos' : 'trade-pnl-neg'}" style="text-align:right; justify-self:end; font-variant-numeric:tabular-nums;">${fmt$(t.pnl)}</span>` +
               `</div>`;
        }
        tradesBody.innerHTML = h;
      }
    }

    // Strategy Readiness Cards
    const stratBody = $('strategy-body');
    if (stratBody) {
      if (!d.strategies || Object.keys(d.strategies).length === 0) {
        stratBody.innerHTML = '<div class="no-trades">Awaiting strategy engine telemetry...</div>';
      } else {
        let sh = '';
        const disabledSyms = [];
        const f = (val, dec=2) => (val === null || val === undefined || isNaN(val)) ? '--' : Number(val).toLocaleString('en-US', {minimumFractionDigits:dec, maximumFractionDigits:dec});
        const strStatusEnabled = det => !!det && typeof det === 'object' && det.enabled !== false && String(det.status || '').toLowerCase() !== 'disabled';

        for (const [sym, data] of Object.entries(d.strategies)) {
          const ind = data.indicators || {};
          const details = ind.strategy_details || {};
          const activeEntries = Object.entries(details).filter(([, det]) => strStatusEnabled(det));

          if (activeEntries.length === 0 && Object.keys(details).length > 0) {
            disabledSyms.push(sym);
            continue;
          }

          const isStale = !!ind.data_stale;
          const barCount = ind.bar_count || 0;
          const price = ind.price;
          const feedBadge = isStale ? '<span class="ops-pill pill-red">FEED DELAYED</span>' : '<span class="ops-pill pill-blue">FEED LIVE</span>';

          const mtf = details.mtf_trend_scalper;
          const lw = details.lw_vol_breakout;
          const orb = details.orb_vwap;

          if (mtf && strStatusEnabled(mtf)) {
            const adxVal = mtf.ltf_adx ?? null;
            const minAdx = Number(mtf.min_adx ?? 38.0);
            const adxPct = adxVal != null && minAdx > 0 ? Math.min(100, (Number(adxVal) / minAdx) * 100) : 0;
            const adxReady = Boolean(mtf.adx_ready) && adxVal != null && Number(adxVal) >= minAdx;
            const adxStatusTxt = adxVal == null
              ? 'Warming 5m bars'
              : (adxReady ? 'Pass — trend threshold met' : 'Below minimum momentum');
            const bias = String(mtf.htf_bias || 'neutral').toLowerCase();
            const biasColor = bias === 'bullish' ? 'var(--green)' : bias === 'bearish' ? 'var(--red)' : 'var(--muted)';
            const hoursList = Array.isArray(mtf.allowed_entry_hours_et) ? mtf.allowed_entry_hours_et.join(', ') : '--';
            const inWin = !!mtf.in_entry_window;
            const winPill = inWin ? '<span class="ops-pill pill-green">ENTRY WINDOW OPEN</span>' : '<span class="ops-pill pill-muted">WAITING ENTRY HOURS</span>';
            const ltfAtr = mtf.ltf_atr ?? null;
            const bracketTxt = (mtf.est_stop_ticks && mtf.est_target_ticks)
              ? `Est. SL ~${mtf.est_stop_ticks}t / TP ~${mtf.est_target_ticks}t`
              : `${mtf.sl_atr_mult ?? 1.5}x SL / ${mtf.tp_atr_mult ?? 4.0}x TP`;

            sh += `<div class="strat-card">
              <div class="strat-hdr">
                <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
                  <span style="font-size: 16px; font-weight: 700; color: #60a5fa;">${esc(sym)}</span>
                  <span class="ops-pill pill-blue">MTF Trend Scalper</span>
                  ${winPill}
                  ${feedBadge}
                </div>
                <div style="display:flex; align-items:center; gap:14px;">
                  <div class="mono" style="font-size:12px;"><span style="color:var(--muted)">Last: </span><strong>${f(price)}</strong></div>
                  <div class="mono" style="color:var(--muted);">${esc(barCount)} bars</div>
                </div>
              </div>
              <div class="strat-metrics">
                <div class="strat-box">
                  <div class="strat-box-lbl">Allowed Entry Hours (ET)</div>
                  <div class="strat-box-val" style="color:${inWin ? 'var(--green)' : 'var(--text)'}">${inWin ? 'OPEN NOW' : 'OUTSIDE HOURS'}</div>
                  <div class="strat-box-sub" style="color:var(--muted)">Hours: ${esc(hoursList)} ET</div>
                </div>
                <div class="strat-box">
                  <div class="strat-box-lbl">15m Macro Trend (EMA 21/50)</div>
                  <div class="strat-box-val" style="color:${biasColor}; text-transform:uppercase;">${esc(bias)}</div>
                  <div class="strat-box-sub" style="color:var(--muted)">EMA21 ${f(mtf.htf_ema21)} / EMA50 ${f(mtf.htf_ema50)}</div>
                </div>
                <div class="strat-box">
                  <div class="strat-box-lbl">5m Momentum ADX vs Min</div>
                  <div class="strat-box-val" style="color:${adxReady ? 'var(--green)' : 'var(--amber)'}">${adxVal != null ? f(adxVal, 1) : '--'} / ${f(minAdx, 1)}</div>
                  <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${adxPct}%; background:${adxReady ? 'var(--green)' : 'var(--amber)'}"></div></div>
                  <div class="strat-box-sub" style="color:${adxReady ? 'var(--green)' : 'var(--muted)'}">${adxStatusTxt}</div>
                </div>
                <div class="strat-box">
                  <div class="strat-box-lbl">5m Volatility & Brackets</div>
                  <div class="strat-box-val">${ltfAtr != null ? f(ltfAtr) : '--'} ATR</div>
                  <div class="strat-box-sub" style="color:var(--muted)">${esc(bracketTxt)}</div>
                </div>
              </div>
            </div>`;
          }

          if (orb && strStatusEnabled(orb)) {
            const hasAsian = !!orb.asian_enabled;
            const orHigh = hasAsian ? orb.asian_opening_range_high : orb.opening_range_high;
            const orLow = hasAsian ? orb.asian_opening_range_low : orb.opening_range_low;
            const orTicks = hasAsian ? orb.asian_range_ticks : orb.range_ticks;
            const minOrTicks = hasAsian ? (orb.asian_min_or_ticks ?? 15) : (orb.min_or_ticks ?? 15);
            const fired = hasAsian ? !!orb.asian_fired_session : !!orb.fired_session;
            const rangeLocked = hasAsian ? !!orb.asian_range_locked : !!orb.range_locked;
            const inOrBuild = hasAsian ? !!orb.in_asian_or_window : !!orb.in_or_window;
            const inFadeWin = hasAsian ? !!orb.in_asian_trade_window : !!orb.in_trade_window;
            const minVolRatio = hasAsian ? (orb.asian_min_volume_ratio ?? 1.2) : (orb.min_volume_ratio ?? 1.2);
            let phaseText = 'OUTSIDE WINDOW', phaseCls = 'pill-muted';
            if (fired) { phaseText = 'FIRED TODAY (1/1)'; phaseCls = 'pill-blue'; }
            else if (inOrBuild) { phaseText = hasAsian ? 'BUILDING ASIAN OR' : 'BUILDING NY OR'; phaseCls = 'pill-amber'; }
            else if (inFadeWin && rangeLocked) { phaseText = hasAsian ? 'FADE WINDOW LIVE' : 'NY ORB LIVE'; phaseCls = 'pill-green'; }
            else if (inFadeWin) { phaseText = hasAsian ? 'FADE WINDOW (NO OR)' : 'NY ORB (NO OR)'; phaseCls = 'pill-amber'; }

            const rangeVal = (orHigh != null && orLow != null) ? `${f(orLow)} – ${f(orHigh)}` : (hasAsian ? 'Pending 18:00 ET' : 'Pending 09:30 ET');
            const rangeSub = orTicks != null
              ? `${orTicks} ticks (Min ${minOrTicks}t: ${orTicks >= minOrTicks ? 'Pass' : 'Too narrow'})`
              : `Requires >= ${minOrTicks} tick range`;
            const rejectNote = hasAsian ? orb.asian_last_reject_reason : orb.last_reject_reason;
            const dirMode = hasAsian ? (orb.asian_direction_mode || 'fade') : (orb.direction_mode || 'fade');
            const nyDualNote = (hasAsian && orb.opening_range_enabled) ? ' + NY' : '';

            sh += `<div class="strat-card">
              <div class="strat-hdr">
                <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
                  <span style="font-size: 16px; font-weight: 700; color: #60a5fa;">${esc(sym)}</span>
                  <span class="ops-pill pill-blue">${hasAsian ? 'Asian ORB Fade' : 'NY ORB / VWAP'}${nyDualNote}</span>
                  <span class="ops-pill ${phaseCls}">${phaseText}</span>
                  ${feedBadge}
                </div>
                <div style="display:flex; align-items:center; gap:14px;">
                  <div class="mono" style="font-size:12px;"><span style="color:var(--muted)">Last: </span><strong>${f(price)}</strong></div>
                  <div class="mono" style="color:var(--muted);">${esc(barCount)} bars</div>
                </div>
              </div>
              <div class="strat-metrics">
                <div class="strat-box">
                  <div class="strat-box-lbl">${hasAsian ? 'Asian Schedule (ET)' : 'NY Schedule (ET)'}</div>
                  <div class="strat-box-val">${esc(hasAsian ? (orb.asian_trade_window || '18:10-20:30 ET') : (orb.trade_window || '09:35-14:00 ET'))}</div>
                  <div class="strat-box-sub" style="color:var(--muted)">OR Build: ${esc(hasAsian ? (orb.asian_or_window || '18:00-18:10 ET') : (orb.opening_range_window || '09:30-09:35 ET'))}</div>
                </div>
                <div class="strat-box">
                  <div class="strat-box-lbl">Opening Range (High / Low)</div>
                  <div class="strat-box-val">${esc(rangeVal)}</div>
                  <div class="strat-box-sub" style="color:${orTicks != null && orTicks < minOrTicks ? 'var(--amber)' : 'var(--muted)'}">${esc(rangeSub)}</div>
                </div>
                <div class="strat-box">
                  <div class="strat-box-lbl">Session Limit & Volume</div>
                  <div class="strat-box-val" style="color:${fired ? 'var(--blue)' : 'var(--green)'}">${fired ? '1 / 1 Taken' : 'Ready (0 / 1)'}</div>
                  <div class="strat-box-sub" style="color:var(--muted)">Min Vol Ratio: ${f(minVolRatio, 1)}x</div>
                </div>
                <div class="strat-box">
                  <div class="strat-box-lbl">Last Filter Status</div>
                  <div class="strat-box-val" style="font-size:12px; color:${rejectNote ? 'var(--amber)' : 'var(--muted)'}">${esc(rejectNote || 'No rejections')}</div>
                  <div class="strat-box-sub" style="color:var(--muted)">Mode: ${esc(String(dirMode).toUpperCase())}</div>
                </div>
              </div>
            </div>`;
          }

          if (lw && strStatusEnabled(lw)) {
            const lwPhaseText = lw.fired_today ? 'FIRED TODAY (1/1)' : lw.in_entry_window ? 'ENTRY WINDOW LIVE' : 'OUTSIDE RTH WINDOW';
            const lwPhaseCls = lw.fired_today ? 'pill-blue' : lw.in_entry_window ? 'pill-green' : 'pill-muted';
            const lwBand = (lw.lower_level != null && lw.upper_level != null)
              ? `${f(lw.lower_level)} – ${f(lw.upper_level)}`
              : 'Pending 09:30 ET';
            const lwStopTxt = lw.est_stop_ticks != null ? `~${lw.est_stop_ticks}t SL` : '--';

            sh += `<div class="strat-card">
              <div class="strat-hdr">
                <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
                  <span style="font-size: 16px; font-weight: 700; color: #60a5fa;">${esc(sym)}</span>
                  <span class="ops-pill pill-blue">LW Vol Breakout</span>
                  <span class="ops-pill ${lwPhaseCls}">${lwPhaseText}</span>
                  ${feedBadge}
                </div>
                <div style="display:flex; align-items:center; gap:14px;">
                  <div class="mono" style="font-size:12px;"><span style="color:var(--muted)">Last: </span><strong>${f(price)}</strong></div>
                  <div class="mono" style="color:var(--muted);">${esc(barCount)} bars</div>
                </div>
              </div>
              <div class="strat-metrics">
                <div class="strat-box">
                  <div class="strat-box-lbl">RTH Entry Window (ET)</div>
                  <div class="strat-box-val">${esc(lw.entry_window || '09:30+5m..14:00 ET')}</div>
                  <div class="strat-box-sub" style="color:${lw.in_entry_window ? 'var(--green)' : 'var(--muted)'}">${lw.in_entry_window ? 'Open now (5m closes)' : 'Awaiting RTH window'}</div>
                </div>
                <div class="strat-box">
                  <div class="strat-box-lbl">Breakout Levels (Low – High)</div>
                  <div class="strat-box-val">${esc(lwBand)}</div>
                  <div class="strat-box-sub" style="color:var(--muted)">Open ${f(lw.rth_open)} | VWAP ${f(lw.rth_vwap)}</div>
                </div>
                <div class="strat-box">
                  <div class="strat-box-lbl">Volatility &amp; Est. Stop</div>
                  <div class="strat-box-val">${esc(lwStopTxt)}</div>
                  <div class="strat-box-sub" style="color:var(--muted)">PrevTR ${f(lw.prev_tr)} | 15m ATR ${f(lw.atr_15m)}</div>
                </div>
                <div class="strat-box">
                  <div class="strat-box-lbl">Session Limit &amp; Filter</div>
                  <div class="strat-box-val" style="color:${lw.fired_today ? 'var(--blue)' : 'var(--green)'}">${lw.fired_today ? '1 / 1 Taken' : 'Ready (0 / 1)'}</div>
                  <div class="strat-box-sub" style="color:${lw.last_reject_reason ? 'var(--amber)' : 'var(--muted)'}">${esc(lw.last_reject_reason || 'No rejections')}</div>
                </div>
              </div>
            </div>`;
          }

          if ((!mtf || !strStatusEnabled(mtf)) && (!orb || !strStatusEnabled(orb)) && (!lw || !strStatusEnabled(lw))) {
            sh += `<div class="strat-card">
              <div class="strat-hdr">
                <div style="display:flex; align-items:center; gap:8px;">
                  <span style="font-size: 16px; font-weight: 700; color: #60a5fa;">${esc(sym)}</span>
                  <span class="ops-pill pill-green">${esc(String(ind.status || 'Active').toUpperCase())}</span>
                  ${feedBadge}
                </div>
                <div class="mono"><span style="color:var(--muted)">Last: </span><strong>${f(price)}</strong> · ${esc(barCount)} bars</div>
              </div>
            </div>`;
          }
        }

        if (disabledSyms.length > 0) {
          sh += `<div class="inactive-footer">Inactive feeds (strategies disabled): <span class="mono">${esc(disabledSyms.join(', '))}</span></div>`;
        }
        stratBody.innerHTML = sh || '<div class="no-trades">No active strategies enabled</div>';
      }
    }

    renderSaturdayOptimizer(d.saturday_optimizer);
  } catch(e) { $('offline').classList.add('show'); }
}

function renderSaturdayOptimizer(sat) {
  const bodyTab = $('sat-body-tab');
  const pillTab = $('sat-phase-pill-tab');
  const lastRunTab = $('sat-last-run-tab');
  const titleTab = $('sat-title-tab');

  const setPill = (txt, cls) => {
    if (pillTab) { pillTab.textContent = txt; pillTab.className = 'ops-pill ' + cls; }
  };
  const setLastRun = txt => {
    if (lastRunTab) lastRunTab.textContent = txt;
  };
  const setBody = content => {
    if (bodyTab) bodyTab.innerHTML = content;
  };

  const modelName = (sat && sat.model_diagnose) ? String(sat.model_diagnose) : 'bartowski/Qwen3.8-27B-GGUF:Q4_K_M';
  const shortModel = modelName.includes('Qwen3.8-27B') ? 'Qwen3.8-27B' : (modelName.split('/').pop() || modelName);
  if (titleTab) {
    titleTab.textContent = `🤖 Saturday Autonomous Optimizer (${shortModel})`;
  }

  const getNextSaturdayET = () => {
    try {
      const now = new Date();
      const nyStr = now.toLocaleString("en-US", { timeZone: "America/New_York" });
      const nyDate = new Date(nyStr);
      const day = nyDate.getDay();
      let daysUntilSat = (6 - day + 7) % 7;
      if (daysUntilSat === 0 && (nyDate.getHours() > 8 || (nyDate.getHours() === 8 && nyDate.getMinutes() > 0))) {
        daysUntilSat = 7;
      }
      const nextSat = new Date(nyDate);
      nextSat.setDate(nyDate.getDate() + daysUntilSat);
      const yyyy = nextSat.getFullYear();
      const mm = String(nextSat.getMonth() + 1).padStart(2, '0');
      const dd = String(nextSat.getDate()).padStart(2, '0');
      return `${yyyy}-${mm}-${dd} 08:00 ET`;
    } catch(e) {
      return 'Sat 08:00 ET';
    }
  };

  const formatLastRunET = (s) => {
    if (!s) return '--';
    if (s.last_updated_utc) {
      try {
        const d = new Date(s.last_updated_utc);
        const nyDate = new Date(d.toLocaleString("en-US", { timeZone: "America/New_York" }));
        const yyyy = nyDate.getFullYear();
        const mm = String(nyDate.getMonth() + 1).padStart(2, '0');
        const dd = String(nyDate.getDate()).padStart(2, '0');
        const hh = String(nyDate.getHours()).padStart(2, '0');
        const min = String(nyDate.getMinutes()).padStart(2, '0');
        return `${yyyy}-${mm}-${dd} ${hh}:${min} ET`;
      } catch(e) {}
    }
    return s.run_id || '--';
  };

  const isDisabled = !sat || sat.enabled === false;
  const optTabBtn = $('optimizer-tab');
  if (optTabBtn) optTabBtn.textContent = isDisabled ? 'Optimizer (Off)' : 'Optimizer';

  const nextRunStr = isDisabled ? 'Disabled' : getNextSaturdayET();
  const lastRunStr = formatLastRunET(sat);

  const runBtn = $('sat-run-btn-tab');
  const setRunBtnBusy = (busy, disabled = false) => {
    if (!runBtn) return;
    const isOff = !busy && !!disabled;
    runBtn.disabled = !!busy || isOff;
    runBtn.style.opacity = busy ? '0.6' : (isOff ? '0.45' : '1');
    runBtn.style.cursor = isOff ? 'not-allowed' : 'pointer';
    runBtn.title = isOff ? 'Disabled (set SATURDAY_OPTIMIZER_ENABLED=true to re-enable)' : '';
  };

  if (!sat || !sat.phase || sat.phase === 'INITIAL') {
    setRunBtnBusy(false, isDisabled);
    if (isDisabled) {
      setPill('DISABLED', 'pill-muted');
      setLastRun(`LAST: ${lastRunStr} | NEXT: Disabled`);
      setBody('<div class="no-trades">Autonomous Saturday optimizer is disabled. Set <code>SATURDAY_OPTIMIZER_ENABLED=true</code> in <code>.env</code> to re-enable.</div>');
    } else {
      setPill('IDLE', 'pill-blue');
      setLastRun(`LAST: ${lastRunStr} | NEXT: ${nextRunStr}`);
      setBody('<div class="no-trades">Optimizer is idle. It runs autonomously on Saturday at 08:00 ET in recommend-only mode, or click "Run Dry-Run" to trigger an audit now.</div>');
    }
    return;
  }

  const phase = sat.phase;
  const winner = sat.promoted_candidate;
  const isDry = sat.dry_run !== false;
  const isRunning = sat.is_running === true;
  setRunBtnBusy(isRunning, isDisabled);
  if (isRunning && phase) {
    setLastRun(`RUNNING (${String(phase).replace(/_/g, ' ')}) | NEXT: ${nextRunStr}`);
  } else {
    setLastRun(`LAST: ${lastRunStr} | NEXT: ${nextRunStr}`);
  }

  if (isDisabled && !isRunning) {
    setPill('DISABLED', 'pill-muted');
  } else if (phase === 'COMPLETED') {
    if (winner) {
      setPill(isDry ? 'DRY-RUN WINNER' : 'PROMOTED', isDry ? 'pill-amber' : 'pill-green');
    } else {
      setPill('BASELINE HELD', 'pill-blue');
    }
  } else if (isRunning) {
    setPill(String(phase || 'RUNNING').replace(/_/g, ' '), 'pill-amber');
  } else {
    setPill(phase === 'FAILED' ? 'FAILED' : 'STALLED / FAILED', 'pill-red');
  }

  const dataStatus = sat.continuous_data_status || {};
  const dataFreshText = dataStatus.max_age_days != null
    ? (dataStatus.is_stale ? `Stale (${dataStatus.max_age_days}d old)` : `Fresh (${dataStatus.max_age_days}d old)`)
    : 'Not checked';
  const llmStatus = sat.llm_status || 'unknown';
  const llmHint = llmStatus === 'forbidden_403' ? '403 CORS blocked (--cors-origins)'
    : llmStatus === 'insufficient_trades' ? 'Skipped (too few trades)'
    : llmStatus;

  const bp = sat.baseline_params || {};
  const baseParts = [];
  const mtfSymParams = bp.mtf_trend_scalper?.symbol_params;
  if (mtfSymParams && typeof mtfSymParams === 'object' && Object.keys(mtfSymParams).length) {
    for (const [spSym, spCfg] of Object.entries(mtfSymParams)) {
      if (spCfg && spCfg.min_adx != null && spCfg.sl_atr_mult != null) {
        baseParts.push(`${spSym}: ADX>=${spCfg.min_adx}, SL=${spCfg.sl_atr_mult}x`);
      }
    }
  } else {
    if (bp.mtf_trend_scalper?.min_adx != null) baseParts.push(`ADX>=${bp.mtf_trend_scalper.min_adx}`);
    if (bp.mtf_trend_scalper?.sl_atr_mult != null) baseParts.push(`SL=${bp.mtf_trend_scalper.sl_atr_mult}x`);
  }
  if (bp.orb_vwap?.asian_min_or_ticks != null) baseParts.push(`AsianOR>=${bp.orb_vwap.asian_min_or_ticks}t`);
  const baseParamStr = baseParts.length ? baseParts.join(' | ') : 'Production YAML';

  let html = '';

  if (isDisabled) {
    html += `<div style="background: rgba(100,116,139,.12); border: 1px solid var(--border); border-left: 3px solid var(--muted); border-radius: 6px; padding: 10px 14px; margin-bottom: 14px; font-size: 12px; color: var(--muted);"><strong style="color: var(--text);">Autonomous Saturday Optimizer Disabled</strong> — Weekly scheduling is off (set <code>SATURDAY_OPTIMIZER_ENABLED=true</code> in <code>.env</code> to re-enable). Showing archived last run below.</div>`;
  }

  // Top Metrics Grid
  const base = sat.baseline_metrics || {};
  html += `<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 16px;">
    <div style="background: var(--surface2); padding: 12px; border-radius: 8px; border: 1px solid var(--border);">
      <div style="font-size: 10px; color: var(--muted); text-transform: uppercase;">Mode & Data Freshness</div>
      <div style="font-size: 14px; font-weight: 700; color: var(--text); margin-top: 4px;">${isDisabled ? 'Disabled (Autonomous Off)' : (isDry ? 'Recommend-Only (Dry-Run)' : 'Auto-Promote Mode')}</div>
      <div style="font-size: 11px; color: ${dataStatus.is_stale ? 'var(--amber)' : 'var(--muted)'};">Data: ${esc(dataFreshText)}</div>
    </div>
    <div style="background: var(--surface2); padding: 12px; border-radius: 8px; border: 1px solid var(--border);">
      <div style="font-size: 10px; color: var(--muted); text-transform: uppercase;">Decision / Outcome</div>
      <div style="font-size: 14px; font-weight: 700; color: ${winner ? 'var(--green)' : 'var(--blue)'}; margin-top: 4px;">${winner ? (isDry ? 'Dry-Run Recommendation' : 'Promoted to Production') : 'Hold Baseline'}</div>
      <div style="font-size: 11px; color: var(--muted);">${winner ? esc(winner.candidate_id) : 'Baseline outperforms'}</div>
    </div>
    <div style="background: var(--surface2); padding: 12px; border-radius: 8px; border: 1px solid var(--border);">
      <div style="font-size: 10px; color: var(--muted); text-transform: uppercase;">Baseline PF / 21d Holdout</div>
      <div style="font-size: 14px; font-weight: 700; color: var(--text); margin-top: 4px;">PF ${Number.isFinite(Number(base.profit_factor)) && base.profit_factor !== null ? Number(base.profit_factor).toFixed(2) : '--'} | Holdout ${fmt$(base.holdout_pnl ?? 0)}</div>
      <div style="font-size: 11px; color: var(--muted);">MDD: ${fmtB(base.max_drawdown ?? 0)} (${Number(base.total_trades ?? 0)} trades)</div>
    </div>
    <div style="background: var(--surface2); padding: 12px; border-radius: 8px; border: 1px solid var(--border);">
      <div style="font-size: 10px; color: var(--muted); text-transform: uppercase;">Model & Sweep</div>
      <div style="font-size: 14px; font-weight: 700; color: var(--text); margin-top: 4px;">${(sat.evaluation_results ?? []).length} tested · ${Number(sat.extracted_trades_count ?? 0)} audited</div>
      <div style="font-size: 11px; color: var(--muted);">${esc(shortModel)} (${esc(llmHint)})</div>
    </div>
  </div>`;

  // Diagnostic Audit Summary
  if (sat.analysis_summary || (sat.identified_flaws && sat.identified_flaws.length)) {
    html += `<div style="background: var(--surface2); padding: 14px; border-radius: 8px; border: 1px solid var(--border); margin-bottom: 16px;">
      <div style="font-size: 11px; font-weight: 700; text-transform: uppercase; color: var(--blue); margin-bottom: 6px;">🧠 Diagnostic Summary (${esc(shortModel)})</div>
      ${sat.analysis_summary ? `<div style="font-size: 12px; line-height: 1.5; color: var(--text); margin-bottom: 10px;">${esc(sat.analysis_summary)}</div>` : ''}`;
    if (sat.identified_flaws && sat.identified_flaws.length) {
      html += `<div style="display: flex; flex-direction: column; gap: 4px;">`;
      for (const flaw of sat.identified_flaws) {
        html += `<div style="display:flex; align-items:flex-start; gap:8px; font-size:11px; color:var(--muted);"><span style="color:var(--amber);">⚠️</span><span>${esc(flaw)}</span></div>`;
      }
      html += `</div>`;
    }
    html += `</div>`;
  }

  // Candidate Evaluation Table
  const results = sat.evaluation_results || [];
  html += `<div style="overflow-x:auto;">
    <div style="font-size: 11px; font-weight: 700; text-transform: uppercase; color: var(--muted); margin-bottom: 6px;">Empirical Backtest & 21-Day Holdout Matrix (MES + MCL Concurrent)</div>
    <table class="sat-table">
      <thead>
        <tr>
          <th>Candidate / Parameter</th>
          <th>Strategy</th>
          <th>Value</th>
          <th>Profit Factor</th>
          <th>Total PnL</th>
          <th>21d Holdout PnL</th>
          <th>Max DD</th>
          <th>Trades</th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody>`;

  if (base && base.total_trades) {
    const isPromoted = winner && !isDry;
    const basePill = isPromoted
      ? '<span class="ops-pill pill-muted">SUPERSEDED</span>'
      : (isDry && winner ? '<span class="ops-pill pill-blue">CURRENT (LIVE)</span>' : '<span class="ops-pill pill-green">ACTIVE (HELD)</span>');
    const baseLabel = isPromoted ? '[BASELINE] Prior Config' : '[BASELINE] Production';

    html += `<tr style="opacity: 0.9;">
      <td><span style="font-weight:700; color:var(--text)">${baseLabel}</span></td>
      <td>MTF + ORB</td>
      <td class="mono" style="font-size:11px;">${esc(baseParamStr)}</td>
      <td><span style="font-weight:700; color:${base.profit_factor >= 1.25 ? 'var(--green)' : 'var(--text)'}">${Number.isFinite(Number(base.profit_factor)) && base.profit_factor !== null ? Number(base.profit_factor).toFixed(2) : '--'}</span></td>
      <td style="color:${base.total_pnl >= 0 ? 'var(--green)' : 'var(--red)'}">${fmt$(base.total_pnl)}</td>
      <td style="color:${base.holdout_pnl >= 0 ? 'var(--green)' : 'var(--red)'}">${fmt$(base.holdout_pnl)}</td>
      <td>${fmtB(base.max_drawdown ?? 0)}</td>
      <td>${Number(base.total_trades ?? 0)}</td>
      <td>${basePill}</td>
    </tr>`;
  }

  if (results.length === 0) {
    html += `<tr><td colspan="9" style="text-align:center; color:var(--muted); padding:20px;">No candidate backtests evaluated yet.</td></tr>`;
  } else {
    for (const r of results) {
      const isWinner = winner && winner.candidate_id === r.candidate_id;
      const pfCol = r.profit_factor >= 1.25 ? 'var(--green)' : 'var(--text)';
      let candPill = '<span class="ops-pill pill-muted">TESTED</span>';
      if (isWinner) {
        candPill = isDry
          ? '<span class="ops-pill pill-amber">DRY-RUN WINNER</span>'
          : '<span class="ops-pill pill-green">PROMOTED (ACTIVE)</span>';
      }
      html += `<tr class="${isWinner ? 'sat-winner-row' : ''}">
        <td><div style="font-weight:600; font-family:'JetBrains Mono', monospace; font-size:11px;">${esc(r.candidate_id)}</div>${r.rationale ? `<div style="font-size:10px; color:var(--muted);">${esc(r.rationale)}</div>` : ''}</td>
        <td>${esc(r.strategy)}</td>
        <td style="font-family:'JetBrains Mono', monospace;">${esc(JSON.stringify(r.value))}</td>
        <td><span style="font-weight:700; color:${pfCol}">${Number.isFinite(Number(r.profit_factor)) && r.profit_factor !== null ? Number(r.profit_factor).toFixed(2) : '--'}</span></td>
        <td style="color:${r.total_pnl >= 0 ? 'var(--green)' : 'var(--red)'}">${fmt$(r.total_pnl)}</td>
        <td style="color:${r.holdout_pnl >= 0 ? 'var(--green)' : 'var(--red)'}">${fmt$(r.holdout_pnl)}</td>
        <td>${fmtB(r.max_drawdown ?? 0)}</td>
        <td>${Number(r.total_trades ?? 0)}</td>
        <td>${candPill}</td>
      </tr>`;
    }
  }

  html += `</tbody></table></div>`;
  setBody(html);
}

refresh();
setInterval(refresh, 1000);
setInterval(() => refreshLiveChart(), 750);
setInterval(() => refreshChart(false), chartOverlayRefreshMs);
</script>
</body>
</html>
"""
HTML = HTML.replace("__APP_VERSION__", VERSION)


def _check_auth(handler) -> bool:
    if not PASSWORD:
        return True
    auth = handler.headers.get("Authorization", "")
    if auth.startswith("Basic "):
        try:
            import hmac
            _, pwd = base64.b64decode(auth[6:]).decode("utf-8").split(":", 1)
            return hmac.compare_digest(pwd.encode("utf-8"), PASSWORD.encode("utf-8"))
        except Exception as auth_err:
            logger.debug("Auth header decode failed: %s", auth_err)
            return False
    return False


class Handler(BaseHTTPRequestHandler):
    supervisor: Any = None
    timeout = 10

    def log_message(self, format, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-XSS-Protection", "1; mode=block")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' https://unpkg.com; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com; "
            "img-src 'self' data:; "
            "connect-src 'self' https://unpkg.com;"
        )
        super().end_headers()

    def _check_host_header(self) -> bool:
        raw_host = self.headers.get("Host", "")
        if not raw_host and str(getattr(self, "request_version", "")) == "HTTP/1.1":
            logger.warning("Dashboard: Missing Host header on HTTP/1.1 request from %s", getattr(self, "client_address", None))
            self.send_response(403)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "Missing Host header"}).encode("utf-8"))
            return False
        if not _is_allowed_host(raw_host):
            logger.warning("Dashboard: Invalid Host header from %s", getattr(self, "client_address", None))
            self.send_response(403)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "Invalid Host header"}).encode("utf-8"))
            return False
        return True

    def _require_auth(self) -> bool:
        if _check_auth(self):
            return True
        logger.warning("Dashboard: unauthorized request to %s from %s", self.path, getattr(self, "client_address", None))
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="TopstepX Dashboard"')
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        self.wfile.write(b"Unauthorized. Set DASHBOARD_PASSWORD env var.")
        return False

    def _check_same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        host = self.headers.get("Host", "")
        if origin:
            if not host or urlparse(origin).netloc != host:
                self.send_response(403)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Cross-origin POST rejected"}).encode("utf-8"))
                return False
            return True
        referer = self.headers.get("Referer")
        if referer and (not host or urlparse(referer).netloc != host):
            self.send_response(403)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "Cross-origin POST rejected"}).encode("utf-8"))
            return False
        return True

    def _check_json_content_type(self) -> bool:
        raw_ct = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if raw_ct != "application/json":
            self.send_response(415)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "Content-Type must be application/json"}).encode("utf-8"))
            return False
        return True

    def do_POST(self):
        if not self._check_host_header():
            return
        if not self._require_auth():
            return
        if not self._check_same_origin():
            return
        if not self._check_json_content_type():
            return

        if self.path == "/api/flatten":
            import asyncio
            if hasattr(self, 'supervisor') and self.supervisor and self.supervisor.loop:
                logger.warning("Dashboard: Triggering EMERGENCY FLATTEN via API")
                try:
                    fut = asyncio.run_coroutine_threadsafe(
                        self.supervisor._flatten_all_emergency(),
                        self.supervisor.loop
                    )
                    result = fut.result(timeout=15.0)
                except RuntimeError as exc:
                    logger.warning("Dashboard: Supervisor loop unavailable for /api/flatten: %s", exc)
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": "Supervisor loop unavailable"}).encode("utf-8"))
                    return
                except concurrent.futures.TimeoutError:
                    logger.error("Dashboard: /api/flatten timed out after 15s")
                    self.send_response(504)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(
                        json.dumps(
                            {
                                "status": "timeout",
                                "flattened": False,
                                "error": "Emergency flatten timed out after 15s; check broker positions and logs.",
                            }
                        ).encode("utf-8")
                    )
                    return
                except Exception as exc:
                    logger.error("Dashboard: /api/flatten failed: %s", exc)
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(
                        json.dumps(
                            {
                                "status": "error",
                                "flattened": False,
                                "error": f"Emergency flatten failed: {exc}",
                            }
                        ).encode("utf-8")
                    )
                    return
                if result is False:
                    logger.error("Dashboard: /api/flatten did not confirm all broker positions flat")
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(
                        json.dumps(
                            {
                                "status": "error",
                                "flattened": False,
                                "error": "Emergency flatten did not confirm all broker positions flat; check logs.",
                            }
                        ).encode("utf-8")
                    )
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"status": "success", "flattened": True}).encode("utf-8"))
            else:
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Supervisor loop not initialized"}).encode("utf-8"))
        elif self.path == "/api/saturday-optimizer/run":
            import subprocess
            import sys
            try:
                with _OPTIMIZER_PROC_LOCK:
                    global _OPTIMIZER_PROC
                    opt_task = getattr(self.supervisor, "_optimizer_task", None) if getattr(self, "supervisor", None) else None
                    task_running = bool(
                        opt_task is not None
                        and callable(getattr(opt_task, "done", None))
                        and opt_task.done() is False
                    )
                    if (_OPTIMIZER_PROC is not None and _OPTIMIZER_PROC.poll() is None) or task_running:
                        self.send_response(409)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps({"error": "Optimizer is already running."}).encode("utf-8"))
                        return

                    if hasattr(self, 'supervisor') and self.supervisor:
                        lock_ctx = self.supervisor._acquire_state_lock() if hasattr(self.supervisor, "_acquire_state_lock") else contextlib.nullcontext()
                        with lock_ctx:
                            active_pos = getattr(self.supervisor, 'active_positions', None) or {}
                            has_positions = any(active_pos.values()) if isinstance(active_pos, dict) else bool(active_pos)
                        if has_positions:
                            self.send_response(400)
                            self.send_header("Content-Type", "application/json")
                            self.end_headers()
                            self.wfile.write(json.dumps({"error": "Optimizer cannot run while positions are open."}).encode("utf-8"))
                            return
                        from datetime import datetime, timezone
                        news_agent = getattr(self.supervisor, 'news_agent', None)
                        is_open = bool(news_agent and hasattr(news_agent, 'is_market_hours') and news_agent.is_market_hours(datetime.now(timezone.utc)))
                        if (is_open or getattr(self.supervisor, 'market_open', False)) and hasattr(self.supervisor, 'logger'):
                            self.supervisor.logger.warning("Manual optimizer dry-run triggered via dashboard during market hours.")

                    opt_script = Path(__file__).resolve().parent / "scripts" / "saturday_autonomous_optimizer.py"
                    cmd = [sys.executable, str(opt_script), "--dry-run", "--force-offline", "--reset-state"]
                    opt_log_path = Path("logs/saturday_optimizer_last_run.log")
                    opt_log_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(opt_log_path, "a", encoding="utf-8") as log_fh:
                        proc = subprocess.Popen(
                            cmd,
                            stdout=log_fh,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    _OPTIMIZER_PROC = proc
                    reaper = threading.Thread(target=proc.wait, daemon=True)
                    reaper.start()
                    logger.info("Dashboard: Spawned Saturday Optimizer dry-run (PID %s)", _OPTIMIZER_PROC.pid)

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"status": "started", "mode": "dry-run"}).encode("utf-8"))
            except Exception as exc:
                logger.warning("Dashboard: Optimizer run failed: %s", exc)
                status_code = 400 if isinstance(exc, ValueError) else 500
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                msg = str(exc) if isinstance(exc, ValueError) else "Internal server error"
                self.wfile.write(json.dumps({"error": msg}).encode("utf-8"))
        elif self.path == "/api/risk-config":
            if not hasattr(self, 'supervisor') or not self.supervisor:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Supervisor not initialized"}).encode("utf-8"))
                return
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                if content_length > 8192:
                    self.send_response(413)
                    self.end_headers()
                    self.wfile.write(b"Payload too large")
                    return
                if content_length < 0:
                    self.send_response(400)
                    if hasattr(self, "request_version"):
                        self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": "Invalid Content-Length"}).encode("utf-8"))
                    return

                raw = self.rfile.read(content_length) if content_length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("Request body must be a JSON object")

                if "max_daily_loss" not in payload or payload.get("max_daily_loss") is None:
                    raise ValueError("max_daily_loss is required")

                new_dll = payload.get("max_daily_loss")
                import math
                import re
                from decimal import Decimal

                val_float = float(new_dll)
                if not math.isfinite(val_float) or val_float < 50.0 or val_float > 100000.0:
                    raise ValueError("max_daily_loss must be between 50 and 100000")

                val_str = str(int(val_float)) if val_float.is_integer() else str(val_float)

                # Persist .env + runtime override BEFORE updating live memory so failures do not leave split state
                env_path = ".env"
                with _ENV_WRITE_LOCK:
                    if os.path.exists(env_path):
                        with open(env_path, encoding="utf-8") as f:
                            content = f.read()

                        if re.search(r"(?m)^MAX_DAILY_LOSS=", content):
                            content = re.sub(r"(?m)^MAX_DAILY_LOSS=.*$", f"MAX_DAILY_LOSS={val_str}", content)
                        else:
                            content = content.rstrip() + f"\nMAX_DAILY_LOSS={val_str}\n"

                        dir_name = os.path.dirname(os.path.abspath(env_path))
                        temp_name = None
                        try:
                            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=dir_name, delete=False) as tf:
                                tf.write(content)
                                temp_name = tf.name
                            os.chmod(temp_name, 0o600)
                            os.replace(temp_name, env_path)
                            logger.warning("Dashboard: updated max_daily_loss to %s", val_str)
                        except Exception:
                            if temp_name and os.path.exists(temp_name):
                                with contextlib.suppress(OSError):
                                    os.unlink(temp_name)
                            raise
                    _persist_runtime_risk_override(val_float, getattr(self.supervisor, "account_id", None))

                val = Decimal(str(val_float))
                risk_agent = self.supervisor.risk_agent
                lock = getattr(risk_agent, "_lock", contextlib.nullcontext())
                with lock:
                    risk_agent.max_daily_loss = val
                sched_fn = getattr(self.supervisor, "_schedule_status_write", None)
                if callable(sched_fn):
                    sched_fn()

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"status": "success", "max_daily_loss": val_float}).encode("utf-8"))
            except (ValueError, TypeError) as exc:
                logger.warning("Dashboard: invalid risk-config payload: %s", exc)
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))
            except Exception as exc:
                logger.warning("Dashboard: risk-config update failed: %s", exc)
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Request failed"}).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_GET(self):
        if not self._check_host_header():
            return
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/healthz":
            sup = getattr(self, "supervisor", None)
            if sup is not None:
                if getattr(sup, "_stopped", False) is True:
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"ok": False, "reason": "supervisor_stopped"}).encode("utf-8"))
                    return
                if not bool(getattr(sup, "running", False)):
                    raw_init = getattr(sup, "_init_ts", _DASHBOARD_STARTED_AT)
                    init_ts = float(raw_init) if isinstance(raw_init, (int, float)) else _DASHBOARD_STARTED_AT
                    if (time.time() - init_ts) > 60.0:
                        self.send_response(503)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps({"ok": False, "reason": "supervisor_not_running"}).encode("utf-8"))
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"ok": True, "starting": True}).encode("utf-8"))
                    return
                raw_last_write = getattr(sup, "_last_status_write", 0.0)
                last_write = float(raw_last_write) if isinstance(raw_last_write, (int, float)) else 0.0
                if last_write > 0 and (time.time() - last_write) > 180.0:
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(
                        json.dumps(
                            {
                                "ok": False,
                                "reason": "status_write_stalled",
                                "stale_seconds": round(time.time() - last_write, 1),
                            }
                        ).encode("utf-8")
                    )
                    return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"ok": True}).encode("utf-8"))
            return
        if not self._require_auth():
            return
        if path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML.encode())
        elif path == "/api/chart":
            if not hasattr(self, 'supervisor') or not self.supervisor:
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Supervisor not initialized"}).encode("utf-8"))
                return
            try:
                params = parse_qs(parsed.query)
                symbol = (params.get("symbol") or [""])[0]
                frame = (params.get("frame") or ["1m"])[0]
                limit = int((params.get("limit") or ["500"])[0])
                payload = self.supervisor.get_chart_payload(symbol=symbol, frame=frame, limit=limit)
                payload = self.supervisor._json_safe(payload) if hasattr(self.supervisor, "_json_safe") else _sanitize_json_value(payload)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(payload, allow_nan=False).encode("utf-8"))
            except Exception as exc:
                logger.warning("Dashboard: chart data failed: %s", exc)
                status_code = 400 if isinstance(exc, ValueError) else 500
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                msg = str(exc) if isinstance(exc, ValueError) else "Internal server error"
                self.wfile.write(json.dumps({"error": msg}).encode("utf-8"))
        elif path == "/api/chart/live":
            if not hasattr(self, 'supervisor') or not self.supervisor:
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Supervisor not initialized"}).encode("utf-8"))
                return
            try:
                params = parse_qs(parsed.query)
                symbol = (params.get("symbol") or [""])[0]
                frame = (params.get("frame") or ["1m"])[0]
                payload = self.supervisor.get_chart_live_payload(symbol=symbol, frame=frame)
                payload = self.supervisor._json_safe(payload) if hasattr(self.supervisor, "_json_safe") else _sanitize_json_value(payload)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(payload, allow_nan=False).encode("utf-8"))
            except Exception as exc:
                logger.warning("Dashboard: live chart data failed: %s", exc)
                status_code = 400 if isinstance(exc, ValueError) else 500
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                msg = str(exc) if isinstance(exc, ValueError) else "Internal server error"
                self.wfile.write(json.dumps({"error": msg}).encode("utf-8"))
        elif path == "/api/status":
            if STATUS_FILE.exists():
                try:
                    stat_info = STATUS_FILE.stat()
                    data = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
                except Exception:
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": "Status file unavailable"}).encode("utf-8"))
                    return
                if not isinstance(data, dict):
                    data = {}
                age_secs = round(max(0.0, time.time() - stat_info.st_mtime), 1)
                data["status_age_seconds"] = age_secs
                if not data.get("last_updated_utc"):
                    data["last_updated_utc"] = datetime.fromtimestamp(stat_info.st_mtime, tz=timezone.utc).isoformat()
                if getattr(self, "supervisor", None) is not None and hasattr(self.supervisor, "running"):
                    data["running"] = bool(self.supervisor.running)
                elif age_secs > 30.0:
                    data["running"] = False
                    data["status_stale"] = True
                sat_enabled = os.getenv("SATURDAY_OPTIMIZER_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
                sat_payload: dict[str, Any] = {}
                sat_state_file = Path("logs/saturday_optimizer_state.json")
                if sat_state_file.exists():
                    try:
                        loaded_sat = json.loads(sat_state_file.read_text(encoding="utf-8"))
                        if isinstance(loaded_sat, dict):
                            sat_payload = loaded_sat
                    except Exception as exc:
                        logger.debug("Failed to read saturday optimizer state: %s", exc)
                with _OPTIMIZER_PROC_LOCK:
                    proc_running = bool(_OPTIMIZER_PROC is not None and _OPTIMIZER_PROC.poll() is None)
                opt_task = getattr(self.supervisor, "_optimizer_task", None) if getattr(self, "supervisor", None) else None
                task_running = bool(
                    opt_task is not None
                    and callable(getattr(opt_task, "done", None))
                    and opt_task.done() is False
                )
                sat_payload["enabled"] = sat_enabled
                sat_payload["is_running"] = proc_running or task_running
                data["saturday_optimizer"] = sat_payload
                try:
                    payload_bytes = json.dumps(_sanitize_json_value(data), allow_nan=False).encode("utf-8")
                except Exception as exc:
                    logger.warning("Dashboard: status serialization failed: %s", exc)
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": "Status serialization failed"}).encode("utf-8"))
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload_bytes)
            else:
                self.send_response(404)
                self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()


def validate_dashboard_bind_security(host: str | None = None, password: str | None = None) -> None:
    """Refuse to bind a non-loopback interface without a password (including Docker DASHBOARD_BIND)."""
    target_host = HOST if host is None else host
    target_password = PASSWORD if password is None else password
    in_docker = Path("/.dockerenv").exists()
    effective_bind = os.getenv("DASHBOARD_BIND", "127.0.0.1").strip() if in_docker else str(target_host or "").strip()
    is_loopback = effective_bind in ("127.0.0.1", "localhost", "::1")
    if not is_loopback and not target_password:
        if os.getenv("DASHBOARD_ALLOW_INSECURE_BIND") != "1":
            msg = (
                f"Refusing to bind non-loopback dashboard interface ({effective_bind}) without DASHBOARD_PASSWORD. "
                "Set DASHBOARD_PASSWORD or DASHBOARD_ALLOW_INSECURE_BIND=1."
            )
            logger.critical(msg)
            raise SystemExit(msg)
        logger.warning(
            "DASHBOARD: Binding to non-loopback interface WITHOUT a password. "
            "Ensure this port is protected by a firewall or reverse proxy."
        )


def main():
    validate_dashboard_bind_security()

    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"\n  ⚡ TopstepX Dashboard  →  http://localhost:{PORT}")
    if HOST not in ("127.0.0.1", "localhost"):
        print(f"  Remote access         →  http://<droplet-ip>:{PORT}")
    print(f"  Auth:  {'PASSWORD PROTECTED ✓' if PASSWORD else 'None  ← add DASHBOARD_PASSWORD env var before exposing remotely'}")
    print(f"  File:  {STATUS_FILE.absolute()}")
    print("  Press Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Dashboard stopped.")


if __name__ == "__main__":
    main()
