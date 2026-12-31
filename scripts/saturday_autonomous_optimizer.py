#!/usr/bin/env python3
"""Saturday Autonomous Optimizer & Strategy Calibrator.

Operates strictly offline on weekends (Friday 17:00 ET to Sunday 17:00 ET).
Runs a single-model Qwen3.8-27B diagnostic stage paired with deterministic
Python risk/contract guardrails and multicore empirical backtesting:
1. Stage 1 (Qwen3.8-27B): Quantitative diagnosis & hypothesis generator
2. Stage 2 (Deterministic Guardrails): Combine risk, bounds & R:R validation
3. Stage 3 (CPU Backtester): Multicore empirical validation across continuous bars + 21-day holdout
4. Stage 4 (Deterministic AST + Runtime): Python AST & strategy contract certification
5. Stage 5 (Report / Promotion): Dry-run recommendation report (default) or atomic YAML update

Compliance:
- AGENTS.md: Offline research only. Zero live execution gates. Zero live latency.
- TopstepX: Enforces combine drawdown limits, circuit breakers, and fee modeling.
- Apple Silicon: Uses Qwen3.8-27B (~17.4 GB) and evicts competing models from llama.cpp.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import contextlib
import copy
import fcntl
import gc
import http.client
import json
import logging
import math
import os
import re
import shutil
import sqlite3
import sys
import time
import urllib.parse
import zoneinfo
from datetime import datetime, timedelta, timezone

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config.settings import get_strategy_config, load_stack_config
from src.utils.backtester import Backtester

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("SaturdayOptimizer")

STATE_FILE = REPO_ROOT / "logs" / "saturday_optimizer_state.json"
LOCK_FILE = REPO_ROOT / "logs" / "saturday_optimizer.lock"
BOT_STATUS_FILE = REPO_ROOT / "logs" / "bot_status.json"
SWARM_DB = REPO_ROOT / "logs" / "swarm.db"
_env_stack_cfg = os.getenv("STACK_CONFIG_PATH")
CONFIG_FILE = (
    (Path(_env_stack_cfg) if Path(_env_stack_cfg).is_absolute() else (REPO_ROOT / _env_stack_cfg))
    if _env_stack_cfg
    else (REPO_ROOT / "config" / "trading_stack.yaml")
)
BACKUP_DIR = REPO_ROOT / "config" / "backups"
REPORTS_DIR = REPO_ROOT / "docs"

CONTINUOUS_DATA = {
    "MES": REPO_ROOT / "data" / "continuous" / "MES_1m.csv",
    "MCL": REPO_ROOT / "data" / "continuous" / "MCL_1m.csv",
}

DEFAULT_MODELS = {
    "diagnose": "bartowski/Qwen3.8-27B-GGUF:Q4_K_M",
    "redteam": "deterministic",
    "certify": "deterministic",
}

MIN_TRADES_FOR_LLM_DIAGNOSIS = 5
MIN_IS_PF_IMPROVEMENT_RATIO = 1.05   # Require >= +5% in-sample PF gain over baseline
MIN_IS_TRADE_RETENTION_RATIO = 0.85  # Prevent over-filtering (>15% trade drop)
MIN_HOLDOUT_TRADES = 10
MIN_HOLDOUT_PF = 1.10
MIN_HOLDOUT_PNL_RETENTION_RATIO = 0.90

_LAST_ROUTER_STATUS = "unknown"

# Real parameters each strategy reads via params.get(...). Candidates outside this map are rejected.
TUNABLE_PARAMS: dict[str, tuple[str, ...]] = {
    "mtf_trend_scalper": ("min_adx", "sl_atr_mult", "tp_atr_mult", "min_stop_ticks", "max_stop_ticks"),
    "orb_vwap": (
        "min_volume_ratio",
        "risk_reward",
        "min_or_ticks",
        "max_or_ticks",
        "breakout_buffer_ticks",
        "fade_reclaim_ticks",
        "asian_risk_reward",
        "asian_min_or_ticks",
        "asian_max_or_ticks",
        "asian_min_volume_ratio",
        "asian_stop_buffer_ticks",
        "asian_breakout_buffer_ticks",
        "asian_fade_reclaim_ticks",
    ),
}
ALL_TUNABLE_PARAMS: list[str] = [p for params in TUNABLE_PARAMS.values() for p in params]

PARAM_BOUNDS: dict[str, dict[str, tuple[float, float]]] = {
    "mtf_trend_scalper": {
        "min_adx": (15.0, 45.0),
        "sl_atr_mult": (1.0, 3.5),
        "tp_atr_mult": (1.5, 6.0),
        "min_stop_ticks": (8.0, 40.0),
        "max_stop_ticks": (30.0, 260.0),
        "skip_open_minutes": (0.0, 30.0),
        "skip_close_minutes": (0.0, 30.0),
    },
    "orb_vwap": {
        "risk_reward": (1.0, 4.0),
        "min_or_ticks": (5.0, 40.0),
        "max_or_ticks": (30.0, 200.0),
        "breakout_buffer_ticks": (0.0, 10.0),
        "fade_reclaim_ticks": (0.0, 10.0),
        "asian_risk_reward": (1.0, 4.0),
        "asian_min_or_ticks": (5.0, 40.0),
        "asian_max_or_ticks": (30.0, 200.0),
        "asian_min_volume_ratio": (0.0, 3.0),
        "asian_stop_buffer_ticks": (0.0, 10.0),
        "asian_breakout_buffer_ticks": (0.0, 10.0),
        "asian_fade_reclaim_ticks": (0.0, 10.0),
        "min_volume_ratio": (0.0, 3.0),
    },
}

_ALLOWED_LLAMA_HOSTS = {"127.0.0.1", "localhost", "::1", "host.docker.internal"}


def _get_llama_base_url() -> str:
    raw = os.environ.get("LLAMA_BASE_URL") or os.environ.get("OLLAMA_HOST", "127.0.0.1:9931")
    url = raw if "://" in raw else f"http://{raw}"
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Invalid LLAMA_BASE_URL scheme: {parsed.scheme}")
    if not parsed.hostname:
        raise ValueError("Invalid LLAMA_BASE_URL: missing hostname")
    if parsed.hostname not in _ALLOWED_LLAMA_HOSTS and os.environ.get("LLAMA_ALLOW_REMOTE") != "1":
        raise ValueError(f"Remote LLAMA_BASE_URL hostname '{parsed.hostname}' not allowed")
    return url.rstrip("/")


def _llama_http_request(
    method: str,
    endpoint: str,
    payload: dict[str, Any] | None = None,
    timeout: int = 30,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes]:
    base_url = _get_llama_base_url()
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname
    if not host:
        raise ValueError(f"No hostname in base URL: {base_url}")
    port = parsed.port or (443 if parsed.scheme == "https" else 9931)
    base_path = parsed.path.rstrip("/")

    conn: http.client.HTTPConnection | http.client.HTTPSConnection
    if parsed.scheme == "https":
        conn = http.client.HTTPSConnection(host, port, timeout=timeout)
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)

    try:
        url = f"{base_path}{endpoint}"
        req_headers = {"User-Agent": "SaturdayOptimizer"}
        if headers:
            req_headers.update(headers)

        body = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            if "Content-Type" not in req_headers:
                req_headers["Content-Type"] = "application/json"

        conn.request(method, url, body=body, headers=req_headers)
        resp = conn.getresponse()
        # Note: Not following redirects as per security requirements
        return resp.status, resp.read()
    finally:
        conn.close()


SCHEMA_HYPOTHESIS = {
    "type": "object",
    "properties": {
        "analysis_summary": {"type": "string"},
        "identified_flaws": {"type": "array", "items": {"type": "string"}},
        "hypotheses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "strategy": {"type": "string", "enum": list(TUNABLE_PARAMS.keys())},
                    "symbol": {"type": "string", "enum": ["MES", "MCL", "MYM"]},
                    "parameter": {
                        "type": "string",
                        "enum": ALL_TUNABLE_PARAMS,
                    },
                    "test_values": {"type": "array", "items": {"type": "number"}},
                    "rationale": {"type": "string"},
                },
                "required": ["strategy", "parameter", "test_values", "rationale"],
            },
        },
    },
    "required": ["analysis_summary", "identified_flaws", "hypotheses"],
}

SCHEMA_REDTEAM = {
    "type": "object",
    "properties": {
        "redteam_summary": {"type": "string"},
        "approved_hypotheses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "strategy": {"type": "string", "enum": list(TUNABLE_PARAMS.keys())},
                    "symbol": {"type": "string", "enum": ["MES", "MCL", "MYM"]},
                    "parameter": {
                        "type": "string",
                        "enum": ALL_TUNABLE_PARAMS,
                    },
                    "test_values": {"type": "array", "items": {"type": "number"}},
                    "rationale": {"type": "string"},
                },
                "required": ["strategy", "parameter", "test_values", "rationale"],
            },
        },
        "rejected_hypotheses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "strategy": {"type": "string"},
                    "parameter": {"type": "string"},
                    "rejection_reason": {"type": "string"},
                },
                "required": ["strategy", "parameter", "rejection_reason"],
            },
        },
    },
    "required": ["redteam_summary", "approved_hypotheses", "rejected_hypotheses"],
}

SCHEMA_CERTIFICATION = {
    "type": "object",
    "properties": {
        "certified": {"type": "boolean"},
        "strategy": {"type": "string"},
        "parameter": {"type": "string"},
        "reason": {"type": "string"},
        "code_signature_verified": {"type": "boolean"},
    },
    "required": ["certified", "strategy", "parameter", "reason", "code_signature_verified"],
}


def _sanitize_json_numbers(obj: Any) -> Any:
    """Replace non-finite floats (inf/-inf/nan) with finite JSON-safe equivalents."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return 0.0
        if math.isinf(obj):
            return 999.0 if obj > 0 else -999.0
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_numbers(v) for v in obj]
    return obj


class StateManager:
    """Resumable state machine to survive machine reboots, sleep, or interruptions."""

    def __init__(self, path: Path):
        self.path = path
        self.state = self.load()

    def load(self) -> dict[str, Any]:
        tmp_file = self.path.with_suffix(".tmp")
        if not self.path.exists() and tmp_file.exists():
            try:
                os.replace(tmp_file, self.path)
            except Exception as e:
                logger.warning(f"Could not recover tmp state file: {e}")
        if self.path.exists():
            try:
                with open(self.path, encoding="utf-8") as f:
                    loaded = json.load(f)
                today_et = datetime.now(zoneinfo.ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
                if loaded.get("phase") == "COMPLETED" and loaded.get("run_id") != today_et:
                    logger.info("Previous optimizer run already COMPLETED; starting a fresh run.")
                else:
                    return loaded
            except Exception as e:
                logger.warning(f"Could not load state file: {e}. Initializing fresh state.")
        return {
            "run_id": datetime.now(zoneinfo.ZoneInfo("America/New_York")).strftime("%Y-%m-%d"),
            "phase": "INITIAL",
            "last_updated_utc": datetime.now(timezone.utc).isoformat(),
            "extracted_trades_count": 0,
            "hypotheses": [],
            "redteam_audit": {},
            "baseline_metrics": {},
            "evaluation_results": [],
            "candidate_for_cert": None,
            "codestral_cert": {},
            "promoted_candidate": None,
        }

    def save(self):
        self.state["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        try:
            sanitized = _sanitize_json_numbers(self.state)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(sanitized, f, indent=2, allow_nan=False)
            os.replace(tmp, self.path)
        except Exception as e:
            logger.error(f"Failed to persist state file {self.path}: {e}")

    def update_phase(self, phase: str):
        self.state["phase"] = phase
        self.save()
        logger.info(f"==> Phase updated to: {phase}")


def is_market_closed() -> bool:
    """Returns True if current time is within CME weekend closure (Fri 17:00 ET to Sun 17:00 ET)."""
    tz_et = zoneinfo.ZoneInfo("America/New_York")
    now_et = datetime.now(tz_et)
    weekday = now_et.weekday()
    hour = now_et.hour

    if weekday == 4 and hour >= 17:  # Friday after 17:00 ET
        return True
    if weekday == 5:  # Saturday all day
        return True
    return bool(weekday == 6 and hour < 17)  # Sunday before 17:00 ET (reserves buffer before Globex open)


def check_llama_router() -> tuple[bool, str]:
    """Checks llama.cpp router health and returns (is_ok, status_code)."""
    global _LAST_ROUTER_STATUS
    try:
        status, body = _llama_http_request("GET", "/health", timeout=3)
        if status == 200:
            _LAST_ROUTER_STATUS = "ok"
            return True, "ok"
        if status == 403:
            _LAST_ROUTER_STATUS = "forbidden_403"
            logger.warning(
                "llama.cpp router rejected request with 403 Forbidden (%s). "
                "Llama.app launches `llama serve --agent`, which locks `--cors-origins` to localhost and rejects "
                "requests via host.docker.internal from inside Docker. Run "
                "`venv/bin/python scripts/saturday_autonomous_optimizer.py --dry-run` on the host against "
                "http://127.0.0.1:9931, or start `llama serve` with `--cors-origins`.",
                body.decode("utf-8", "ignore")[:200],
            )
            return False, "forbidden_403"
        _LAST_ROUTER_STATUS = f"http_{status}"
        return False, _LAST_ROUTER_STATUS
    except Exception:
        _LAST_ROUTER_STATUS = "offline"
        return False, "offline"


def ping_llama_router() -> bool:
    ok, _ = check_llama_router()
    return ok


ping_ollama = ping_llama_router


def get_loaded_models() -> list[str]:
    """Returns IDs of models currently loaded in llama.cpp."""
    try:
        status, body = _llama_http_request("GET", "/models", timeout=3)
        if status == 200:
            data = json.loads(body)
            return [
                str(m.get("id", ""))
                for m in data.get("data", [])
                if isinstance(m.get("status"), dict)
                and m["status"].get("value") == "loaded"
                and m.get("id")
            ]
    except Exception as e:
        logger.debug(f"llama.cpp model list error: {e}")
    return []


def wait_for_gpu_free(timeout_s: int = 45, allow_models: set[str] | None = None) -> bool:
    """Polls llama.cpp /models to confirm no competing model is loaded before loading the next."""
    allowed = allow_models or set()
    t0 = time.time()
    waited = False
    while time.time() - t0 < timeout_s:
        loaded = [m for m in get_loaded_models() if m not in allowed]
        if not loaded:
            if waited:
                time.sleep(2)  # Apple Silicon unified memory compaction buffer after eviction
            return True
        waited = True
        time.sleep(2)
    logger.warning("GPU eviction confirmation timed out after %ds; aborting LLM call.", timeout_s)
    return False


def evict_model_from_gpu(model_name: str) -> None:
    """Explicitly signals llama.cpp router to unload model from Metal GPU memory."""
    try:
        _llama_http_request(
            "POST",
            "/models/unload",
            payload={"model": model_name},
            timeout=5,
        )
    except Exception as e:
        logger.debug(f"llama.cpp eviction error: {e}")


def call_llm_stage(
    model_name: str,
    system_prompt: str,
    user_content: str,
    schema: dict[str, Any] | None = None,
    timeout: int = 300,
    evict_after: bool = True,
) -> dict[str, Any] | None:
    """Invokes a local llama.cpp model, evicting any competing resident models first."""
    for loaded_id in get_loaded_models():
        if loaded_id != model_name:
            logger.info(f"Evicting competing model '{loaded_id}' before loading '{model_name}'...")
            evict_model_from_gpu(loaded_id)
    if not wait_for_gpu_free(allow_models={model_name}):
        return None

    body: dict[str, Any] = {
        "model": model_name,
        "stream": False,
        "temperature": 0.15,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    if schema:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": schema},
        }

    try:
        logger.info(f"Querying model '{model_name}' on local GPU...")
        t0 = time.time()
        status, body_bytes = _llama_http_request(
            "POST",
            "/v1/chat/completions",
            payload=body,
            timeout=timeout,
        )
        if status != 200:
            logger.error(f"LLM stage failed with status {status}: {body_bytes.decode('utf-8', 'ignore')}")
            return None

        data = json.loads(body_bytes)
        choices = data.get("choices", [])
        raw_content = choices[0].get("message", {}).get("content") if choices else ""
        content = raw_content if isinstance(raw_content, str) else ""
        logger.info(f"Model '{model_name}' responded in {time.time()-t0:.1f}s")
        if not content.strip():
            logger.warning("Model '%s' returned empty/null content.", model_name)
            return None
        if "```json" in content:
            content = content.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in content:
            content = content.split("```", 1)[1].split("```", 1)[0].strip()
        return json.loads(content)
    except Exception as e:
        logger.error(f"Error calling model '{model_name}': {e}")
        return None
    finally:
        if evict_after:
            evict_model_from_gpu(model_name)


def extract_recent_trades(db_path: Path, days: int = 7) -> list[dict[str, Any]]:
    """Extracts recent trades from swarm.db via an atomic snapshot backup."""
    if not db_path.exists():
        logger.error(f"Database not found: {db_path}")
        return []

    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    src_con: sqlite3.Connection | None = None
    con: sqlite3.Connection | None = None
    try:
        src_con = sqlite3.connect(str(db_path), timeout=10.0)
        src_con.execute("PRAGMA busy_timeout=10000")
        con = sqlite3.connect(":memory:")
        con.row_factory = sqlite3.Row
        src_con.backup(con)
        rows = con.execute(
            """
            SELECT o.id,
                   o.trade_key,
                   o.symbol,
                   COALESCE(c.strategy_name, json_extract(o.outcome_json, '$.closed_position.strategy_name'), 'unknown') AS strategy_name,
                   COALESCE(c.side, json_extract(o.outcome_json, '$.closed_position.side'), '') AS side,
                   COALESCE(c.quantity, CAST(json_extract(o.outcome_json, '$.closed_position.qty') AS INTEGER), 1) AS quantity,
                   COALESCE(c.entry_price, CAST(json_extract(o.outcome_json, '$.closed_position.entry') AS REAL), 0.0) AS entry_price,
                   COALESCE(c.opened_at, o.closed_at) AS opened_at,
                   COALESCE(o.session, c.session, json_extract(o.outcome_json, '$.session')) AS session,
                   COALESCE(c.selected_signal_json, '{}') AS selected_signal_json,
                   COALESCE(c.account_snapshot_json, '{}') AS account_snapshot_json,
                   COALESCE(c.route_context_json, '{}') AS route_context_json,
                   COALESCE(o.outcome_json, '{}') AS outcome_json,
                   o.pnl,
                   o.close_type
            FROM trade_outcomes o
            LEFT JOIN trade_contexts c ON o.trade_key = c.trade_key
            WHERE COALESCE(c.opened_at, o.closed_at) >= ?
            ORDER BY o.closed_at ASC, o.id ASC
            """,
            (cutoff,),
        ).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.Error as exc:
        logger.warning(f"Failed to extract recent trades from {db_path}: {exc}")
        return []
    finally:
        if con is not None:
            con.close()
        if src_con is not None:
            src_con.close()


def _format_trade_sample(t: dict[str, Any]) -> dict[str, Any]:
    sig_meta = {}
    raw_sig = t.get("selected_signal_json")
    if raw_sig:
        try:
            sig_meta = json.loads(raw_sig).get("metadata", {})
        except (ValueError, TypeError, AttributeError):
            sig_meta = {}
    outcome_meta = {}
    raw_out = t.get("outcome_json")
    if raw_out:
        try:
            parsed_out = json.loads(raw_out)
            if isinstance(parsed_out, dict):
                outcome_meta = parsed_out
        except (ValueError, TypeError):
            outcome_meta = {}
    entry = {
        "symbol": t.get("symbol"),
        "strategy": t.get("strategy_name"),
        "side": t.get("side"),
        "pnl": t.get("pnl"),
        "close_type": t.get("close_type"),
        "session": t.get("session"),
        "signal_details": sig_meta,
    }
    for exc_key in ("mfe_ticks", "mae_ticks", "mfe_r", "mae_r"):
        val = outcome_meta.get(exc_key)
        if val is None and isinstance(outcome_meta.get("closed_position"), dict):
            val = outcome_meta["closed_position"].get(exc_key)
        if val is not None:
            entry[exc_key] = val
    return entry


_INT_TICK_PARAMS: set[str] = {
    "min_stop_ticks",
    "max_stop_ticks",
    "min_or_ticks",
    "max_or_ticks",
    "breakout_buffer_ticks",
    "fade_reclaim_ticks",
    "asian_min_or_ticks",
    "asian_max_or_ticks",
    "asian_stop_buffer_ticks",
    "asian_breakout_buffer_ticks",
    "asian_fade_reclaim_ticks",
}


def extract_active_strategy_params(base_config: dict[str, Any] | None) -> dict[str, Any]:
    """Extracts enabled strategies and their active tunable parameters (including per-symbol overrides)."""
    if not isinstance(base_config, dict):
        return {}
    active: dict[str, Any] = {}
    for spec in (base_config.get("strategies", {}) or {}).get("strategies", []):
        if not isinstance(spec, dict) or not spec.get("enabled"):
            continue
        name = spec.get("name")
        if name not in TUNABLE_PARAMS:
            continue
        params = spec.get("params") or {}
        if not isinstance(params, dict):
            continue
        enabled_syms = [str(s).upper() for s in (params.get("enabled_symbols") or [])]
        merged = dict(params)
        sym_params = params.get("symbol_params")
        per_symbol_snapshot: dict[str, dict[str, Any]] = {}
        if isinstance(sym_params, dict):
            target_syms = enabled_syms if enabled_syms else [str(k).upper() for k in sym_params]
            # Collect per-symbol snapshots for all enabled symbols
            for sym_key in target_syms:
                override = sym_params.get(sym_key)
                if isinstance(override, dict):
                    per_symbol_snapshot[sym_key] = {
                        k: override[k]
                        for k in (*TUNABLE_PARAMS[name], "opening_range_enabled", "asian_enabled", "allowed_entry_hours_et")
                        if k in override
                    }
            # For flat primary summary keys used by backtest & Stage 1/2/4, prefer the symbol
            # present in CONTINUOUS_DATA so unbacktested symbols (e.g. MYM) never clobber MES.
            primary_syms = [s for s in target_syms if s in CONTINUOUS_DATA] or target_syms
            for sym_key in reversed(primary_syms):
                override = sym_params.get(sym_key)
                if isinstance(override, dict):
                    merged.update(override)
        summary: dict[str, Any] = {
            "enabled_symbols": list(params.get("enabled_symbols") or []),
        }
        if per_symbol_snapshot:
            summary["symbol_params"] = per_symbol_snapshot
        for key in TUNABLE_PARAMS[name]:
            if key in merged:
                summary[key] = merged[key]
        for extra_key in ("opening_range_enabled", "asian_enabled", "allowed_entry_hours_et"):
            if extra_key in merged:
                summary[extra_key] = merged[extra_key]
        active[name] = summary
    return active


def query_llm_hypotheses(
    trades: list[dict[str, Any]],
    model: str = DEFAULT_MODELS["diagnose"],
    base_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage 1: Asks local Qwen3.8-27B to diagnose losing trades and propose parameter sweep hypotheses."""
    if not ping_ollama():
        logger.warning("llama.cpp router unavailable (%s). Using deterministic fallback parameter grid.", _LAST_ROUTER_STATUS)
        res = get_fallback_hypotheses(base_config=base_config)
        res["llm_status"] = _LAST_ROUTER_STATUS if _LAST_ROUTER_STATUS != "unknown" else "offline"
        return res

    if base_config is None and CONFIG_FILE.exists():
        with contextlib.suppress(Exception):
            base_config = load_stack_config(str(CONFIG_FILE))

    losses = [t for t in trades if (t.get("pnl") or 0) <= 0]
    wins = [t for t in trades if (t.get("pnl") or 0) > 0]

    sample_losses = [_format_trade_sample(t) for t in losses[:15]]
    sample_wins = [_format_trade_sample(t) for t in wins[:10]]

    summary_data = {
        "total_trades": len(trades),
        "wins_count": len(wins),
        "losses_count": len(losses),
        "current_active_params": extract_active_strategy_params(base_config),
        "sample_losses": sample_losses,
        "sample_wins": sample_wins,
    }

    system_prompt = (
        "You are an offline quantitative strategy auditor for an automated futures bot (MES and MCL). "
        "Review recent losing trades alongside `current_active_params` and identify recurring structural patterns or friction points. "
        "Formulate testable parameter hypotheses that can be empirically backtested across continuous bar data. "
        "You may only propose hypotheses using these exact strategy/parameter pairs: "
        + "; ".join(f"{k}: {', '.join(v)}" for k, v in TUNABLE_PARAMS.items())
        + ". Avoid proposing values identical to `current_active_params`. "
        "When tuning a multi-symbol strategy such as `mtf_trend_scalper`, include the target `symbol` "
        "(e.g. \"MES\" or \"MCL\") so per-symbol overrides do not clobber other symbols. "
        "When tuning `orb_vwap` while `opening_range_enabled` is false, prefer `asian_*` parameters. "
        "Provide 3 test_values per hypothesis, spaced widely enough to change behavior. "
        "Output strictly valid JSON matching the schema."
    )

    user_content = json.dumps(summary_data, default=str)
    res = call_llm_stage(model, system_prompt, user_content, schema=SCHEMA_HYPOTHESIS, timeout=240)
    if res and isinstance(res, dict) and "hypotheses" in res:
        res["llm_status"] = "ok"
        return res

    logger.warning("Stage 1 LLM returned invalid or empty response. Falling back to default parameter grid.")
    fallback = get_fallback_hypotheses(base_config=base_config)
    fallback["llm_status"] = "invalid_response"
    return fallback


def _cross_param_violation(
    strat_name: str,
    param_name: str,
    fval: float,
    strat_cfg: dict[str, Any],
) -> str | None:
    if strat_name == "mtf_trend_scalper":
        cur_tp = float(strat_cfg.get("tp_atr_mult", 4.0) or 4.0)
        cur_sl = float(strat_cfg.get("sl_atr_mult", 1.5) or 1.5)
        cur_min_stop = float(strat_cfg.get("min_stop_ticks", 16) or 16)
        cur_max_stop = float(strat_cfg.get("max_stop_ticks", 80) or 80)
        if param_name == "sl_atr_mult" and fval >= cur_tp:
            return f"{fval} (sl_atr_mult >= active tp_atr_mult {cur_tp})"
        if param_name == "tp_atr_mult" and fval <= cur_sl:
            return f"{fval} (tp_atr_mult <= active sl_atr_mult {cur_sl})"
        if param_name == "min_stop_ticks" and fval >= cur_max_stop:
            return f"{fval} (min_stop_ticks >= active max_stop_ticks {cur_max_stop})"
        if param_name == "max_stop_ticks" and fval <= cur_min_stop:
            return f"{fval} (max_stop_ticks <= active min_stop_ticks {cur_min_stop})"
    elif strat_name == "orb_vwap":
        cur_max_or = float(strat_cfg.get("max_or_ticks", 120) or 120)
        cur_min_or = float(strat_cfg.get("min_or_ticks", 15) or 15)
        cur_asian_max = float(strat_cfg.get("asian_max_or_ticks", cur_max_or) or cur_max_or)
        cur_asian_min = float(strat_cfg.get("asian_min_or_ticks", cur_min_or) or cur_min_or)
        asian_only = bool(strat_cfg.get("asian_enabled")) and not bool(strat_cfg.get("opening_range_enabled", True))
        eff_max_or = min(cur_max_or, cur_asian_max) if asian_only else cur_max_or
        eff_min_or = max(cur_min_or, cur_asian_min) if asian_only else cur_min_or
        if param_name == "min_or_ticks" and fval >= eff_max_or:
            return f"{fval} (min_or_ticks >= active max {eff_max_or})"
        if param_name == "max_or_ticks" and fval <= eff_min_or:
            return f"{fval} (max_or_ticks <= active min {eff_min_or})"
        if param_name == "asian_min_or_ticks" and fval >= (eff_max_or if asian_only else cur_asian_max):
            limit_val = eff_max_or if asian_only else cur_asian_max
            return f"{fval} (asian_min_or_ticks >= active max {limit_val})"
        if param_name == "asian_max_or_ticks" and fval <= (eff_min_or if asian_only else cur_asian_min):
            limit_val = eff_min_or if asian_only else cur_asian_min
            return f"{fval} (asian_max_or_ticks <= active min {limit_val})"
    return None


def stage_risk_audit(
    hypotheses: list[dict[str, Any]],
    base_config: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stage 2: Deterministic Combine Risk, Bounds & Cross-Parameter Safety Audit."""
    if base_config is None and CONFIG_FILE.exists():
        with contextlib.suppress(Exception):
            base_config = load_stack_config(str(CONFIG_FILE))
    active_params = extract_active_strategy_params(base_config)

    approved: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for hypo in hypotheses or []:
        if not isinstance(hypo, dict):
            continue
        strat_name = hypo.get("strategy")
        param_name = hypo.get("parameter")
        raw_vals = hypo.get("test_values")

        if not is_valid_candidate_param(strat_name, param_name):
            rejected.append({
                "strategy": strat_name,
                "parameter": param_name,
                "rejection_reason": f"Parameter '{param_name}' is not whitelisted/active in {strat_name}.",
            })
            continue

        if active_params and strat_name not in active_params:
            rejected.append({
                "strategy": strat_name,
                "parameter": param_name,
                "rejection_reason": f"Strategy '{strat_name}' is disabled in active config.",
            })
            continue

        if not isinstance(raw_vals, list) or not raw_vals:
            rejected.append({
                "strategy": strat_name,
                "parameter": param_name,
                "rejection_reason": "No test_values provided.",
            })
            continue

        strat_cfg = active_params.get(strat_name, {})
        raw_sym = hypo.get("symbol")
        if raw_sym and isinstance(strat_cfg.get("symbol_params"), dict):
            sym_key = str(raw_sym).upper()
            sym_override = strat_cfg["symbol_params"].get(sym_key)
            if isinstance(sym_override, dict):
                effective_strat_cfg = {**strat_cfg, **sym_override}
            else:
                effective_strat_cfg = strat_cfg
        else:
            effective_strat_cfg = strat_cfg
        valid_vals: list[Any] = []
        seen_vals: set[Any] = set()
        drop_reasons: list[str] = []

        for val in raw_vals:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                drop_reasons.append(f"{val!r} (non-finite or invalid type)")
                continue
            if param_name in _INT_TICK_PARAMS and isinstance(val, float) and not val.is_integer():
                drop_reasons.append(f"{val} (integer tick parameter requires whole number)")
                continue
            if not is_valid_param_value(strat_name, param_name, val):
                drop_reasons.append(f"{val} (outside PARAM_BOUNDS)")
                continue

            fval = float(val)
            violation = _cross_param_violation(strat_name, param_name, fval, effective_strat_cfg)
            if violation:
                drop_reasons.append(violation)
                continue

            if fval not in seen_vals:
                seen_vals.add(fval)
                valid_vals.append(val)
            if len(valid_vals) >= 5:
                break

        if valid_vals:
            clean_hypo = dict(hypo)
            clean_hypo["test_values"] = valid_vals
            approved.append(clean_hypo)
            if drop_reasons:
                rejected.append({
                    "strategy": strat_name,
                    "parameter": param_name,
                    "rejection_reason": "Pruned invalid values: " + "; ".join(drop_reasons),
                })
        else:
            rejected.append({
                "strategy": strat_name,
                "parameter": param_name,
                "rejection_reason": "All values rejected: " + ("; ".join(drop_reasons) or "none valid"),
            })

    summary = (
        f"Deterministic combine risk audit: approved {len(approved)}/{len(hypotheses or [])} "
        f"hypotheses ({len(rejected)} rejection notes)."
    )
    return approved, {
        "redteam_summary": summary,
        "audit_mode": "deterministic",
        "approved_hypotheses": approved,
        "rejected_hypotheses": rejected,
    }


def stage_llama_redteam(
    hypotheses: list[dict[str, Any]],
    model: str | None = DEFAULT_MODELS["redteam"],
    base_config: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stage 2: Combine Risk Audit (deterministic by default, or optional LLM red-team + deterministic filter)."""
    if model in (None, "", "deterministic"):
        return stage_risk_audit(hypotheses, base_config=base_config)

    det_approved, det_audit = stage_risk_audit(hypotheses, base_config=base_config)
    if not ping_ollama():
        logger.warning("llama.cpp router offline; applied deterministic risk audit.")
        return det_approved, {
            "redteam_summary": "llama.cpp router offline; applied deterministic combine risk guardrails.",
            "audit_mode": "deterministic_offline_fallback",
            "approved_hypotheses": det_approved,
            "rejected_hypotheses": det_audit.get("rejected_hypotheses", []),
        }

    system_prompt = (
        "You are an Adversarial Chief Risk Officer for a TopstepX Futures Combine (MES and MCL). "
        "Review the proposed parameter hypotheses from the diagnostic stage. "
        "Adversarially scrutinize and REJECT any hypothesis that logically violates combine risk safety:\n"
        "1. Stop Loss: sl_atr_mult must be >= 1.0 (never scalp with negative edge) and <= 3.5 (never blow past daily loss limits).\n"
        "2. Risk/Reward: tp_atr_mult must be > sl_atr_mult (minimum 1.0:1 reward-to-risk ratio).\n"
        "3. Trend Momentum: min_adx must be >= 15.0 and <= 45.0 (avoid chop, avoid overly restrictive filters).\n"
        "4. Overtrading Risk: Reject any parameter set likely to increase execution frequency into high commission drag.\n"
        "Output strictly valid JSON matching the schema with approved_hypotheses and rejected_hypotheses with clear reasons."
    )

    user_content = json.dumps({"hypotheses": det_approved}, indent=2)
    res = call_llm_stage(model, system_prompt, user_content, schema=SCHEMA_REDTEAM, timeout=300)

    if res and isinstance(res, dict) and "approved_hypotheses" in res:
        llm_approved = res.get("approved_hypotheses", [])
        final_approved, post_audit = stage_risk_audit(llm_approved, base_config=base_config)
        combined_rejected = list(res.get("rejected_hypotheses", [])) + list(post_audit.get("rejected_hypotheses", []))
        res["approved_hypotheses"] = final_approved
        res["rejected_hypotheses"] = combined_rejected
        res["audit_mode"] = f"llm:{model}+deterministic"
        logger.info(f"LLM Red-Team ({model}) approved {len(final_approved)}/{len(hypotheses)} hypotheses.")
        for rej in combined_rejected:
            logger.warning(f"Red-Team REJECTED {rej.get('strategy')}.{rej.get('parameter')}: {rej.get('rejection_reason')}")
        return final_approved, res

    logger.warning("LLM Red-Team failed or returned invalid format; proceeding with conservative parameter grid.")
    fallback = get_fallback_hypotheses(base_config=base_config).get("hypotheses", [])
    safe_fallback, fallback_audit = stage_risk_audit(fallback, base_config=base_config)
    return safe_fallback, {
        "redteam_summary": "Red-team fallback: API failed or unparseable. Switched to conservative parameter grid.",
        "audit_mode": "fallback_grid",
        "approved_hypotheses": safe_fallback,
        "rejected_hypotheses": list(det_audit.get("rejected_hypotheses", [])) + list(fallback_audit.get("rejected_hypotheses", [])),
    }


def stage_contract_certify(
    candidate: dict[str, Any],
    base_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage 4: Fail-closed Python AST, parameter-bounds, and runtime strategy instantiation check."""
    strat_name = candidate.get("strategy")
    param_name = candidate.get("parameter")
    param_val = candidate.get("value")

    if not is_valid_candidate_param(strat_name, param_name):
        return {
            "certified": False,
            "strategy": strat_name,
            "parameter": param_name,
            "value": param_val,
            "reason": f"Parameter '{param_name}' is not whitelisted for tuning.",
            "code_signature_verified": False,
            "audit_mode": "deterministic",
        }

    if param_val is None or isinstance(param_val, bool):
        return {
            "certified": False,
            "strategy": strat_name,
            "parameter": param_name,
            "value": param_val,
            "reason": f"Invalid parameter value type: {type(param_val).__name__}",
            "code_signature_verified": False,
            "audit_mode": "deterministic",
        }

    if isinstance(param_val, (int, float)) and not math.isfinite(float(param_val)):
        return {
            "certified": False,
            "strategy": strat_name,
            "parameter": param_name,
            "value": param_val,
            "reason": f"Non-finite numeric value for '{param_name}'.",
            "code_signature_verified": False,
            "audit_mode": "deterministic",
        }

    if param_name in _INT_TICK_PARAMS and isinstance(param_val, float) and not param_val.is_integer():
        return {
            "certified": False,
            "strategy": strat_name,
            "parameter": param_name,
            "value": param_val,
            "reason": f"Integer tick parameter '{param_name}' received non-integer float {param_val!r}.",
            "code_signature_verified": False,
            "audit_mode": "deterministic",
        }

    if not is_valid_param_value(strat_name, param_name, param_val):
        return {
            "certified": False,
            "strategy": strat_name,
            "parameter": param_name,
            "value": param_val,
            "reason": f"Value {param_val!r} is outside safety bounds for {strat_name}.{param_name}.",
            "code_signature_verified": False,
            "audit_mode": "deterministic",
        }

    if isinstance(base_config, dict):
        active_map = extract_active_strategy_params(base_config)
        if strat_name not in active_map:
            return {
                "certified": False,
                "strategy": strat_name,
                "parameter": param_name,
                "value": param_val,
                "reason": f"Strategy '{strat_name}' is disabled in base_config.",
                "code_signature_verified": False,
                "audit_mode": "deterministic",
            }
        try:
            fval = float(param_val)
        except (TypeError, ValueError):
            return {
                "certified": False,
                "strategy": strat_name,
                "parameter": param_name,
                "value": param_val,
                "reason": f"Invalid non-numeric parameter value {param_val!r} for {strat_name}.{param_name}.",
                "code_signature_verified": False,
                "audit_mode": "deterministic",
            }
        if not math.isfinite(fval):
            return {
                "certified": False,
                "strategy": strat_name,
                "parameter": param_name,
                "value": param_val,
                "reason": f"Non-finite numeric value for '{param_name}'.",
                "code_signature_verified": False,
                "audit_mode": "deterministic",
            }
        violation = _cross_param_violation(strat_name, param_name, fval, active_map.get(strat_name, {}))
        if violation:
            return {
                "certified": False,
                "strategy": strat_name,
                "parameter": param_name,
                "value": param_val,
                "reason": f"Cross-parameter violation: {violation}",
                "code_signature_verified": False,
                "audit_mode": "deterministic",
            }

    strat_file = REPO_ROOT / "src" / "strategies" / f"{strat_name}.py"
    try:
        source_text = strat_file.read_text(encoding="utf-8")
        tree = ast.parse(source_text, filename=str(strat_file))
        has_ast_ref = any(
            isinstance(node, ast.Constant) and node.value == param_name
            for node in ast.walk(tree)
        )
    except (OSError, SyntaxError) as exc:
        return {
            "certified": False,
            "strategy": strat_name,
            "parameter": param_name,
            "value": param_val,
            "reason": f"AST verification failed for {strat_file.name}: {exc}",
            "code_signature_verified": False,
            "audit_mode": "deterministic",
        }

    if not has_ast_ref:
        return {
            "certified": False,
            "strategy": strat_name,
            "parameter": param_name,
            "value": param_val,
            "reason": f"AST check did not find literal reference to '{param_name}' in {strat_file.name}.",
            "code_signature_verified": False,
            "audit_mode": "deterministic",
        }

    # Prove real strategy instantiation succeeds with the candidate value
    try:
        cfg = copy.deepcopy(base_config) if isinstance(base_config, dict) else None
        if cfg is None and CONFIG_FILE.exists():
            cfg = load_stack_config(str(CONFIG_FILE))
        if not isinstance(cfg, dict):
            cfg = {"strategies": {"strategies": [{"name": strat_name, "enabled": True, "params": {}}]}}

        if not apply_param_override(cfg, strat_name, param_name, param_val, symbol=candidate.get("symbol")):
            cfg = {"strategies": {"strategies": [{"name": strat_name, "enabled": True, "params": {}}]}}
            apply_param_override(cfg, strat_name, param_name, param_val, symbol=candidate.get("symbol"))

        strat_spec = next(
            (s for s in (cfg.get("strategies", {}) or {}).get("strategies", []) if s.get("name") == strat_name),
            {},
        )
        params = dict(strat_spec.get("params") or {})
        if strat_name == "mtf_trend_scalper":
            from src.strategies.mtf_trend_scalper import MTFTrendScalperStrategy
            MTFTrendScalperStrategy("MES", params)
        elif strat_name == "orb_vwap":
            from src.strategies.orb_vwap import ORBVWAPStrategy
            ORBVWAPStrategy("MCL", params)
    except Exception as exc:
        return {
            "certified": False,
            "strategy": strat_name,
            "parameter": param_name,
            "value": param_val,
            "reason": f"Runtime strategy instantiation failed: {exc}",
            "code_signature_verified": False,
            "audit_mode": "deterministic",
        }

    return {
        "certified": True,
        "strategy": strat_name,
        "parameter": param_name,
        "value": param_val,
        "reason": f"Deterministic AST literal check + {strat_name} runtime instantiation passed.",
        "code_signature_verified": True,
        "audit_mode": "deterministic",
    }


def stage_codestral_certify(
    candidate: dict[str, Any],
    model: str | None = DEFAULT_MODELS["certify"],
    base_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage 4: Strategy contract certifier (deterministic AST + runtime check, optional LLM review)."""
    det_cert = stage_contract_certify(candidate, base_config=base_config)
    if not det_cert.get("certified"):
        return det_cert

    if model in (None, "", "deterministic"):
        return det_cert

    strat_name = candidate.get("strategy")
    param_name = candidate.get("parameter")
    param_val = candidate.get("value")

    if not ping_ollama():
        logger.warning("llama.cpp router offline; using deterministic AST/runtime certification.")
        return det_cert

    strat_file = REPO_ROOT / "src" / "strategies" / f"{strat_name}.py"
    code_snippet = ""
    if strat_file.exists():
        try:
            code_snippet = strat_file.read_text(encoding="utf-8")[:8000]
        except Exception:
            code_snippet = ""

    system_prompt = (
        "You are an expert Python AST & Software Contract Auditor. "
        "Review the proposed parameter candidate against the Python strategy implementation. "
        "Verify that:\n"
        "1. The parameter is actively accessed via self.params.get() or similar in the strategy class.\n"
        "2. The proposed value matches the expected type (float, int, list).\n"
        "3. The proposed value will not cause ZeroDivisionError, infinite loops, or runtime exceptions.\n"
        "Output strictly valid JSON matching the schema."
    )

    user_content = json.dumps({
        "candidate": {
            "strategy": strat_name,
            "parameter": param_name,
            "value": param_val,
            "rationale": candidate.get("rationale"),
        },
        "strategy_code_snippet": code_snippet,
    }, indent=2)

    res = call_llm_stage(model, system_prompt, user_content, schema=SCHEMA_CERTIFICATION, timeout=180)
    if res and isinstance(res, dict) and "certified" in res:
        res.setdefault("value", param_val)
        res["audit_mode"] = f"llm:{model}+deterministic"
        logger.info(f"Contract Certification ({model}): certified={res.get('certified')}, reason={res.get('reason')}")
        return res

    logger.warning("Optional LLM certification failed or unparseable; retaining deterministic AST+runtime certification.")
    return det_cert


def get_fallback_hypotheses(base_config: dict[str, Any] | None = None) -> dict[str, Any]:
    if base_config is None:
        try:
            base_config = load_stack_config(str(CONFIG_FILE))
        except Exception:
            base_config = None

    base_adx = 25.0
    base_sl = 1.5
    base_asian_or = 15
    orb_enabled = not isinstance(base_config, dict)
    mtf_symbol_baselines: list[tuple[str, float, float]] = []
    if isinstance(base_config, dict):
        for spec in (base_config.get("strategies", {}) or {}).get("strategies", []):
            if not isinstance(spec, dict):
                continue
            if spec.get("name") == "mtf_trend_scalper":
                params = spec.get("params", {})
                if isinstance(params, dict):
                    sym_params = params.get("symbol_params", {})
                    enabled_syms = [str(s).upper() for s in (params.get("enabled_symbols") or [])]
                    enabled_syms_set = set(enabled_syms)
                    found_adx = False
                    found_sl = False
                    if isinstance(sym_params, dict):
                        for sym_key, sym_cfg in sym_params.items():
                            if enabled_syms_set and str(sym_key).upper() not in enabled_syms_set:
                                continue
                            if isinstance(sym_cfg, dict):
                                if not found_adx and "min_adx" in sym_cfg:
                                    with contextlib.suppress(ValueError, TypeError):
                                        base_adx = float(sym_cfg["min_adx"])
                                        found_adx = True
                                if not found_sl and "sl_atr_mult" in sym_cfg:
                                    with contextlib.suppress(ValueError, TypeError):
                                        base_sl = float(sym_cfg["sl_atr_mult"])
                                        found_sl = True
                        for sym_key in enabled_syms:
                            if sym_key in CONTINUOUS_DATA and isinstance(sym_params.get(sym_key), dict):
                                sym_cfg = sym_params[sym_key]
                                try:
                                    sym_adx = float(sym_cfg.get("min_adx", params.get("min_adx", 25.0)))
                                    sym_sl = float(sym_cfg.get("sl_atr_mult", params.get("sl_atr_mult", 1.5)))
                                    mtf_symbol_baselines.append((sym_key, sym_adx, sym_sl))
                                except (ValueError, TypeError):
                                    continue
                    if not found_adx and "min_adx" in params:
                        with contextlib.suppress(ValueError, TypeError):
                            base_adx = float(params["min_adx"])
                    if not found_sl and "sl_atr_mult" in params:
                        with contextlib.suppress(ValueError, TypeError):
                            base_sl = float(params["sl_atr_mult"])
            elif spec.get("name") == "orb_vwap":
                orb_enabled = bool(spec.get("enabled", True))
                active_orb = extract_active_strategy_params(base_config).get("orb_vwap", {})
                if "asian_min_or_ticks" in active_orb:
                    with contextlib.suppress(ValueError, TypeError):
                        base_asian_or = int(active_orb["asian_min_or_ticks"])
                else:
                    params = spec.get("params", {})
                    if isinstance(params, dict) and "asian_min_or_ticks" in params:
                        with contextlib.suppress(ValueError, TypeError):
                            base_asian_or = int(params["asian_min_or_ticks"])

    if len(mtf_symbol_baselines) > 1:
        hypotheses: list[dict[str, Any]] = []
        for idx, (sym_key, sym_adx, sym_sl) in enumerate(mtf_symbol_baselines):
            adx_vals = (
                [round(sym_adx - 5.0, 1), round(sym_adx - 2.0, 1), round(sym_adx, 1), round(sym_adx + 3.0, 1)]
                if idx == 0
                else [round(sym_adx - 3.0, 1), round(sym_adx, 1), round(sym_adx + 2.0, 1)]
            )
            hypotheses.extend([
                {
                    "strategy": "mtf_trend_scalper",
                    "symbol": sym_key,
                    "parameter": "min_adx",
                    "test_values": adx_vals,
                    "rationale": f"Test {sym_key} ADX momentum threshold sensitivity across market volatility shifts.",
                },
                {
                    "strategy": "mtf_trend_scalper",
                    "symbol": sym_key,
                    "parameter": "sl_atr_mult",
                    "test_values": [
                        round(max(1.0, sym_sl - 0.2), 2),
                        round(sym_sl, 2),
                        round(sym_sl + 0.3, 2),
                    ],
                    "rationale": f"Calibrate {sym_key} stop-loss ATR breathing room.",
                },
            ])
    else:
        hypotheses = [
            {
                "strategy": "mtf_trend_scalper",
                "parameter": "min_adx",
                "test_values": [
                    round(base_adx - 5.0, 1),
                    round(base_adx - 2.0, 1),
                    round(base_adx, 1),
                    round(base_adx + 3.0, 1),
                ],
                "rationale": "Test ADX momentum threshold sensitivity across market volatility shifts.",
            },
            {
                "strategy": "mtf_trend_scalper",
                "parameter": "sl_atr_mult",
                "test_values": [
                    round(max(1.0, base_sl - 0.2), 2),
                    round(base_sl, 2),
                    round(base_sl + 0.3, 2),
                ],
                "rationale": "Calibrate stop-loss ATR breathing room.",
            },
        ]
    if orb_enabled:
        hypotheses.append(
            {
                "strategy": "orb_vwap",
                "parameter": "asian_min_or_ticks",
                "test_values": sorted({max(5, base_asian_or - 3), base_asian_or, min(40, base_asian_or + 5)}),
                "rationale": "Calibrate Asian session opening-range minimum tick width.",
            }
        )

    return {
        "analysis_summary": "Deterministic grid sweep around current production baseline.",
        "identified_flaws": ["Routine weekly parameter neighborhood calibration."],
        "hypotheses": hypotheses,
    }


def is_valid_candidate_param(strategy: str | None, param: str | None) -> bool:
    """True only if the strategy is known, the param is whitelisted, and the strategy source reads it."""
    if strategy not in TUNABLE_PARAMS or param not in TUNABLE_PARAMS[strategy]:
        return False
    src_file = REPO_ROOT / "src" / "strategies" / f"{strategy}.py"
    try:
        return f'"{param}"' in src_file.read_text(encoding="utf-8")
    except OSError:
        return False


_ORB_ASIAN_PARAM_MIRRORS: dict[str, str] = {
    "risk_reward": "asian_risk_reward",
    "min_or_ticks": "asian_min_or_ticks",
    "max_or_ticks": "asian_max_or_ticks",
    "stop_buffer_ticks": "asian_stop_buffer_ticks",
    "breakout_buffer_ticks": "asian_breakout_buffer_ticks",
    "fade_reclaim_ticks": "asian_fade_reclaim_ticks",
    "min_volume_ratio": "asian_min_volume_ratio",
}


_ORB_ASIAN_REVERSE_MIRRORS: dict[str, str] = {v: k for k, v in _ORB_ASIAN_PARAM_MIRRORS.items()}


def is_valid_param_value(strategy: str | None, param: str | None, value: Any) -> bool:
    """Checks whether a parameter value satisfies safety bounds."""
    if isinstance(value, bool):
        return False
    if not strategy or not param:
        return False

    if param == "allowed_entry_hours_et":
        if isinstance(value, list):
            if not value:
                return False
            return all(
                isinstance(h, int) and not isinstance(h, bool) and 0 <= h <= 23
                for h in value
            )
        if isinstance(value, (int, float)):
            return 0 <= value <= 23
        return False

    strat_bounds = PARAM_BOUNDS.get(strategy)
    if not strat_bounds:
        return False

    bounds = strat_bounds.get(param)
    if bounds is None:
        mirror = _ORB_ASIAN_PARAM_MIRRORS.get(param)
        if mirror:
            bounds = strat_bounds.get(mirror)
        else:
            reverse_mirror = _ORB_ASIAN_REVERSE_MIRRORS.get(param)
            if reverse_mirror:
                bounds = strat_bounds.get(reverse_mirror)

    if bounds is None:
        return False

    if not isinstance(value, (int, float)):
        return False

    min_val, max_val = bounds
    return min_val <= float(value) <= max_val


def apply_param_override(
    cfg: dict[str, Any],
    strategy: str,
    param: str,
    value: Any,
    symbol: str | None = None,
) -> bool:
    """Sets a strategy param in-place on the live config dict, scoping symbol_params to backtested targets."""
    from src.strategies.base import BaseStrategy

    target_override = BaseStrategy._base_symbol(str(symbol).upper()) if symbol else None
    applied = False
    for spec in (cfg.get("strategies", {}) or {}).get("strategies", []):
        if spec.get("name") == strategy:
            params_dict = spec.setdefault("params", {})
            mirrored_param = None
            if (
                strategy == "orb_vwap"
                and params_dict.get("asian_enabled")
                and not params_dict.get("opening_range_enabled", True)
            ):
                if param in _ORB_ASIAN_PARAM_MIRRORS:
                    mirrored_param = _ORB_ASIAN_PARAM_MIRRORS[param]
                elif param in _ORB_ASIAN_REVERSE_MIRRORS:
                    mirrored_param = _ORB_ASIAN_REVERSE_MIRRORS[param]
            sym_params = params_dict.get("symbol_params")
            enabled_raw = params_dict.get("enabled_symbols")
            enabled_bases = (
                {BaseStrategy._base_symbol(str(s).upper()) for s in enabled_raw}
                if isinstance(enabled_raw, list) and enabled_raw
                else None
            )
            continuous_roots = {k.upper() for k in CONTINUOUS_DATA}
            if target_override:
                scoped_syms: set[str] | None = {target_override}
            elif enabled_bases is not None and (enabled_bases & continuous_roots):
                # Never overwrite unbacktested symbols (e.g. MYM) when only MES/MCL are in CONTINUOUS_DATA.
                scoped_syms = enabled_bases & continuous_roots
            else:
                scoped_syms = enabled_bases

            has_unbacktested = bool(
                enabled_bases is not None and scoped_syms is not None and (enabled_bases - scoped_syms)
            )
            if target_override or has_unbacktested:
                if not isinstance(sym_params, dict):
                    sym_params = {}
                    params_dict["symbol_params"] = sym_params
                targets = sorted(scoped_syms) if scoped_syms else ([target_override] if target_override else [])
                for sym_key in targets:
                    sym_override = sym_params.setdefault(sym_key, {})
                    if isinstance(sym_override, dict):
                        sym_override[param] = value
                        if mirrored_param:
                            sym_override[mirrored_param] = value
                # Also update any contract-month aliases (e.g. MESZ6) already present in symbol_params
                if targets:
                    target_set = set(targets)
                    for sym_key, sym_override in sym_params.items():
                        sk_up = str(sym_key).upper()
                        if sk_up in target_set or BaseStrategy._base_symbol(sk_up) not in target_set:
                            continue
                        if isinstance(sym_override, dict):
                            sym_override[param] = value
                            if mirrored_param:
                                sym_override[mirrored_param] = value
            else:
                params_dict[param] = value
                if mirrored_param:
                    params_dict[mirrored_param] = value
                if isinstance(sym_params, dict):
                    for sym_key, sym_override in sym_params.items():
                        if scoped_syms is not None:
                            sk_up = str(sym_key).upper()
                            if sk_up not in scoped_syms and BaseStrategy._base_symbol(sk_up) not in scoped_syms:
                                continue
                        if isinstance(sym_override, dict):
                            has_param = param in sym_override
                            has_mirror = bool(mirrored_param and mirrored_param in sym_override)
                            if has_param or has_mirror:
                                sym_override[param] = value
                                if mirrored_param:
                                    sym_override[mirrored_param] = value
            applied = True
    return applied


def _run_single_symbol(sym: str, path: Path, strat_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Runs a backtest on a single symbol with telemetry disabled for maximum sweep speed."""
    if not path.exists():
        logger.warning(f"Continuous data missing for {sym}: {path}")
        return []
    df = pd.read_csv(path)
    bt = Backtester(sym, strategy_config=strat_cfg, telemetry_enabled=False)
    res = bt.run_dataframe(df, dataset_label=str(path))
    trades = []
    if res and "trades" in res:
        for t in res["trades"]:
            tc = dict(t)
            tc["symbol"] = sym
            trades.append(tc)
    return trades


def _extract_csv_last_timestamp(path: Path) -> datetime | None:
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size == 0:
                return None
            f.seek(max(0, size - 4096), os.SEEK_SET)
            lines = [ln for ln in f.read().decode("utf-8", errors="replace").strip().splitlines() if ln.strip()]
            if not lines:
                return None
            ts_str = lines[-1].split(",")[0].strip()
            parsed = pd.to_datetime(ts_str, utc=True, errors="coerce")
            if pd.isna(parsed):
                return None
            return parsed.to_pydatetime()
    except Exception as exc:
        logger.debug(f"Could not extract max timestamp from {path}: {exc}")
        return None


def get_continuous_data_status(
    reference_dt: datetime | None = None,
    max_stale_days: int = 3,
) -> dict[str, Any]:
    """Inspects CONTINUOUS_DATA CSVs and reports freshness per symbol."""
    ref = reference_dt or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    symbols: dict[str, Any] = {}
    max_age_days = 0.0
    missing_any = False

    for sym, raw_path in CONTINUOUS_DATA.items():
        path = Path(raw_path)
        last_dt = _extract_csv_last_timestamp(path)
        if last_dt is None:
            missing_any = True
            symbols[sym] = {"exists": path.exists(), "last_date": None, "age_days": None}
            continue
        age_days = round(max(0.0, (ref - last_dt).total_seconds() / 86400.0), 2)
        max_age_days = max(max_age_days, age_days)
        symbols[sym] = {
            "exists": True,
            "last_date": last_dt.isoformat(),
            "age_days": age_days,
        }

    is_stale = missing_any or (max_age_days > max_stale_days)
    return {
        "symbols": symbols,
        "max_age_days": max_age_days,
        "max_stale_days": max_stale_days,
        "is_stale": is_stale,
    }


def refresh_continuous_data_if_stale(
    max_stale_days: int = 3,
    *,
    allow_broker_backfill: bool = True,
) -> dict[str, Any]:
    """Best-effort refresh of continuous 1m CSVs before Stage 3 backtest sweeps."""
    status = get_continuous_data_status(max_stale_days=max_stale_days)
    if not status["is_stale"]:
        status["refreshed"] = False
        return status

    logger.warning(
        f"Continuous backtest data is stale (max_age_days={status['max_age_days']} > {max_stale_days}); "
        "attempting refresh before Stage 3..."
    )
    refreshed_any = False
    if allow_broker_backfill and os.getenv("PROJECTX_API_KEY") and (os.getenv("TOPSTEPX_USERNAME") or os.getenv("PROJECTX_USERNAME")):
        try:
            from scripts.backfill_bars import fetch as fetch_bars
            from src.api.projectx_client import ProjectXClient

            client = ProjectXClient()
            if client.login():
                end_dt = datetime.now(timezone.utc).replace(second=0, microsecond=0)
                backfill_dir = REPO_ROOT / "data" / "backfill"
                backfill_dir.mkdir(parents=True, exist_ok=True)
                refresh_targets = list(status["symbols"].items())
                if "MYM" not in status["symbols"]:
                    mym_last = _extract_csv_last_timestamp(REPO_ROOT / "data" / "continuous" / "MYM_1m.csv")
                    refresh_targets.append(("MYM", {"last_date": mym_last.isoformat() if mym_last else None}))
                for sym, info in refresh_targets:
                    resolved_sym = client.resolve_symbol(sym)
                    meta = client.get_contract_meta(sym) or (client.get_contract_meta(resolved_sym) if resolved_sym else None)
                    cid = meta.get("id") if isinstance(meta, dict) else None
                    if not cid:
                        logger.warning(f"Could not resolve active contractId for {sym}; skipping broker bar backfill.")
                        continue
                    last_iso = info.get("last_date")
                    if last_iso:
                        start_dt = pd.to_datetime(last_iso, utc=True).to_pydatetime() - timedelta(days=2)
                    elif sym == "MYM":
                        start_dt = end_dt - timedelta(days=60)
                    else:
                        start_dt = end_dt - timedelta(days=120)

                    # During rollover windows, refresh BOTH the active contract AND at most the adjacent recent contract
                    # so volume-based stitching does not jump early, while isolating failures on expired contracts.
                    from scripts.build_continuous_bars import ROOTS as _CONT_ROOTS, _atomic_write_text, contract_rank

                    cids_to_refresh = [cid]
                    prod_code = (_CONT_ROOTS.get(sym, (sym.lower(), sym))[1])
                    existing_cids = sorted(
                        (p.stem for p in backfill_dir.glob(f"CON.F.US.{prod_code}.*.csv") if p.stem != cid),
                        key=contract_rank,
                        reverse=True,
                    )
                    for existing_cid in existing_cids[:1]:
                        if existing_cid not in cids_to_refresh:
                            cids_to_refresh.append(existing_cid)

                    for refresh_cid in cids_to_refresh:
                        try:
                            df_new = fetch_bars(client, refresh_cid, start_dt, end_dt)
                        except Exception as cid_exc:
                            logger.warning(f"Broker bar backfill failed for {sym} ({refresh_cid}): {cid_exc}")
                            continue
                        logger.info(f"Broker bar backfill for {sym} ({refresh_cid}): fetched {len(df_new)} rows.")
                        if not df_new.empty:
                            out_csv = backfill_dir / f"{refresh_cid}.csv"
                            if out_csv.exists():
                                existing = pd.read_csv(out_csv)
                                existing["timestamp"] = pd.to_datetime(existing["timestamp"], format="mixed", utc=True)
                                df_new = (
                                    pd.concat([existing, df_new])
                                    .drop_duplicates("timestamp", keep="last")
                                    .sort_values("timestamp")
                                    .reset_index(drop=True)
                                )
                            _atomic_write_text(out_csv, df_new.to_csv(index=False))
                            refreshed_any = True
        except Exception as exc:
            logger.warning(f"Continuous data broker backfill skipped/failed (non-fatal): {exc}")

    try:
        from scripts.build_continuous_bars import main as build_continuous_main

        build_continuous_main()
        refreshed_any = True
    except Exception as exc:
        logger.warning(f"Continuous bar rebuild skipped/failed (non-fatal): {exc}")

    updated = get_continuous_data_status(max_stale_days=max_stale_days)
    updated["refreshed"] = refreshed_any
    if updated["is_stale"]:
        updated["warning"] = (
            f"Continuous data remains {updated['max_age_days']}d old after refresh attempt; "
            "backtest metrics may lag recent live trades."
        )
        logger.warning(updated["warning"])
    return updated


def _get_dataset_cutoff_date(holdout_days: int) -> str | None:
    """Inspects CONTINUOUS_DATA and returns (max_date - timedelta(days=holdout_days)).strftime('%Y-%m-%d')."""
    max_dt: datetime | None = None
    for raw_path in CONTINUOUS_DATA.values():
        path = Path(raw_path)
        dt = _extract_csv_last_timestamp(path)
        if dt is not None and (max_dt is None or dt > max_dt):
            max_dt = dt
    if max_dt is None:
        return None
    return (max_dt - timedelta(days=holdout_days)).strftime("%Y-%m-%d")


def _parse_trade_ts(raw_ts: Any) -> pd.Timestamp | None:
    if raw_ts is None or raw_ts == "":
        return None
    ts = pd.to_datetime(raw_ts, utc=True, errors="coerce")
    return None if pd.isna(ts) else ts


def _apply_shared_portfolio_risk(
    trades: list[dict[str, Any]],
    config_dict: dict[str, Any],
) -> list[dict[str, Any]]:
    """Enforce account-wide daily_loss_halt and daily_profit_target across combined symbols."""
    routing = (config_dict or {}).get("routing") or {}
    raw_halt = routing.get("daily_loss_halt")
    raw_target = routing.get("daily_profit_target")
    daily_loss_halt = float(raw_halt) if raw_halt not in (None, "") and float(raw_halt) > 0 else None
    daily_profit_target = float(raw_target) if raw_target not in (None, "") and float(raw_target) > 0 else None
    if daily_loss_halt is None and daily_profit_target is None:
        return list(trades)

    enriched = []
    for idx, trade in enumerate(trades):
        t_open = _parse_trade_ts(trade.get("time_open") or trade.get("time_close"))
        t_close = _parse_trade_ts(trade.get("time_close") or trade.get("time_open"))
        if t_open is not None and t_close is not None and t_close < t_open:
            t_close = t_open
        enriched.append((t_open, t_close, idx, trade))

    enriched.sort(
        key=lambda item: (
            item[0].value if item[0] is not None else -1,
            item[1].value if item[1] is not None else -1,
            item[2],
        )
    )

    accepted: list[dict[str, Any]] = []
    # Track closed trades per Globex session as (close_ts, pnl)
    session_closed: dict[str, list[tuple[pd.Timestamp, float]]] = {}

    for t_open, t_close, _idx, trade in enriched:
        if t_open is None:
            accepted.append(trade)
            continue
        session_key = Backtester._session_key(t_open) or t_open.strftime("%Y-%m-%d")
        realized_so_far = sum(
            pnl
            for close_ts, pnl in session_closed.get(session_key, ())
            if close_ts <= t_open
        )
        if daily_loss_halt is not None and realized_so_far <= -daily_loss_halt:
            continue
        if daily_profit_target is not None and realized_so_far >= daily_profit_target:
            continue

        accepted.append(trade)
        close_ref = t_close or t_open
        close_session = Backtester._session_key(close_ref) or session_key
        session_closed.setdefault(close_session, []).append(
            (close_ref, float(trade.get("pnl", 0.0) or 0.0))
        )

    return accepted


def _compute_portfolio_max_drawdown(trades: list[dict[str, Any]]) -> float:
    """Compute portfolio max drawdown accounting for concurrent overlapping open MAE across symbols."""
    if not trades:
        return 0.0

    timeline: list[tuple[int, int, int]] = []
    parsed_trades: list[tuple[float, float]] = []
    has_timestamps = True

    for idx, t in enumerate(trades):
        t_open = _parse_trade_ts(t.get("time_open") or t.get("time_close"))
        t_close = _parse_trade_ts(t.get("time_close") or t.get("time_open"))
        if t_open is None or t_close is None:
            has_timestamps = False
            break
        if t_close < t_open:
            t_close = t_open
        mae_dollars = max(0.0, float(t.get("mae_dollars", 0.0) or 0.0))
        pnl = float(t.get("pnl", 0.0) or 0.0)
        parsed_trades.append((mae_dollars, pnl))
        timeline.append((t_open.value, 0, idx))
        timeline.append((t_close.value, 1, idx))

    if not has_timestamps:
        cum_pnl = 0.0
        peak_pnl = 0.0
        max_dd = 0.0
        for t in trades:
            mae_d = max(0.0, float(t.get("mae_dollars", 0.0) or 0.0))
            max_dd = max(max_dd, peak_pnl - (cum_pnl - mae_d))
            cum_pnl += float(t.get("pnl", 0.0) or 0.0)
            peak_pnl = max(peak_pnl, cum_pnl)
            max_dd = max(max_dd, peak_pnl - cum_pnl)
        return max_dd

    timeline.sort(key=lambda ev: (ev[0], ev[1], ev[2]))
    active_open: dict[int, float] = {}
    cum_pnl = 0.0
    peak_pnl = 0.0
    max_dd = 0.0

    for _ts_ns, kind, idx in timeline:
        mae_d, pnl = parsed_trades[idx]
        if kind == 0:
            active_open[idx] = mae_d
            concurrent_mae = sum(active_open.values())
            max_dd = max(max_dd, peak_pnl - (cum_pnl - concurrent_mae))
        else:
            concurrent_mae = sum(active_open.values())
            max_dd = max(max_dd, peak_pnl - (cum_pnl - concurrent_mae))
            active_open.pop(idx, None)
            cum_pnl += pnl
            peak_pnl = max(peak_pnl, cum_pnl)
            max_dd = max(max_dd, peak_pnl - cum_pnl)

    return max_dd


def evaluate_backtest_candidate(
    config_dict: dict[str, Any], holdout_days: int = 21
) -> dict[str, Any]:
    """Runs portfolio backtest concurrently across continuous MES and MCL bars with shared risk & holdout slicing."""
    strat_cfg = get_strategy_config(config_dict)
    raw_portfolio_trades = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(CONTINUOUS_DATA))) as executor:
        futures = [
            executor.submit(_run_single_symbol, sym, path, strat_cfg)
            for sym, path in CONTINUOUS_DATA.items()
        ]
        for f in concurrent.futures.as_completed(futures):
            raw_portfolio_trades.extend(f.result())

    portfolio_trades = _apply_shared_portfolio_risk(raw_portfolio_trades, config_dict)

    if not portfolio_trades:
        return {
            "total_trades": 0,
            "win_rate": 0.0,
            "total_pnl": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
            "in_sample_trades": 0,
            "in_sample_pnl": 0.0,
            "in_sample_pf": 0.0,
            "in_sample_max_drawdown": 0.0,
            "holdout_pnl": 0.0,
            "holdout_pf": 0.0,
            "holdout_trades": 0,
            "holdout_win_rate": 0.0,
        }

    portfolio_trades.sort(key=lambda x: str(x.get("time_close") or x.get("time_open") or ""))
    total_trades = len(portfolio_trades)
    wins = [t for t in portfolio_trades if t.get("pnl", 0) > 0]
    losses = [t for t in portfolio_trades if t.get("pnl", 0) < 0]
    win_rate = len(wins) / total_trades if total_trades else 0.0
    total_pnl = sum(t.get("pnl", 0) for t in portfolio_trades)
    gross_win = sum(t.get("pnl", 0) for t in wins)
    gross_loss = abs(sum(t.get("pnl", 0) for t in losses))
    pf = min(999.0, gross_win / gross_loss) if gross_loss > 0 else (999.0 if gross_win > 0 else 0.0)
    max_drawdown = _compute_portfolio_max_drawdown(portfolio_trades)

    all_dates = sorted({str(t.get("time_open", ""))[:10] for t in portfolio_trades if t.get("time_open")})
    cutoff_date = _get_dataset_cutoff_date(holdout_days)
    if cutoff_date is None and all_dates:
        cutoff_date = (datetime.fromisoformat(all_dates[-1]) - timedelta(days=holdout_days)).strftime("%Y-%m-%d")

    if cutoff_date is not None:
        holdout = [t for t in portfolio_trades if str(t.get("time_open", ""))[:10] >= cutoff_date]
        insample = [t for t in portfolio_trades if str(t.get("time_open", ""))[:10] < cutoff_date]
    else:
        holdout = []
        insample = portfolio_trades

    insample_pnl = sum(float(t.get("pnl", 0.0) or 0.0) for t in insample)
    is_wins = sum(float(t.get("pnl", 0.0) or 0.0) for t in insample if float(t.get("pnl", 0.0) or 0.0) > 0)
    is_losses = abs(sum(float(t.get("pnl", 0.0) or 0.0) for t in insample if float(t.get("pnl", 0.0) or 0.0) < 0))
    insample_pf = min(999.0, is_wins / is_losses) if is_losses > 0 else (999.0 if is_wins > 0 else 0.0)
    insample_mdd = _compute_portfolio_max_drawdown(insample)

    if holdout:
        holdout_pnl = sum(float(t.get("pnl", 0.0) or 0.0) for t in holdout)
        holdout_wr = sum(1 for t in holdout if float(t.get("pnl", 0.0) or 0.0) > 0) / len(holdout)
        ho_wins = sum(float(t.get("pnl", 0.0) or 0.0) for t in holdout if float(t.get("pnl", 0.0) or 0.0) > 0)
        ho_losses = abs(sum(float(t.get("pnl", 0.0) or 0.0) for t in holdout if float(t.get("pnl", 0.0) or 0.0) < 0))
        holdout_pf = min(999.0, ho_wins / ho_losses) if ho_losses > 0 else (999.0 if ho_wins > 0 else 0.0)
    else:
        holdout_pnl = 0.0
        holdout_wr = 0.0
        holdout_pf = 0.0
        holdout = []

    return {
        "total_trades": total_trades,
        "win_rate": round(win_rate, 4),
        "total_pnl": round(total_pnl, 2),
        "profit_factor": round(pf, 3),
        "max_drawdown": round(max_drawdown, 2),
        "in_sample_trades": len(insample),
        "in_sample_pnl": round(insample_pnl, 2),
        "in_sample_pf": round(insample_pf, 3),
        "in_sample_max_drawdown": round(insample_mdd, 2),
        "holdout_pnl": round(holdout_pnl, 2),
        "holdout_pf": round(holdout_pf, 3),
        "holdout_trades": len(holdout),
        "holdout_win_rate": round(holdout_wr, 4),
    }


class _QuotedTimeSafeDumper(yaml.SafeDumper):
    """Ensure HH:MM / HH:MM:SS strings remain quoted so YAML 1.1 never parses them as sexagesimal ints."""


def _repr_time_str(dumper: yaml.SafeDumper, data: str):
    if re.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?", data):
        return dumper.represent_scalar("tag:yaml.org,2002:str", data, style='"')
    return dumper.represent_scalar("tag:yaml.org,2002:str", data)


_QuotedTimeSafeDumper.add_representer(str, _repr_time_str)


def stage_atomic_config_update(
    new_config: dict[str, Any], candidate_summary: str, dry_run: bool = False
) -> bool:
    """Backs up existing config and performs an atomic replace."""
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_file = BACKUP_DIR / f"trading_stack_pre_opt_{ts}.yaml"

    if dry_run:
        logger.info(f"[DRY-RUN] Would backup {CONFIG_FILE} to {backup_file}")
        logger.info(f"[DRY-RUN] Config promotion details:\n{candidate_summary}")
        return True

    # Pre-promotion active position check (CRO & Architect safety gate — fail closed on corrupt status)
    if BOT_STATUS_FILE.exists():
        try:
            bot_status = json.loads(BOT_STATUS_FILE.read_text(encoding="utf-8"))
            if not isinstance(bot_status, dict):
                logger.error("Aborting live config promotion: bot_status.json has invalid JSON structure.")
                return False
            active_pos = bot_status.get("active_positions") or {}
            if isinstance(active_pos, dict) and any(active_pos.values()):
                logger.error("Aborting live config promotion: open positions detected in bot_status.json!")
                return False
        except Exception as e:
            logger.error(f"Aborting live config promotion: failed to parse {BOT_STATUS_FILE}: {e}")
            return False

    # 1. Create Backup
    shutil.copy2(CONFIG_FILE, backup_file)
    logger.info(f"Created configuration backup at: {backup_file}")

    # 2. Write and validate temporary file
    tmp_file = CONFIG_FILE.with_suffix(".tmp")
    try:
        with open(tmp_file, "w", encoding="utf-8") as f:
            yaml.dump(new_config, f, Dumper=_QuotedTimeSafeDumper, sort_keys=False)
    except Exception as e:
        logger.error(f"Failed to write temporary config file: {e}")
        return False

    try:
        with open(tmp_file, encoding="utf-8") as f:
            yaml.safe_load(f)
    except Exception as e:
        logger.error(f"Validation failed on staged config: {e}. Aborting swap.")
        if tmp_file.exists():
            tmp_file.unlink()
        return False

    # 3. Atomic Replacement
    os.replace(tmp_file, CONFIG_FILE)
    logger.info(f"Successfully promoted and atomically replaced {CONFIG_FILE}!")
    return True


def generate_optimization_report(
    state: dict[str, Any],
    base_metrics: dict[str, Any],
    winner: dict[str, Any] | None,
    redteam_audit: dict[str, Any] | None,
    codestral_cert: dict[str, Any] | None,
    dry_run: bool = False,
) -> Path:
    """Generates a complete markdown audit trail of the optimization run."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report_file = REPORTS_DIR / f"saturday_optimizer_run_{ts}.md"

    status_str = "DRY-RUN (RECOMMEND-ONLY)" if dry_run else ("PROMOTED" if winner else "HELD BASELINE")
    promo_mode = "RECOMMEND-ONLY (DRY-RUN)" if dry_run else "LIVE"
    diag_model = state.get("model_diagnose") or DEFAULT_MODELS["diagnose"]
    llm_status = state.get("llm_status") or "unknown"
    data_status = state.get("continuous_data_status") or {}
    if data_status:
        fresh_str = (
            f"stale (max_age={data_status.get('max_age_days')}d)"
            if data_status.get("is_stale")
            else f"fresh (max_age={data_status.get('max_age_days')}d)"
        )
    else:
        fresh_str = "unknown"

    redteam_label = (redteam_audit or {}).get("audit_mode") or "Deterministic Python Guardrails"
    cert_label = (codestral_cert or {}).get("audit_mode") or "Deterministic AST + Runtime"

    md = [
        "# Saturday Autonomous Optimization Report",
        "",
        f"- **Run ID:** `{state.get('run_id')}`",
        f"- **Execution Timestamp (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Status:** **{status_str}**",
        f"- **Promotion Mode:** `{promo_mode}`",
        f"- **Model:** `{diag_model}` (LLM status: `{llm_status}`)",
        f"- **Data Freshness:** {fresh_str}",
        f"- **Extracted Trade Count:** {state.get('extracted_trades_count', 0)}",
        "",
        "---",
        "",
        f"## Stage 1: Diagnosis & Hypothesis Generation ({diag_model})",
        "",
        f"**Analysis Summary:** {state.get('analysis_summary', 'N/A')}",
        "",
        "**Identified Flaws:**",
    ]
    for flaw in state.get("identified_flaws", []):
        md.append(f"- {flaw}")

    md.extend([
        "",
        "---",
        "",
        f"## Stage 2: Combine Risk & Bounds Audit ({redteam_label})",
        "",
        f"**Audit Summary:** {(redteam_audit or {}).get('redteam_summary', 'N/A')}",
        "",
        f"**Approved Hypotheses ({len((redteam_audit or {}).get('approved_hypotheses', []))}):**",
    ])
    for app in (redteam_audit or {}).get("approved_hypotheses", []):
        md.append(f"- `{app.get('strategy')}.{app.get('parameter')}` values={app.get('test_values')} ({app.get('rationale')})")

    if (redteam_audit or {}).get("rejected_hypotheses"):
        md.append("\n**Rejected Hypotheses:**")
        for rej in (redteam_audit or {}).get("rejected_hypotheses", []):
            md.append(f"- ❌ `{rej.get('strategy')}.{rej.get('parameter')}`: {rej.get('rejection_reason')}")

    md.extend([
        "",
        "---",
        "",
        "## Stage 3: Backtest Performance Sweep (CPU Multicore)",
        "",
        "| Candidate | Trades | Win Rate | Total PnL | PF | Holdout PnL | Holdout WR | Max DD |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        f"| **BASELINE** | {base_metrics.get('total_trades')} | {base_metrics.get('win_rate', 0)*100:.1f}% | ${base_metrics.get('total_pnl', 0):+8.2f} | {base_metrics.get('profit_factor', 0):.2f} | ${base_metrics.get('holdout_pnl', 0):+7.2f} | {base_metrics.get('holdout_win_rate', 0)*100:.1f}% | ${base_metrics.get('max_drawdown', 0):.2f} |",
    ])

    for cand in state.get("evaluation_results", []):
        marker = "🏆 **WINNER** " if winner and cand.get("candidate_id") == winner.get("candidate_id") else ""
        md.append(
            f"| {marker}`{cand.get('candidate_id')}` | {cand.get('total_trades')} | {cand.get('win_rate', 0)*100:.1f}% | "
            f"${cand.get('total_pnl', 0):+8.2f} | {cand.get('profit_factor', 0):.2f} | "
            f"${cand.get('holdout_pnl', 0):+7.2f} | {cand.get('holdout_win_rate', 0)*100:.1f}% | ${cand.get('max_drawdown', 0):.2f} |"
        )

    cert_val = (codestral_cert or {}).get("value")
    if cert_val is None and winner:
        cert_val = winner.get("value")
    cert_val_str = "N/A" if cert_val is None else cert_val

    md.extend([
        "",
        "---",
        "",
        f"## Stage 4: Strategy Contract Certification ({cert_label})",
        "",
        f"- **Certified:** `{(codestral_cert or {}).get('certified', 'N/A')}`",
        f"- **Target:** `{(codestral_cert or {}).get('strategy', 'N/A')}.{(codestral_cert or {}).get('parameter', 'N/A')} = {cert_val_str}`",
        f"- **Reason:** {(codestral_cert or {}).get('reason', 'N/A')}",
        f"- **Code Signature Verified:** `{(codestral_cert or {}).get('code_signature_verified', 'N/A')}`",
        "",
        "---",
        "",
        "## Stage 5: Promotion & Deployment",
        "",
    ])

    if winner:
        if dry_run:
            md.append(f"📝 Recommended candidate `{winner.get('candidate_id')}` (dry-run; `config/trading_stack.yaml` unchanged).")
        else:
            md.append(f"✅ Promoted candidate `{winner.get('candidate_id')}` to `config/trading_stack.yaml`.")
    else:
        md.append("ℹ️ Baseline retained. No candidate surpassed the holdout profit factor and drawdown constraints.")

    report_file.write_text("\n".join(md), encoding="utf-8")
    logger.info(f"Generated optimization report at: {report_file}")
    return report_file


def run_optimizer(
    dry_run: bool = False,
    force_offline: bool = False,
    model: str | None = None,
    model_diagnose: str = DEFAULT_MODELS["diagnose"],
    model_redteam: str = DEFAULT_MODELS["redteam"],
    model_certify: str = DEFAULT_MODELS["certify"],
    history_days: int = 30,
    max_candidates: int = 9,
    skip_data_refresh: bool = False,
    min_trades_for_llm: int = MIN_TRADES_FOR_LLM_DIAGNOSIS,
    reset_state: bool = False,
):
    if model:
        model_diagnose = model

    try:
        LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOCK_FILE, "w", encoding="utf-8") as lock_fh:
            try:
                fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                logger.warning("Another Saturday Autonomous Optimizer instance is already running (lock held). Exiting.")
                return 2

            try:
                if reset_state and STATE_FILE.exists():
                    STATE_FILE.unlink()
                    logger.info("Reset optimizer state file.")
                _run_optimizer_locked(
                    dry_run=dry_run,
                    force_offline=force_offline,
                    model_diagnose=model_diagnose,
                    model_redteam=model_redteam,
                    model_certify=model_certify,
                    history_days=history_days,
                    max_candidates=max_candidates,
                    skip_data_refresh=skip_data_refresh,
                    min_trades_for_llm=min_trades_for_llm,
                )
            finally:
                try:
                    fcntl.flock(lock_fh, fcntl.LOCK_UN)
                except OSError as unlock_err:
                    logger.debug(f"Could not unlock {LOCK_FILE}: {unlock_err}")
    except OSError as lock_err:
        logger.error(f"Could not open lockfile {LOCK_FILE}: {lock_err}")


def _run_optimizer_locked(
    dry_run: bool,
    force_offline: bool,
    model_diagnose: str,
    model_redteam: str,
    model_certify: str,
    history_days: int,
    max_candidates: int,
    skip_data_refresh: bool = False,
    min_trades_for_llm: int = MIN_TRADES_FOR_LLM_DIAGNOSIS,
):
    logger.info("=" * 80)
    logger.info("SATURDAY AUTONOMOUS OPTIMIZER INITIATING")
    logger.info(f"Pipeline: Diagnose={model_diagnose} | RiskAudit={model_redteam} | Certify={model_certify}")
    logger.info("=" * 80)

    # Safety Guard: Check Market Hours
    if not is_market_closed() and not force_offline:
        logger.warning(
            "MARKET IS CURRENTLY OPEN or within active trading hours! "
            "Forcing --dry-run mode to prevent live configuration modification."
        )
        dry_run = True

    mgr = StateManager(STATE_FILE)
    if mgr.state.get("phase") == "COMPLETED":
        logger.info("Optimizer run %s already COMPLETED; use --reset-state to re-run.", mgr.state.get("run_id"))
        return

    base_config = load_stack_config(str(CONFIG_FILE))
    mgr.state["dry_run"] = dry_run
    mgr.state["model_diagnose"] = model_diagnose
    mgr.state["baseline_params"] = extract_active_strategy_params(base_config)
    mgr.save()
    try:
        return _execute_optimizer_stages(
            mgr=mgr,
            base_config=base_config,
            dry_run=dry_run,
            force_offline=force_offline,
            model_diagnose=model_diagnose,
            model_redteam=model_redteam,
            model_certify=model_certify,
            history_days=history_days,
            max_candidates=max_candidates,
            skip_data_refresh=skip_data_refresh,
            min_trades_for_llm=min_trades_for_llm,
        )
    except Exception as exc:
        logger.exception("Saturday Autonomous Optimizer failed: %s", exc)
        mgr.state["phase"] = "FAILED"
        mgr.state["error"] = str(exc)
        mgr.save()
        raise


def _execute_optimizer_stages(
    *,
    mgr: StateManager,
    base_config: dict[str, Any],
    dry_run: bool,
    force_offline: bool,
    model_diagnose: str,
    model_redteam: str,
    model_certify: str,
    history_days: int,
    max_candidates: int,
    skip_data_refresh: bool = False,
    min_trades_for_llm: int = MIN_TRADES_FOR_LLM_DIAGNOSIS,
):

    # Phase 1: Ingestion
    if mgr.state["phase"] in ("INITIAL", "INGESTION"):
        logger.info(f"Extracting recent trades from past {history_days} days...")
        trades = extract_recent_trades(SWARM_DB, days=history_days)
        mgr.state["extracted_trades_count"] = len(trades)
        mgr.update_phase("DIAGNOSTIC_AUDIT")
    else:
        trades = extract_recent_trades(SWARM_DB, days=history_days)

    # Phase 2: Stage 1 Diagnostic Audit via Qwen3.8-27B
    if mgr.state["phase"] in ("DIAGNOSTIC_AUDIT", "STAGE1_DIAGNOSE"):
        losses = [t for t in trades if (t.get("pnl") or 0) <= 0]
        if len(trades) < min_trades_for_llm or len(losses) == 0:
            logger.info(
                f"Skipping LLM diagnosis: {len(trades)} trades ({len(losses)} losses) in last {history_days}d "
                f"(minimum {min_trades_for_llm} trades with >=1 loss required)."
            )
            diag = get_fallback_hypotheses(base_config=base_config)
            diag["analysis_summary"] = (
                f"Only {len(trades)} recent trades ({len(losses)} losses) in last {history_days}d "
                f"(min {min_trades_for_llm}); ran baseline neighborhood verification without LLM diagnosis."
            )
            diag["llm_status"] = "insufficient_trades"
        else:
            logger.info(f"Running Stage 1 LLM diagnostic on {len(trades)} trades with model {model_diagnose}...")
            diag = query_llm_hypotheses(trades, model=model_diagnose, base_config=base_config)
        mgr.state["hypotheses"] = diag.get("hypotheses", [])
        mgr.state["identified_flaws"] = diag.get("identified_flaws", [])
        mgr.state["analysis_summary"] = diag.get("analysis_summary", "")
        mgr.state["llm_status"] = diag.get("llm_status", "unknown")
        mgr.update_phase("REDTEAM_AUDIT")

    # Phase 3: Stage 2 Combine Risk & Bounds Audit
    if mgr.state["phase"] in ("REDTEAM_AUDIT", "STAGE2_REDTEAM"):
        logger.info(f"Running Stage 2 Combine Risk Audit ({model_redteam})...")
        approved_hypo, redteam_audit = stage_llama_redteam(
            mgr.state.get("hypotheses", []),
            model=model_redteam,
            base_config=base_config,
        )
        mgr.state["hypotheses"] = approved_hypo
        mgr.state["redteam_audit"] = redteam_audit
        mgr.update_phase("BASELINE_EVALUATION")

    # Phase 4: Baseline Evaluation
    if mgr.state["phase"] == "BASELINE_EVALUATION":
        if not skip_data_refresh:
            mgr.state["continuous_data_status"] = refresh_continuous_data_if_stale()
        else:
            mgr.state["continuous_data_status"] = get_continuous_data_status()
        mgr.save()
        logger.info("Evaluating baseline production metrics...")
        base_metrics = evaluate_backtest_candidate(base_config)
        mgr.state["baseline_metrics"] = base_metrics
        logger.info(
            f"BASELINE: Total PnL=${base_metrics['total_pnl']:+8.2f} | "
            f"PF={base_metrics['profit_factor']:.2f} | "
            f"Holdout PnL=${base_metrics['holdout_pnl']:+7.2f} | "
            f"Trades={base_metrics['total_trades']}"
        )
        mgr.update_phase("HYPOTHESIS_TESTING")

    # Phase 5: Stage 3 Multicore Backtesting Sweep (CPU)
    base_metrics = mgr.state["baseline_metrics"]
    eval_results = mgr.state.get("evaluation_results", [])

    if mgr.state["phase"] in ("HYPOTHESIS_TESTING", "STAGE3_BACKTEST"):
        logger.info(f"Testing candidate parameter hypotheses (max {max_candidates} effective candidates)...")
        tested_count = sum(1 for r in eval_results if not r.get("no_effect"))
        total_attempts = len(eval_results)
        max_attempts = max(max_candidates * 3, 18)
        for hypo in mgr.state.get("hypotheses", []):
            if tested_count >= max_candidates or total_attempts >= max_attempts:
                logger.info(
                    f"Reached candidate evaluation limit (effective={tested_count}/{max_candidates}, "
                    f"attempts={total_attempts}/{max_attempts}). Proceeding to validation."
                )
                break

            strat_name = hypo.get("strategy")
            param_name = hypo.get("parameter")
            test_values = hypo.get("test_values", [])

            if not is_valid_candidate_param(strat_name, param_name):
                logger.warning(f"Rejecting hypothesis {strat_name}.{param_name}: not a real tunable parameter.")
                continue

            for val in test_values:
                if tested_count >= max_candidates or total_attempts >= max_attempts:
                    break

                if param_name == "allowed_entry_hours_et":
                    if isinstance(val, (int, float)):
                        val = [int(val)]
                    elif not isinstance(val, list):
                        continue

                if not is_valid_param_value(strat_name, param_name, val):
                    logger.warning(
                        f"Rejecting candidate value {strat_name}.{param_name}={val}: outside safety bounds."
                    )
                    continue

                hypo_sym = hypo.get("symbol")
                candidate_id = f"{strat_name}:{hypo_sym}.{param_name}={val}" if hypo_sym else f"{strat_name}.{param_name}={val}"
                if any(r.get("candidate_id") == candidate_id for r in eval_results):
                    continue

                logger.info(f"Testing Candidate ({tested_count + 1}/{max_candidates}): {candidate_id}...")
                test_cfg = copy.deepcopy(base_config)
                if not apply_param_override(test_cfg, strat_name, param_name, val, symbol=hypo_sym):
                    logger.warning(f"Could not apply {candidate_id}: strategy not found in config.")
                    continue

                cand_metrics = evaluate_backtest_candidate(test_cfg)
                gc.collect()
                if all(cand_metrics.get(k) == base_metrics.get(k) for k in ("total_trades", "total_pnl", "profit_factor", "max_drawdown")):
                    logger.warning(f"Candidate {candidate_id} produced results identical to baseline (no effect).")
                    cand_metrics["no_effect"] = True
                else:
                    tested_count += 1
                total_attempts += 1
                cand_metrics["candidate_id"] = candidate_id
                cand_metrics["strategy"] = strat_name
                cand_metrics["parameter"] = param_name
                cand_metrics["value"] = val
                if hypo_sym:
                    cand_metrics["symbol"] = hypo_sym
                cand_metrics["rationale"] = hypo.get("rationale")
                eval_results.append(cand_metrics)
                mgr.state["evaluation_results"] = eval_results
                mgr.save()

                logger.info(
                    f"  -> PF={cand_metrics['profit_factor']:.2f} | "
                    f"Total PnL=${cand_metrics['total_pnl']:+8.2f} | "
                    f"Holdout PnL=${cand_metrics['holdout_pnl']:+7.2f} | "
                    f"Trades={cand_metrics['total_trades']}"
                )

        mgr.update_phase("VALIDATION_GATE")

    # Phase 6: Validation Gate & Selection
    # Strictly separate In-Sample ranking from Out-of-Sample (21-day holdout) confirmation
    # to eliminate holdout snooping / data leakage and prevent parameter ratcheting.
    if mgr.state["phase"] == "VALIDATION_GATE":
        logger.info("Evaluating candidates against strict in-sample ranking + holdout confirmation gates...")
        best_in_sample = None
        base_is_pf = base_metrics.get("in_sample_pf", base_metrics.get("profit_factor", 1.25))
        base_is_pnl = base_metrics.get("in_sample_pnl", base_metrics.get("total_pnl", 0.0))
        base_is_mdd = base_metrics.get("in_sample_max_drawdown", base_metrics.get("max_drawdown", 1000.0))
        base_holdout = base_metrics.get("holdout_pnl", 0.0)
        base_is_trades = int(base_metrics.get("in_sample_trades", base_metrics.get("total_trades", 0)) or 0)
        base_holdout_trades = int(base_metrics.get("holdout_trades", 0) or 0)

        min_required_is_trades = (
            min(base_is_trades, max(min(15, base_is_trades), int(math.ceil(base_is_trades * MIN_IS_TRADE_RETENTION_RATIO))))
            if base_is_trades > 0
            else 40
        )
        min_required_holdout_trades = (
            min(base_holdout_trades, max(min(6, base_holdout_trades), int(math.ceil(base_holdout_trades * 0.75))))
            if base_holdout_trades > 0
            else MIN_HOLDOUT_TRADES
        )
        min_required_is_pf = max(1.25, base_is_pf * MIN_IS_PF_IMPROVEMENT_RATIO)
        logger.info(
            f"Validation gate thresholds: IS_PF>={min_required_is_pf:.3f} (base {base_is_pf:.3f}), "
            f"IS_trades>={min_required_is_trades} (base {base_is_trades}), "
            f"HO_trades>={min_required_holdout_trades} (base {base_holdout_trades})"
        )
        if eval_results:
            no_effect_rate = sum(1 for r in eval_results if r.get("no_effect")) / len(eval_results)
            if no_effect_rate > 0.5:
                logger.warning(f"High no_effect rate ({no_effect_rate:.1%}) in candidate sweep — review parameter mappings.")

        max_allowed_is_mdd = max(base_is_mdd * 1.15, 600.0)
        for cand in eval_results:
            is_pf = cand.get("in_sample_pf", cand.get("profit_factor", 0.0))
            is_pnl = cand.get("in_sample_pnl", cand.get("total_pnl", 0.0))
            is_mdd = cand.get("in_sample_max_drawdown", cand.get("max_drawdown", float("inf")))
            is_trades = int(cand.get("in_sample_trades", cand.get("total_trades", 0)) or 0)

            if (
                not cand.get("no_effect")
                and is_pf >= min_required_is_pf
                and is_pnl > base_is_pnl
                and is_trades >= min_required_is_trades
                and is_mdd <= max_allowed_is_mdd
            ):
                if best_in_sample is None or (
                    (is_pf, is_pnl, is_trades, -is_mdd)
                    > (
                        best_in_sample.get("in_sample_pf", best_in_sample.get("profit_factor", 0.0)),
                        best_in_sample.get("in_sample_pnl", best_in_sample.get("total_pnl", 0.0)),
                        int(best_in_sample.get("in_sample_trades", best_in_sample.get("total_trades", 0)) or 0),
                        -best_in_sample.get("in_sample_max_drawdown", best_in_sample.get("max_drawdown", float("inf"))),
                    )
                ):
                    best_in_sample = cand

        best_candidate = None
        if best_in_sample is not None:
            ho_pnl = best_in_sample.get("holdout_pnl", 0.0)
            ho_pf = best_in_sample.get("holdout_pf", best_in_sample.get("profit_factor", 0.0))
            ho_trades = int(best_in_sample.get("holdout_trades", 0) or 0)
            ho_floor = (base_holdout * MIN_HOLDOUT_PNL_RETENTION_RATIO) if base_holdout > 0 else 0.0
            if ho_trades >= min_required_holdout_trades and ho_pnl > 0 and ho_pf >= MIN_HOLDOUT_PF and ho_pnl >= ho_floor:
                best_candidate = best_in_sample
            else:
                logger.info(
                    f"Top in-sample finalist {best_in_sample.get('candidate_id')} failed 21-day OOS holdout gate "
                    f"(Holdout PnL=${ho_pnl:+.2f} vs floor ${ho_floor:+.2f}, PF={ho_pf:.2f} >= {MIN_HOLDOUT_PF:.2f}, "
                    f"trades={ho_trades} >= {min_required_holdout_trades}); retaining baseline."
                )

        if best_candidate:
            logger.info(
                f"POTENTIAL WINNING CANDIDATE IDENTIFIED: {best_candidate['candidate_id']} "
                f"(PF={best_candidate['profit_factor']:.2f}, Holdout=${best_candidate['holdout_pnl']:+7.2f})"
            )
            mgr.state["candidate_for_cert"] = best_candidate
            mgr.update_phase("CODESTRAL_CERTIFICATION")
        else:
            logger.info("No candidate outperformed the current production baseline under holdout rigor.")
            generate_optimization_report(mgr.state, base_metrics, None, mgr.state.get("redteam_audit"), None, dry_run=dry_run)
            mgr.update_phase("COMPLETED")

    # Phase 7: Stage 4 Strategy Contract Certification
    if mgr.state["phase"] in ("CODESTRAL_CERTIFICATION", "STAGE4_CERTIFY"):
        cand = mgr.state.get("candidate_for_cert")
        if cand:
            logger.info(f"Running Stage 4 Contract Certification ({model_certify}) for candidate {cand.get('candidate_id')}...")
            cert = stage_codestral_certify(cand, model=model_certify, base_config=base_config)
            mgr.state["codestral_cert"] = cert
            if cert.get("certified"):
                logger.info(f"Candidate {cand.get('candidate_id')} CERTIFIED for promotion: {cert.get('reason')}")
                mgr.state["promoted_candidate"] = cand
                mgr.update_phase("PROMOTION")
            else:
                logger.warning(f"Candidate {cand.get('candidate_id')} FAILED certification: {cert.get('reason')}")
                generate_optimization_report(mgr.state, base_metrics, None, mgr.state.get("redteam_audit"), cert, dry_run=dry_run)
                mgr.update_phase("COMPLETED")
        else:
            mgr.update_phase("COMPLETED")

    # Phase 8: Stage 5 Atomic Promotion & Report Generation
    if mgr.state["phase"] == "PROMOTION":
        winner = mgr.state.get("promoted_candidate")
        data_status = mgr.state.get("continuous_data_status") or {}
        effective_dry_run = dry_run
        if data_status.get("is_stale") and not effective_dry_run:
            logger.warning(
                "Refusing live config promotion because continuous backtest data is stale (max_age_days=%s); "
                "forcing dry-run report only.",
                data_status.get("max_age_days"),
            )
            effective_dry_run = True
            mgr.state["dry_run"] = True

        if winner:
            promoted_cfg = copy.deepcopy(base_config)
            apply_param_override(
                promoted_cfg,
                winner["strategy"],
                winner["parameter"],
                winner["value"],
                symbol=winner.get("symbol"),
            )

            summary = (
                f"Promoted: {winner['candidate_id']}\n"
                f"Rationale: {winner.get('rationale')}\n"
                f"Baseline: PF={base_metrics['profit_factor']:.2f}, Holdout=${base_metrics['holdout_pnl']:+7.2f}\n"
                f"Candidate: PF={winner['profit_factor']:.2f}, Holdout=${winner['holdout_pnl']:+7.2f}\n"
            )
            promoted_ok = stage_atomic_config_update(promoted_cfg, summary, dry_run=effective_dry_run)
            if not promoted_ok:
                logger.warning(f"Config promotion skipped/aborted for {winner.get('candidate_id')}; keeping baseline active.")
                mgr.state["promoted_candidate"] = None
                winner = None

        generate_optimization_report(
            mgr.state,
            base_metrics,
            winner,
            mgr.state.get("redteam_audit"),
            mgr.state.get("codestral_cert"),
            dry_run=effective_dry_run,
        )
        mgr.update_phase("COMPLETED")

    logger.info("=" * 80)
    logger.info("SATURDAY OPTIMIZER ROUTINE FINISHED")
    logger.info("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Saturday Autonomous Optimizer (Qwen3.8-27B + Deterministic Guardrails)")
    parser.add_argument("--dry-run", action="store_true", help="Report only; do not stage config changes")
    parser.add_argument("--force-offline", action="store_true", help="Bypass market hours check for testing")
    parser.add_argument("--model", type=str, default=None, help="Override diagnostic llama.cpp model")
    parser.add_argument("--model-diagnose", type=str, default=DEFAULT_MODELS["diagnose"], help="llama.cpp model for diagnosis")
    parser.add_argument("--model-redteam", type=str, default=DEFAULT_MODELS["redteam"], help="Risk audit mode ('deterministic' or llama.cpp model ID)")
    parser.add_argument("--model-certify", type=str, default=DEFAULT_MODELS["certify"], help="Contract certification mode ('deterministic' or llama.cpp model ID)")
    parser.add_argument("--days", type=int, default=30, help="Days of past trades to inspect")
    parser.add_argument("--max-candidates", type=int, default=9, help="Max parameter candidates to evaluate")
    parser.add_argument("--min-trades-for-llm", type=int, default=MIN_TRADES_FOR_LLM_DIAGNOSIS, help="Minimum recent trades required to run Stage 1 LLM diagnosis")
    parser.add_argument("--skip-data-refresh", action="store_true", help="Skip pre-sweep continuous data freshness refresh")
    parser.add_argument("--reset-state", action="store_true", help="Reset state file and start fresh")
    args = parser.parse_args()

    rc = run_optimizer(
        dry_run=args.dry_run,
        force_offline=args.force_offline,
        model=args.model,
        model_diagnose=args.model_diagnose,
        model_redteam=args.model_redteam,
        model_certify=args.model_certify,
        history_days=args.days,
        max_candidates=args.max_candidates,
        skip_data_refresh=args.skip_data_refresh,
        min_trades_for_llm=args.min_trades_for_llm,
        reset_state=args.reset_state,
    )
    raise SystemExit(int(rc or 0))
