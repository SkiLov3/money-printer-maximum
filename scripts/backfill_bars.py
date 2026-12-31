#!/usr/bin/env python3
# pyright: reportArgumentType=false
"""Read-only 1m bar backfill for explicit ProjectX contract IDs (including expired ones).

Places no orders. Output: data/backfill/<contract_id>.csv (timestamp,open,high,low,close,volume).

Usage:
  python scripts/backfill_bars.py --start 2026-05-01 CON.F.US.MCLE.V26 CON.F.US.MGC.Z26
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.projectx_client import ProjectXClient  # noqa: E402

CHUNK_MINUTES = 15_000


def fetch(client, contract_id, start, end, *, max_chunk_retries: int = 2):
    frames, cursor = [], start
    while cursor < end:
        chunk_end = min(end, cursor + timedelta(minutes=CHUNK_MINUTES))
        payload = None
        last_err: Exception | None = None
        for attempt in range(max_chunk_retries + 1):
            try:
                payload = client.retrieve_bars(
                    contract_id=contract_id,
                    start_time=cursor,
                    end_time=chunk_end,
                    unit=2,
                    unit_number=1,
                    limit=20000,
                )
                if isinstance(payload, dict) and payload.get("errorCode") not in (None, 0) and not payload.get("bars"):
                    raise RuntimeError(f"retrieve_bars error payload: {payload}")
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                if attempt < max_chunk_retries:
                    time.sleep(1.5 * (attempt + 1))
        if last_err is not None:
            raise RuntimeError(
                f"Chunk fetch failed for {contract_id} [{cursor.isoformat()} -> {chunk_end.isoformat()}]: {last_err}"
            ) from last_err
        bars = payload.get("bars", []) if isinstance(payload, dict) else []
        if bars:
            f = pd.DataFrame(bars).rename(columns={"t": "timestamp", "o": "open", "h": "high",
                                                   "l": "low", "c": "close", "v": "volume"})
            f["timestamp"] = pd.to_datetime(f["timestamp"], utc=True)
            frames.append(f[["timestamp", "open", "high", "low", "close", "volume"]])
            last = f["timestamp"].max().to_pydatetime()
            # advance past last bar; if the API capped the chunk, resume from there
            cursor = max(last + timedelta(minutes=1), cursor + timedelta(minutes=1)) if last < chunk_end - timedelta(minutes=5) else chunk_end
        else:
            cursor = chunk_end
        time.sleep(0.6)  # gentle rate limit
    if not frames:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    return pd.concat(frames).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            df.to_csv(tf, index=False)
            tmp_path = tf.name
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


def _parse_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("contracts", nargs="+")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", default=None)
    ap.add_argument("--outdir", default="data/backfill")
    a = ap.parse_args()
    load_dotenv()
    start = _parse_utc(a.start)
    end = (
        _parse_utc(a.end)
        if a.end
        else datetime.now(timezone.utc).replace(second=0, microsecond=0)
    )
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    client = ProjectXClient()
    if not client.login():
        raise SystemExit("login failed")
    for cid in a.contracts:
        df = fetch(client, cid, start, end)
        if df.empty:
            print(f"{cid}: no bars", flush=True)
            continue
        out = Path(a.outdir) / f"{cid}.csv"
        if out.exists():
            existing = pd.read_csv(out)
            existing["timestamp"] = pd.to_datetime(existing["timestamp"], format="mixed", utc=True)
            df = (
                pd.concat([existing, df])
                .drop_duplicates("timestamp", keep="last")
                .sort_values("timestamp")
                .reset_index(drop=True)
            )
        _atomic_write_csv(out, df)
        print(f"{cid}: {len(df)} bars {df.timestamp.min():%Y-%m-%d} -> {df.timestamp.max():%Y-%m-%d} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
