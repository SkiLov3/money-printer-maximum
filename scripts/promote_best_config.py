#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
from pathlib import Path
import sys
import tempfile

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import load_stack_config


def _deep_merge_dicts(base: dict, updates: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, val in updates.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _extract_candidate(payload: dict) -> dict:
    if isinstance(payload.get("best_trial"), dict):
        return payload["best_trial"].get("config", {})
    if isinstance(payload.get("status"), dict) and isinstance(payload["status"].get("best_trial"), dict):
        return payload["status"]["best_trial"].get("config", {})
    if isinstance(payload.get("best"), dict):
        return payload["best"].get("config", {})
    raise ValueError("Could not find best candidate config in report.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Promote the best optimizer/report config into a runnable stack YAML.")
    parser.add_argument("--report", required=True, help="Path to optimization/meta-optimizer JSON report")
    parser.add_argument("--base-config", default="config/trading_stack.yaml")
    parser.add_argument("--output", required=True, help="Output YAML path for promoted stack config")
    args = parser.parse_args()

    base = load_stack_config(args.base_config)
    report_path = Path(args.report)
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    candidate = _extract_candidate(payload)
    if isinstance(candidate, dict) and "strategies" in candidate:
        strategies_val = candidate["strategies"]
        if isinstance(strategies_val, dict):
            promoted_strategies = strategies_val
        elif isinstance(strategies_val, list):
            promoted_strategies = candidate
        else:
            raise ValueError("Report candidate strategies block has invalid type.")
    elif isinstance(candidate, list):
        promoted_strategies = {"strategies": candidate}
    else:
        raise ValueError("Report candidate config does not contain a strategies block.")

    promoted = copy.deepcopy(base)
    if isinstance(base.get("strategies"), dict) and isinstance(promoted_strategies, dict):
        promoted["strategies"] = _deep_merge_dicts(base["strategies"], promoted_strategies)
    else:
        promoted["strategies"] = promoted_strategies

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_text = yaml.safe_dump(promoted, sort_keys=False)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(output_path.parent),
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tf.write(yaml_text)
            tmp_path = tf.name
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, output_path)
        tmp_path = None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
    print(str(output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
