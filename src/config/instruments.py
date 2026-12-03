"""Centralized futures contract specifications and symbol normalization helpers."""
from __future__ import annotations

import re
from typing import Iterable

MICRO_PREFIXES: frozenset[str] = frozenset(
    {
        "MNQ",
        "MES",
        "MCL",
        "MGC",
        "MYM",
        "M2K",
        "MHG",
        "MNG",
        "SIL",
        "MBT",
        "MET",
        "M6E",
        "M6A",
        "M6B",
        "M6J",
        "MNK",
    }
)

DEFAULT_TICK_VALUES: dict[str, float] = {
    "MNQ": 0.50,
    "NQ": 5.0,
    "ENQ": 5.0,
    "MES": 1.25,
    "ES": 12.50,
    "EP": 12.50,
    "MCL": 1.00,
    "MCLE": 1.00,
    "CL": 10.00,
    "MGC": 1.00,
    "GC": 10.00,
    "MYM": 0.50,
    "YM": 5.00,
    "M2K": 0.50,
    "RTY": 5.00,
    "M6E": 1.25,
    "6E": 6.25,
    "M6A": 1.00,
    "M6B": 0.625,
    "M6J": 1.25,
    "MNK": 2.50,
    "NKD": 25.0,
    "MHG": 1.25,
    "HG": 12.50,
    "MNG": 1.00,
    "NG": 10.00,
    "SIL": 5.00,
    "SI": 25.00,
    "MBT": 0.50,
    "MET": 0.05,
}

DEFAULT_TICK_SIZES: dict[str, float] = {
    "MNQ": 0.25,
    "NQ": 0.25,
    "ENQ": 0.25,
    "MES": 0.25,
    "ES": 0.25,
    "EP": 0.25,
    "MCL": 0.01,
    "MCLE": 0.01,
    "CL": 0.01,
    "MGC": 0.10,
    "GC": 0.10,
    "MYM": 1.00,
    "YM": 1.00,
    "M2K": 0.10,
    "RTY": 0.10,
    "M6E": 0.0001,
    "6E": 0.00005,
    "M6A": 0.0001,
    "M6B": 0.0001,
    "M6J": 0.000001,
    "MNK": 5.0,
    "NKD": 5.0,
    "MHG": 0.0005,
    "HG": 0.0005,
    "MNG": 0.001,
    "NG": 0.001,
    "SIL": 0.005,
    "SI": 0.005,
    "MBT": 5.0,
    "MET": 0.50,
}

PROJECTX_ROOT_ALIASES: dict[str, str] = {
    "ENQ": "NQ",
    "EP": "ES",
    "MCLE": "MCL",
    "GMET": "MET",
}

_CONTRACT_ID_RE = re.compile(
    r"^CON\.[A-Z0-9]+\.[A-Z0-9]+\.([A-Z0-9]+)\.[FGHJKMNQUVXZ]\d{1,2}$"
)
_EXPIRY_SUFFIX_RE = re.compile(r"^([A-Z0-9]+?)[FGHJKMNQUVXZ]\d{1,2}$")
_MONTH_YEAR_RE = re.compile(r"^[FGHJKMNQUVXZ]\d{1,2}$")


def extract_base_symbol(symbol: str, known_symbols: Iterable[str] | None = None) -> str:
    """Resolve a shorthand contract, root symbol, or ProjectX contractId to its root ticker."""
    symbol_upper = str(symbol or "").strip().upper().lstrip("/")
    if not symbol_upper:
        return ""

    cid_match = _CONTRACT_ID_RE.match(symbol_upper)
    if cid_match:
        root = cid_match.group(1)
        return PROJECTX_ROOT_ALIASES.get(root, root)

    known_set = {str(k).upper() for k in known_symbols} if known_symbols else set()
    all_known = known_set | set(DEFAULT_TICK_SIZES.keys())

    # Preserve caller-explicit roots (e.g. ENQ in symbol_brackets), otherwise normalize ProjectX aliases first.
    if symbol_upper in known_set:
        return symbol_upper
    if symbol_upper in PROJECTX_ROOT_ALIASES:
        return PROJECTX_ROOT_ALIASES[symbol_upper]

    # Exact root match must precede expiry-suffix stripping so MHG/MNG keep trailing 'G'.
    if symbol_upper in all_known:
        return symbol_upper

    # If caller explicitly defines ENQ in known_symbols (e.g. symbol_brackets), keep exact prefix priority below;
    # otherwise map ProjectX aliases cleanly.
    exp_match = _EXPIRY_SUFFIX_RE.match(symbol_upper)
    if exp_match:
        root = exp_match.group(1)
        if root in known_set:
            return root
        return PROJECTX_ROOT_ALIASES.get(root, root)

    best_match = None
    for known in all_known:
        if symbol_upper.startswith(known):
            rem = symbol_upper[len(known):]
            if not rem or _MONTH_YEAR_RE.match(rem):
                if best_match is None or len(known) > len(best_match):
                    best_match = known
    if best_match:
        return best_match

    return symbol_upper
