"""Factor construction. Every signal at date t uses only data up to t."""
from __future__ import annotations

import math

FACTOR_COLS = ["momentum", "value", "low_vol", "quality", "size"]


def _stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = sum(values) / len(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def compute_factors(
    rows: list[dict], momentum_window: int = 20, vol_window: int = 20
) -> list[dict]:
    """Add raw factor columns; rolling windows use realized returns only."""
    out = [dict(r) for r in sorted(rows, key=lambda r: (r["ticker"], r["date"]))]
    by_ticker: dict[str, list[dict]] = {}
    for r in out:
        by_ticker.setdefault(r["ticker"], []).append(r)

    for series in by_ticker.values():
        series.sort(key=lambda r: r["date"])
        closes = [r["close"] for r in series]
        for i, r in enumerate(series):
            r["momentum"] = (
                closes[i] / closes[i - momentum_window] - 1.0
                if i >= momentum_window
                else None
            )
            # realized returns up to and including date i: close[k+1]/close[k]
            past_rets = [
                closes[k + 1] / closes[k] - 1.0
                for k in range(max(0, i - vol_window), i)
            ]
            vol = _stdev(past_rets) if len(past_rets) >= vol_window // 2 else None
            r["volatility"] = vol
            r["low_vol"] = -vol if vol is not None else None
            r["value"] = 1.0 / r["pe"] if r.get("pe") not in (None, 0) else None
            r["quality"] = r.get("roe")
            r["size"] = r.get("log_mcap")
    return out


def add_forward_returns(rows: list[dict]) -> list[dict]:
    """Target = next-day return, earned by positions held at date t."""
    out = [dict(r) for r in rows]
    by_ticker: dict[str, list[dict]] = {}
    for r in out:
        by_ticker.setdefault(r["ticker"], []).append(r)
    for series in by_ticker.values():
        series.sort(key=lambda r: r["date"])
        for i, r in enumerate(series):
            r["fwd_ret"] = series[i + 1]["ret"] if i + 1 < len(series) else None
    return out
