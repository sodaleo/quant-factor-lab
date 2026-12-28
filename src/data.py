"""Synthetic panel data generator for pipeline demonstration.

WARNING: Synthetic data exists ONLY so the full research pipeline runs offline
with zero dependencies. Any real factor study must replace this with licensed
point-in-time market/fundamental data and handle survivorship bias.
"""
from __future__ import annotations

import math
import random
from datetime import date, timedelta


def _business_dates(start: date, n: int) -> list[str]:
    out: list[str] = []
    d = start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def make_synthetic_panel(
    n_stocks: int = 300,
    n_days: int = 250,
    seed: int = 42,
    start: str = "2023-01-02",
) -> list[dict]:
    """Return a long-format daily panel as a list of row dicts.

    Each row: date, ticker, close, ret (realized up to this date), fwd_ret
    (next-day return), pe, roe, log_mcap, industry.
    """
    rng = random.Random(seed)
    dates = _business_dates(date.fromisoformat(start), n_days + 1)
    tickers = [f"S{i:04d}" for i in range(n_stocks)]

    meta: dict[str, dict] = {}
    for t in tickers:
        value = rng.gauss(0.0, 1.0)
        quality = rng.gauss(0.0, 1.0)
        size = rng.gauss(0.0, 1.0)
        meta[t] = {
            "value": value,
            "quality": quality,
            "size": size,
            "pe": 20.0 * math.exp(-0.4 * value),
            "roe": 0.10 + 0.03 * quality,
            "log_mcap": 20.0 + 0.8 * size,
            "industry": rng.randrange(10),
            "beta": rng.gauss(1.0, 0.25),
            "idio_vol": rng.uniform(0.012, 0.030),
        }

    mkt = [rng.gauss(0.0003, 0.010) for _ in range(n_days)]
    ind = [[rng.gauss(0.0, 0.006) for _ in range(10)] for _ in range(n_days)]

    close: dict[str, list[float]] = {t: [10.0] for t in tickers}
    ret: dict[str, list[float]] = {t: [] for t in tickers}
    prev: dict[str, float] = {t: 0.0 for t in tickers}

    for day in range(n_days):
        for t in tickers:
            m = meta[t]
            expected = (
                0.0001
                + 0.02 * prev[t]
                + 0.00030 * m["value"]
                + 0.00025 * m["quality"]
                - 0.00020 * m["size"]
                + m["beta"] * mkt[day]
                + ind[day][m["industry"]]
            )
            r = expected + rng.gauss(0.0, 1.0) * m["idio_vol"]
            ret[t].append(r)
            close[t].append(close[t][-1] * math.exp(r))
            prev[t] = r

    rows: list[dict] = []
    for di, d in enumerate(dates):
        for t in tickers:
            m = meta[t]
            rows.append(
                {
                    "date": d,
                    "ticker": t,
                    "close": close[t][di],
                    "ret": ret[t][di - 1] if di > 0 else None,
                    "fwd_ret": ret[t][di] if di < n_days else None,
                    "pe": m["pe"],
                    "roe": m["roe"],
                    "log_mcap": m["log_mcap"],
                    "industry": m["industry"],
                }
            )
    return rows
