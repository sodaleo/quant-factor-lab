"""Factor validation: IC / RankIC, quintile spread, portfolio metrics."""
from __future__ import annotations

import math

from .preprocess import group_by_date


def _ranks(values: list[float]) -> list[float]:
    """Average ranks (1-based), handling ties."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _pearson(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return 0.0
    mx, my = sum(x) / len(x), sum(y) / len(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = sum((a - mx) ** 2 for a in x)
    dy = sum((b - my) ** 2 for b in y)
    return num / math.sqrt(dx * dy) if dx > 0 and dy > 0 else 0.0


def ic_summary(rows: list[dict], factor_col: str, target_col: str = "fwd_ret") -> dict:
    """Cross-sectional Spearman IC averaged over dates."""
    ics: list[float] = []
    for grp in group_by_date(rows).values():
        valid = [r for r in grp if r.get(factor_col) is not None and r.get(target_col) is not None]
        if len(valid) < 10:
            continue
        fx = _ranks([r[factor_col] for r in valid])
        fy = _ranks([r[target_col] for r in valid])
        ics.append(_pearson(fx, fy))
    if not ics:
        return {"mean_ic": 0.0, "icir": 0.0, "t_stat": 0.0, "ic_pos_ratio": 0.0, "n_dates": 0}
    mean = sum(ics) / len(ics)
    var = sum((v - mean) ** 2 for v in ics) / (len(ics) - 1) if len(ics) > 1 else 0.0
    std = math.sqrt(var)
    icir = mean / std if std > 0 else 0.0
    return {
        "mean_ic": mean,
        "icir": icir,
        "t_stat": icir * math.sqrt(len(ics)),
        "ic_pos_ratio": sum(1 for v in ics if v > 0) / len(ics),
        "n_dates": len(ics),
    }


def quintile_returns(
    rows: list[dict], factor_col: str, target_col: str = "fwd_ret", n: int = 5
) -> dict[str, dict[int, float]]:
    """Mean target return per factor bucket (0 = lowest, n-1 = highest)."""
    result: dict[str, dict[int, float]] = {}
    for d, grp in group_by_date(rows).items():
        valid = [r for r in grp if r.get(factor_col) is not None and r.get(target_col) is not None]
        if len(valid) < n:
            continue
        order = sorted(valid, key=lambda r: r[factor_col])
        m = len(order)
        sums = [0.0] * n
        cnts = [0] * n
        for rank, r in enumerate(order, start=1):
            b = min(n - 1, int((rank - 1) * n / m))
            sums[b] += r[target_col]
            cnts[b] += 1
        result[d] = {b: sums[b] / cnts[b] for b in range(n) if cnts[b] > 0}
    return result


def performance_metrics(returns: list[float], periods_per_year: int = 252) -> dict:
    """Annualized return, volatility, Sharpe, max drawdown, Calmar, win rate."""
    r = [v for v in returns if v is not None]
    if not r:
        return {k: float("nan") for k in ("ann_ret", "ann_vol", "sharpe", "max_dd", "calmar", "win_rate")}
    growth = 1.0
    for v in r:
        growth *= 1.0 + v
    ann_ret = growth ** (periods_per_year / len(r)) - 1.0 if growth > 0 else -1.0
    m = sum(r) / len(r)
    var = sum((v - m) ** 2 for v in r) / (len(r) - 1) if len(r) > 1 else 0.0
    ann_vol = math.sqrt(var) * math.sqrt(periods_per_year)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    nav = 1.0
    peak = 1.0
    max_dd = 0.0
    for v in r:
        nav *= 1.0 + v
        peak = max(peak, nav)
        max_dd = min(max_dd, nav / peak - 1.0)
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else float("nan")
    return {
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "calmar": calmar,
        "win_rate": sum(1 for v in r if v > 0) / len(r),
    }
