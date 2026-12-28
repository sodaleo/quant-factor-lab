"""Long-short quintile backtest with explicit transaction costs."""
from __future__ import annotations

from .evaluation import performance_metrics, quintile_returns
from .preprocess import group_by_date


def long_short_backtest(
    rows: list[dict],
    factor_col: str,
    target_col: str = "fwd_ret",
    n: int = 5,
    cost_bps: float = 10.0,
) -> dict:
    """Equal-weight long top bucket / short bottom bucket, rebalanced daily.

    One-way turnover = 0.5 * sum(|w_t - w_{t-1}|); cost is charged on both
    buy and sell legs: cost = turnover * 2 * cost_bps / 10000.
    """
    dates: list[str] = []
    gross: list[float] = []
    net: list[float] = []
    turnover: list[float] = []
    cost: list[float] = []
    prev_w: dict[str, float] = {}

    by_date = group_by_date(rows)
    for d in sorted(by_date):
        valid = [
            r for r in by_date[d]
            if r.get(factor_col) is not None and r.get(target_col) is not None
        ]
        if len(valid) < n:
            continue
        order = sorted(valid, key=lambda r: r[factor_col])
        m = len(order)
        buckets: dict[int, list[dict]] = {b: [] for b in range(n)}
        for rank, r in enumerate(order, start=1):
            buckets[min(n - 1, int((rank - 1) * n / m))].append(r)
        w: dict[str, float] = {}
        for r in buckets[n - 1]:
            w[r["ticker"]] = 1.0 / len(buckets[n - 1])
        for r in buckets[0]:
            w[r["ticker"]] = -1.0 / len(buckets[0])
        g = sum(w[r["ticker"]] * r[target_col] for r in valid if r["ticker"] in w)

        keys = set(w) | set(prev_w)
        t = 0.5 * sum(abs(w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in keys)
        if not prev_w:
            t = 1.0
        c = t * 2.0 * cost_bps / 1e4

        dates.append(d)
        gross.append(g)
        net.append(g - c)
        turnover.append(t)
        cost.append(c)
        prev_w = w

    return {
        "dates": dates,
        "gross": gross,
        "net": net,
        "turnover": turnover,
        "cost": cost,
        "quintiles": quintile_returns(rows, factor_col, target_col, n),
        "metrics_gross": performance_metrics(gross),
        "metrics_net": performance_metrics(net),
        "avg_turnover": sum(turnover) / len(turnover) if turnover else 0.0,
    }
