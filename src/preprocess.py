"""Cross-sectional preprocessing: winsorize, standardize, neutralize."""
from __future__ import annotations

import math


def group_by_date(rows: list[dict]) -> dict[str, list[dict]]:
    """Group row references by date."""
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["date"], []).append(r)
    return out


def quantile(values: list[float], q: float) -> float:
    """Linear-interpolated quantile."""
    s = sorted(values)
    if not s:
        return 0.0
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def winsorize(values: list[float], lower: float = 0.01, upper: float = 0.99) -> list[float]:
    """Clip extreme values at quantiles."""
    lo, hi = quantile(values, lower), quantile(values, upper)
    return [min(hi, max(lo, v)) for v in values]


def standardize(values: list[float]) -> list[float]:
    """Z-score normalization."""
    if not values:
        return []
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    std = math.sqrt(var)
    return [(v - mean) / std for v in values] if std > 0 else [0.0] * len(values)


def neutralize(
    rows: list[dict],
    col: str,
    by: str = "industry",
    size_col: str = "log_mcap",
    demean: bool = True,
    regress_size: bool = True,
) -> list[dict]:
    """Industry-demean and size-orthogonalize a factor within each date.

    Applied cross-sectionally per date, so no future information is used.
    """
    out = [dict(r) for r in rows]
    for grp in group_by_date(out).values():
        valid = [
            r for r in grp
            if r.get(col) is not None
            and (not regress_size or r.get(size_col) is not None)
            and (not demean or by not in r or r.get(by) is not None)
        ]
        if len(valid) < 2:
            continue
        vals = standardize(winsorize([r[col] for r in valid]))
        if demean and by in valid[0]:
            sums: dict = {}
            cnts: dict = {}
            for r, v in zip(valid, vals):
                key = r[by]
                sums[key] = sums.get(key, 0.0) + v
                cnts[key] = cnts.get(key, 0) + 1
            vals = [v - sums[r[by]] / cnts[r[by]] for r, v in zip(valid, vals)]
        if regress_size and size_col in valid[0]:
            x = standardize([r[size_col] for r in valid])
            denom = sum(v * v for v in x)
            beta = sum(xi * vi for xi, vi in zip(x, vals)) / denom if denom > 0 else 0.0
            vals = [vi - beta * xi for xi, vi in zip(x, vals)]
        vals = standardize(vals)
        for r, v in zip(valid, vals):
            r[col] = v
    return out
