"""Unit tests for data hygiene and pipeline correctness.

Run: python -m unittest discover -s tests -v
"""
from __future__ import annotations

import unittest

from src.backtest import long_short_backtest
from src.data import make_synthetic_panel
from src.evaluation import performance_metrics
from src.factors import compute_factors
from src.preprocess import neutralize, standardize, winsorize


class TestPreprocess(unittest.TestCase):
    def test_winsorize_clips_extremes(self):
        s = [1.0, 2.0, 3.0, 4.0, 100.0]
        clipped = winsorize(s, 0.1, 0.9)
        self.assertLess(clipped[-1], max(s))

    def test_standardize_zero_mean(self):
        z = standardize([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(sum(z) / len(z), 0.0, places=10)
        self.assertAlmostEqual(sum(v * v for v in z) / len(z), 1.0, places=10)

    def test_neutralize_removes_size_exposure(self):
        panel = neutralize(compute_factors(make_synthetic_panel(n_stocks=60, n_days=20)), "momentum")
        by_date: dict = {}
        for r in panel:
            if r["momentum"] is not None:
                by_date.setdefault(r["date"], []).append(r)
        for grp in by_date.values():
            x = [r["log_mcap"] for r in grp]
            y = [r["momentum"] for r in grp]
            mx, my = sum(x) / len(x), sum(y) / len(y)
            cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
            var = sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)
            corr = cov / var ** 0.5 if var > 0 else 0.0
            self.assertAlmostEqual(abs(corr), 0.0, places=8)


class TestNoLookAhead(unittest.TestCase):
    def test_future_prices_do_not_change_past_factor(self):
        raw = make_synthetic_panel(n_stocks=40, n_days=60, seed=7)
        cut = sorted({r["date"] for r in raw})[30]
        f1 = compute_factors(raw)
        tampered = [dict(r) for r in raw]
        for r in tampered:
            if r["date"] > cut:
                r["close"] *= 5.0
        f2 = compute_factors(tampered)
        a = [r["momentum"] for r in f1 if r["date"] <= cut]
        b = [r["momentum"] for r in f2 if r["date"] <= cut]
        self.assertEqual(
            [(-999 if v is None else v) for v in a],
            [(-999 if v is None else v) for v in b],
        )


class TestBacktest(unittest.TestCase):
    def test_metrics_on_known_series(self):
        m = performance_metrics([0.1, 0.1, -0.1], periods_per_year=3)
        self.assertAlmostEqual(m["ann_ret"], 1.1 * 1.1 * 0.9 - 1, places=8)
        self.assertAlmostEqual(m["win_rate"], 2 / 3, places=8)

    def test_long_short_net_lower_than_gross_with_cost(self):
        panel = neutralize(compute_factors(make_synthetic_panel(n_stocks=60, n_days=40)), "momentum")
        bt = long_short_backtest(panel, "momentum", cost_bps=10.0)
        self.assertLess(sum(bt["net"]), sum(bt["gross"]))
        self.assertGreaterEqual(bt["avg_turnover"], 0.0)
        self.assertEqual(len(bt["gross"]), len(bt["net"]))


if __name__ == "__main__":
    unittest.main()
