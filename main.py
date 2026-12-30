"""One-command end-to-end factor research demo (zero third-party deps).

Run with bundled synthetic data:  python main.py
Run with Tushare real data:       python fetch_tushare.py && python main.py --panel data/panel.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.backtest import long_short_backtest
from src.data import make_synthetic_panel
from src.evaluation import ic_summary
from src.factors import FACTOR_COLS, add_forward_returns, compute_factors
from src.preprocess import group_by_date, neutralize, standardize, winsorize

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def load_panel_csv(path: Path) -> list[dict]:
    """Load a long-format panel CSV (e.g. produced by fetch_tushare.py)."""
    rows: list[dict] = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        for raw in csv.DictReader(f):
            row: dict = {"date": raw["date"], "ticker": raw["ticker"]}
            for col in ("close", "ret", "pe", "roe", "log_mcap"):
                v = raw.get(col, "")
                row[col] = float(v) if v not in ("", None) else None
            ind = raw.get("industry", "")
            row["industry"] = int(float(ind)) if ind not in ("", None) else -1
            rows.append(row)
    return rows


def prepare_panel(panel: list[dict] | None = None,
                  momentum_window: int = 20, vol_window: int = 20) -> list[dict]:
    if panel is None:
        panel = make_synthetic_panel()
    n_dates = len({r["date"] for r in panel})
    cap = max(2, n_dates // 4)
    panel = compute_factors(panel,
                            momentum_window=min(momentum_window, cap),
                            vol_window=min(vol_window, cap))
    panel = add_forward_returns(panel)
    for col in FACTOR_COLS:
        panel = neutralize(panel, col, demean=True, regress_size=(col != "size"))
    return panel


def write_svg_nav(dates: list[str], net: list[float], path: Path, cost_bps: float = 10.0) -> None:
    """Draw a minimal equity curve as standalone SVG (no plotting library)."""
    if not net:
        return
    nav = []
    v = 1.0
    for r in net:
        v *= 1.0 + r
        nav.append(v)
    lo, hi = min(min(nav), 1.0), max(max(nav), 1.0)
    span = hi - lo or 1.0
    w, h, pad = 720, 260, 36
    pts = []
    for i, v in enumerate(nav):
        x = pad + (w - 2 * pad) * i / max(1, len(nav) - 1)
        y = h - pad - (h - 2 * pad) * (v - lo) / span
        pts.append(f"{x:.1f},{y:.1f}")
    base_y = h - pad - (h - 2 * pad) * (1.0 - lo) / span
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%">'
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>'
        f'<line x1="{pad}" y1="{base_y:.1f}" x2="{w-pad}" y2="{base_y:.1f}" '
        f'stroke="#888780" stroke-width="1" stroke-dasharray="4 4"/>'
        f'<polyline fill="none" stroke="#185FA5" stroke-width="2" points="{" ".join(pts)}"/>'
        f'<text x="{pad}" y="22" font-size="13" fill="#0C447C">'
        f'Out-of-sample net NAV ({cost_bps:g} bps one-way cost)</text>'
        f'<text x="{pad}" y="{h-10}" font-size="11" fill="#5F5E5A">{dates[0]}</text>'
        f'<text x="{w-pad}" y="{h-10}" font-size="11" fill="#5F5E5A" text-anchor="end">{dates[-1]}</text>'
        f'</svg>'
    )
    path.write_text(svg, encoding="utf-8")


def run(panel_path: Path | None = None, cost_bps: float = 10.0,
        momentum_window: int = 20, vol_window: int = 20) -> None:
    raw = load_panel_csv(panel_path) if panel_path is not None else None
    panel = prepare_panel(raw, momentum_window=momentum_window, vol_window=vol_window)
    dates = sorted({r["date"] for r in panel})
    split = dates[int(len(dates) * 0.6)]
    insample = [r for r in panel if r["date"] < split]
    oos = [r for r in panel if r["date"] >= split]

    print("=" * 74)
    print(f"Panel: {len({r['ticker'] for r in panel})} stocks x {len(dates)} dates | IS/OOS split: {split}")
    print("=" * 74)

    weights = {}
    for col in FACTOR_COLS:
        s = ic_summary(insample, col)
        weights[col] = max(0.0, s["mean_ic"])
        print(
            f"{col:10s}  IS mean IC={s['mean_ic']:+.4f}  ICIR={s['icir']:+.2f}  "
            f"t={s['t_stat']:+.2f}  pos={s['ic_pos_ratio']:.0%}"
        )
    total = sum(weights.values()) or 1.0
    weights = {k: v / total for k, v in weights.items()}

    print("\nComposite weights (IC-weighted, estimated in-sample only):")
    for k, v in weights.items():
        print(f"  {k:10s} {v:.2%}")

    panel = add_composite(panel, weights)
    insample = [r for r in panel if r["date"] < split]
    oos = [r for r in panel if r["date"] >= split]

    ic_rows = []
    for col in FACTOR_COLS + ["composite"]:
        ic_rows.append({"factor": col, **ic_summary(insample, col)})
    with (RESULTS / "factor_ic.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ic_rows[0]))
        writer.writeheader()
        writer.writerows(ic_rows)

    for label, data in (("In-sample", insample), ("Out-of-sample", oos)):
        bt = long_short_backtest(data, "composite", cost_bps=cost_bps)
        mg, mn = bt["metrics_gross"], bt["metrics_net"]
        print(f"\n[{label}] gross Sharpe={mg['sharpe']:.2f}, ann={mg['ann_ret']:.2%}, maxDD={mg['max_dd']:.2%}")
        print(
            f"[{label}] net   Sharpe={mn['sharpe']:.2f}, ann={mn['ann_ret']:.2%}, "
            f"maxDD={mn['max_dd']:.2%}, turnover={bt['avg_turnover']:.1%}"
        )
        if label == "Out-of-sample":
            with (RESULTS / "oos_nav.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["date", "net_ret", "turnover"])
                w.writerows(zip(bt["dates"], bt["net"], bt["turnover"]))
            write_svg_nav(bt["dates"], bt["net"], RESULTS / "equity_curve.svg", cost_bps)
            print(f"Chart saved: {RESULTS / 'equity_curve.svg'}")

    print(f"\nSaved: {RESULTS / 'factor_ic.csv'}, {RESULTS / 'oos_nav.csv'}")


def add_composite(rows: list[dict], weights: dict[str, float]) -> list[dict]:
    """Cross-sectional z-score of each active factor, then IC-weighted sum."""
    out = [dict(r) for r in rows]
    active = [col for col, w in weights.items() if w > 0]
    for grp in group_by_date(out).values():
        z_by_col = {}
        for col in active:
            valid = [r for r in grp if r.get(col) is not None]
            vals = standardize(winsorize([r[col] for r in valid]))
            z_by_col[col] = {id(r): v for r, v in zip(valid, vals)}
        for r in grp:
            r["composite"] = sum(
                z_by_col[col].get(id(r), 0.0) * weights[col] for col in active
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-factor research pipeline")
    parser.add_argument("--panel", type=Path, default=None,
                        help="Path to a real panel CSV (default: built-in synthetic data)")
    parser.add_argument("--cost-bps", type=float, default=10.0,
                        help="One-way transaction cost in basis points")
    parser.add_argument("--momentum-window", type=int, default=20)
    parser.add_argument("--vol-window", type=int, default=20)
    args = parser.parse_args()
    run(panel_path=args.panel, cost_bps=args.cost_bps,
        momentum_window=args.momentum_window, vol_window=args.vol_window)
