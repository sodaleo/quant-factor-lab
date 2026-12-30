"""Fetch an A-share daily panel from Tushare Pro for quant-factor-lab.

This script turns raw Tushare tables into the exact long-format schema that
src/factors.py, src/preprocess.py, src/evaluation.py and src/backtest.py expect.

Setup:
    pip install tushare pandas
    set TUSHARE_TOKEN=your_token        # Windows PowerShell: $env:TUSHARE_TOKEN="..."
    python fetch_tushare.py --start 20200101 --end 20251231
    python main.py --panel data/panel.csv

Never commit your token. Prefer the TUSHARE_TOKEN environment variable; an
optional local token.txt is ignored by .gitignore.

Point-in-time rules implemented here:
  * Daily rows use pct_chg ( dividend / split adjusted ) as realized return.
  * Fundamentals are sorted by announcement date (ann_date), NOT report period
    (end_date), and merged backward so date t only sees reports announced <= t.
  * Universe is built from each day's daily table (includes later-delisted stocks),
    reducing survivorship bias compared with stock_basic(list_status='L') alone.
"""
from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DAILY_FIELDS = "ts_code,trade_date,close,pre_close,pct_chg,vol,amount"
BASIC_FIELDS = "ts_code,trade_date,pe_ttm,total_mv,circ_mv,turnover_rate,limit_status"
ADJ_FIELDS = "ts_code,trade_date,adj_factor"
FINA_FIELDS = "ts_code,ann_date,end_date,roe_waa,roe_dt"
LIMIT_UP_DOWN = {2, 3, 5, 6}  # from daily_basic.limit_status output notes

OUT_COLUMNS = [
    "date", "ticker", "close", "ret", "fwd_ret", "pe", "roe", "log_mcap",
    "industry", "tradable", "turnover_rate", "limit_status", "amount",
    "name", "market", "ann_date",
]
DAILY_PANEL_COLS = [
    "date", "ticker", "close", "ret", "pe", "log_mcap", "industry",
    "tradable", "turnover_rate", "limit_status", "amount", "name", "market",
]


def _num(frame, col: str):
    """Return a numeric Series, or an all-NaN Series when column is absent."""
    import pandas as pd

    if col in frame:
        return pd.to_numeric(frame[col], errors="coerce")
    return pd.Series(float("nan"), index=frame.index, dtype="float64")


def get_pro(token: str | None = None):
    """Initialize Tushare Pro API from env var or local token.txt."""
    try:
        import tushare as ts
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise SystemExit("请先安装 tushare 和 pandas: pip install tushare pandas") from exc

    tok = token or os.environ.get("TUSHARE_TOKEN")
    token_file = ROOT / "token.txt"
    if not tok and token_file.exists():
        tok = token_file.read_text(encoding="utf-8").strip()
    if not tok:
        raise SystemExit(
            "未找到 Tushare token。请设置环境变量 TUSHARE_TOKEN，"
            "或在项目根目录新建 token.txt（已在 .gitignore 中忽略）。"
        )
    ts.set_token(tok)
    return ts.pro_api()


def call_api(pro, name: str, retries: int = 4, **kwargs):
    """Call a Tushare endpoint with basic rate-limit and transient-error retries."""
    for attempt in range(retries):
        try:
            return getattr(pro, name)(**kwargs)
        except Exception as exc:  # noqa: BLE001 - SDK raises plain Exception
            msg = str(exc)
            rate_limited = any(k in msg for k in ("每分钟", "频次", "429", "频率"))
            if rate_limited and attempt < retries - 1:
                print(f"  [rate limit] {name}: wait 61s then retry ({attempt + 1}/{retries})", flush=True)
                time.sleep(61)
                continue
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    return None


def _to_float(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def load_meta(pro) -> "object":
    """Load stock static metadata for L/D/P statuses and map industry names to ints."""
    import pandas as pd

    frames = []
    for status in ("L", "D", "P"):
        df = call_api(pro, "stock_basic", list_status=status,
                      fields="ts_code,name,industry,market,list_date")
        if df is not None and not df.empty:
            frames.append(df)
    if not frames:
        raise RuntimeError("stock_basic 返回为空，请检查 token 与积分权限")
    meta = pd.concat(frames, ignore_index=True).drop_duplicates("ts_code")
    industries = sorted({str(v) for v in meta["industry"].dropna().unique() if str(v) not in ("", "nan")})
    ind_map = {name: i for i, name in enumerate(industries)}
    meta["industry_code"] = meta["industry"].map(ind_map)
    return meta, ind_map


def load_trading_days(pro, start: str, end: str) -> list[str]:
    import pandas as pd

    df = call_api(pro, "trade_cal", exchange="SSE", start_date=start,
                  end_date=end, is_open="1", fields="exchange,cal_date,is_open")
    if df is None or df.empty:
        raise RuntimeError("trade_cal 返回为空")
    return sorted(df["cal_date"].astype(str).tolist())


def build_daily_panel(pro, days: list[str], meta, min_amount: float) -> "object":
    """Loop by trade_date and merge daily / daily_basic / adj_factor / suspend_d."""
    import pandas as pd

    meta_idx = meta.set_index("ts_code")
    parts = []
    for i, d in enumerate(days, 1):
        daily = call_api(pro, "daily", trade_date=d, fields=DAILY_FIELDS)
        if daily is None or daily.empty:
            continue
        basic = call_api(pro, "daily_basic", trade_date=d, fields=BASIC_FIELDS)
        adj = call_api(pro, "adj_factor", trade_date=d, fields=ADJ_FIELDS)
        susp = call_api(pro, "suspend_d", trade_date=d, suspend_type="S",
                        fields="ts_code,trade_date")

        frame = daily
        for extra in (basic, adj):
            if extra is not None and not extra.empty:
                frame = frame.merge(extra, on=["ts_code", "trade_date"], how="left")
        suspended = set(susp["ts_code"]) if susp is not None and not susp.empty else set()

        frame["date"] = d[:4] + "-" + d[4:6] + "-" + d[6:8]
        frame["ticker"] = frame["ts_code"]
        frame["ret"] = pd.to_numeric(frame["pct_chg"], errors="coerce") / 100.0
        frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
        if "adj_factor" in frame:
            frame["close"] = frame["close"] * pd.to_numeric(frame["adj_factor"], errors="coerce")
        frame["pe"] = _num(frame, "pe_ttm")
        frame.loc[frame["pe"] <= 0, "pe"] = None  # loss-making firms have no valid E/P
        mv = _num(frame, "total_mv")
        frame["log_mcap"] = mv.apply(lambda x: math.log(x) if _to_float(x) and x > 0 else None)
        frame["turnover_rate"] = _num(frame, "turnover_rate")
        frame["limit_status"] = _num(frame, "limit_status")
        frame["amount"] = _num(frame, "amount")

        info = frame["ticker"].map(meta_idx["industry_code"])
        frame["industry"] = info
        frame["name"] = frame["ticker"].map(meta_idx["name"])
        frame["market"] = frame["ticker"].map(meta_idx["market"])
        list_date = pd.to_datetime(frame["ticker"].map(meta_idx["list_date"]), errors="coerce")
        cur_date = pd.to_datetime(d, format="%Y%m%d")
        age_ok = (cur_date - list_date).dt.days >= 120
        name = frame["name"].fillna("").astype(str)
        not_st = ~name.str.contains("ST", case=False, regex=False)
        not_suspended = ~frame["ticker"].isin(suspended)
        not_limit = ~frame["limit_status"].isin(LIMIT_UP_DOWN)
        liquid = frame["amount"].fillna(0) >= min_amount
        frame["tradable"] = (
            age_ok & not_st & not_suspended & not_limit & liquid
            & frame["close"].notna() & frame["ret"].notna()
        )
        parts.append(frame[DAILY_PANEL_COLS])
        if i % 50 == 0 or i == len(days):
            print(f"  fetched {i}/{len(days)} trading days", flush=True)

    if not parts:
        raise RuntimeError("没有拉到任何日线数据")
    panel = pd.concat(parts, ignore_index=True)
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    panel["fwd_ret"] = panel.groupby("ticker")["ret"].shift(-1)
    return panel


def load_fundamentals(pro, start: str, end: str, fallback_stocks: int = 0) -> "object":
    """Fetch ROE from fina_indicator_vip (5000 pts), with optional single-stock fallback."""
    import pandas as pd

    first_year = int(start[:4]) - 1
    last_year = int(end[:4])
    periods = [
        f"{y}{mmdd}"
        for y in range(first_year, last_year + 1)
        for mmdd in ("0331", "0630", "0930", "1231")
    ]
    frames = []
    for period in periods:
        df = call_api(pro, "fina_indicator_vip", period=period, fields=FINA_FIELDS)
        if df is not None and not df.empty:
            frames.append(df)
    if frames:
        fina = pd.concat(frames, ignore_index=True)
    elif fallback_stocks > 0:
        print("  fina_indicator_vip 不可用，改用逐只股票 fina_indicator（仅限小股票池）")
        print("  提示：逐只拉取速度慢且不适合全市场，建议升级到 5000 积分后用 VIP 接口")
        codes = call_api(pro, "stock_basic", list_status="L", fields="ts_code")["ts_code"].tolist()
        for code in codes[:fallback_stocks]:
            df = call_api(pro, "fina_indicator", ts_code=code, fields=FINA_FIELDS)
            if df is not None and not df.empty:
                frames.append(df)
        fina = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    else:
        fina = pd.DataFrame()

    if fina.empty:
        print("  [warn] 未获取到财务指标，roe 列将全部为空；quality 因子不可用")
        return fina
    fina = fina.dropna(subset=["ts_code", "ann_date"])
    fina = fina.sort_values(["ts_code", "ann_date", "end_date"])
    fina = fina.drop_duplicates(["ts_code", "ann_date"], keep="last")
    fina["ann_date"] = fina["ann_date"].astype(str).str.replace("-", "", regex=False).astype("int64")
    fina["roe_waa"] = pd.to_numeric(fina["roe_waa"], errors="coerce")
    fina["roe_dt"] = pd.to_numeric(fina["roe_dt"], errors="coerce")
    fina["roe"] = fina["roe_waa"].fillna(fina["roe_dt"])
    return fina[["ts_code", "ann_date", "roe"]].rename(columns={"ts_code": "ticker"}).sort_values("ann_date")


def attach_point_in_time_roe(panel: "object", fina: "object") -> "object":
    """Merge latest announced ROE as of each trading date (no look-ahead)."""
    import pandas as pd

    if fina is None or fina.empty:
        panel["roe"] = None
        panel["ann_date"] = None
        return panel
    left = panel.sort_values("date").copy()
    left["_date_key"] = left["date"].str.replace("-", "", regex=False).astype("int64")
    merged = pd.merge_asof(
        left, fina, by="ticker", left_on="_date_key", right_on="ann_date",
        direction="backward", allow_exact_matches=True,
    )
    return merged.drop(columns=["_date_key"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Tushare Pro daily panel for quant-factor-lab")
    parser.add_argument("--start", default="20200101", help="Start date YYYYMMDD")
    parser.add_argument("--end", default="20251231", help="End date YYYYMMDD")
    parser.add_argument("--token", default=None, help="Tushare token (prefer TUSHARE_TOKEN env var)")
    parser.add_argument("--output", default=str(ROOT / "data" / "panel.csv"))
    parser.add_argument("--min-amount", type=float, default=10000.0,
                        help="Minimum daily amount in 千元 (default 10000 = 1000万元)")
    parser.add_argument("--fina-fallback", type=int, default=0,
                        help="If fina_indicator_vip unavailable, pull this many stocks one by one")
    args = parser.parse_args()

    import pandas as pd

    pro = get_pro(args.token)
    print("1/4 loading trading calendar and stock metadata ...", flush=True)
    days = load_trading_days(pro, args.start, args.end)
    meta, ind_map = load_meta(pro)
    print(f"    {len(days)} trading days, {len(meta)} stocks, {len(ind_map)} industries", flush=True)

    print("2/4 fetching daily / daily_basic / adj_factor / suspend_d ...", flush=True)
    panel = build_daily_panel(pro, days, meta, args.min_amount)

    print("3/4 fetching point-in-time ROE ...", flush=True)
    fina = load_fundamentals(pro, args.start, args.end, fallback_stocks=args.fina_fallback)
    panel = attach_point_in_time_roe(panel, fina)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel[OUT_COLUMNS].to_csv(out, index=False, float_format="%.10g")
    print(f"4/4 saved {len(panel)} rows -> {out}", flush=True)
    print(f"    tradable ratio: {panel['tradable'].mean():.1%}, "
          f"roe coverage: {panel['roe'].notna().mean():.1%}", flush=True)
    print(f"Next: python main.py --panel {out}", flush=True)


if __name__ == "__main__":
    main()
