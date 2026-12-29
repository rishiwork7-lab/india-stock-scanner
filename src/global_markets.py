"""Global Macro & Multi-Market Flow engine.

Tracks major global equity markets (India, US, Japan, Europe, Asia/EM),
commodities (Crude Oil, Gold, Silver, Copper, Natural Gas), forex (DXY, USD/INR,
USD/JPY, EUR/USD), and macro gauges (US 10Y, VIX, Bitcoin).

Computes 1D/1W/1M/3M/6M/1Y returns, MA50/MA200 trend status, JdK RRG-style
flow quadrants relative to global equities, Top 3 Rising & Top 3 Falling markets,
and normalized 6-month comparison series for charting.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# (ticker, code, label, group, region_or_note)
GLOBAL_UNIVERSE: List[Tuple[str, str, str, str, str]] = [
    # Equities (Countries / Regions)
    ("^NSEI", "NIFTY50", "India (Nifty 50)", "Equities", "India"),
    ("^BSESN", "SENSEX", "India (Sensex)", "Equities", "India"),
    ("^GSPC", "SP500", "US (S&P 500)", "Equities", "United States"),
    ("^IXIC", "NASDAQ", "US (Nasdaq)", "Equities", "United States"),
    ("^N225", "NIKKEI225", "Japan (Nikkei 225)", "Equities", "Japan"),
    ("^GDAXI", "DAX", "Germany (DAX)", "Equities", "Europe"),
    ("^FTSE", "FTSE100", "UK (FTSE 100)", "Equities", "Europe"),
    ("^HSI", "HANGSENG", "Hong Kong (Hang Seng)", "Equities", "Asia"),
    ("^KS11", "KOSPI", "South Korea (KOSPI)", "Equities", "Asia"),
    ("^TWII", "TAIEX", "Taiwan (TAIEX)", "Equities", "Asia"),
    ("ACWI", "ACWI", "Global Equities (ACWI)", "Equities", "Global Benchmark"),
    # Commodities
    ("BZ=F", "BRENT", "Brent Crude Oil", "Commodities", "Energy"),
    ("CL=F", "WTI", "WTI Crude Oil", "Commodities", "Energy"),
    ("GC=F", "GOLD", "Gold", "Commodities", "Precious Metals"),
    ("SI=F", "SILVER", "Silver", "Commodities", "Precious Metals"),
    ("HG=F", "COPPER", "Copper", "Commodities", "Industrial Metals"),
    ("NG=F", "NATGAS", "Natural Gas", "Commodities", "Energy"),
    # Forex & Macro
    ("DX-Y.NYB", "DXY", "US Dollar Index (DXY)", "Forex & Macro", "USD Strength"),
    ("USDINR=X", "USDINR", "USD / INR", "Forex & Macro", "India FX"),
    ("USDJPY=X", "USDJPY", "USD / JPY", "Forex & Macro", "Japan FX"),
    ("EURUSD=X", "EURUSD", "EUR / USD", "Forex & Macro", "Europe FX"),
    ("^TNX", "US10Y", "US 10Y Yield (%)", "Forex & Macro", "Rates"),
    ("^VIX", "VIX", "US Volatility (VIX)", "Forex & Macro", "Volatility"),
    ("BTC-USD", "BTC", "Bitcoin (USD)", "Forex & Macro", "Crypto / Liquidity"),
]


def _f(v) -> Optional[float]:
    try:
        if v is None:
            return None
        x = float(v)
        return None if (np.isnan(x) or np.isinf(x)) else x
    except (TypeError, ValueError):
        return None


def _round(v: Optional[float], d: int = 2) -> Optional[float]:
    x = _f(v)
    return round(x, d) if x is not None else None


def _ret(s: pd.Series, n: int) -> Optional[float]:
    if len(s) <= n:
        return None
    p0 = float(s.iloc[-1 - n])
    p1 = float(s.iloc[-1])
    if p0 == 0:
        return None
    return round((p1 / p0 - 1.0) * 100.0, 2)


def _quadrant(rs_ratio: Optional[float], rs_mom: Optional[float]) -> str:
    if rs_ratio is None or rs_mom is None:
        return "Neutral"
    if rs_ratio >= 100.0 and rs_mom >= 100.0:
        return "Leading"
    if rs_ratio >= 100.0 and rs_mom < 100.0:
        return "Weakening"
    if rs_ratio < 100.0 and rs_mom < 100.0:
        return "Lagging"
    return "Improving"


def _compute_rrg(series: pd.Series, bench: pd.Series) -> Tuple[Optional[float], Optional[float]]:
    df = pd.DataFrame({"s": series, "b": bench}).dropna()
    if len(df) < 70:
        return None, None
    rel = 100.0 * (df["s"] / df["b"].replace(0, np.nan)).dropna()
    if len(rel) < 70:
        return None, None
    ema_fast = rel.ewm(span=8, adjust=False).mean()
    ema_slow = rel.ewm(span=50, adjust=False).mean()
    rs_ratio = 100.0 * (ema_fast / ema_slow.replace(0, np.nan))
    mom_fast = rs_ratio.ewm(span=3, adjust=False).mean()
    mom_slow = rs_ratio.ewm(span=12, adjust=False).mean()
    rs_mom = 100.0 * (mom_fast / mom_slow.replace(0, np.nan))
    return _round(rs_ratio.iloc[-1], 2), _round(rs_mom.iloc[-1], 2)


def download_global_prices(tickers: List[str], period: str = "15mo") -> Dict[str, pd.Series]:
    raw = yf.download(tickers, period=period, auto_adjust=True, group_by="ticker", threads=True, progress=False)
    out: Dict[str, pd.Series] = {}
    if raw is None or raw.empty:
        return out
    if not isinstance(raw.columns, pd.MultiIndex):
        if len(tickers) == 1 and "Close" in raw.columns:
            s = raw["Close"].dropna()
            if not s.empty:
                out[tickers[0]] = s
        return out
    lvl0 = set(raw.columns.get_level_values(0))
    for t in tickers:
        if t in lvl0 and "Close" in raw[t].columns:
            s = raw[t]["Close"].dropna()
            s = s[s > 0]
            if not s.empty:
                out[t] = s
    return out


def build_global_markets(
    downloader: Optional[Callable[[List[str]], Dict[str, pd.Series]]] = None,
    log: Callable[[str], None] = logger.info,
) -> Dict:
    """Fetch global markets, compute momentum + RRG flow, and return dashboard payload."""
    tickers = [x[0] for x in GLOBAL_UNIVERSE]
    series_map = (downloader or download_global_prices)(tickers)
    log(f"global_markets: loaded {len(series_map)}/{len(tickers)} global tickers")

    # Use ACWI as global equity benchmark; fallback to equal-weight equities if unavailable
    bench = series_map.get("ACWI")
    if bench is None or len(bench) < 70:
        eq_rets = [series_map[t].pct_change() for t, _, _, grp, _ in GLOBAL_UNIVERSE if grp == "Equities" and t in series_map]
        if eq_rets:
            avg_r = pd.concat(eq_rets, axis=1).mean(axis=1).fillna(0.0)
            bench = 100.0 * (1.0 + avg_r).cumprod()

    items: List[Dict] = []
    for ticker, code, label, group, note in GLOBAL_UNIVERSE:
        s = series_map.get(ticker)
        if s is None or len(s) < 25:
            continue
        s = s.sort_index()
        px = float(s.iloc[-1])
        ma50 = float(s.tail(50).mean()) if len(s) >= 50 else None
        ma200 = float(s.tail(200).mean()) if len(s) >= 200 else None
        r1d = _ret(s, 1)
        r1w = _ret(s, 5)
        r1m = _ret(s, 21)
        r3m = _ret(s, 63)
        r6m = _ret(s, 126)
        r1y = _ret(s, 252)

        rs_r, rs_m = _compute_rrg(s, bench) if bench is not None else (None, None)
        quad = _quadrant(rs_r, rs_m)

        # Composite momentum score for ranking markets going up vs going down
        m_parts = [
            (r1w or 0.0) * 0.20,
            (r1m or 0.0) * 0.40,
            (r3m or 0.0) * 0.40,
        ]
        mom_score = round(sum(m_parts), 2)
        above_50 = (px > ma50) if ma50 is not None else None
        above_200 = (px > ma200) if ma200 is not None else None

        if above_200 and above_50 and (r1m or 0) > 0:
            trend = "Uptrend"
        elif above_200 is False and above_50 is False and (r1m or 0) < 0:
            trend = "Downtrend"
        else:
            trend = "Mixed / Turning"

        items.append({
            "ticker": ticker,
            "code": code,
            "label": label,
            "group": group,
            "note": note,
            "date": s.index[-1].strftime("%Y-%m-%d"),
            "price": _round(px, 2 if px >= 10 else 4),
            "ret_1d": r1d,
            "ret_1w": r1w,
            "ret_1m": r1m,
            "ret_3m": r3m,
            "ret_6m": r6m,
            "ret_1y": r1y,
            "above_ma50": above_50,
            "above_ma200": above_200,
            "trend": trend,
            "rs_ratio": rs_r,
            "rs_momentum": rs_m,
            "quadrant": quad,
            "mom_score": mom_score,
        })

    # Exclude VIX/US10Y/FX crosses from "Going Up / Going Down" investable market callouts
    investable = [x for x in items if x["group"] in ("Equities", "Commodities") or x["code"] == "BTC"]
    investable_sorted = sorted(investable, key=lambda x: x["mom_score"], reverse=True)
    going_up = investable_sorted[:3]
    going_down = sorted(investable, key=lambda x: x["mom_score"])[:3]

    # Macro flow narrative
    by_code = {x["code"]: x for x in items}
    notes: List[str] = []
    if going_up:
        notes.append("Strongest momentum: " + ", ".join(f"{x['label']} ({x['ret_1m']:+.1f}% 1M)" for x in going_up if x.get("ret_1m") is not None))
    if going_down:
        notes.append("Weakest / outflow: " + ", ".join(f"{x['label']} ({x['ret_1m']:+.1f}% 1M)" for x in going_down if x.get("ret_1m") is not None))
    dxy = by_code.get("DXY")
    brent = by_code.get("BRENT")
    nifty = by_code.get("NIFTY50")
    if dxy and dxy.get("ret_1m") is not None:
        notes.append(f"US Dollar (DXY) is {dxy['ret_1m']:+.1f}% (1M) — {'headwind for EM/India' if dxy['ret_1m'] > 1.5 else 'supportive/neutral for EM/India' if dxy['ret_1m'] < -1.0 else 'range-bound'}.")
    if brent and brent.get("ret_1m") is not None:
        notes.append(f"Brent Crude is ${brent['price']} ({brent['ret_1m']:+.1f}% 1M) — {'inflationary pressure on India' if brent['ret_1m'] > 5 else 'benign/supportive for India' if brent['ret_1m'] < -3 else 'steady'}.")
    if nifty and nifty.get("quadrant"):
        notes.append(f"India (Nifty 50) vs Global Equities is in the {nifty['quadrant']} quadrant (1M {nifty['ret_1m']:+.1f}%, 3M {nifty['ret_3m']:+.1f}%).")

    # Normalized 6-month (126-session) comparison chart series (rebased to 100)
    chart_codes = ["NIFTY50", "SP500", "NIKKEI225", "GOLD", "BRENT", "DXY"]
    chart_series: Dict[str, List[Dict]] = {}
    for code in chart_codes:
        match = next((t for t, c, *_ in GLOBAL_UNIVERSE if c == code), None)
        if match and match in series_map:
            s = series_map[match].sort_index().tail(130)
            if len(s) >= 10:
                base = float(s.iloc[0])
                chart_series[code] = [
                    {"time": idx.strftime("%Y-%m-%d"), "value": round((float(v) / base) * 100.0, 2)}
                    for idx, v in s.items()
                ]

    latest_date = max((x["date"] for x in items), default=datetime.now().strftime("%Y-%m-%d"))
    return {
        "date": latest_date,
        "going_up": going_up,
        "going_down": going_down,
        "macro_notes": notes,
        "items": sorted(items, key=lambda x: (x["group"], -x["mom_score"])),
        "chart_series": chart_series,
    }
