"""Daily sector rotation engine (JdK-style Relative Rotation vs Nifty 50 + sector breadth + stock candidates).

Works across Bullish, Sideways, and Bearish regimes because every sector (13 sector ETFs + 4 additional NSE sector
baskets + safe-haven/size benchmarks) is measured relative to the Nifty 50 (^NSEI) on both relative trend (RS-Ratio)
and relative acceleration (RS-Momentum), along with 20-session movement trails, rank shifts (1D / 1W / 1M), volume/turnover
surge, and constituent Nifty 500 stock breadth.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .scanner import INDEX
from .universe import ETFS, INDEX_LISTS

logger = logging.getLogger(__name__)

# Map each sector ETF to its NSE index key in universe.INDEX_LISTS
ETF_INDEX_MAP: Dict[str, str] = {
    "BANKBEES": "niftybank",
    "PSUBNKBEES": "niftypsubank",
    "PVTBANIETF": "niftyprivatebank",
    "ITBEES": "niftyit",
    "PHARMABEES": "niftypharma",
    "HEALTHIETF": "niftyhealthcare",
    "AUTOBEES": "niftyauto",
    "FMCGIETF": "niftyfmcg",
    "METALIETF": "niftymetal",
    "CPSEETF": "niftycpse",
    "MOREALTY": "niftyrealty",
    "MODEFENCE": "niftyindiadefence",
    "OILIETF": "niftyoilgas",
}

# Defensive / size benchmarks to track alongside sectors (useful in sideways/bearish markets)
BENCHMARK_CODES: List[Tuple[str, str, str]] = [
    ("GOLDBEES", "Gold (Safe Haven)", "Defensive"),
    ("SILVERBEES", "Silver", "Defensive"),
    ("MIDCAPETF", "Nifty Midcap 150", "Size"),
    ("HDFCSML250", "Nifty Smallcap 250", "Size"),
]

MIN_COMMON_BARS = 70
MIN_STOCK_TV_CR = 10.0
RESULTS_BLOCK_SESSIONS = 5


def _round(v: Optional[float], d: int = 2) -> Optional[float]:
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return None
    return round(float(v), d)


def _ret(s: pd.Series, n: int) -> Optional[float]:
    if len(s) <= n or float(s.iloc[-1 - n]) == 0:
        return None
    return round((float(s.iloc[-1]) / float(s.iloc[-1 - n]) - 1) * 100, 2)


def _excess(s: pd.Series, b: pd.Series, n: int) -> Optional[float]:
    rs, rb = _ret(s, n), _ret(b, n)
    if rs is None or rb is None:
        return None
    return round(rs - rb, 2)


def _quadrant(rs_ratio: float, rs_mom: float) -> str:
    if rs_ratio >= 100.0 and rs_mom >= 100.0:
        return "Leading"
    if rs_ratio >= 100.0 and rs_mom < 100.0:
        return "Weakening"
    if rs_ratio < 100.0 and rs_mom < 100.0:
        return "Lagging"
    return "Improving"


def _compute_rrg_series(sec_df: pd.DataFrame, nifty_df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Return aligned DataFrame with columns: close, nifty, volume, tv, rs_ratio, rs_mom."""
    if sec_df is None or nifty_df is None or sec_df.empty or nifty_df.empty:
        return None
    s = sec_df[["date", "close", "volume"]].copy()
    s["date"] = pd.to_datetime(s["date"]).dt.normalize()
    s = s.drop_duplicates("date").set_index("date").sort_index()

    b = nifty_df[["date", "close"]].copy()
    b["date"] = pd.to_datetime(b["date"]).dt.normalize()
    b = b.drop_duplicates("date").set_index("date").sort_index()

    joined = pd.DataFrame({"close": s["close"].astype(float), "volume": s["volume"].astype(float), "nifty": b["close"].astype(float)}).dropna()
    if len(joined) < MIN_COMMON_BARS:
        return None

    rel = 100.0 * joined["close"] / joined["nifty"].replace(0, np.nan)
    rel = rel.dropna()
    if len(rel) < MIN_COMMON_BARS:
        return None

    joined = joined.loc[rel.index].copy()
    ema_fast = rel.ewm(span=8, adjust=False).mean()
    ema_slow = rel.ewm(span=50, adjust=False).mean()
    rs_ratio = 100.0 * (ema_fast / ema_slow.replace(0, np.nan))
    mom_fast = rs_ratio.ewm(span=3, adjust=False).mean()
    mom_slow = rs_ratio.ewm(span=12, adjust=False).mean()
    rs_mom = 100.0 * (mom_fast / mom_slow.replace(0, np.nan))

    joined["rs_ratio"] = rs_ratio
    joined["rs_mom"] = rs_mom
    joined["tv"] = joined["close"] * joined["volume"]
    return joined.dropna(subset=["rs_ratio", "rs_mom"])


def _basket_df(codes: List[str], prices: Dict[str, pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Build an equal-weight daily price/volume basket from constituent stocks when no sector ETF is listed."""
    closes = {}
    tvs = {}
    for c in codes:
        df = prices.get(c)
        if df is None or len(df) < MIN_COMMON_BARS:
            continue
        d = df[["date", "close", "volume"]].copy()
        d["date"] = pd.to_datetime(d["date"]).dt.normalize()
        d = d.drop_duplicates("date").set_index("date").sort_index()
        closes[c] = d["close"].astype(float)
        tvs[c] = (d["close"].astype(float) * d["volume"].astype(float))
    if len(closes) < 2:
        return None
    px = pd.DataFrame(closes).sort_index()
    rets = px.pct_change().mean(axis=1).fillna(0.0)
    idx_close = 100.0 * (1.0 + rets).cumprod()
    total_tv = pd.DataFrame(tvs).sum(axis=1).fillna(0.0)
    vol = (total_tv / idx_close.replace(0, np.nan)).fillna(0.0)
    return pd.DataFrame({"date": idx_close.index, "close": idx_close.values, "volume": vol.values}).reset_index(drop=True)


def _stock_above_ma(df: Optional[pd.DataFrame], n: int) -> Optional[bool]:
    if df is None or len(df) < n:
        return None
    c = df["close"].astype(float)
    return bool(c.iloc[-1] > c.tail(n).mean())


def _sector_breadth(codes: List[str], stock_map: Dict[str, Dict], prices: Dict[str, pd.DataFrame]) -> Dict:
    members = [stock_map[c] for c in codes if c in stock_map]
    n = len(members)
    if n == 0:
        return {"stock_count": 0, "buy_count": 0, "watch_count": 0, "avoid_count": 0,
                "above_ma50_pct": None, "above_ma200_pct": None, "avg_ret_1d": None,
                "avg_ret_1w": None, "avg_ret_1m": None, "total_tv_cr": 0.0}
    buys = sum(1 for r in members if (r.get("swing") or {}).get("signal") == "Buy")
    watches = sum(1 for r in members if (r.get("swing") or {}).get("signal") == "Watch")
    avoids = sum(1 for r in members if (r.get("swing") or {}).get("signal") == "Avoid")
    ma50_flags = [f for f in (_stock_above_ma(prices.get(r["code"]), 50) for r in members) if f is not None]
    ma200_flags = [f for f in (_stock_above_ma(prices.get(r["code"]), 200) for r in members) if f is not None]
    avg = lambda k: _round(float(np.mean([r[k] for r in members if r.get(k) is not None])), 2) if any(r.get(k) is not None for r in members) else None  # noqa: E731
    total_tv = sum((r.get("traded_value_cr") or 0.0) for r in members)
    return {
        "stock_count": n,
        "buy_count": buys,
        "watch_count": watches,
        "avoid_count": avoids,
        "above_ma50_pct": round(sum(ma50_flags) / len(ma50_flags) * 100, 1) if ma50_flags else None,
        "above_ma200_pct": round(sum(ma200_flags) / len(ma200_flags) * 100, 1) if ma200_flags else None,
        "avg_ret_1d": avg("change_pct"),
        "avg_ret_1w": avg("ret_1w"),
        "avg_ret_1m": avg("ret_1m"),
        "total_tv_cr": round(total_tv, 1),
    }


def _rank_sector_stocks(codes: List[str], stock_map: Dict[str, Dict], regime_state: str,
                       stock_rot: Optional[Dict[str, Dict]] = None, limit: int = 4) -> List[Dict]:
    """Pick top candidate stocks inside a sector, aligning with the stock's own rotation phase (Leading/Improving first)."""
    rows = []
    for c in codes:
        r = stock_map.get(c)
        if not r or r.get("stale") or not r.get("price"):
            continue
        sw = r.get("swing") or {}
        sig = sw.get("signal") or "Avoid"
        tv = r.get("traded_value_cr") or 0.0
        nr = (r.get("events") or {}).get("next_results") or {}
        sess = nr.get("sessions")
        results_blocked = sess is not None and sess <= RESULTS_BLOCK_SESSIONS
        liquid = tv >= MIN_STOCK_TV_CR

        sr = (stock_rot or {}).get(c) or {}
        quad = sr.get("quadrant")
        if quad in ("Leading", "Improving"):
            rot_tier = 2
        elif quad == "Weakening" or not sr:
            rot_tier = 1
        else:
            rot_tier = 0

        sig_ok = 1 if sig in ("Buy", "Watch") else 0
        buy_bonus = 12.0 if sig == "Buy" else 0.0
        rot_pts = (sr.get("flow_score") or 0.0) * 1.5 + (sr.get("rotation_score") or 0.0) * 1.0
        if regime_state == "Bearish":
            rs_score = rot_pts + buy_bonus * 0.5 + (sw.get("rs_3m") or 0.0) * 1.2 + (r.get("ret_1m") or 0.0) * 0.5 + (sw.get("score") or 0.0) * 0.3
        elif regime_state == "Sideways":
            rs_score = rot_pts + buy_bonus + (sw.get("rs_3m") or 0.0) * 1.0 + (r.get("ret_1w") or 0.0) * 0.8 + (sw.get("score") or 0.0) * 0.4
        else:
            rs_score = rot_pts + buy_bonus + (sw.get("score") or 0.0) * 0.5 + (sw.get("rs_3m") or 0.0) * 0.8 + (r.get("ret_1m") or 0.0) * 0.3

        rows.append((1 if (liquid and not results_blocked) else 0, rot_tier, sig_ok, rs_score, r, sr, results_blocked, liquid))

    rows.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
    out = []
    for _, _, _, _, r, sr, results_blocked, liquid in rows[:limit]:
        sw = r.get("swing") or {}
        sh = r.get("short") or {}
        out.append({
            "code": r["code"],
            "name": r["name"],
            "industry": r.get("industry"),
            "stock_quadrant": sr.get("quadrant"),
            "stock_flow_score": sr.get("flow_score"),
            "stock_rank": sr.get("rank"),
            "price": r["price"],
            "change_pct": r.get("change_pct"),
            "ret_1w": r.get("ret_1w"),
            "ret_1m": r.get("ret_1m"),
            "ret_3m": r.get("ret_3m"),
            "rs_3m": sw.get("rs_3m"),
            "rs_6m": sw.get("rs_6m"),
            "swing_score": sw.get("score"),
            "signal": sw.get("signal"),
            "setup": sw.get("setup"),
            "short_score": sh.get("score"),
            "entry": sw.get("entry"),
            "stop": sw.get("stop"),
            "target1": sw.get("target1"),
            "target2": sw.get("target2"),
            "risk_pct": sw.get("risk_pct"),
            "traded_value_cr": r.get("traded_value_cr"),
            "results_blocked": results_blocked,
            "liquid": liquid,
            "next_results": (r.get("events") or {}).get("next_results"),
        })
    return out


def _detect_regime(nifty_df: Optional[pd.DataFrame], stocks: List[Dict], prices: Dict[str, pd.DataFrame]) -> Dict:
    if nifty_df is None or len(nifty_df) < 60:
        return {"state": "Sideways", "label": "Unknown", "guidance": "Nifty 50 history unavailable; focus on relative strength.",
                "nifty_price": None, "above_ma50": None, "above_ma200": None, "breadth_ma50_pct": None, "breadth_ma200_pct": None}

    c = nifty_df["close"].astype(float)
    px = float(c.iloc[-1])
    ma50 = float(c.tail(50).mean()) if len(c) >= 50 else None
    ma200 = float(c.tail(200).mean()) if len(c) >= 200 else None
    above_ma50 = bool(px > ma50) if ma50 is not None else None
    above_ma200 = bool(px > ma200) if ma200 is not None else None
    ma50_prev = float(c.iloc[-21 - 50:-21].mean()) if len(c) >= 71 else None
    ma50_rising = bool(ma50 > ma50_prev) if (ma50 is not None and ma50_prev is not None) else None

    ma50_flags = [f for f in (_stock_above_ma(prices.get(r["code"]), 50) for r in stocks) if f is not None]
    ma200_flags = [f for f in (_stock_above_ma(prices.get(r["code"]), 200) for r in stocks) if f is not None]
    b50 = round(sum(ma50_flags) / len(ma50_flags) * 100, 1) if ma50_flags else None
    b200 = round(sum(ma200_flags) / len(ma200_flags) * 100, 1) if ma200_flags else None
    buys = sum(1 for r in stocks if (r.get("swing") or {}).get("signal") == "Buy")
    avoids = sum(1 for r in stocks if (r.get("swing") or {}).get("signal") == "Avoid")

    if above_ma50 and (above_ma200 is not False) and (b50 is None or b50 >= 45):
        state = "Bullish"
        guidance = ("Uptrend active: Nifty 50 is above its 50- and 200-day averages. Look for Leading and newly Improving "
                    "sectors with strong breadth and swing Buy setups.")
    elif (above_ma200 is False and above_ma50 is False) or (above_ma200 is False and b50 is not None and b50 < 35):
        state = "Bearish"
        guidance = ("Risk-off / Bearish tape: Nifty 50 is below key moving averages. Watch defensive sectors (Pharma, FMCG, IT) "
                    "and Gold/Silver for capital preservation, keep smaller size or cash, and track Improving sectors for early turns.")
    else:
        state = "Sideways"
        guidance = ("Sideways / Mixed tape: market trend is choppy. Prioritize Improving sectors turning up with volume surge "
                    "and high-RS stock holdouts rather than chasing extended names.")

    return {
        "state": state,
        "guidance": guidance,
        "nifty_price": round(px, 2),
        "nifty_ret_1d": _ret(c, 1),
        "nifty_ret_1w": _ret(c, 5),
        "nifty_ret_1m": _ret(c, 21),
        "nifty_ret_3m": _ret(c, 63),
        "ma50": _round(ma50),
        "ma200": _round(ma200),
        "above_ma50": above_ma50,
        "above_ma200": above_ma200,
        "ma50_rising": ma50_rising,
        "breadth_ma50_pct": b50,
        "breadth_ma200_pct": b200,
        "buy_count": buys,
        "avoid_count": avoids,
        "stock_total": len(stocks),
    }


def _sector_stock_rotations(codes: List[str], sector_df: Optional[pd.DataFrame], prices: Dict[str, pd.DataFrame],
                            stock_map: Dict[str, Dict]) -> Dict[str, Dict]:
    """Compute RRG quadrant, RS-Ratio, RS-Momentum, flow score, and 20d trail for each stock relative to its sector."""
    if sector_df is None or sector_df.empty:
        return {}
    out: Dict[str, Dict] = {}
    ranked = []
    for code in codes:
        if code not in stock_map:
            continue
        rrg = _compute_rrg_series(prices.get(code), sector_df)
        if rrg is None or len(rrg) < 25:
            continue
        c = rrg["close"]
        b = rrg["nifty"]  # sector close in this relative computation
        rs_r = float(rrg["rs_ratio"].iloc[-1])
        rs_m = float(rrg["rs_mom"].iloc[-1])
        n_pts = len(rrg)
        offsets = sorted({max(0, n_pts - 1 - off) for off in (20, 15, 10, 5, 0)})
        trail = [{"date": rrg.index[i].strftime("%Y-%m-%d"),
                  "rs_ratio": round(float(rrg["rs_ratio"].iloc[i]), 2),
                  "rs_momentum": round(float(rrg["rs_mom"].iloc[i]), 2)} for i in offsets]
        ex_1w = _excess(c, b, 5)
        ex_1m = _excess(c, b, 21)
        tv = rrg["tv"]
        tv60 = float(tv.tail(60).mean()) if len(tv) >= 20 else 0.0
        tv20 = float(tv.tail(20).mean()) if len(tv) >= 20 else 0.0
        tv_surge = round(tv20 / tv60, 2) if tv60 > 0 else None
        rot_score = (rs_r - 100.0) + 2.0 * (rs_m - 100.0)
        flow_score = ((rs_m - 100.0) * 2.5) + ((ex_1w or 0.0) * 0.5) + ((ex_1m or 0.0) * 0.2)
        if tv_surge is not None and tv_surge > 1.0:
            flow_score += min((tv_surge - 1.0) * 2.0, 1.5)
        item = {
            "code": code,
            "quadrant": _quadrant(rs_r, rs_m),
            "rs_ratio": round(rs_r, 2),
            "rs_momentum": round(rs_m, 2),
            "rotation_score": round(rot_score, 2),
            "flow_score": round(flow_score, 2),
            "excess_1w": ex_1w,
            "excess_1m": ex_1m,
            "tv_surge": tv_surge,
            "trail": trail,
        }
        ranked.append(item)
    ranked.sort(key=lambda x: x["rotation_score"], reverse=True)
    for i, item in enumerate(ranked, 1):
        code = item.pop("code")
        item["rank"] = i
        out[code] = item
    return out


def _build_entry(key: str, label: str, code: str, kind: str, index_key: Optional[str],
                 df: Optional[pd.DataFrame], nifty_df: Optional[pd.DataFrame],
                 codes: List[str], stock_map: Dict[str, Dict], prices: Dict[str, pd.DataFrame],
                 etf_row: Optional[Dict]) -> Optional[Dict]:
    rrg = _compute_rrg_series(df, nifty_df)
    if rrg is None or len(rrg) < 25:
        return None

    c = rrg["close"]
    b = rrg["nifty"]
    rs_r = float(rrg["rs_ratio"].iloc[-1])
    rs_m = float(rrg["rs_mom"].iloc[-1])

    # 20-session trail sampled every 5 sessions (plus today) so rotation arrows are readable
    n_pts = len(rrg)
    offsets = sorted({max(0, n_pts - 1 - off) for off in (20, 15, 10, 5, 0)})
    trail = [{"date": rrg.index[i].strftime("%Y-%m-%d"),
              "rs_ratio": round(float(rrg["rs_ratio"].iloc[i]), 2),
              "rs_momentum": round(float(rrg["rs_mom"].iloc[i]), 2)} for i in offsets]

    # Turnover / volume surge (5d and 20d avg vs 60d avg)
    tv = rrg["tv"]
    tv60 = float(tv.tail(60).mean()) if len(tv) >= 20 else 0.0
    tv20 = float(tv.tail(20).mean()) if len(tv) >= 20 else 0.0
    tv5 = float(tv.tail(5).mean()) if len(tv) >= 5 else 0.0
    tv_surge = round(tv20 / tv60, 2) if tv60 > 0 else None
    tv_surge_5d = round(tv5 / tv60, 2) if tv60 > 0 else None

    ret_1d = _ret(c, 1)
    ret_1w = _ret(c, 5)
    ret_1m = _ret(c, 21)
    ret_3m = _ret(c, 63)
    ret_6m = _ret(c, 126)
    ex_1w = _excess(c, b, 5)
    ex_1m = _excess(c, b, 21)
    ex_3m = _excess(c, b, 63)

    above_ma50 = bool(c.iloc[-1] > c.tail(50).mean()) if len(c) >= 50 else None
    above_ma200 = bool(c.iloc[-1] > c.tail(200).mean()) if len(c) >= 200 else None

    breadth = _sector_breadth(codes, stock_map, prices) if codes else {}
    # Composite rotation score used to rank sectors & detect rank shifts over 1D / 1W / 1M
    score_at = lambda idx: float((rrg["rs_ratio"].iloc[idx] - 100.0) + 2.0 * (rrg["rs_mom"].iloc[idx] - 100.0))  # noqa: E731
    rot_now = score_at(-1)
    rot_1d = score_at(-2) if len(rrg) >= 2 else None
    rot_1w = score_at(-6) if len(rrg) >= 6 else None
    rot_1m = score_at(-22) if len(rrg) >= 22 else None

    # Money flow score: short-term relative acceleration + RS-Momentum + turnover surge + breadth
    flow_score = ((rs_m - 100.0) * 2.5) + ((ex_1w or 0.0) * 0.6) + ((ex_1m or 0.0) * 0.25)
    if tv_surge is not None and tv_surge > 1.0:
        flow_score += min((tv_surge - 1.0) * 3.0, 2.0)

    quad = _quadrant(rs_r, rs_m)
    if (rs_m >= 100.2 and (ex_1w or 0) >= 0) or (quad in ("Improving", "Leading") and flow_score > 0.5):
        flow_state = "Inflow"
    elif (rs_m <= 99.8 and (ex_1w or 0) <= 0) or (quad in ("Weakening", "Lagging") and flow_score < -0.5):
        flow_state = "Outflow"
    else:
        flow_state = "Neutral"

    stock_rot = _sector_stock_rotations(codes, df, prices, stock_map) if codes else {}

    return {
        "key": key,
        "label": label,
        "code": code,
        "kind": kind,
        "index_key": index_key,
        "quadrant": quad,
        "flow_state": flow_state,
        "flow_score": round(flow_score, 2),
        "rs_ratio": round(rs_r, 2),
        "rs_momentum": round(rs_m, 2),
        "rotation_score": round(rot_now, 2),
        "_rot_1d": rot_1d,
        "_rot_1w": rot_1w,
        "_rot_1m": rot_1m,
        "price": _round(float(c.iloc[-1])),
        "ret_1d": ret_1d,
        "ret_1w": ret_1w,
        "ret_1m": ret_1m,
        "ret_3m": ret_3m,
        "ret_6m": ret_6m,
        "excess_1w": ex_1w,
        "excess_1m": ex_1m,
        "excess_3m": ex_3m,
        "above_ma50": above_ma50,
        "above_ma200": above_ma200,
        "tv_surge": tv_surge,
        "tv_surge_5d": tv_surge_5d,
        "traded_value_cr": etf_row.get("traded_value_cr") if etf_row else breadth.get("total_tv_cr"),
        "swing_signal": (etf_row or {}).get("swing", {}).get("signal"),
        "swing_score": (etf_row or {}).get("swing", {}).get("score"),
        "trail": trail,
        "breadth": breadth,
        "codes": codes,
        "stock_rot": stock_rot,
    }


def _assign_ranks(entries: List[Dict]) -> None:
    """Rank sectors today and 1D/1W/1M ago to show exact rank changes (inflow/outflow momentum)."""
    entries.sort(key=lambda x: x["rotation_score"], reverse=True)
    for i, e in enumerate(entries, 1):
        e["rank"] = i

    for suffix, field in (("1d", "_rot_1d"), ("1w", "_rot_1w"), ("1m", "_rot_1m")):
        with_hist = [e for e in entries if e.get(field) is not None]
        with_hist.sort(key=lambda x: x[field], reverse=True)
        prev_rank = {e["key"]: i for i, e in enumerate(with_hist, 1)}
        for e in entries:
            pr = prev_rank.get(e["key"])
            e[f"rank_{suffix}"] = pr
            e[f"rank_delta_{suffix}"] = (pr - e["rank"]) if pr is not None else None
            e.pop(field, None)


def build_rotation(scan: Dict, prices: Dict[str, pd.DataFrame], indices: Optional[Dict] = None) -> Dict:
    """Compute the full daily Sector Rotation payload from scanned stocks/ETFs, price bars, and NSE index memberships."""
    indices = indices if indices is not None else scan.get("indices") or {}
    nifty_df = prices.get(INDEX)
    stocks = scan.get("stocks") or []
    stock_map = {r["code"]: r for r in stocks}
    etf_map = {e["code"]: e for e in (scan.get("etfs") or [])}

    regime = _detect_regime(nifty_df, stocks, prices)

    sectors: List[Dict] = []
    seen_indices = set()

    # 1. All 13 Sector ETFs (actual tradeable ETF bars + linked NSE constituent stocks)
    for etf in ETFS:
        if etf.category != "Sector":
            continue
        idx_key = ETF_INDEX_MAP.get(etf.symbol)
        if idx_key:
            seen_indices.add(idx_key)
        codes = (indices.get(idx_key) or {}).get("codes", []) if idx_key else []
        entry = _build_entry(
            key=idx_key or etf.symbol.lower(),
            label=etf.tracks,
            code=etf.symbol,
            kind="ETF",
            index_key=idx_key,
            df=prices.get(etf.symbol),
            nifty_df=nifty_df,
            codes=codes,
            stock_map=stock_map,
            prices=prices,
            etf_row=etf_map.get(etf.symbol),
        )
        if entry:
            sectors.append(entry)

    # 2. Additional NSE Sectors without an ETF in ETFS (equal-weight constituent basket)
    for idx_key, label, group, _file in INDEX_LISTS:
        if group != "Sector" or idx_key in seen_indices:
            continue
        codes = (indices.get(idx_key) or {}).get("codes", [])
        if not codes:
            continue
        entry = _build_entry(
            key=idx_key,
            label=label,
            code=idx_key.upper(),
            kind="Index basket",
            index_key=idx_key,
            df=_basket_df(codes, prices),
            nifty_df=nifty_df,
            codes=codes,
            stock_map=stock_map,
            prices=prices,
            etf_row=None,
        )
        if entry:
            sectors.append(entry)

    _assign_ranks(sectors)

    # Attach top 4 stock candidates per sector (aligned with each stock's rotation phase)
    for s in sectors:
        s["candidates"] = _rank_sector_stocks(s["codes"], stock_map, regime["state"], s.get("stock_rot"), limit=4)

    # 3. Safe-haven / Size benchmarks (Gold, Silver, Midcap, Smallcap)
    benchmarks: List[Dict] = []
    for sym, label, bkind in BENCHMARK_CODES:
        entry = _build_entry(
            key=sym.lower(),
            label=label,
            code=sym,
            kind=bkind,
            index_key=None,
            df=prices.get(sym),
            nifty_df=nifty_df,
            codes=[],
            stock_map=stock_map,
            prices=prices,
            etf_row=etf_map.get(sym),
        )
        if entry:
            entry.pop("_rot_1d", None)
            entry.pop("_rot_1w", None)
            entry.pop("_rot_1m", None)
            benchmarks.append(entry)

    # 4. Money inflow / outflow lists & Top Trade Picks across leading/improving sectors
    inflows = sorted([s for s in sectors if s["flow_score"] > 0],
                     key=lambda x: x["flow_score"], reverse=True)
    outflows = sorted([s for s in sectors if s["flow_score"] <= 0],
                      key=lambda x: x["flow_score"])

    top_picks: List[Dict] = []
    seen_codes = set()
    # Prioritize Improving (early turn) and Leading sectors sorted by flow_score & rotation_score
    focus_sectors = sorted(
        [s for s in sectors if s["quadrant"] in ("Leading", "Improving")],
        key=lambda x: (1 if x["quadrant"] == "Improving" else 0, x["flow_score"]),
        reverse=True,
    )
    if not focus_sectors:
        # In severe bear markets where all equity sectors may be Weakening/Lagging, fall back to top 3 by RS/flow
        focus_sectors = sorted(sectors, key=lambda x: x["flow_score"], reverse=True)[:4]

    for s in focus_sectors:
        for cand in s["candidates"]:
            if cand["code"] in seen_codes:
                continue
            seen_codes.add(cand["code"])
            top_picks.append({
                **cand,
                "sector_key": s["key"],
                "sector_label": s["label"],
                "sector_code": s["code"],
                "sector_quadrant": s["quadrant"],
                "sector_rank": s["rank"],
            })

    # Clean up internal code list? Keep codes on each sector so the UI can show ALL stocks inside any clicked sector!
    return {
        "date": scan.get("date"),
        "regime": regime,
        "sectors": sectors,
        "benchmarks": benchmarks,
        "flows": {
            "inflows": [{"key": s["key"], "label": s["label"], "code": s["code"], "quadrant": s["quadrant"],
                         "flow_score": s["flow_score"], "rank": s["rank"], "rank_delta_1w": s["rank_delta_1w"],
                         "excess_1w": s["excess_1w"], "excess_1m": s["excess_1m"], "tv_surge": s["tv_surge"]}
                        for s in inflows],
            "outflows": [{"key": s["key"], "label": s["label"], "code": s["code"], "quadrant": s["quadrant"],
                          "flow_score": s["flow_score"], "rank": s["rank"], "rank_delta_1w": s["rank_delta_1w"],
                          "excess_1w": s["excess_1w"], "excess_1m": s["excess_1m"], "tv_surge": s["tv_surge"]}
                         for s in outflows],
        },
        "top_picks": top_picks[:16],
    }
