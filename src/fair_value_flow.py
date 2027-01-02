"""Fair Value, Volume Profile (Order-Flow Proxy), Liquidity Sweeps & FVG engine.

Computes for any stock:
1. Fundamental Fair Value (blending Earnings/GARP, ROE-adjusted Book, and Analyst Consensus)
   -> Fair Value price (₹), Margin of Safety %, and Valuation Verdict.
2. Volume Profile (90-session POC, VAH, VAL) -> where institutions traded the most volume.
3. Liquidity Sweeps (Bullish/Bearish stop-hunt + reclaim on volume >= 1.15x).
4. Fair Value Gaps (unfilled 3-candle bullish institutional imbalance zones).
5. Exact Entry / Buy Zone, Stop-Loss, and Horizon-based Expected Return (1M vs 12M).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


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


def compute_fair_value(price: float, fd: Dict, industry: str = "") -> Dict:
    """Compute blended intrinsic Fair Value (₹) and Margin of Safety %."""
    if not price or price <= 0 or not fd:
        return {"fair_value": None, "mos_pct": None, "verdict": "No Data", "components": {}}

    is_fin = "financial" in (industry or "").lower() or "bank" in (industry or "").lower()
    pe = _f(fd.get("pe") or fd.get("pe_ratio"))
    fpe = _f(fd.get("forward_pe"))
    pb = _f(fd.get("pb") or fd.get("pb_ratio"))
    roe = _f(fd.get("roe_pct"))
    rev_g = _f(fd.get("rev_growth_pct")) or 0.0
    eps_g = _f(fd.get("eps_growth_pct")) or 0.0
    target = _f(fd.get("analyst_target")) or _f(fd.get("analyst_target_mean"))
    a_cnt = _f(fd.get("analyst_count")) or 0

    comps: Dict[str, float] = {}

    # 1. Earnings / GARP Fair Value (require revenue confirmation for high-multiple expansion)
    if pe is not None and 2.0 < pe < 150.0:
        eps = price / pe
        eff_eps_g = min(eps_g, max(0.0, rev_g) + 5.0) if rev_g < 5.0 else eps_g
        growth_blend = max(0.0, min(25.0, 0.55 * max(0.0, rev_g) + 0.45 * max(0.0, eff_eps_g)))
        base_pe = 14.0 if is_fin else 16.0
        raw_fair_pe = min(30.0, base_pe + growth_blend * 0.45)
        # Anchor to current P/E regime so low-multiple cyclicals/utilities don't get assigned 2.5x P/E
        ref_pe = fpe if (fpe is not None and 2.0 < fpe < 120.0) else pe
        fair_pe = min(raw_fair_pe, max(14.0, ref_pe * 1.40))
        comps["earnings_fv"] = round(eps * fair_pe, 2)

    # 2. ROE-Adjusted Book Fair Value
    if pb is not None and 0.2 < pb < 30.0:
        bvps = price / pb
        roe_eff = roe if (roe is not None and roe > 0) else 12.0
        fair_pb = max(0.9, min(4.0, (roe_eff / 12.0) * 1.35))
        comps["book_fv"] = round(bvps * fair_pb, 2)

    # 3. Analyst Consensus Target
    if target is not None and target > 0 and a_cnt >= 2:
        comps["analyst_fv"] = round(target, 2)

    if not comps:
        return {"fair_value": None, "mos_pct": None, "verdict": "No Data", "components": {}}

    weights: Dict[str, float] = {}
    if is_fin:
        if "book_fv" in comps:
            weights["book_fv"] = 0.40
        if "analyst_fv" in comps:
            weights["analyst_fv"] = 0.45
        if "earnings_fv" in comps:
            weights["earnings_fv"] = 0.15
    else:
        if "analyst_fv" in comps:
            weights["analyst_fv"] = 0.50
            if "earnings_fv" in comps:
                weights["earnings_fv"] = 0.30
            if "book_fv" in comps:
                weights["book_fv"] = 0.20
        else:
            if "earnings_fv" in comps:
                weights["earnings_fv"] = 0.60
            if "book_fv" in comps:
                weights["book_fv"] = 0.40

    w_sum = sum(weights[k] for k in comps)
    fv = sum(comps[k] * weights[k] for k in comps) / w_sum
    mos = ((fv / price) - 1.0) * 100.0
    verdict = "Undervalued" if mos >= 12.0 else ("Overvalued" if mos <= -10.0 else "Fairly Priced")
    return {
        "fair_value": round(fv, 2),
        "mos_pct": round(mos, 1),
        "verdict": verdict,
        "components": comps,
    }


def compute_volume_profile(df: Optional[pd.DataFrame], lookback: int = 90, bins: int = 24) -> Dict:
    """Compute Volume Profile (POC, VAH, VAL) over the last `lookback` sessions."""
    if df is None or df.empty or len(df) < 30:
        return {}
    sub = df.tail(lookback).copy()
    lo = float(sub["low"].min())
    hi = float(sub["high"].max())
    if hi <= lo:
        return {}

    edges = np.linspace(lo, hi, bins + 1)
    mids = (edges[:-1] + edges[1:]) / 2.0
    vol_bins = np.zeros(bins, dtype=float)

    closes = sub["close"].astype(float).values
    vols = sub["volume"].astype(float).values
    for c, v in zip(closes, vols):
        idx = min(bins - 1, max(0, int((c - lo) / (hi - lo) * bins)))
        vol_bins[idx] += c * v  # traded value per price level

    total_v = float(vol_bins.sum())
    if total_v <= 0:
        return {}

    poc_idx = int(np.argmax(vol_bins))
    poc = round(float(mids[poc_idx]), 2)

    # Expand outward from POC until 70% of traded value is captured
    lo_i = hi_i = poc_idx
    acc = vol_bins[poc_idx]
    target = 0.70 * total_v
    while acc < target and (lo_i > 0 or hi_i < bins - 1):
        left_v = vol_bins[lo_i - 1] if lo_i > 0 else -1.0
        right_v = vol_bins[hi_i + 1] if hi_i < bins - 1 else -1.0
        if right_v >= left_v and hi_i < bins - 1:
            hi_i += 1
            acc += vol_bins[hi_i]
        elif lo_i > 0:
            lo_i -= 1
            acc += vol_bins[lo_i]
        else:
            break

    return {
        "poc": poc,
        "val": round(float(edges[lo_i]), 2),
        "vah": round(float(edges[hi_i + 1]), 2),
    }


def detect_sweeps_and_fvg(df: Optional[pd.DataFrame], lookback: int = 45) -> Dict:
    """Detect recent Bullish/Bearish Liquidity Sweeps and active Bullish Fair Value Gaps."""
    if df is None or df.empty or len(df) < 30:
        return {"sweeps": [], "latest_bull_sweep": None, "active_fvg": None}

    d = df.tail(lookback + 20).reset_index(drop=True)
    vols = d["volume"].astype(float)
    avg20 = vols.rolling(20).mean().shift(1)
    prior_lo15 = d["low"].astype(float).rolling(15).min().shift(1)
    prior_hi15 = d["high"].astype(float).rolling(15).max().shift(1)

    sweeps: List[Dict] = []
    start_i = max(20, len(d) - lookback)
    for i in range(start_i, len(d)):
        lo_p = _f(prior_lo15.iloc[i])
        hi_p = _f(prior_hi15.iloc[i])
        av = _f(avg20.iloc[i])
        v = _f(d["volume"].iloc[i]) or 0.0
        vx = round(v / av, 2) if (av and av > 0) else 1.0
        l_i = float(d["low"].iloc[i])
        h_i = float(d["high"].iloc[i])
        c_i = float(d["close"].iloc[i])
        dt = str(d["date"].iloc[i])[:10]

        if lo_p is not None and l_i < lo_p and c_i > lo_p and vx >= 1.15:
            sweeps.append({"date": dt, "type": "bull", "level": round(lo_p, 2), "close": round(c_i, 2), "vol_x": vx})
        elif hi_p is not None and h_i > hi_p and c_i < hi_p and vx >= 1.15:
            sweeps.append({"date": dt, "type": "bear", "level": round(hi_p, 2), "close": round(c_i, 2), "vol_x": vx})

    bull_sweeps = [s for s in sweeps if s["type"] == "bull"]
    latest_bull = bull_sweeps[-1] if bull_sweeps else None

    # Active unfilled bullish FVG in last 30 sessions
    active_fvg = None
    fvg_start = max(2, len(d) - 30)
    for i in range(len(d) - 1, fvg_start - 1, -1):
        h_prev2 = float(d["high"].iloc[i - 2])
        l_cur = float(d["low"].iloc[i])
        if l_cur > h_prev2 * 1.003:  # meaningful gap >0.3%
            # Check if unfilled by subsequent candles
            sub_low = float(d["low"].iloc[i:].min())
            if sub_low > h_prev2:
                active_fvg = {"bottom": round(h_prev2, 2), "top": round(l_cur, 2)}
                break

    return {
        "sweeps": sweeps[-6:],
        "latest_bull_sweep": latest_bull,
        "active_fvg": active_fvg,
    }


def compute_sepa_check(df: Optional[pd.DataFrame]) -> Dict:
    """Check Minervini SEPA Trend Template (Price > MA50 > MA150 > MA200, MA200 rising)."""
    if df is None or df.empty or len(df) < 220:
        return {"sepa": False, "ma150": None, "ma200_rising": None}
    c = df["close"].astype(float)
    px = float(c.iloc[-1])
    ma50 = float(c.tail(50).mean())
    ma150 = float(c.tail(150).mean())
    ma200 = float(c.tail(200).mean())
    ma200_prev20 = float(c.iloc[-220:-20].mean())
    ma200_rising = ma200 > ma200_prev20
    sepa = (px > ma50 > ma150 > ma200) and ma200_rising
    return {"sepa": sepa, "ma150": round(ma150, 2), "ma200_rising": ma200_rising}
