"""Alpha Desk: Single-portal high-conviction confluence engine.

Synthesizes all 5 scanner layers:
1. Trend & Price Action (Stage-2 >MA200, MA50>MA200, 52W High proximity, Swing score)
2. Multibagger DNA (ATR% >= 2.8%, mid/small-cap discovery liquidity, Up/Down volume accumulation)
3. Sector & Stock Rotation (JdK RRG Leading/Improving sector + Stock vs Sector leadership)
4. Value & Quality (ROE >= 15%, low D/E, Revenue/Earnings growth, OCF/PAT)
5. Sentiment & Event Safety (News + Analyst consensus, no imminent results trap)

Outputs:
- stage2_leaders: High-conviction Stage-2 uptrend + value + rotation + sentiment stocks
- turnarounds: Quality/improving stocks recovering from >20% drawdowns on accumulation
- top_sectors: Leading & Improving sectors/ETFs
- avoid_list: High Downfall Risk stocks to stay away from
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def _f(v) -> Optional[float]:
    try:
        if v is None:
            return None
        x = float(v)
        return None if x != x else x
    except (TypeError, ValueError):
        return None


def _round(v: Optional[float], d: int = 2) -> Optional[float]:
    x = _f(v)
    return round(x, d) if x is not None else None


def _tech_from_prices(df: Optional[pd.DataFrame]) -> Dict:
    if df is None or df.empty or len(df) < 50:
        return {}
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    px = float(c.iloc[-1])
    ma50 = float(c.tail(50).mean())
    ma200 = float(c.tail(200).mean()) if len(c) >= 200 else None
    high_52w = float(h.tail(252).max()) if len(h) >= 60 else float(h.max())
    dist_52w = round((px / high_52w - 1.0) * 100.0, 1) if high_52w > 0 else None
    return {
        "ma50": round(ma50, 2),
        "ma200": round(ma200, 2) if ma200 is not None else None,
        "above_ma50": px > ma50,
        "above_ma200": (px > ma200) if ma200 is not None else None,
        "golden_cross": (ma50 > ma200) if ma200 is not None else None,
        "dist_52w_pct": dist_52w,
    }


def _evaluate_dna(item: Dict, scan_row: Dict, tech: Dict) -> List[Dict]:
    sw = scan_row.get("swing") or {}
    f = item.get("fundamentals") or {}
    rt = item.get("rotation") or {}
    ev = scan_row.get("events") or {}
    ind = (item.get("industry") or "").lower()
    is_fin = "financial" in ind or "bank" in ind

    atr_pct = _f(sw.get("atr_pct"))
    tv_cr = _f(item.get("traded_value_cr"))
    ud_vol = _f(sw.get("ud_volume_ratio"))
    dist_52 = _f(tech.get("dist_52w_pct"))
    roe = _f(f.get("roe_pct"))
    de = _f(f.get("debt_to_equity"))
    rev_g = _f(f.get("rev_growth_pct"))
    eps_g = _f(f.get("eps_growth_pct"))
    pb = _f(f.get("pb"))
    sent = _f(item.get("sentiment_score")) or 50.0
    blocked = bool(ev.get("results_blocked"))

    sec_q = rt.get("sector_quadrant") or ""
    stk_q = rt.get("stock_quadrant") or ""

    checks = [
        {"key": "above_200", "label": "Stage-2 (>200-DMA)", "pass": tech.get("above_ma200") is True},
        {"key": "golden", "label": "MA50 > MA200", "pass": tech.get("golden_cross") is True},
        {"key": "near_high", "label": "Near 52W High (<=15%)", "pass": dist_52 is not None and dist_52 >= -15.0},
        {"key": "atr", "label": "Active Beta (ATR >= 2.8%)", "pass": atr_pct is not None and atr_pct >= 2.8},
        {"key": "liquidity", "label": "Mid-Cap Sweet Spot (₹10–150 Cr)", "pass": tv_cr is not None and 10.0 <= tv_cr <= 150.0},
        {"key": "accum", "label": "Accumulation (Up/Dn Vol >= 1.1x)", "pass": ud_vol is not None and ud_vol >= 1.1},
        {"key": "rotation", "label": "Sector & Stock Tailwind", "pass": sec_q in ("Improving", "Leading") and stk_q in ("Improving", "Leading")},
        {
            "key": "fundamentals",
            "label": "Quality + Growth Engine",
            "pass": (
                (roe is not None and roe >= 15.0)
                and ((rev_g is not None and rev_g >= 12.0) or (eps_g is not None and eps_g >= 15.0))
                and ((pb is not None and pb <= 3.5) if is_fin else (de is None or de <= 0.75))
            ),
        },
        {"key": "sentiment", "label": "Sentiment >= 50 & Event-Safe", "pass": sent >= 50.0 and not blocked},
    ]
    return checks


def build_alpha_desk(
    scan: Dict,
    rotation: Dict,
    value_rotation: Dict,
    prices: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict:
    """Build the single-portal Alpha Desk payload from all scanner layers."""
    scan_by_code = {s["code"]: s for s in (scan.get("stocks") or [])}
    prices = prices or {}

    # Combine items and bear_items by code so every scored stock is available
    vr_by_code: Dict[str, Dict] = {}
    for x in (value_rotation.get("items") or []) + (value_rotation.get("bear_items") or []):
        if x["code"] not in vr_by_code:
            vr_by_code[x["code"]] = x

    stage2_leaders: List[Dict] = []
    turnarounds: List[Dict] = []

    for code, item in vr_by_code.items():
        s = scan_by_code.get(code)
        if not s or s.get("stale"):
            continue
        sw = s.get("swing") or {}
        tech = _tech_from_prices(prices.get(code))
        # Fallback if prices dict wasn't passed (e.g. unit test or offline rebuild from JSON)
        if not tech:
            ma_st = s.get("ma_status") or {}
            tech = {
                "ma50": _f(sw.get("ma50")) or _f(ma_st.get("ma50")),
                "ma200": _f(sw.get("ma200")) or _f(ma_st.get("ma200")),
                "above_ma50": sw.get("above_ma50"),
                "above_ma200": sw.get("above_ma200"),
                "golden_cross": sw.get("golden_cross"),
                "dist_52w_pct": _f(sw.get("dist_52w_pct")),
            }

        checks = _evaluate_dna(item, s, tech)
        dna_pass = sum(1 for c in checks if c["pass"])
        dna_pct = (dna_pass / len(checks)) * 100.0

        val_sc = _f(item.get("value_score")) or 0.0
        rot_sc = _f(item.get("rotation_score")) or 0.0
        sent_sc = _f(item.get("sentiment_score")) or 50.0
        sw_sc = _f(sw.get("score")) or 50.0

        confluence = round(0.30 * dna_pct + 0.25 * val_sc + 0.25 * rot_sc + 0.20 * (0.5 * sw_sc + 0.5 * sent_sc), 1)

        px = _f(item.get("price")) or 0.0
        atr14 = _f(sw.get("atr14"))
        atr_stop = round(px - 2.2 * atr14, 2) if (px > 0 and atr14 is not None) else None
        sw_stop = _f(sw.get("stop"))
        init_stop = max([v for v in (atr_stop, sw_stop) if v is not None], default=None)

        entry_obj = {
            **item,
            "dna_passed": dna_pass,
            "dna_total": len(checks),
            "dna_checks": checks,
            "confluence_score": confluence,
            "tech": tech,
            "atr_pct": _round(sw.get("atr_pct"), 2),
            "ud_volume_ratio": _round(sw.get("ud_volume_ratio"), 2),
            "ride_plan": {
                "entry": _round(sw.get("entry") or px),
                "initial_stop": _round(init_stop),
                "ride_trail_ma50": _round(tech.get("ma50")),
                "target1": _round(sw.get("target1")),
                "setup": sw.get("setup_text") or sw.get("setup"),
            },
        }

        bear_sc = _f(item.get("bear_score")) or 0.0
        if bear_sc >= 50:
            continue

        above_200 = tech.get("above_ma200")
        dist_52 = _f(tech.get("dist_52w_pct"))
        r1m = _f(item.get("ret_1m")) or 0.0
        ud_v = _f(sw.get("ud_volume_ratio")) or 0.0

        if above_200 is True or (above_200 is None and sw_sc >= 55):
            stage2_leaders.append(entry_obj)
        elif (above_200 is False or (dist_52 is not None and dist_52 < -20.0)) and r1m > 0 and ud_v >= 1.05 and val_sc >= 45:
            turnarounds.append(entry_obj)

    stage2_leaders.sort(key=lambda x: (x["confluence_score"], x["dna_passed"]), reverse=True)
    turnarounds.sort(key=lambda x: (x["confluence_score"], x["value_score"]), reverse=True)

    top_sectors = [
        {
            "label": sec.get("label"),
            "code": sec.get("code"),
            "quadrant": sec.get("quadrant"),
            "flow_state": sec.get("flow_state"),
            "ret_1m": sec.get("ret_1m"),
            "ret_3m": sec.get("ret_3m"),
            "rotation_score": sec.get("rotation_score"),
        }
        for sec in (rotation.get("sectors") or [])
        if sec.get("quadrant") in ("Leading", "Improving")
    ][:6]

    avoid_list = (value_rotation.get("bear_items") or [])[:12]

    return {
        "date": value_rotation.get("date") or scan.get("date"),
        "regime": rotation.get("regime"),
        "summary": {
            "stage2_count": len(stage2_leaders),
            "high_dna_count": sum(1 for x in stage2_leaders if x["dna_passed"] >= 7),
            "turnaround_count": len(turnarounds),
            "bear_avoid_count": value_rotation.get("bear_risk_count") or len(avoid_list),
        },
        "top_sectors": top_sectors,
        "stage2_leaders": stage2_leaders[:40],
        "turnarounds": turnarounds[:20],
        "avoid_list": avoid_list,
    }
