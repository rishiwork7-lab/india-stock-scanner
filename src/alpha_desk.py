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

from .fair_value_flow import (
    compute_fair_value,
    compute_sepa_check,
    compute_volume_profile,
    detect_sweeps_and_fvg,
)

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
    v = df["volume"].astype(float) if "volume" in df.columns else None
    px = float(c.iloc[-1])
    ma50 = float(c.tail(50).mean())
    ma200 = float(c.tail(200).mean()) if len(c) >= 200 else None
    high_52w = float(h.tail(252).max()) if len(h) >= 60 else float(h.max())
    high_20 = float(h.iloc[-21:-1].max()) if len(h) >= 21 else None
    high_50 = float(h.iloc[-51:-1].max()) if len(h) >= 51 else None
    vol_surge = None
    if v is not None and len(v) >= 21:
        avg20 = float(v.iloc[-21:-1].mean())
        if avg20 > 0:
            vol_surge = round(float(v.iloc[-1]) / avg20, 2)
    dist_52w = round((px / high_52w - 1.0) * 100.0, 1) if high_52w > 0 else None
    return {
        "ma50": round(ma50, 2),
        "ma200": round(ma200, 2) if ma200 is not None else None,
        "above_ma50": px > ma50,
        "above_ma200": (px > ma200) if ma200 is not None else None,
        "golden_cross": (ma50 > ma200) if ma200 is not None else None,
        "dist_52w_pct": dist_52w,
        "brk_20d": (px > high_20) if high_20 is not None else False,
        "brk_50d": (px > high_50) if high_50 is not None else False,
        "vol_surge": vol_surge,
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

    # Combine all scored stocks so every stock in Scanner gets Fair Value, Volume Profile, Sweeps & Strategy
    vr_by_code: Dict[str, Dict] = {}
    for x in (value_rotation.get("all_items") or value_rotation.get("items") or []) + (value_rotation.get("bear_items") or []):
        if x["code"] not in vr_by_code:
            vr_by_code[x["code"]] = x

    stage2_leaders: List[Dict] = []
    compounder_gems: List[Dict] = []
    turnarounds: List[Dict] = []
    intel_map: Dict[str, Dict] = {}

    stocks_list = scan.get("stocks") or []
    fresh_count = sum(1 for s in stocks_list if not s.get("stale"))
    enforce_fresh = fresh_count >= max(1, len(stocks_list) // 2)

    for code, item in vr_by_code.items():
        s = scan_by_code.get(code)
        if not s or (enforce_fresh and s.get("stale")):
            continue
        sw = s.get("swing") or {}
        df_px = prices.get(code)
        tech = _tech_from_prices(df_px)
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

        px = _f(item.get("price")) or 0.0
        sn_meta = item.get("sentiment") or {}
        fv_input = {
            **(item.get("fundamentals") or {}),
            "analyst_target": sn_meta.get("analyst_target"),
            "analyst_count": sn_meta.get("analyst_count"),
        }
        fv_data = compute_fair_value(px, fv_input, item.get("industry") or "")
        vp_data = compute_volume_profile(df_px)
        swp_data = detect_sweeps_and_fvg(df_px)
        sepa_data = compute_sepa_check(df_px)
        tech["sepa"] = sepa_data.get("sepa", False) or (
            tech.get("above_ma200") is True and tech.get("golden_cross") is True and (tech.get("dist_52w_pct") or -99) >= -25.0
        )

        checks = _evaluate_dna(item, s, tech)
        dna_pass = sum(1 for c in checks if c["pass"])
        dna_pct = (dna_pass / len(checks)) * 100.0

        val_sc = _f(item.get("value_score")) or 0.0
        rot_sc = _f(item.get("rotation_score")) or 0.0
        sent_sc = _f(item.get("sentiment_score")) or 50.0
        sw_sc = _f(sw.get("score")) or 50.0

        confluence = round(0.30 * dna_pct + 0.25 * val_sc + 0.25 * rot_sc + 0.20 * (0.5 * sw_sc + 0.5 * sent_sc), 1)

        atr14 = _f(sw.get("atr14"))
        atr_stop = round(px - 2.2 * atr14, 2) if (px > 0 and atr14 is not None) else None
        sw_stop = _f(sw.get("stop"))
        init_stop = max([v for v in (atr_stop, sw_stop) if v is not None], default=None)
        if init_stop is None and px > 0:
            init_stop = round(px * 0.92, 2)

        # Optimal Buy Zone using Volume Profile (POC / VAL) & Active FVG / Sweep
        poc = _f(vp_data.get("poc"))
        val = _f(vp_data.get("val"))
        vah = _f(vp_data.get("vah"))
        fvg = swp_data.get("active_fvg")
        bull_swp = swp_data.get("latest_bull_sweep")

        buy_price = _f(sw.get("entry")) or px
        buy_note = "Breakout / Market Entry"
        if not (tech.get("brk_20d") or tech.get("brk_50d")) and px > 0:
            if fvg and fvg["top"] <= px and (px - fvg["top"]) / px <= 0.06:
                buy_price = fvg["top"]
                buy_note = f"Pullback to FVG (₹{fvg['bottom']}–₹{fvg['top']})"
            elif poc and poc <= px and (px - poc) / px <= 0.06:
                buy_price = poc
                buy_note = f"Pullback to Volume POC (₹{poc})"
            elif val and val <= px and (px - val) / px <= 0.07:
                buy_price = val
                buy_note = f"Pullback to Value Area Low (₹{val})"
        elif bull_swp:
            buy_note = f"Post-Sweep Reclaim ({bull_swp['date']} @ ₹{bull_swp['level']})"

        # Anchor stop below swept low if close enough
        if bull_swp and bull_swp["level"] < buy_price and (buy_price - bull_swp["level"]) / buy_price <= 0.11:
            init_stop = round(bull_swp["level"] * 0.985, 2)

        entry_px = buy_price or px
        risk_val = max(0.01, entry_px - init_stop) if init_stop else entry_px * 0.08
        risk_pct = round((risk_val / entry_px) * 100.0, 1) if entry_px > 0 else None
        t1 = _f(sw.get("target1")) or round(entry_px + 2.0 * risk_val, 2)
        if vah and vah > entry_px * 1.04 and vah > t1:
            t1 = round(vah, 2)
        t2 = _f(sw.get("target2")) or round(entry_px + 3.5 * risk_val, 2)
        fv_px = _f(fv_data.get("fair_value"))
        if fv_px and fv_px > t2:
            t2 = round(fv_px, 2)

        atr_p = _f(sw.get("atr_pct")) or 0.0
        ud_v = _f(sw.get("ud_volume_ratio")) or 0.0
        tv_cr = _f(item.get("traded_value_cr")) or 0.0
        sec_q = (item.get("rotation") or {}).get("sector_quadrant") or ""
        vel_bonus = (
            (10.0 if tech.get("brk_50d") else 6.0 if tech.get("brk_20d") else 0.0)
            + (6.0 if atr_p >= 3.5 else 3.0 if atr_p >= 2.8 else 0.0)
            + (5.0 if ud_v >= 1.3 else 2.0 if ud_v >= 1.1 else 0.0)
            + (5.0 if sec_q in ("Leading", "Improving") else 0.0)
            + (4.0 if (fv_data.get("mos_pct") or 0) >= 10.0 else 0.0)
        )
        velocity_score = round(min(100.0, confluence * 0.75 + vel_bonus), 1)

        # Backtest-grounded categorization & expected return horizon
        is_compounder = (
            bool(tech.get("sepa"))
            and atr_p >= 3.0
            and tv_cr <= 80.0
            and sec_q in ("Leading", "Improving")
            and val_sc >= 45.0
        )
        is_velocity_1m = (
            (tech.get("brk_20d") or tech.get("brk_50d"))
            and atr_p >= 3.5
            and ud_v >= 1.2
            and sec_q in ("Leading", "Improving")
            and tech.get("above_ma200") is True
        )

        if is_compounder and is_velocity_1m:
            horizon_tag = "1Y Gem + 1M Breakout"
            exp_return = "10–15% (1M) · +52% avg / 100%+ potential (12M)"
            thesis = "Passes both Minervini SEPA + Mid-Cap Tailwind (t=+8.9) and 20d Accumulation Breakout (t=+4.8)."
        elif is_compounder:
            horizon_tag = "1Y Compounder Gem (100%+)"
            exp_return = "+52% avg · 18% hit 100%+ (10–15M hold)"
            thesis = "SEPA Stage-2 uptrend + ATR>=3% + Mid-Cap discovery + Improving/Leading sector (low-churn hold)."
        elif is_velocity_1m:
            horizon_tag = "1M–3M Velocity Breakout"
            exp_return = "10–15%+ target (1–3M swing)"
            thesis = "20d/50d Breakout + ATR>=3.5% + Up/Dn Vol>=1.2x inside Leading/Improving sector."
        elif tech.get("above_ma200") is True:
            horizon_tag = "Stage-2 Core Leader"
            exp_return = "+25–40% (6–12M trend ride)"
            thesis = "Established Stage-2 uptrend with solid Value + Rotation alignment."
        else:
            horizon_tag = "Turnaround / Re-Rating"
            exp_return = "+15–30% (mean-reversion leg)"
            thesis = "Recovering from >20% drawdown on rising accumulation."

        entry_obj = {
            **item,
            "dna_passed": dna_pass,
            "dna_total": len(checks),
            "dna_checks": checks,
            "confluence_score": confluence,
            "velocity_score": velocity_score,
            "horizon_tag": horizon_tag,
            "expected_return": exp_return,
            "thesis": thesis,
            "is_compounder": is_compounder,
            "tech": tech,
            "fair_value": fv_data,
            "volume_profile": vp_data,
            "liquidity": swp_data,
            "atr_pct": _round(sw.get("atr_pct"), 2),
            "ud_volume_ratio": _round(sw.get("ud_volume_ratio"), 2),
            "ride_plan": {
                "entry": _round(entry_px),
                "buy_note": buy_note,
                "initial_stop": _round(init_stop),
                "risk_pct": risk_pct,
                "ride_trail_ma50": _round(tech.get("ma50")),
                "target1": _round(t1),
                "target2": _round(t2),
                "rr_ratio": round((t1 - entry_px) / risk_val, 1) if risk_val > 0 else None,
                "setup": sw.get("setup_text") or sw.get("setup"),
            },
        }

        bear_sc = _f(item.get("bear_score")) or 0.0
        intel_map[code] = {
            "fv": fv_data.get("fair_value"),
            "mos": fv_data.get("mos_pct"),
            "verdict": fv_data.get("verdict"),
            "poc": vp_data.get("poc"),
            "val": vp_data.get("val"),
            "vah": vp_data.get("vah"),
            "sweep": bull_swp,
            "sweeps": swp_data.get("sweeps") or [],
            "fvg": fvg,
            "buy": entry_obj["ride_plan"]["entry"],
            "buy_note": buy_note,
            "stop": entry_obj["ride_plan"]["initial_stop"],
            "risk_pct": risk_pct,
            "t1": entry_obj["ride_plan"]["target1"],
            "t2": entry_obj["ride_plan"]["target2"],
            "rr": entry_obj["ride_plan"]["rr_ratio"],
            "trail": entry_obj["ride_plan"]["ride_trail_ma50"],
            "tag": horizon_tag,
            "exp": exp_return,
            "thesis": thesis,
            "val_sc": item.get("value_score"),
            "rot_sc": item.get("rotation_score"),
            "sent_sc": item.get("sentiment_score"),
            "sent_lbl": item.get("sentiment_label"),
            "bear_sc": bear_sc,
            "conf": confluence,
            "vel": velocity_score,
            "dna": f"{dna_pass}/{len(checks)}",
        }
        if bear_sc >= 50:
            continue

        above_200 = tech.get("above_ma200")
        dist_52 = _f(tech.get("dist_52w_pct"))
        r1m = _f(item.get("ret_1m")) or 0.0
        ud_v_chk = _f(sw.get("ud_volume_ratio")) or 0.0

        if is_compounder:
            compounder_gems.append(entry_obj)
        if above_200 is True or (above_200 is None and sw_sc >= 55):
            stage2_leaders.append(entry_obj)
        elif (above_200 is False or (dist_52 is not None and dist_52 < -20.0)) and r1m > 0 and ud_v_chk >= 1.05 and val_sc >= 45:
            turnarounds.append(entry_obj)

    stage2_leaders.sort(key=lambda x: (x["confluence_score"], x["dna_passed"]), reverse=True)
    compounder_gems.sort(key=lambda x: (x["confluence_score"], x["value_score"]), reverse=True)
    turnarounds.sort(key=lambda x: (x["confluence_score"], x["value_score"]), reverse=True)

    # Radar 1: 10%+ Upcoming Month Radar (High-beta Stage-2 + Sector tailwind + Accumulation/Breakout)
    ten_pct_radar = [
        x for x in stage2_leaders
        if (x.get("atr_pct") or 0) >= 2.8
        and (x.get("ud_volume_ratio") or 0) >= 1.1
        and ((x.get("rotation") or {}).get("sector_quadrant") in ("Improving", "Leading"))
        and ((x.get("dna_passed") or 0) >= 6 or (x.get("tech") or {}).get("brk_20d") or (x.get("tech") or {}).get("brk_50d"))
    ]
    ten_pct_radar.sort(key=lambda x: (x["velocity_score"], x["confluence_score"]), reverse=True)
    if len(ten_pct_radar) < 10:
        seen_10 = {x["code"] for x in ten_pct_radar}
        for x in sorted(stage2_leaders, key=lambda r: r["velocity_score"], reverse=True):
            if x["code"] not in seen_10 and (x.get("atr_pct") or 0) >= 2.5:
                ten_pct_radar.append(x)
                seen_10.add(x["code"])
            if len(ten_pct_radar) >= 15:
                break

    # Radar 2: Best 6 Max-Return Entries (top 6 diversified, max 2 per sector, event-safe)
    best_six: List[Dict] = []
    b5_sec: Dict[str, int] = {}
    for x in ten_pct_radar + stage2_leaders:
        if len(best_six) >= 6:
            break
        code = x["code"]
        if any(b["code"] == code for b in best_six):
            continue
        s = scan_by_code.get(code) or {}
        if (s.get("events") or {}).get("results_blocked"):
            continue
        sk = ((x.get("rotation") or {}).get("sector_label")) or x.get("industry") or code
        if b5_sec.get(sk, 0) >= 2:
            continue
        b5_sec[sk] = b5_sec.get(sk, 0) + 1
        best_six.append(x)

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
            "compounder_count": len(compounder_gems),
            "high_dna_count": sum(1 for x in stage2_leaders if x["dna_passed"] >= 7),
            "ten_pct_radar_count": len(ten_pct_radar),
            "best_five_count": len(best_six),
            "turnaround_count": len(turnarounds),
            "bear_avoid_count": value_rotation.get("bear_risk_count") or len(avoid_list),
        },
        "top_sectors": top_sectors,
        "best_five": best_six,
        "best_six": best_six,
        "ten_pct_radar": ten_pct_radar[:25],
        "compounder_gems": compounder_gems[:25],
        "stage2_leaders": stage2_leaders[:40],
        "turnarounds": turnarounds[:20],
        "avoid_list": avoid_list,
        "intel": intel_map,
    }
