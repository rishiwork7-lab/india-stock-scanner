"""Monthly Capital Allocator: Top-down decision engine for where money grows fastest now.

Synthesizes:
1. Gate 1 (Macro & Regime Sizing): Global Markets (DXY, Brent, VIX) + India Regime (Nifty 50 trend)
   -> sets Equity vs. Gold vs. Cash target weights.
2. Gate 2 (Fastest-Growing Markets & Sectors): Top global markets + Top Leading/Improving Indian sectors.
3. Gate 3 (Concentrated 6-Slot Equity Selection): Picks top 6 Stage-2 leaders from Alpha Desk
   (DNA + Value + Rotation + Sentiment, Bear Risk < 45, max 2 per sector) with Entry, Initial Stop,
   and 50-DMA Ride Trail.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def _f(v) -> Optional[float]:
    try:
        if v is None:
            return None
        x = float(v)
        return None if x != x else x
    except (TypeError, ValueError):
        return None


def build_monthly_allocator(
    scan: Dict,
    rotation: Dict,
    alpha_desk: Dict,
    global_markets: Optional[Dict] = None,
    capital: float = 100_000.0,
) -> Dict:
    """Produce the Monthly Capital Allocator payload and condition specifications."""
    gm = global_markets or {}
    gm_by_code = {x["code"]: x for x in (gm.get("items") or [])}
    reg = rotation.get("regime") or {}
    reg_state = reg.get("state") or "Sideways"

    dxy = gm_by_code.get("DXY") or {}
    brent = gm_by_code.get("BRENT") or {}
    vix = gm_by_code.get("VIX") or {}
    nifty_gm = gm_by_code.get("NIFTY50") or {}

    dxy_1m = _f(dxy.get("ret_1m"))
    brent_1m = _f(brent.get("ret_1m"))
    vix_px = _f(vix.get("price"))

    # Gate 1: Regime & Macro Sizing
    macro_headwinds = 0
    if dxy_1m is not None and dxy_1m > 1.5:
        macro_headwinds += 1
    if brent_1m is not None and brent_1m > 5.0:
        macro_headwinds += 1
    if vix_px is not None and vix_px >= 20.0:
        macro_headwinds += 1

    if reg_state == "Bearish":
        mode = "Defensive (Risk-Off)"
        eq_target_pct, gold_target_pct, cash_target_pct = 30.0, 30.0, 40.0
        max_slots = 2
    elif reg_state == "Bullish" and macro_headwinds <= 1:
        mode = "Aggressive Growth (Risk-On)"
        eq_target_pct, gold_target_pct, cash_target_pct = 90.0, 10.0, 0.0
        max_slots = 6
    else:
        mode = "Selective Rotation (Balanced)"
        eq_target_pct, gold_target_pct, cash_target_pct = 72.0, 18.0, 10.0
        max_slots = 6

    # Gate 2: Fastest-growing markets & Indian sectors
    top_global = (gm.get("going_up") or [])[:3]
    top_sectors = (alpha_desk.get("top_sectors") or [])[:4]

    # Gate 3: Select concentrated 6-slot stock picks (max 2 per sector)
    scan_by_code = {s["code"]: s for s in (scan.get("stocks") or [])}
    etfs = {e["code"]: e for e in (scan.get("etfs") or [])}

    pool = list(alpha_desk.get("stage2_leaders") or [])
    chosen: List[Dict] = []
    sec_counts: Dict[str, int] = {}

    def _try_pick(item: Dict) -> bool:
        code = item["code"]
        if any(c["code"] == code for c in chosen):
            return False
        s = scan_by_code.get(code) or {}
        if (s.get("events") or {}).get("results_blocked"):
            return False
        if (_f(item.get("bear_score")) or 0.0) >= 45.0:
            return False
        if (_f(item.get("value_score")) or 0.0) < 40.0:
            return False
        sec_key = ((item.get("rotation") or {}).get("sector_label")) or item.get("industry") or code
        if sec_counts.get(sec_key, 0) >= 2:
            return False
        sec_counts[sec_key] = sec_counts.get(sec_key, 0) + 1
        chosen.append(item)
        return True

    # First pass: high DNA (>= 6/9)
    for item in pool:
        if len(chosen) >= max_slots:
            break
        if (item.get("dna_passed") or 0) >= 6:
            _try_pick(item)

    # Second pass: remaining Stage-2 leaders if needed
    for item in pool:
        if len(chosen) >= max_slots:
            break
        _try_pick(item)

    slot_weight_pct = round(eq_target_pct / max_slots, 1) if max_slots else 0.0
    allocations: List[Dict] = []

    for item in chosen:
        px = _f(item.get("price")) or 0.0
        rp = item.get("ride_plan") or {}
        rt = item.get("rotation") or {}
        qty = int((capital * (slot_weight_pct / 100.0)) // px) if px > 0 else 0
        amt = round(qty * px, 2)
        why = (
            f"{item.get('dna_passed')}/{item.get('dna_total')} DNA · "
            f"{rt.get('sector_label') or item.get('industry')} ({rt.get('sector_quadrant')}) · "
            f"Value {item.get('value_score'):.0f} · Sent {item.get('sentiment_label')}"
        )
        allocations.append({
            "code": item["code"],
            "name": item.get("name"),
            "kind": "stock",
            "role": "Growth Leader",
            "industry": item.get("industry"),
            "sector_quadrant": rt.get("sector_quadrant"),
            "weight_pct": slot_weight_pct,
            "amount": amt,
            "qty": qty,
            "price": px,
            "confluence_score": item.get("confluence_score"),
            "dna_passed": item.get("dna_passed"),
            "dna_total": item.get("dna_total"),
            "value_score": item.get("value_score"),
            "rotation_score": item.get("rotation_score"),
            "sentiment_score": item.get("sentiment_score"),
            "entry": rp.get("entry") or px,
            "initial_stop": rp.get("initial_stop"),
            "ride_trail_ma50": rp.get("ride_trail_ma50"),
            "why": why,
        })

    # Gold / Defensive ETF cushion
    gold_etf = etfs.get("GOLDBEES") or {}
    gold_px = _f(gold_etf.get("price")) or 0.0
    if gold_target_pct > 0 and gold_px > 0:
        g_qty = int((capital * (gold_target_pct / 100.0)) // gold_px)
        allocations.append({
            "code": "GOLDBEES",
            "name": gold_etf.get("name") or "Nippon India ETF Gold BeES",
            "kind": "etf",
            "role": "Macro Cushion",
            "industry": "Gold (Safe Haven)",
            "sector_quadrant": (gm_by_code.get("GOLD") or {}).get("quadrant") or "Defensive",
            "weight_pct": gold_target_pct,
            "amount": round(g_qty * gold_px, 2),
            "qty": g_qty,
            "price": gold_px,
            "confluence_score": None,
            "why": f"Portfolio shock absorber ({gold_target_pct:.0f}% weight in {mode}).",
        })

    invested = round(sum(a["amount"] for a in allocations), 2)
    cash_left = round(capital - invested, 2)

    # Explicit Condition Specifications
    specs = [
        {
            "gate": "Gate 1 · India Market Regime",
            "rule": "Nifty 50 above 50 & 200-DMA (Bullish = 90% eq, Sideways = 72% eq, Bearish = 30% eq)",
            "status": "PASS" if reg_state == "Bullish" else ("WARN" if reg_state == "Sideways" else "FAIL"),
            "value": reg_state,
        },
        {
            "gate": "Gate 1 · US Dollar (DXY 1M)",
            "rule": "DXY 1M <= +1.5% (no EM liquidity squeeze)",
            "status": "PASS" if (dxy_1m is None or dxy_1m <= 1.5) else "WARN",
            "value": f"{dxy_1m:+.1f}%" if dxy_1m is not None else "N/A",
        },
        {
            "gate": "Gate 1 · Brent Crude (1M)",
            "rule": "Brent 1M <= +5.0% (no India inflation shock)",
            "status": "PASS" if (brent_1m is None or brent_1m <= 5.0) else "WARN",
            "value": f"${brent.get('price')} ({brent_1m:+.1f}%)" if brent_1m is not None else "N/A",
        },
        {
            "gate": "Gate 1 · Global Volatility (VIX)",
            "rule": "VIX < 20 (calm risk appetite)",
            "status": "PASS" if (vix_px is None or vix_px < 20.0) else "WARN",
            "value": f"{vix_px:.1f}" if vix_px is not None else "N/A",
        },
        {
            "gate": "Gate 2 · India vs Global Flow",
            "rule": "Nifty 50 RRG Quadrant & 3M return",
            "status": "PASS" if nifty_gm.get("quadrant") in ("Leading", "Improving") else "WARN",
            "value": f"{nifty_gm.get('quadrant', '–')} ({nifty_gm.get('ret_3m', 0):+.1f}% 3M)" if nifty_gm else "N/A",
        },
        {
            "gate": "Gate 3 · Stock Selection Spec",
            "rule": "Stage-2 (>200-DMA), >=6/9 DNA, Value >=40, Bear Risk <45, No Results in 5d, Max 2/sector",
            "status": "PASS" if len(chosen) >= max_slots else "WARN",
            "value": f"{len(chosen)}/{max_slots} slots filled",
        },
        {
            "gate": "Exit · Sit & Ride Rule",
            "rule": "Initial stop 2.2x ATR; trail on weekly close below 50-DMA; exit if Bear Risk >= 60",
            "status": "PASS",
            "value": "Active",
        },
    ]

    return {
        "date": alpha_desk.get("date") or scan.get("date"),
        "mode": mode,
        "regime_state": reg_state,
        "capital": capital,
        "weights": {
            "equity_pct": eq_target_pct,
            "gold_pct": gold_target_pct,
            "cash_pct": cash_target_pct,
            "slot_weight_pct": slot_weight_pct,
            "max_slots": max_slots,
        },
        "invested": invested,
        "cash": cash_left,
        "top_global_markets": top_global,
        "top_indian_sectors": top_sectors,
        "allocations": allocations,
        "conditions": specs,
    }
