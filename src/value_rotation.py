"""Value + Sector Rotation + Stock Sentiment combined screener.

Combines:
1. Value & Quality (0-100): P/E, Forward P/E, P/B, Dividend Yield, ROE%, Debt/Equity,
   Operating Cash Flow / Net Profit, Promoter Holding, Revenue & Earnings Growth.
   (Financials are evaluated on P/B + ROE + Growth rather than Debt/Equity.)
2. Sector & Stock Rotation (0-100): JdK RRG quadrant & flow score of the stock's sector
   and the stock relative to its sector, plus bonus points for the empirically strongest
   Improving->Leading pattern (Stock vs Sector = Leading, ATR > 3%, Volume surge >= 1.2x).
3. Stock Sentiment (0-100): Computed for top Value+Rotation candidates from recent news
   headlines (Google News / SearchService) + analyst target upside & consensus.
"""
from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import yfinance as yf

from .india.symbols import parse_symbol
from .search_service import GoogleNewsRSS

logger = logging.getLogger(__name__)

CACHE_MAX_AGE_DAYS = 1
TOP_SENTIMENT_CANDIDATES = 40

POS_WORDS = {
    "beat", "beats", "surge", "surges", "rally", "rallies", "upgrade", "upgraded",
    "buy", "outperform", "record", "growth", "profit", "strong", "wins", "win",
    "order", "contract", "expansion", "margin", "bullish", "high", "soars",
    "dividend", "buyback", "partnership", "approval", "launch", "boost",
}
NEG_WORDS = {
    "miss", "misses", "fall", "falls", "drop", "drops", "slump", "downgrade",
    "downgraded", "sell", "underperform", "loss", "weak", "probe", "fraud",
    "penalty", "fine", "lawsuit", "recall", "delay", "debt", "default", "cut",
    "cuts", "bearish", "warning", "resign", "resignation", "sebi", "raid",
}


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


def _fetch_one_fundamental(code: str) -> Tuple[str, Dict]:
    try:
        t = parse_symbol(code)
        info = yf.Ticker(t.yf_symbol).info or {}
        if not info:
            return code, {}
        pct = lambda v: round(_f(v) * 100, 2) if _f(v) is not None else None  # noqa: E731
        de = _f(info.get("debtToEquity"))
        # yfinance returns debtToEquity as percentage (e.g. 45.0 = 0.45x)
        de_ratio = round(de / 100.0, 2) if de is not None else None
        return code, {
            "pe_ratio": _round(info.get("trailingPE")),
            "forward_pe": _round(info.get("forwardPE")),
            "pb_ratio": _round(info.get("priceToBook")),
            "roe_pct": pct(info.get("returnOnEquity")),
            "debt_to_equity": de_ratio,
            "operating_cash_flow": _f(info.get("operatingCashflow")),
            "net_profit": _f(info.get("netIncomeToCommon")),
            "revenue_growth_pct": pct(info.get("revenueGrowth")),
            "earnings_growth_pct": pct(info.get("earningsGrowth")),
            "dividend_yield_pct": _round(info.get("dividendYield")),
            "promoter_holding_pct": pct(info.get("heldPercentInsiders")),
            "institutional_holding_pct": pct(info.get("heldPercentInstitutions")),
            "analyst_target_mean": _round(info.get("targetMeanPrice")),
            "analyst_recommendation": info.get("recommendationKey"),
            "analyst_count": info.get("numberOfAnalystOpinions"),
            "market_cap_cr": _round((_f(info.get("marketCap")) or 0) / 1e7, 1) if info.get("marketCap") else None,
        }
    except Exception as e:
        logger.debug("%s fundamentals fetch failed: %s", code, e)
        return code, {}


def load_or_fetch_fundamentals(
    codes: List[str],
    cache_dir: Path,
    as_of_date: str,
    fetcher: Optional[Callable[[str], Tuple[str, Dict]]] = None,
    log: Callable[[str], None] = logger.info,
) -> Dict[str, Dict]:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "fundamentals_latest.json"

    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            c_date = cached.get("date")
            data = cached.get("data") or {}
            if c_date and data:
                age = (datetime.strptime(as_of_date, "%Y-%m-%d") - datetime.strptime(c_date, "%Y-%m-%d")).days
                if 0 <= age <= CACHE_MAX_AGE_DAYS and len(data) >= len(codes) * 0.6:
                    log(f"value_rotation: using cached fundamentals from {c_date} ({len(data)} stocks)")
                    return data
        except Exception as e:
            logger.debug("fundamentals cache read skipped: %s", e)

    fn = fetcher or _fetch_one_fundamental
    out: Dict[str, Dict] = {}
    log(f"value_rotation: fetching fundamentals for {len(codes)} stocks...")
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(fn, c): c for c in codes}
        for fut in as_completed(futs):
            code, fd = fut.result()
            if fd:
                out[code] = fd

    if out:
        try:
            cache_file.write_text(json.dumps({"date": as_of_date, "data": out}, separators=(",", ":")), encoding="utf-8")
        except Exception as e:
            logger.debug("fundamentals cache write failed: %s", e)
    log(f"value_rotation: loaded fundamentals for {len(out)}/{len(codes)} stocks")
    return out


def score_value(fd: Dict, industry: str) -> Tuple[float, str, List[str]]:
    """Return (value_score 0-100, tag, reasons)."""
    if not fd:
        return 0.0, "No Data", []

    is_fin = "financial" in (industry or "").lower() or "bank" in (industry or "").lower()
    pts = 0.0
    reasons: List[str] = []

    pe = _f(fd.get("pe_ratio"))
    fpe = _f(fd.get("forward_pe"))
    pb = _f(fd.get("pb_ratio"))
    roe = _f(fd.get("roe_pct"))
    de = _f(fd.get("debt_to_equity"))
    ocf = _f(fd.get("operating_cash_flow"))
    pat = _f(fd.get("net_profit"))
    rev_g = _f(fd.get("revenue_growth_pct"))
    eps_g = _f(fd.get("earnings_growth_pct"))
    dy = _f(fd.get("dividend_yield_pct"))
    prom = _f(fd.get("promoter_holding_pct"))

    # 1. Valuation (0-40)
    use_pe = fpe if (fpe is not None and 0 < fpe < 120) else pe
    if use_pe is not None and use_pe > 0:
        if use_pe <= 15:
            pts += 24
            reasons.append(f"Attractive P/E ({use_pe:.1f}x)")
        elif use_pe <= 22:
            pts += 18
            reasons.append(f"Reasonable P/E ({use_pe:.1f}x)")
        elif use_pe <= 30:
            pts += 10
        elif use_pe <= 45:
            pts += 4
    if pb is not None and pb > 0:
        if is_fin:
            if pb <= 1.8:
                pts += 14
                reasons.append(f"Low P/B for financials ({pb:.2f}x)")
            elif pb <= 2.8:
                pts += 9
            elif pb <= 4.0:
                pts += 4
        else:
            if pb <= 2.5:
                pts += 10
                reasons.append(f"Low P/B ({pb:.2f}x)")
            elif pb <= 4.5:
                pts += 6
            elif pb <= 7.0:
                pts += 2
    if dy is not None and dy >= 1.5:
        pts += 6 if dy >= 3.0 else 3
        if dy >= 2.0:
            reasons.append(f"Dividend yield {dy:.1f}%")

    # 2. Quality & Cash (0-40)
    if roe is not None:
        if roe >= 18:
            pts += 18
            reasons.append(f"Strong ROE ({roe:.1f}%)")
        elif roe >= 13:
            pts += 12
            reasons.append(f"Healthy ROE ({roe:.1f}%)")
        elif roe >= 8:
            pts += 6
    if is_fin:
        # Financials: award stability points if ROE & P/B are sensible rather than D/E
        if roe is not None and roe >= 12 and pb is not None and pb <= 3.0:
            pts += 12
    else:
        if de is not None:
            if de <= 0.35:
                pts += 10
                reasons.append(f"Low debt (D/E {de:.2f})")
            elif de <= 0.75:
                pts += 6
            elif de > 1.5:
                pts -= 5
        if ocf is not None and pat is not None and pat > 0:
            ocf_pat = ocf / pat
            if ocf_pat >= 0.85:
                pts += 10
                reasons.append(f"Cash-backed profit (OCF/PAT {ocf_pat:.2f}x)")
            elif ocf_pat >= 0.5:
                pts += 5
            elif ocf < 0:
                pts -= 6
    if prom is not None and prom >= 40:
        pts += 4

    # 3. Growth / Anti-Value-Trap (0-20)
    if rev_g is not None:
        if rev_g >= 12:
            pts += 10
            reasons.append(f"Revenue +{rev_g:.1f}%")
        elif rev_g >= 4:
            pts += 6
        elif rev_g < -5:
            pts -= 5
    if eps_g is not None:
        if eps_g >= 15:
            pts += 10
            reasons.append(f"Earnings +{eps_g:.1f}%")
        elif eps_g >= 5:
            pts += 6
        elif eps_g < -10:
            pts -= 5

    score = max(0.0, min(100.0, round(pts, 1)))
    if score >= 65:
        tag = "Strong Value"
    elif score >= 45:
        tag = "GARP / Fair"
    elif (use_pe is not None and use_pe <= 16) and ((rev_g or 0) < 0 or (roe or 0) < 10):
        tag = "Value Trap Risk"
    else:
        tag = "Expensive / Weak"
    return score, tag, reasons[:5]


def score_rotation_for_stock(stock: Dict, sec_info: Optional[Dict], stk_rot: Optional[Dict]) -> Tuple[float, Dict]:
    """Return (rotation_score 0-100, rotation_meta)."""
    sec_quad = (sec_info or {}).get("quadrant") or "Unknown"
    sec_flow = float((sec_info or {}).get("flow_score") or 0.0)
    stk_quad = (stk_rot or {}).get("quadrant") or "Unknown"
    rs_r = _f((stk_rot or {}).get("rs_ratio"))
    rs_m = _f((stk_rot or {}).get("rs_momentum"))

    pts = 30.0
    if sec_quad == "Leading":
        pts += 25
    elif sec_quad == "Improving":
        pts += 22
    elif sec_quad == "Weakening":
        pts += 8
    elif sec_quad == "Lagging":
        pts -= 12

    if stk_quad == "Leading":
        pts += 25
    elif stk_quad == "Improving":
        pts += 16
    elif stk_quad == "Weakening":
        pts += 6
    elif stk_quad == "Lagging":
        pts -= 8

    # Empirical bonus from our Nifty 500 rotation study
    sw = stock.get("swing") or {}
    atr_pct = _f(sw.get("atr_pct"))
    vol_ratio = _f(sw.get("ud_volume_ratio"))
    if sec_quad in ("Improving", "Leading") and stk_quad == "Leading":
        pts += 10
        if atr_pct is not None and atr_pct > 3.0:
            pts += 5
        if vol_ratio is not None and vol_ratio >= 1.2:
            pts += 5

    pts += max(-10.0, min(10.0, sec_flow * 2.5))
    score = max(0.0, min(100.0, round(pts, 1)))
    return score, {
        "sector_label": (sec_info or {}).get("label") or stock.get("industry"),
        "sector_quadrant": sec_quad,
        "sector_flow_state": (sec_info or {}).get("flow_state"),
        "stock_quadrant": stk_quad,
        "rs_ratio": rs_r,
        "rs_momentum": rs_m,
    }


def _headline_polarity(title: str) -> int:
    words = {w.strip(".,:;!?()[]{}\"'").lower() for w in (title or "").split()}
    pos = len(words & POS_WORDS)
    neg = len(words & NEG_WORDS)
    if pos > neg:
        return 1
    if neg > pos:
        return -1
    return 0


def score_bear_risk(stock: Dict, fd: Dict, rot_meta: Dict, sent_score: float, sent_meta: Dict) -> Tuple[float, str, List[str]]:
    """Return (bear_score 0-100, bear_tag, reasons) identifying stocks in downfall / breakdown."""
    pts = 0.0
    reasons: List[str] = []

    sec_q = (rot_meta or {}).get("sector_quadrant") or ""
    stk_q = (rot_meta or {}).get("stock_quadrant") or ""
    if sec_q == "Lagging":
        pts += 22
        reasons.append("Lagging sector")
    elif sec_q == "Weakening":
        pts += 14
        reasons.append("Weakening sector")

    if stk_q == "Lagging":
        pts += 18
        reasons.append("Lagging vs sector")
    elif stk_q == "Weakening":
        pts += 10
        reasons.append("Weakening vs sector")

    sw = stock.get("swing") or {}
    sig = sw.get("signal")
    sw_sc = _f(sw.get("score"))
    r1m = _f(stock.get("ret_1m"))
    r3m = _f(stock.get("ret_3m"))
    ud = _f(sw.get("ud_volume_ratio"))

    if sig == "Avoid":
        pts += 15
        reasons.append("Swing Avoid")
    elif sw_sc is not None and sw_sc < 40:
        pts += 10
        reasons.append(f"Weak swing ({sw_sc:.0f})")
    if r1m is not None and r1m < -3:
        pts += 8
    if r3m is not None and r3m < -5:
        pts += 8
        reasons.append(f"3M {r3m:+.1f}%")
    if ud is not None and ud < 0.85:
        pts += 5
        reasons.append("Distribution vol")

    rev_g = _f(fd.get("revenue_growth_pct"))
    eps_g = _f(fd.get("earnings_growth_pct"))
    ocf = _f(fd.get("operating_cash_flow"))
    de = _f(fd.get("debt_to_equity"))
    pe = _f(fd.get("pe_ratio"))
    is_fin = "financial" in (stock.get("industry") or "").lower() or "bank" in (stock.get("industry") or "").lower()

    if eps_g is not None and eps_g < -10:
        pts += 8
        reasons.append(f"Earnings {eps_g:+.1f}%")
    if rev_g is not None and rev_g < -3:
        pts += 5
    if ocf is not None and ocf < 0:
        pts += 6
        reasons.append("Negative OCF")
    if not is_fin and de is not None and de > 1.5:
        pts += 5
        reasons.append(f"High debt (D/E {de:.1f})")
    if pe is not None and pe > 50:
        pts += 4

    if sent_score <= 42:
        pts += 8
        reasons.append("Bearish sentiment")
    if (sent_meta or {}).get("neg_headlines", 0) > (sent_meta or {}).get("pos_headlines", 0):
        pts += 5
    up = _f((sent_meta or {}).get("upside_pct"))
    if up is not None and up < -5:
        pts += 5

    score = max(0.0, min(100.0, round(pts, 1)))
    tag = "High Downfall Risk" if score >= 60 else ("Weakening" if score >= 42 else "Low Risk")
    return score, tag, reasons[:5]


def compute_sentiment(
    code: str,
    name: str,
    price: Optional[float],
    fd: Dict,
    news_provider: Optional[GoogleNewsRSS],
) -> Tuple[float, str, Dict]:
    """Compute stock sentiment (0-100) from news headlines + analyst consensus."""
    pts = 50.0
    headlines: List[Dict] = []

    # 1. Analyst target upside & recommendation
    target = _f(fd.get("analyst_target_mean"))
    upside_pct = None
    if target is not None and price is not None and price > 0:
        upside_pct = round((target / price - 1.0) * 100.0, 1)
        if upside_pct >= 20:
            pts += 15
        elif upside_pct >= 10:
            pts += 10
        elif upside_pct <= -10:
            pts -= 12

    rec = (fd.get("analyst_recommendation") or "").lower()
    if rec in ("strong_buy", "buy"):
        pts += 10
    elif rec == "hold":
        pts += 2
    elif rec in ("underperform", "sell"):
        pts -= 12

    # 2. Recent news headlines (free Google News RSS)
    pos_cnt = neg_cnt = 0
    if news_provider is not None:
        try:
            q = f"{name or code} stock NSE"
            res = news_provider.search(q, max_results=5, days=14)
            for r in res:
                pol = _headline_polarity(r.title)
                if pol > 0:
                    pos_cnt += 1
                elif pol < 0:
                    neg_cnt += 1
                headlines.append({
                    "title": r.title,
                    "url": r.url,
                    "source": r.source,
                    "date": (r.published_date or "")[:10],
                    "tone": "positive" if pol > 0 else ("negative" if pol < 0 else "neutral"),
                })
        except Exception as e:
            logger.debug("%s news sentiment failed: %s", code, e)

    pts += max(-20.0, min(20.0, (pos_cnt - neg_cnt) * 6.0))
    score = max(0.0, min(100.0, round(pts, 1)))
    label = "Bullish" if score >= 62 else ("Cautious" if score <= 42 else "Neutral")
    return score, label, {
        "label": label,
        "upside_pct": upside_pct,
        "analyst_target": target,
        "analyst_rec": rec or None,
        "analyst_count": fd.get("analyst_count"),
        "pos_headlines": pos_cnt,
        "neg_headlines": neg_cnt,
        "headlines": headlines[:4],
    }


def build_value_rotation(
    scan: Dict,
    rotation: Dict,
    cache_dir: Path,
    search=None,
    fetcher: Optional[Callable[[str], Tuple[str, Dict]]] = None,
    fetch_news: bool = True,
    log: Callable[[str], None] = logger.info,
) -> Dict:
    """Build the Value + Rotation + Sentiment payload for the website."""
    stocks = scan.get("stocks") or []
    as_of = scan.get("date") or datetime.now().strftime("%Y-%m-%d")

    # Map each stock code to its best matching sector rotation info & stock-vs-sector rotation
    sec_by_code: Dict[str, Dict] = {}
    stk_rot_by_code: Dict[str, Dict] = {}
    for sec in rotation.get("sectors") or []:
        sr_map = {x["code"]: x for x in (sec.get("stock_rotations") or [])}
        member_codes = set(sec.get("codes") or []) | set(sr_map.keys())
        for c in member_codes:
            if c not in sec_by_code or (sec.get("flow_score") or 0) > (sec_by_code[c].get("flow_score") or -999):
                sec_by_code[c] = sec
                if c in sr_map:
                    stk_rot_by_code[c] = sr_map[c]

    for tp in rotation.get("top_picks") or []:
        c = tp.get("code")
        if c and c not in stk_rot_by_code:
            stk_rot_by_code[c] = {
                "code": c,
                "quadrant": tp.get("stock_quadrant") or tp.get("quadrant"),
                "rs_ratio": tp.get("rs_ratio"),
                "rs_momentum": tp.get("rs_momentum"),
            }

    # Build industry-level fallback quadrant from scan stocks when a stock isn't in an ETF sector
    ind_rets: Dict[str, List[Tuple[float, float]]] = {}
    all_r1, all_r3 = [], []
    for s in stocks:
        r1, r3 = _f(s.get("ret_1m")), _f(s.get("ret_3m"))
        if r1 is not None and r3 is not None:
            all_r1.append(r1)
            all_r3.append(r3)
            ind = s.get("industry") or ""
            if ind:
                ind_rets.setdefault(ind, []).append((r1, r3))
    univ_r1 = sorted(all_r1)[len(all_r1) // 2] if all_r1 else 0.0
    univ_r3 = sorted(all_r3)[len(all_r3) // 2] if all_r3 else 0.0

    def _rel_quad(r3_diff: float, r1_diff: float) -> str:
        if r3_diff >= 0 and r1_diff >= 0:
            return "Leading"
        if r3_diff < 0 and r1_diff >= 0:
            return "Improving"
        if r3_diff >= 0 and r1_diff < 0:
            return "Weakening"
        return "Lagging"

    ind_fallback: Dict[str, Dict] = {}
    for ind, pairs in ind_rets.items():
        avg1 = sum(p[0] for p in pairs) / len(pairs)
        avg3 = sum(p[1] for p in pairs) / len(pairs)
        q = _rel_quad(avg3 - univ_r3, avg1 - univ_r1)
        ind_fallback[ind] = {"label": ind, "quadrant": q, "flow_score": round((avg1 - univ_r1) / 5.0, 2), "ret_1m": avg1, "ret_3m": avg3}

    fresh_codes = [s["code"] for s in stocks if not s.get("stale")]
    codes = fresh_codes if len(fresh_codes) >= max(1, len(stocks) // 2) else [s["code"] for s in stocks]
    funda_map = load_or_fetch_fundamentals(codes, Path(cache_dir), as_of, fetcher=fetcher, log=log)

    prelim: List[Dict] = []
    for s in stocks:
        code = s["code"]
        fd = funda_map.get(code) or {}
        if not fd:
            continue
        sec_info = sec_by_code.get(code) or ind_fallback.get(s.get("industry") or "")
        stk_rot = stk_rot_by_code.get(code)
        if stk_rot is None:
            r1, r3 = _f(s.get("ret_1m")), _f(s.get("ret_3m"))
            b1 = _f((sec_info or {}).get("ret_1m"))
            b3 = _f((sec_info or {}).get("ret_3m"))
            if r1 is not None and r3 is not None and b1 is not None and b3 is not None:
                stk_rot = {
                    "quadrant": _rel_quad(r3 - b3, r1 - b1),
                    "rs_ratio": round(100.0 + (r3 - b3) * 0.15, 2),
                    "rs_momentum": round(100.0 + (r1 - b1) * 0.15, 2),
                }
        val_score, val_tag, val_reasons = score_value(fd, s.get("industry") or "")
        rot_score, rot_meta = score_rotation_for_stock(s, sec_info, stk_rot)
        pre_score = round(0.55 * val_score + 0.45 * rot_score, 1)
        prelim.append({
            "stock": s,
            "fd": fd,
            "val_score": val_score,
            "val_tag": val_tag,
            "val_reasons": val_reasons,
            "rot_score": rot_score,
            "rot_meta": rot_meta,
            "pre_score": pre_score,
        })

    prelim.sort(key=lambda x: x["pre_score"], reverse=True)

    news_provider = GoogleNewsRSS() if fetch_news else None
    top_codes = {x["stock"]["code"] for x in prelim[:TOP_SENTIMENT_CANDIDATES]}
    # Also fetch news sentiment for the worst rotation/value laggards (bear watch)
    bear_prelim = sorted(prelim, key=lambda x: x["pre_score"])[:25]
    bear_codes = {x["stock"]["code"] for x in bear_prelim}
    sent_codes = top_codes | bear_codes

    def _enrich_sentiment(row: Dict) -> Tuple[str, float, str, Dict]:
        s = row["stock"]
        use_news = news_provider if s["code"] in sent_codes else None
        sc, lbl, meta = compute_sentiment(s["code"], s.get("name") or s["code"], _f(s.get("price")), row["fd"], use_news)
        return s["code"], sc, lbl, meta

    sent_results: Dict[str, Tuple[float, str, Dict]] = {}
    if fetch_news and prelim:
        targets_for_news = [r for r in prelim if r["stock"]["code"] in sent_codes]
        log(f"value_rotation: fetching news sentiment for {len(targets_for_news)} bullish/bearish candidates...")
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_enrich_sentiment, r) for r in targets_for_news]
            for fut in as_completed(futs):
                c, sc, lbl, meta = fut.result()
                sent_results[c] = (sc, lbl, meta)

    items: List[Dict] = []
    for row in prelim:
        s = row["stock"]
        fd = row["fd"]
        code = s["code"]
        if code in sent_results:
            sent_score, sent_label, sent_meta = sent_results[code]
        else:
            sent_score, sent_label, sent_meta = compute_sentiment(code, s.get("name") or code, _f(s.get("price")), fd, None)

        combined = round(0.40 * row["val_score"] + 0.35 * row["rot_score"] + 0.25 * sent_score, 1)
        bear_score, bear_tag, bear_reasons = score_bear_risk(s, fd, row["rot_meta"], sent_score, sent_meta)
        sw = s.get("swing") or {}
        ocf = _f(fd.get("operating_cash_flow"))
        pat = _f(fd.get("net_profit"))
        ocf_pat = round(ocf / pat, 2) if (ocf is not None and pat is not None and pat > 0) else None

        items.append({
            "code": code,
            "name": s.get("name"),
            "industry": s.get("industry"),
            "price": _round(s.get("price")),
            "change_pct": _round(s.get("change_pct")),
            "ret_1m": _round(s.get("ret_1m")),
            "ret_3m": _round(s.get("ret_3m")),
            "traded_value_cr": _round(s.get("traded_value_cr"), 1),
            "swing_signal": sw.get("signal"),
            "swing_score": _round(sw.get("score"), 0),
            "value_score": row["val_score"],
            "value_tag": row["val_tag"],
            "value_reasons": row["val_reasons"],
            "rotation_score": row["rot_score"],
            "rotation": row["rot_meta"],
            "sentiment_score": sent_score,
            "sentiment_label": sent_label,
            "sentiment": sent_meta,
            "combined_score": combined,
            "bear_score": bear_score,
            "bear_tag": bear_tag,
            "bear_reasons": bear_reasons,
            "fundamentals": {
                "pe": fd.get("pe_ratio"),
                "forward_pe": fd.get("forward_pe"),
                "pb": fd.get("pb_ratio"),
                "roe_pct": fd.get("roe_pct"),
                "debt_to_equity": fd.get("debt_to_equity"),
                "ocf_pat": ocf_pat,
                "rev_growth_pct": fd.get("revenue_growth_pct"),
                "eps_growth_pct": fd.get("earnings_growth_pct"),
                "dividend_yield_pct": fd.get("dividend_yield_pct"),
                "promoter_pct": fd.get("promoter_holding_pct"),
                "market_cap_cr": fd.get("market_cap_cr"),
            },
        })

    items.sort(key=lambda x: x["combined_score"], reverse=True)
    bear_items = sorted(items, key=lambda x: x["bear_score"], reverse=True)[:100]
    return {
        "date": as_of,
        "regime": rotation.get("regime"),
        "total_scored": len(items),
        "strong_value_count": sum(1 for x in items if x["value_score"] >= 65),
        "sweet_spot_count": sum(
            1 for x in items
            if x["value_score"] >= 55
            and (x["rotation"].get("sector_quadrant") in ("Improving", "Leading"))
            and x["sentiment_score"] >= 55
        ),
        "bear_risk_count": sum(1 for x in items if x["bear_score"] >= 60),
        "all_items": items,
        "items": items[:150],
        "bear_items": bear_items,
    }
