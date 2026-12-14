"""Sector + Stock Rotation backtest: picking top 4 liquid stocks from Leading/Improving sectors (monthly).

Uses the 5-year Nifty 500 price cache (data/swing_check/prices.pkl), 12 NSE sector indices (data/edge/sector_indices.pkl),
and bundled NSE sector constituent lists (src/india/indices/). Costs: 0.25% per side on traded stock value.
Run: .venv/bin/python tools/edge_sector_stock_rotation.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
from swing_check import prices as load_stock_prices, universe as load_uni  # noqa: E402
from src.universe import index_list  # noqa: E402

OUT = ROOT / "data" / "edge"
EVID = ROOT / "evidence"
SIDE_COST = 0.0025
CASH_YIELD = 0.06
MIN_HIST = 200
MIN_TV = 1e8        # ₹10 crore median daily traded value
TOP_STOCKS = 4

SECTOR_INDEX_MAP = {
    "^NSEBANK": "niftybank",
    "^CNXPSUBANK": "niftypsubank",
    "^CNXIT": "niftyit",
    "^CNXPHARMA": "niftypharma",
    "^CNXAUTO": "niftyauto",
    "^CNXFMCG": "niftyfmcg",
    "^CNXMETAL": "niftymetal",
    "^CNXREALTY": "niftyrealty",
    "^CNXENERGY": "niftyenergy",
    "^CNXPSE": "niftypse",
    "^CNXINFRA": "niftyinfra",
    "NIFTY_FIN_SERVICE.NS": "niftyfinance",
}


def load_sector_closes() -> pd.DataFrame:
    df = pd.read_pickle(OUT / "sector_indices.pkl")
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    # Clean single-day >25% bad prints (same rule as edge_sector_rotation.py)
    out = df.copy()
    for c in out:
        r = out[c].pct_change()
        out.loc[r.abs() > 0.25, c] = np.nan
        out[c] = out[c].ffill()
    return out


def compute_sector_scores(sec_df: pd.DataFrame, upto: pd.Timestamp) -> list[tuple[str, float, str]]:
    hist = sec_df.loc[:upto]
    if len(hist) < 70:
        return []
    b = hist["^NSEI"].dropna()
    scored = []
    for ticker in SECTOR_INDEX_MAP:
        if ticker not in hist:
            continue
        s = hist[ticker].dropna()
        joined = pd.concat([s, b], axis=1, join="inner").dropna()
        if len(joined) < 70:
            continue
        rel = 100.0 * joined.iloc[:, 0] / joined.iloc[:, 1].replace(0, np.nan)
        rel = rel.dropna()
        if len(rel) < 70:
            continue
        rs_ratio = 100.0 * rel.ewm(span=8, adjust=False).mean() / rel.ewm(span=50, adjust=False).mean()
        rs_mom = 100.0 * rs_ratio.ewm(span=3, adjust=False).mean() / rs_ratio.ewm(span=12, adjust=False).mean()
        r_now, m_now = float(rs_ratio.iloc[-1]), float(rs_mom.iloc[-1])
        quad = ("Leading" if r_now >= 100 and m_now >= 100 else
                "Weakening" if r_now >= 100 and m_now < 100 else
                "Lagging" if r_now < 100 and m_now < 100 else "Improving")
        rot_score = (r_now - 100.0) + 2.0 * (m_now - 100.0)
        scored.append((ticker, rot_score, quad))
    # Prioritize Leading & Improving sectors
    scored.sort(key=lambda x: (1 if x[2] in ("Leading", "Improving") else 0, x[1]), reverse=True)
    return scored


def panels(data, syms):
    cols = [f"{s}.NS" for s in syms if f"{s}.NS" in data.columns.get_level_values(0)]
    get = lambda f: pd.DataFrame({c[:-3]: data[c][f] for c in cols})  # noqa: E731
    o, c, v = get("Open"), get("Close"), get("Volume")
    for p in (o, c, v):
        if p.index.tz is not None:
            p.index = p.index.tz_localize(None)
    return o, c, v


def backtest(o: pd.DataFrame, c: pd.DataFrame, v: pd.DataFrame, sec_df: pd.DataFrame,
             members_by_sector: dict[str, list[str]], cash_when_bearish: bool) -> dict:
    # Align stock dates & month-ends after enough history for 200d MA
    dates = c.index
    nifty = sec_df["^NSEI"].reindex(dates).ffill()
    nifty_ma200 = nifty.rolling(200).mean()

    month_ends = pd.Series(dates, index=dates).groupby(dates.to_period("M")).tail(1).values
    # Start once we have >= 210 sessions
    rebal_indices = [dates.get_loc(d) for d in month_ends if dates.get_loc(d) >= 210 and dates.get_loc(d) < len(dates) - 5]

    prev_w: dict[str, float] = {}
    monthly_rows = []

    for idx_pos in range(len(rebal_indices) - 1):
        i_sig = rebal_indices[idx_pos]
        i_next = rebal_indices[idx_pos + 1]
        i_entry = i_sig + 1
        i_exit = min(i_next + 1, len(dates) - 1)
        if i_entry >= i_exit:
            continue

        sig_date = dates[i_sig]
        is_bear = cash_when_bearish and pd.notna(nifty_ma200.iloc[i_sig]) and float(nifty.iloc[i_sig]) < float(nifty_ma200.iloc[i_sig])

        chosen: list[str] = []
        if not is_bear:
            sec_ranked = compute_sector_scores(sec_df, sig_date)
            # Pick top 4 stocks across top 3 rotating sectors (max 2 per sector)
            hist_c = c.iloc[:i_sig + 1]
            hist_v = v.iloc[:i_sig + 1]
            for ticker, _rscore, _quad in sec_ranked[:4]:
                idx_key = SECTOR_INDEX_MAP[ticker]
                pool = members_by_sector.get(idx_key, [])
                sec_cands = []
                for sym in pool:
                    if sym not in hist_c or sym in chosen:
                        continue
                    sc = hist_c[sym].dropna()
                    if len(sc) < MIN_HIST:
                        continue
                    tv = float((hist_c[sym] * hist_v[sym]).tail(60).median())
                    if np.isnan(tv) or tv < MIN_TV:
                        continue
                    px = float(sc.iloc[-1])
                    ma50 = float(sc.tail(50).mean())
                    ma200 = float(sc.tail(200).mean())
                    if px <= ma50 or px <= ma200:
                        continue
                    # 12-1 or 6-1 momentum inside the sector
                    mom = (px / float(sc.iloc[-min(len(sc), 127)])) - 1.0
                    rs_3m = (px / float(sc.iloc[-64]) - 1.0) - (float(nifty.iloc[i_sig]) / float(nifty.iloc[i_sig - 63]) - 1.0)
                    sec_cands.append((mom + rs_3m, sym))
                sec_cands.sort(reverse=True)
                for _, sym in sec_cands[:2]:
                    if len(chosen) < TOP_STOCKS:
                        chosen.append(sym)
                if len(chosen) >= TOP_STOCKS:
                    break

        w_new = {s: 1.0 / len(chosen) for s in chosen} if chosen else {}
        turnover = sum(abs(w_new.get(s, 0.0) - prev_w.get(s, 0.0)) for s in set(w_new) | set(prev_w))

        if chosen:
            rets = []
            for sym in chosen:
                en = float(o[sym].iloc[i_entry])
                ex = float(o[sym].iloc[i_exit])
                if np.isnan(en) or np.isnan(ex) or en <= 0:
                    rets.append(0.0)
                else:
                    rets.append(ex / en - 1.0)
            gross = float(np.mean(rets))
        else:
            gross = CASH_YIELD / 12.0

        net = gross - turnover * SIDE_COST
        n_ret = float(nifty.iloc[i_next] / nifty.iloc[i_sig] - 1.0)
        # Equal-weight universe benchmark (open-to-open)
        univ_en = o.iloc[i_entry]
        univ_ex = o.iloc[i_exit]
        valid = (univ_en > 0) & univ_en.notna() & univ_ex.notna()
        univ_ret = float((univ_ex[valid] / univ_en[valid] - 1.0).mean())

        monthly_rows.append({
            "from": sig_date.strftime("%Y-%m-%d"),
            "to": dates[i_next].strftime("%Y-%m-%d"),
            "ret": net,
            "nifty": n_ret,
            "univ": univ_ret,
            "picks": chosen,
            "cash": not bool(chosen),
        })
        prev_w = w_new

    m = pd.DataFrame(monthly_rows)
    eq = (1.0 + m["ret"]).cumprod()
    nq = (1.0 + m["nifty"]).cumprod()
    uq = (1.0 + m["univ"]).cumprod()
    ex_n = m["ret"] - m["nifty"]
    ex_u = m["ret"] - m["univ"]

    cagr = lambda s: round(float(s.iloc[-1] ** (12.0 / len(s)) - 1.0) * 100, 2) if len(s) else None  # noqa: E731
    dd = lambda s: round(float((s / s.cummax() - 1.0).min() * 100), 1) if len(s) else None  # noqa: E731
    tstat = lambda x: round(float(x.mean() / (x.std() / math.sqrt(len(x)))), 2) if len(x) > 2 and x.std() > 0 else None  # noqa: E731

    mid = len(m) // 2
    h1_eq = (1.0 + m["ret"].iloc[:mid]).cumprod()
    h1_nq = (1.0 + m["nifty"].iloc[:mid]).cumprod()
    h2_eq = (1.0 + m["ret"].iloc[mid:]).cumprod()
    h2_nq = (1.0 + m["nifty"].iloc[mid:]).cumprod()

    t_n = tstat(ex_n)
    t_u = tstat(ex_u)
    ok = (
        cagr(h1_eq) > cagr(h1_nq)
        and cagr(h2_eq) > cagr(h2_nq)
        and (t_n or 0) >= 2.0
        and (t_u or 0) >= 2.0
        and dd(eq) >= dd(nq) - 5.0
    )

    return {
        "months": len(m),
        "from": m["from"].iloc[0],
        "to": m["to"].iloc[-1],
        "cagr_pct": cagr(eq),
        "nifty_cagr_pct": cagr(nq),
        "universe_cagr_pct": cagr(uq),
        "max_dd_pct": dd(eq),
        "nifty_max_dd_pct": dd(nq),
        "avg_monthly_return_pct": round(float(m["ret"].mean() * 100), 2),
        "median_monthly_return_pct": round(float(m["ret"].median() * 100), 2),
        "months_above_5pct": int((m["ret"] >= 0.05).sum()),
        "months_beating_nifty_pct": round(float((ex_n > 0).mean() * 100), 1),
        "excess_vs_nifty_monthly_pct": round(float(ex_n.mean() * 100), 2),
        "t_vs_nifty": t_n,
        "excess_vs_universe_monthly_pct": round(float(ex_u.mean() * 100), 2),
        "t_vs_universe": tstat(ex_u),
        "cash_months": int(m["cash"].sum()),
        "first_half": {"cagr_pct": cagr(h1_eq), "nifty_cagr_pct": cagr(h1_nq)},
        "second_half": {"cagr_pct": cagr(h2_eq), "nifty_cagr_pct": cagr(h2_nq)},
        "verdict": "PASS" if ok else "FAIL",
        "latest_picks": m["picks"].iloc[-1],
    }


def main():
    syms = load_uni()
    raw = load_stock_prices(syms)
    o, c, v = panels(raw, syms)
    sec_df = load_sector_closes()

    members_by_sector = {}
    for idx_key in set(SECTOR_INDEX_MAP.values()):
        rows, _src = index_list(idx_key)
        members_by_sector[idx_key] = [r["symbol"] for r in rows]

    res = {
        "test": "E5 sector + stock rotation (top 4 liquid uptrending stocks from top rotating sectors, monthly)",
        "cost_per_side_pct": SIDE_COST * 100,
        "rules": {
            "A_always_invested": backtest(o, c, v, sec_df, members_by_sector, cash_when_bearish=False),
            "B_cash_when_nifty_below_200dma": backtest(o, c, v, sec_df, members_by_sector, cash_when_bearish=True),
        },
        "note": "Uses current Nifty 500 constituents (survivorship-biased; compare against average Nifty 500 stock as well as Nifty 50).",
    }
    EVID.mkdir(exist_ok=True)
    (EVID / "edge_sector_stock_rotation.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
