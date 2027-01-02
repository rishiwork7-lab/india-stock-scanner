import json
from pathlib import Path

from src.allocator import build_monthly_allocator
from src.alpha_desk import build_alpha_desk
from src.fair_value_flow import compute_fair_value, compute_volume_profile, detect_sweeps_and_fvg
from src.global_markets import build_global_markets
from src.portfolio import BY_ID, plan as pf_plan
from src.value_rotation import build_value_rotation, score_value


def test_score_value_strong_quality_and_financials():
    good_mfg = {
        "pe_ratio": 14.0,
        "forward_pe": 12.5,
        "pb_ratio": 2.1,
        "roe_pct": 22.0,
        "debt_to_equity": 0.2,
        "operating_cash_flow": 120.0,
        "net_profit": 100.0,
        "revenue_growth_pct": 16.0,
        "earnings_growth_pct": 20.0,
        "dividend_yield_pct": 2.2,
        "promoter_holding_pct": 55.0,
    }
    sc, tag, reasons = score_value(good_mfg, "Capital Goods")
    assert sc >= 75
    assert tag == "Strong Value"
    assert any("P/E" in r for r in reasons)

    fin = {
        "pe_ratio": 13.0,
        "pb_ratio": 1.6,
        "roe_pct": 16.0,
        "debt_to_equity": 6.5,  # high leverage normal for banks
        "revenue_growth_pct": 14.0,
        "earnings_growth_pct": 18.0,
    }
    fsc, ftag, _ = score_value(fin, "Financial Services")
    assert fsc >= 65
    assert ftag == "Strong Value"


def test_build_value_rotation_ranks_and_combines(tmp_path: Path):
    scan = {
        "date": "2026-12-24",
        "stocks": [
            {"code": "GOOD", "name": "Good Co", "industry": "Capital Goods", "price": 100.0, "change_pct": 1.2,
             "ret_1m": 5.0, "ret_3m": 12.0, "traded_value_cr": 50.0, "swing": {"signal": "Buy", "score": 78, "atr_pct": 3.4, "ud_volume_ratio": 1.3}},
            {"code": "WEAK", "name": "Weak Co", "industry": "Textiles", "price": 50.0, "change_pct": -1.0,
             "ret_1m": -4.0, "ret_3m": -10.0, "traded_value_cr": 15.0, "swing": {"signal": "Watch", "score": 40, "atr_pct": 2.1, "ud_volume_ratio": 0.8}},
        ],
    }
    rotation = {
        "regime": {"state": "Bullish"},
        "sectors": [
            {
                "label": "Capital Goods", "quadrant": "Improving", "flow_state": "Improving -> Leading", "flow_score": 2.5,
                "stock_rotations": [{"code": "GOOD", "quadrant": "Leading", "rs_ratio": 101.2, "rs_momentum": 100.8}],
            },
            {
                "label": "Textiles", "quadrant": "Lagging", "flow_state": "Lagging", "flow_score": -1.5,
                "stock_rotations": [{"code": "WEAK", "quadrant": "Lagging", "rs_ratio": 97.5, "rs_momentum": 98.2}],
            },
        ],
    }

    def fake_fetch(code: str):
        if code == "GOOD":
            return code, {
                "pe_ratio": 14.0, "forward_pe": 12.0, "pb_ratio": 2.0, "roe_pct": 20.0,
                "debt_to_equity": 0.2, "operating_cash_flow": 100.0, "net_profit": 100.0,
                "revenue_growth_pct": 15.0, "earnings_growth_pct": 18.0,
                "analyst_target_mean": 125.0, "analyst_recommendation": "buy", "analyst_count": 8,
            }
        return code, {
            "pe_ratio": 45.0, "pb_ratio": 6.0, "roe_pct": 5.0, "debt_to_equity": 2.0,
            "revenue_growth_pct": -10.0, "earnings_growth_pct": -20.0,
            "analyst_target_mean": 40.0, "analyst_recommendation": "sell", "analyst_count": 3,
        }

    out = build_value_rotation(scan, rotation, tmp_path, fetcher=fake_fetch, fetch_news=False)
    assert out["total_scored"] == 2
    assert out["items"][0]["code"] == "GOOD"
    assert out["items"][0]["combined_score"] > out["items"][1]["combined_score"]
    assert out["items"][0]["sentiment_label"] == "Bullish"
    assert out["bear_items"][0]["code"] == "WEAK"
    assert out["bear_items"][0]["bear_score"] >= 60

    ad = build_alpha_desk(scan, rotation, out)
    assert ad["stage2_leaders"][0]["code"] == "GOOD"
    assert ad["stage2_leaders"][0]["confluence_score"] > 60
    assert ad["best_five"][0]["code"] == "GOOD"
    assert ad["ten_pct_radar"][0]["code"] == "GOOD"
    assert ad["best_five"][0]["ride_plan"]["target2"] > ad["best_five"][0]["ride_plan"]["target1"]
    assert ad["avoid_list"][0]["code"] == "WEAK"
    assert "GOOD" in ad["intel"] and "WEAK" in ad["intel"]


def test_build_global_markets_ranks_up_and_down():
    import numpy as np
    import pandas as pd

    dates = pd.date_range("2025-11-01", periods=260, freq="B")

    def fake_dl(tickers):
        out = {}
        for i, t in enumerate(tickers):
            if t == "^N225":
                vals = np.linspace(100, 145, len(dates))
            elif t == "GC=F":
                vals = np.linspace(100, 130, len(dates))
            elif t == "BZ=F":
                vals = np.linspace(100, 75, len(dates))
            else:
                vals = np.linspace(100, 105 + (i % 4), len(dates))
            out[t] = pd.Series(vals, index=dates)
        return out

    gm = build_global_markets(downloader=fake_dl)
    assert gm["going_up"][0]["code"] == "NIKKEI225"
    assert gm["going_down"][0]["code"] == "BRENT"
    assert "NIFTY50" in gm["chart_series"]


def test_monthly_allocator_and_c6_plan():
    scan = {
        "date": "2027-01-01",
        "etfs": [{"code": "GOLDBEES", "name": "Gold BeES", "price": 60.0, "tracks": "Gold"}],
        "stocks": [
            {"code": "LEAD1", "name": "Leader 1", "industry": "Capital Goods", "price": 100.0, "ret_1m": 8.0, "ret_3m": 20.0, "ret_1y": 55.0,
             "traded_value_cr": 40.0, "swing": {"signal": "Buy", "score": 80, "atr14": 3.5, "atr_pct": 3.5, "ud_volume_ratio": 1.4, "stop": 92.0}},
        ],
        "alpha_desk": {
            "regime": {"state": "Bullish"},
            "stage2_leaders": [
                {"code": "LEAD1", "name": "Leader 1", "industry": "Capital Goods", "price": 100.0, "dna_passed": 8, "dna_total": 9,
                 "value_score": 70.0, "rotation_score": 90.0, "sentiment_score": 65.0, "sentiment_label": "Bullish",
                 "confluence_score": 82.0, "bear_score": 15.0, "rotation": {"sector_label": "Capital Goods", "sector_quadrant": "Leading"},
                 "ride_plan": {"entry": 100.0, "initial_stop": 92.3, "ride_trail_ma50": 95.0}},
            ],
        },
    }
    rot = {"regime": {"state": "Bullish"}, "sectors": []}
    al = build_monthly_allocator(scan, rot, {"date": "2027-01-01", "top_sectors": [], "stage2_leaders": scan["alpha_desk"]["stage2_leaders"]}, None)
    assert al["mode"] == "Aggressive Growth (Risk-On)"
    assert al["weights"]["equity_pct"] == 90.0
    assert al["allocations"][0]["code"] == "LEAD1"
    p = pf_plan(scan, 100_000.0, BY_ID["C6"])
    codes = [h["code"] for h in p["holdings"]]
    assert "GOLDBEES" in codes and "LEAD1" in codes


def test_fair_value_volume_profile_and_sweeps():
    import numpy as np
    import pandas as pd

    fv = compute_fair_value(100.0, {"pe": 12.0, "pb": 1.5, "roe_pct": 20.0, "rev_growth_pct": 20.0, "eps_growth_pct": 25.0, "analyst_target": 135.0, "analyst_count": 5}, "Capital Goods")
    assert fv["fair_value"] > 115.0
    assert fv["mos_pct"] > 15.0
    assert fv["verdict"] == "Undervalued"

    dates = pd.date_range("2026-08-01", periods=90, freq="B")
    closes = np.linspace(95, 110, 90)
    lows = closes - 1.5
    highs = closes + 1.5
    vols = np.full(90, 1000.0)
    # Inject a bullish liquidity sweep below prior lows on high volume
    lows[-3] = 85.0
    closes[-3] = 109.0
    vols[-3] = 3000.0
    df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "open": closes, "high": highs, "low": lows, "close": closes, "volume": vols})
    vp = compute_volume_profile(df)
    assert vp["val"] <= vp["poc"] <= vp["vah"]
    swp = detect_sweeps_and_fvg(df)
    assert swp["latest_bull_sweep"] is not None
    assert swp["latest_bull_sweep"]["type"] == "bull"
