"""
Objective Head-to-Head Benchmark of 4 Trend-Regime Filters on BOTH:
  1. BIST100 (XU100, 2010-2026)
  2. 8 Major Liquid BIST30 Stocks (2016-2026) — larger sample size (~240+ events) to prevent overfitting!

Filters compared (all strictly causal, zero look-ahead):
  - EMA50      : Close > EMA(50)
  - SuperTrend : ATR(10), mult=3.0 trend == +1 (volatility-adaptive descending trendline)
  - KAMA       : Close > Kaufman Adaptive Moving Average (10, 2, 30)
  - BOS_20     : Close >= prior 20-bar highest Close (structural Break of Structure)
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import yfinance as yf

from data_loader import load_clean
from features import build_feature_table, compute_atr
from bbts_model import compute_bbts
from evaluate_features import compute_forward_outcomes, decluster_signals
from test_stocks import v3_hmm_bull

warnings.filterwarnings("ignore")


def compute_kama(close: pd.Series, er_len: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    c = close.values
    n = len(c)
    kama = np.full(n, np.nan)
    fast_sc = 2.0 / (fast + 1.0)
    slow_sc = 2.0 / (slow + 1.0)
    if n <= er_len:
        return pd.Series(kama, index=close.index)
    kama[er_len] = c[er_len]
    for i in range(er_len + 1, n):
        change = abs(c[i] - c[i - er_len])
        vol = np.sum(np.abs(np.diff(c[i - er_len : i + 1])))
        er = change / (vol + 1e-12)
        sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        kama[i] = kama[i - 1] + sc * (c[i] - kama[i - 1])
    return pd.Series(kama, index=close.index)


def compute_supertrend_up(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> pd.Series:
    atr = compute_atr(df, period).values
    hl2 = ((df["High"] + df["Low"]) / 2.0).values
    close = df["Close"].values
    n = len(df)
    upper = hl2 + mult * atr
    lower = hl2 - mult * atr
    f_upper = np.copy(upper)
    f_lower = np.copy(lower)
    trend = np.ones(n, dtype=np.int8)

    for i in range(1, n):
        if np.isnan(atr[i]) or np.isnan(f_upper[i - 1]):
            continue
        f_upper[i] = upper[i] if (upper[i] < f_upper[i - 1] or close[i - 1] > f_upper[i - 1]) else f_upper[i - 1]
        f_lower[i] = lower[i] if (lower[i] > f_lower[i - 1] or close[i - 1] < f_lower[i - 1]) else f_lower[i - 1]

        if trend[i - 1] == 1:
            trend[i] = -1 if close[i] < f_lower[i] else 1
        else:
            trend[i] = 1 if close[i] > f_upper[i] else -1

    return pd.Series(trend == 1, index=df.index)


def compute_filters(df: pd.DataFrame) -> dict[str, pd.Series]:
    close = df["Close"]
    ema50 = close.ewm(span=50, adjust=False).mean()
    kama = compute_kama(close, 10, 2, 30)
    st_up = compute_supertrend_up(df, 10, 3.0)
    bos20 = close >= close.shift(1).rolling(20, min_periods=20).max()
    return {
        "EMA50 (Close > EMA50)": close > ema50,
        "SuperTrend (10, 3.0 UP)": st_up,
        "KAMA (Close > KAMA)": close > kama,
        "BOS_20 (Close >= 20d High)": bos20,
    }


def summarize(sub: pd.DataFrame) -> dict:
    s = sub.dropna(subset=["fwd_20d", "mfe_20d", "mae_20d"])
    if len(s) == 0:
        return {"N": 0, "20g%": np.nan, "40g%": np.nan, "Win20%": np.nan, "MFE%": np.nan, "MAE%": np.nan, "MFE/MAE": np.nan}
    mfe = s["mfe_20d"].mean()
    mae = s["mae_20d"].mean()
    return {
        "N": len(s),
        "20g%": round(s["fwd_20d"].mean(), 2),
        "40g%": round(s["fwd_40d"].mean(), 2),
        "Win20%": round((s["fwd_20d"] > 0).mean() * 100.0, 1),
        "MFE%": round(mfe, 2),
        "MAE%": round(mae, 2),
        "MFE/MAE": round(mfe / abs(mae), 2),
    }


def run_benchmark():
    xu100 = load_clean("XU100")
    xu030 = load_clean("XU030")
    xbank = load_clean("XBANK")
    xusin = load_clean("XUSIN")

    # --- 1. XU100 (2010-2026) ---
    feat = build_feature_table(xu100, xu030, xbank, xusin, basket_close=None)
    bbts = compute_bbts(feat, xu100)
    outc = compute_forward_outcomes(xu100)
    pbull = v3_hmm_bull(feat)
    filters = compute_filters(xu100)

    sl = xu100.index >= "2010-06-01"
    conf_raw = (bbts["confirmed_signal_raw"] == 1) & (bbts["n_pillars_bull"] >= 4)
    ev_conf = decluster_signals(conf_raw.loc[sl], cooldown=15)
    ev_hmm = ev_conf & (pbull.loc[sl] >= 50.0)

    print("\n=== 1. BIST100 (XU100, 2010-2026) — CONF + HMM>=50% SPLIT BY TREND FILTER ===")
    rows = []
    for fname, fmask in filters.items():
        fm = fmask.loc[sl]
        hi = summarize(outc.loc[sl].loc[ev_hmm & fm])
        lo = summarize(outc.loc[sl].loc[ev_hmm & (~fm)])
        rows.append({"Filter": fname, "PASS_N": hi["N"], "PASS_20g%": hi["20g%"], "PASS_Win%": hi["Win20%"], "PASS_MAE%": hi["MAE%"], "PASS_M/M": hi["MFE/MAE"], "FAIL_N": lo["N"], "FAIL_20g%": lo["20g%"], "FAIL_M/M": lo["MFE/MAE"]})
    print(pd.DataFrame(rows).to_string(index=False))

    # --- 2. 8 BIST30 Stocks Pooled (2016-2026) ---
    stocks = ["THYAO.IS", "GARAN.IS", "KCHOL.IS", "TUPRS.IS", "EREGL.IS", "ASELS.IS", "BIMAS.IS", "SISE.IS"]
    pooled_pass = {k: [] for k in filters}
    pooled_fail = {k: [] for k in filters}

    for sym in stocks:
        raw = yf.download(sym, start="2015-01-01", progress=False, auto_adjust=True)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw.index = pd.to_datetime(raw.index).tz_localize(None)
        raw = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()

        f_s = build_feature_table(raw, xu030, xbank, xusin, basket_close=None)
        b_s = compute_bbts(f_s, raw)
        o_s = compute_forward_outcomes(raw)
        p_s = v3_hmm_bull(f_s)
        flt = compute_filters(raw)

        s_sl = raw.index >= "2016-01-01"
        c_raw = (b_s["confirmed_signal_raw"] == 1) & (b_s["n_pillars_bull"] >= 4)
        e_c = decluster_signals(c_raw.loc[s_sl], cooldown=15)
        e_h = e_c & (p_s.loc[s_sl] >= 50.0)

        for fname, fmask in flt.items():
            fm = fmask.loc[s_sl]
            pooled_pass[fname].append(o_s.loc[s_sl].loc[e_h & fm])
            pooled_fail[fname].append(o_s.loc[s_sl].loc[e_h & (~fm)])

    print("\n=== 2. 8 MAJOR BIST30 STOCKS POOLED (2016-2026) — CONF + HMM>=50% SPLIT BY TREND FILTER ===")
    rows2 = []
    for fname in filters:
        hi = summarize(pd.concat(pooled_pass[fname]))
        lo = summarize(pd.concat(pooled_fail[fname]))
        rows2.append({"Filter": fname, "PASS_N": hi["N"], "PASS_20g%": hi["20g%"], "PASS_Win%": hi["Win20%"], "PASS_MAE%": hi["MAE%"], "PASS_M/M": hi["MFE/MAE"], "FAIL_N": lo["N"], "FAIL_20g%": lo["20g%"], "FAIL_M/M": lo["MFE/MAE"]})
    print(pd.DataFrame(rows2).to_string(index=False))


if __name__ == "__main__":
    run_benchmark()
