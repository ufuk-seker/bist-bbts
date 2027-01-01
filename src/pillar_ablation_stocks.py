"""
Leave-One-Pillar-Out Ablation & Internal Window Plateau Check across 31 Cached BIST Stocks.
Splits strictly into IS (2016-2021), OOS (2022-2026), and Recent (2024-2026) with 0.25% RT cost.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd

from data_loader import load_clean
from features import (
    build_feature_table,
    compute_atr,
    positive_cusum,
    causal_failed_breakdown,
)
from bbts_model import compute_bbts, _scale_linear
from evaluate_features import compute_forward_outcomes, decluster_signals
from test_stocks import v3_hmm_bull
from backtest_stocks_full import UNIVERSE, load_stock_ohlcv

warnings.filterwarnings("ignore")


def eval_variant_on_universe(
    stocks_raw: dict[str, pd.DataFrame],
    base_cache: dict[str, dict],
    weights: tuple[float, float, float, float, float] = (0.25, 0.25, 0.20, 0.15, 0.15),
    vol_win: int = 10,
    cusum_k: float = 0.25,
    ema_span: int = 3,
    fb_lookback: int = 20,
    atr_mult: float = 2.5,
    cost_bps_rt: float = 25.0,
) -> dict:
    w1, w2, w3, w4, w5 = weights
    w_sum = w1 + w2 + w3 + w4 + w5
    w1, w2, w3, w4, w5 = w1 / w_sum, w2 / w_sum, w3 / w_sum, w4 / w_sum, w5 / w_sum
    active_pillars = sum(1 for w in weights if w > 0)
    min_pil = 4 if active_pillars == 5 else 3

    rows = []
    for sym, df in stocks_raw.items():
        c = base_cache[sym]
        p1 = c["P1"]
        p2 = c["P2"]
        p3 = c["P3"]
        p4 = c["P4"]
        p5 = c["P5"]

        if fb_lookback != 20:
            fb_new = causal_failed_breakdown(df, lookback=fb_lookback, max_bars_below=4)["fb_recent"]
            p1 = c["P1_no_fb"] + 0.35 * (fb_new * 100.0)
        if cusum_k != 0.25:
            cp = positive_cusum(c["log_ret"], vol_window=20, drift_k=cusum_k)
            p2 = _scale_linear(cp, 0.0, 3.5)
        if vol_win != 10:
            vol = df["Volume"].replace(0, np.nan)
            up_v = vol.where(c["log_ret"] > 0, 0.0).rolling(vol_win, min_periods=max(3, vol_win // 2)).sum()
            dn_v = vol.where(c["log_ret"] < 0, 0.0).rolling(vol_win, min_periods=max(3, vol_win // 2)).sum()
            udr = np.log((up_v + 1.0) / (dn_v + 1.0))
            p4 = _scale_linear(udr, -0.5, 0.8)

        bbts_raw = w1 * p1 + w2 * p2 + w3 * p3 + w4 * p4 + w5 * p5
        bbts = bbts_raw if ema_span == 1 else bbts_raw.ewm(span=ema_span, adjust=False).mean()

        n_pil = (
            ((p1 >= 50).astype(int) if w1 > 0 else 0)
            + ((p2 >= 45).astype(int) if w2 > 0 else 0)
            + ((p3 >= 55).astype(int) if w3 > 0 else 0)
            + ((p4 >= 55).astype(int) if w4 > 0 else 0)
            + ((p5 >= 55).astype(int) if w5 > 0 else 0)
        )

        sl = df.index >= "2016-01-01"
        was_b50 = bbts.shift(1).rolling(15, min_periods=5).min() < 50.0
        cross60 = (bbts >= 60.0) & (bbts.shift(1) < 60.0)
        cusum_ok = (p2 >= 35.0) if w2 > 0 else True
        raw_sig = (c["bottom_ctx"] == 1) & was_b50 & cross60 & (n_pil >= min_pil) & cusum_ok & (c["above_ema10"] == 1)
        ev = decluster_signals(raw_sig.loc[sl], cooldown=15)
        sigs = (ev & (c["above_ema50"].loc[sl] == 1) & (c["P_Bull"].loc[sl] >= 50.0)).values

        sub_df = df.loc[sl]
        opens = sub_df["Open"].values
        closes = sub_df["Close"].values
        atr = c["atr14"].loc[sl].values
        dates = sub_df.index
        mfe20 = c["mfe_20d"].loc[sl].values
        mae20 = c["mae_20d"].loc[sl].values

        n = len(sub_df)
        i = 0
        while i < n - 2:
            if sigs[i]:
                e_idx = i + 1
                e_px = opens[e_idx]
                peak_c = closes[e_idx]
                x_idx = min(n - 1, e_idx + 60)
                for j in range(e_idx, min(n - 1, e_idx + 60)):
                    if closes[j] > peak_c:
                        peak_c = closes[j]
                    if closes[j] < peak_c - atr_mult * atr[j]:
                        x_idx = j + 1
                        break
                x_px = opens[x_idx]
                net = (x_px / e_px - 1.0) * 100.0 - (cost_bps_rt / 100.0)
                rows.append({"date": dates[e_idx], "net": net, "mfe": mfe20[i], "mae": mae20[i]})
                i = x_idx + 1
            else:
                i += 1

    tdf = pd.DataFrame(rows)

    def _s(sub):
        if len(sub) == 0:
            return (0, np.nan, np.nan, np.nan)
        w = sub["net"] > 0
        gw = sub.loc[w, "net"].sum()
        gl = abs(sub.loc[~w, "net"].sum())
        pf = gw / gl if gl > 0 else np.inf
        s20 = sub.dropna(subset=["mfe", "mae"])
        mm = s20["mfe"].mean() / abs(s20["mae"].mean()) if len(s20) else np.nan
        return (len(sub), round(sub["net"].mean(), 2), round(pf, 2), round(mm, 2))

    n1, r1, pf1, mm1 = _s(tdf[tdf["date"] <= "2021-12-31"])
    n2, r2, pf2, mm2 = _s(tdf[tdf["date"] >= "2022-01-01"])
    n3, r3, pf3, mm3 = _s(tdf[tdf["date"] >= "2024-01-01"])
    return {
        "IS_N": n1, "IS_Net%": r1, "IS_PF": pf1,
        "OOS_N": n2, "OOS_Net%": r2, "OOS_PF": pf2, "OOS_M/M": mm2,
        "24-26_PF": pf3,
    }


def main():
    xu030 = load_clean("XU030")
    xbank = load_clean("XBANK")
    xusin = load_clean("XUSIN")

    stocks_raw = {}
    base_cache = {}
    for sym in UNIVERSE:
        df = load_stock_ohlcv(sym, force=False)
        if df is None:
            continue
        feat = build_feature_table(df, xu030, xbank, xusin, basket_close=None)
        bbts = compute_bbts(feat, df)
        outc = compute_forward_outcomes(df)
        pbull = v3_hmm_bull(feat)
        ema10 = df["Close"].ewm(span=10, adjust=False).mean()
        ema50 = df["Close"].ewm(span=50, adjust=False).mean()
        stocks_raw[sym] = df
        base_cache[sym] = {
            "log_ret": feat["log_ret"],
            "P1": bbts["P1_struct"],
            "P1_no_fb": bbts["P1_struct"] - 0.35 * (feat["fb_recent"] * 100.0),
            "P2": bbts["P2_cusum"],
            "P3": bbts["P3_mom_decay"],
            "P4": bbts["P4_vol"],
            "P5": bbts["P5_breadth"],
            "bottom_ctx": bbts["bottom_ctx"],
            "above_ema10": (df["Close"] > ema10).astype(int),
            "above_ema50": (df["Close"] > ema50).astype(int),
            "P_Bull": pbull,
            "atr14": compute_atr(df, 14),
            "mfe_20d": outc["mfe_20d"],
            "mae_20d": outc["mae_20d"],
        }

    # 1. Leave-One-Pillar-Out Ablation
    print("=== 1. SÜTUN ÇIKARMA TESTİ (LEAVE-ONE-PILLAR-OUT, 31 HİSSE) ===")
    ab_rows = []
    for label, w in [
        ("TAM MODEL (5 Sütun) *", (0.25, 0.25, 0.20, 0.15, 0.15)),
        ("P1 (Yapı/Tuzak) ÇIKAR", (0.00, 0.25, 0.20, 0.15, 0.15)),
        ("P2 (CUSUM) ÇIKAR",      (0.25, 0.00, 0.20, 0.15, 0.15)),
        ("P3 (Mom/Baskı) ÇIKAR",  (0.25, 0.25, 0.00, 0.15, 0.15)),
        ("P4 (Hacim) ÇIKAR",      (0.25, 0.25, 0.20, 0.00, 0.15)),
        ("P5 (BIST Yayılım) ÇIKAR",(0.25, 0.25, 0.20, 0.15, 0.00)),
    ]:
        r = eval_variant_on_universe(stocks_raw, base_cache, weights=w)
        r["Model"] = label
        ab_rows.append(r)
    cols = ["Model", "IS_N", "IS_Net%", "IS_PF", "OOS_N", "OOS_Net%", "OOS_PF", "OOS_M/M", "24-26_PF"]
    print(pd.DataFrame(ab_rows)[cols].to_string(index=False))

    # 2. Internal Window Plateaus
    print("\n=== 2. P4 HACİM PENCERESİ PLATOSU (5g / 10g* / 15g / 20g) ===")
    w_rows = []
    for vw in [5, 10, 15, 20]:
        r = eval_variant_on_universe(stocks_raw, base_cache, vol_win=vw)
        r["Model"] = f"Hacim {vw}g" + (" *" if vw == 10 else "")
        w_rows.append(r)
    print(pd.DataFrame(w_rows)[cols].to_string(index=False))

    print("\n=== 3. CUSUM DRIFT k PLATOSU (0.15 / 0.25* / 0.35 / 0.45) ===")
    c_rows = []
    for ck in [0.15, 0.25, 0.35, 0.45]:
        r = eval_variant_on_universe(stocks_raw, base_cache, cusum_k=ck)
        r["Model"] = f"CUSUM k={ck:.2f}" + (" *" if ck == 0.25 else "")
        c_rows.append(r)
    print(pd.DataFrame(c_rows)[cols].to_string(index=False))

    print("\n=== 4. BBTS YUMUŞATMA & FAILED BREAKDOWN PENCERESİ ===")
    m_rows = []
    for sp in [1, 3, 5]:
        r = eval_variant_on_universe(stocks_raw, base_cache, ema_span=sp)
        r["Model"] = f"BBTS EMA({sp})" + (" *" if sp == 3 else "")
        m_rows.append(r)
    for fb in [10, 20, 30]:
        r = eval_variant_on_universe(stocks_raw, base_cache, fb_lookback=fb)
        r["Model"] = f"FailedBD {fb}g" + (" *" if fb == 20 else "")
        m_rows.append(r)
    print(pd.DataFrame(m_rows)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
