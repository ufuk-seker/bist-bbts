"""
Test BIST BBTS v3 HMM directly on 8 major liquid BIST30 stocks (2016-2026)
to verify whether the index-calibrated model generalizes cleanly to individual stocks.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import yfinance as yf

from data_loader import load_clean
from features import build_feature_table
from bbts_model import compute_bbts
from evaluate_features import compute_forward_outcomes, decluster_signals

warnings.filterwarnings("ignore")


def v3_hmm_bull(feat: pd.DataFrame) -> pd.Series:
    vol20 = feat["log_ret"].rolling(20, min_periods=20).std().shift(1)
    roc5 = np.log(feat["Close"] / feat["Close"].shift(5))
    z5 = (roc5 / (vol20 * np.sqrt(5) + 1e-10)).clip(-4, 4)
    x0 = (z5 - 0.162523) / 1.110991
    x1 = (feat["log_svr"].clip(-4, 4) - 0.283346) / 1.245408
    x2 = (feat["sector_breadth"] - 0.547536) / 0.355112
    M = np.array(
        [
            [-1.171382, -0.929118, -1.360014],
            [-0.068252, -0.162061, -0.073775],
            [0.894035, 0.824113, 1.032180],
        ]
    )
    V = np.array(
        [
            [0.438986, 0.439662, 0.035280],
            [0.275206, 0.432659, 0.319883],
            [0.401963, 0.687663, 0.035691],
        ]
    )
    A = np.array(
        [
            [0.821978, 0.174499, 0.003523],
            [0.113479, 0.775919, 0.110602],
            [0.003292, 0.116933, 0.879775],
        ]
    )
    p = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])
    out = np.full(len(feat), np.nan)
    X = np.column_stack([x0.values, x1.values, x2.values])
    for i in range(len(X)):
        if np.any(np.isnan(X[i])):
            continue
        le = -0.5 * np.sum(np.log(2 * np.pi * V) + ((X[i] - M) ** 2) / V, axis=1)
        b = np.exp(le - le.max())
        u = (p @ A) * b
        p = u / (u.sum() + 1e-15)
        out[i] = p[2] * 100.0
    return pd.Series(out, index=feat.index)


def main():
    xu030 = load_clean("XU030")
    xbank = load_clean("XBANK")
    xusin = load_clean("XUSIN")

    stocks = ["THYAO.IS", "GARAN.IS", "KCHOL.IS", "TUPRS.IS", "EREGL.IS", "ASELS.IS", "BIMAS.IS", "SISE.IS"]
    rows = []
    all_base, all_conf, all_aplus = [], [], []

    for sym in stocks:
        raw = yf.download(sym, start="2015-01-01", progress=False, auto_adjust=True)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw.index = pd.to_datetime(raw.index).tz_localize(None)
        raw = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()

        feat = build_feature_table(raw, xu030, xbank, xusin, basket_close=None)
        bbts = compute_bbts(feat, raw)
        outc = compute_forward_outcomes(raw)
        pbull = v3_hmm_bull(feat)
        ema50 = raw["Close"].ewm(span=50, adjust=False).mean()

        sl = raw.index >= "2016-01-01"
        base_df = outc.loc[sl & (bbts["bottom_ctx"] == 1)]
        all_base.append(base_df)

        conf_raw = (bbts["confirmed_signal_raw"] == 1) & (bbts["n_pillars_bull"] >= 4)
        conf_ev = decluster_signals(conf_raw.loc[sl], cooldown=15)
        aplus_ev = conf_ev & (raw.loc[sl, "Close"] > ema50.loc[sl]) & (pbull.loc[sl] >= 50.0)

        sc = outc.loc[sl].loc[conf_ev].dropna(subset=["fwd_20d", "mfe_20d", "mae_20d"])
        sa = outc.loc[sl].loc[aplus_ev].dropna(subset=["fwd_20d", "mfe_20d", "mae_20d"])
        all_conf.append(sc)
        all_aplus.append(sa)

        mm_a = sa["mfe_20d"].mean() / abs(sa["mae_20d"].mean()) if len(sa) else np.nan
        rows.append(
            {
                "Hisse": sym[:-3],
                "Taban_20g%": round(base_df["fwd_20d"].mean(), 2),
                "CONF_N": len(sc),
                "CONF_20g%": round(sc["fwd_20d"].mean(), 2) if len(sc) else np.nan,
                "CONF_Kazan%": round((sc["fwd_20d"] > 0).mean() * 100, 1) if len(sc) else np.nan,
                "A+_N": len(sa),
                "A+_20g%": round(sa["fwd_20d"].mean(), 2) if len(sa) else np.nan,
                "A+_Kazan%": round((sa["fwd_20d"] > 0).mean() * 100, 1) if len(sa) else np.nan,
                "A+_MFE/MAE": round(mm_a, 2) if not np.isnan(mm_a) else np.nan,
            }
        )

    res = pd.DataFrame(rows)
    print("\n=== BBTS v3 HMM ON 8 MAJOR BIST30 STOCKS (2016-2026) ===")
    print(res.to_string(index=False))

    bc = pd.concat(all_base)
    cc = pd.concat(all_conf)
    ac = pd.concat(all_aplus)
    print("\n=== POOLED 8-STOCK SUMMARY ===")
    print(
        f"Taban Baseline : 20g={bc['fwd_20d'].mean():+.2f}% | 40g={bc['fwd_40d'].mean():+.2f}% | "
        f"Kazan20={(bc['fwd_20d']>0).mean()*100:.1f}% | MFE/MAE={bc['mfe_20d'].mean()/abs(bc['mae_20d'].mean()):.2f}"
    )
    print(
        f"CONF (4+ sütun): N={len(cc):3d} | 20g={cc['fwd_20d'].mean():+.2f}% | 40g={cc['fwd_40d'].mean():+.2f}% | "
        f"Kazan20={(cc['fwd_20d']>0).mean()*100:.1f}% | MFE/MAE={cc['mfe_20d'].mean()/abs(cc['mae_20d'].mean()):.2f}"
    )
    print(
        f"A+ ONAY (HMM+) : N={len(ac):3d} | 20g={ac['fwd_20d'].mean():+.2f}% | 40g={ac['fwd_40d'].mean():+.2f}% | "
        f"Kazan20={(ac['fwd_20d']>0).mean()*100:.1f}% | MFE/MAE={ac['mfe_20d'].mean()/abs(ac['mae_20d'].mean()):.2f}"
    )


if __name__ == "__main__":
    main()
