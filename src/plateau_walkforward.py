"""
Plateau (Parameter Sensitivity) & Strict Walk-Forward Test (2016-2021 -> 2022-2026 OOS)
across 31 cached liquid BIST stocks + XU100.

Goal: Verify whether our default parameters sit on a wide, stable performance plateau
(not a fragile overfitted spike), and check if any clean adjustment genuinely improves
strict out-of-sample (2022-2026) performance.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd

from data_loader import load_clean
from features import build_feature_table, compute_atr
from bbts_model import compute_bbts
from evaluate_features import compute_forward_outcomes, decluster_signals
from test_stocks import v3_hmm_bull
from backtest_stocks_full import UNIVERSE, load_stock_ohlcv

warnings.filterwarnings("ignore")


def precompute_universe():
    xu030 = load_clean("XU030")
    xbank = load_clean("XBANK")
    xusin = load_clean("XUSIN")
    data = {}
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
        atr14 = compute_atr(df, 14)

        frame = pd.DataFrame(
            {
                "Open": df["Open"],
                "High": df["High"],
                "Low": df["Low"],
                "Close": df["Close"],
                "atr14": atr14,
                "above_ema10": (df["Close"] > ema10).astype(int),
                "above_ema50": (df["Close"] > ema50).astype(int),
                "BBTS": bbts["BBTS"],
                "P2_cusum": bbts["P2_cusum"],
                "P4_vol": bbts["P4_vol"],
                "n_pillars": bbts["n_pillars_bull"],
                "bottom_ctx": bbts["bottom_ctx"],
                "P_Bull": pbull,
                "fwd_20d": outc["fwd_20d"],
                "mfe_20d": outc["mfe_20d"],
                "mae_20d": outc["mae_20d"],
            },
            index=df.index,
        ).loc[df.index >= "2016-01-01"]
        data[sym] = frame
    return data


def get_signals(frame: pd.DataFrame, bbts_th: float = 60.0, hmm_th: float = 50.0, min_pil: int = 4, p4_min: float = 55.0) -> pd.Series:
    was_below = frame["BBTS"].shift(1).rolling(15, min_periods=5).min() < (bbts_th - 10.0)
    cross = (frame["BBTS"] >= bbts_th) & (frame["BBTS"].shift(1) < bbts_th)
    raw = (
        (frame["bottom_ctx"] == 1)
        & was_below
        & cross
        & (frame["n_pillars"] >= min_pil)
        & (frame["P2_cusum"] >= 35.0)
        & (frame["above_ema10"] == 1)
    )
    ev = decluster_signals(raw, cooldown=15)
    return ev & (frame["above_ema50"] == 1) & (frame["P_Bull"] >= hmm_th) & (frame["P4_vol"] >= p4_min)


def sim_trades_multi(
    data: dict[str, pd.DataFrame],
    bbts_th: float = 60.0,
    hmm_th: float = 50.0,
    min_pil: int = 4,
    atr_mult: float = 2.5,
    partial_tp_pct: float | None = None,
    cost_bps_rt: float = 25.0,
) -> pd.DataFrame:
    rows = []
    for sym, f in data.items():
        sigs = get_signals(f, bbts_th=bbts_th, hmm_th=hmm_th, min_pil=min_pil).values
        opens = f["Open"].values
        highs = f["High"].values
        closes = f["Close"].values
        atr = f["atr14"].values
        dates = f.index
        mfe20 = f["mfe_20d"].values
        mae20 = f["mae_20d"].values
        fwd20 = f["fwd_20d"].values
        n = len(f)
        i = 0
        while i < n - 2:
            if sigs[i]:
                e_idx = i + 1
                e_px = opens[e_idx]
                peak_c = closes[e_idx]
                x_idx = min(n - 1, e_idx + 60)
                partial_hit = False
                partial_ret = 0.0
                for j in range(e_idx, min(n - 1, e_idx + 60)):
                    if partial_tp_pct is not None and not partial_hit:
                        if highs[j] >= e_px * (1.0 + partial_tp_pct / 100.0):
                            partial_hit = True
                            partial_ret = partial_tp_pct
                    if closes[j] > peak_c:
                        peak_c = closes[j]
                    if closes[j] < peak_c - atr_mult * atr[j]:
                        x_idx = j + 1
                        break
                x_px = opens[x_idx]
                full_ret = (x_px / e_px - 1.0) * 100.0
                if partial_tp_pct is not None and partial_hit:
                    gross = 0.5 * partial_ret + 0.5 * full_ret
                else:
                    gross = full_ret
                net = gross - (cost_bps_rt / 100.0)
                rows.append(
                    {
                        "date": dates[e_idx],
                        "net_ret": net,
                        "fwd_20d": fwd20[i],
                        "mfe_20d": mfe20[i],
                        "mae_20d": mae20[i],
                    }
                )
                i = x_idx + 1
            else:
                i += 1
    return pd.DataFrame(rows)


def stats_split(tdf: pd.DataFrame, label: str) -> dict:
    def _calc(sub):
        if len(sub) == 0:
            return (0, np.nan, np.nan, np.nan)
        wins = sub["net_ret"] > 0
        gw = sub.loc[wins, "net_ret"].sum()
        gl = abs(sub.loc[~wins, "net_ret"].sum())
        pf = gw / gl if gl > 0 else np.inf
        s20 = sub.dropna(subset=["mfe_20d", "mae_20d"])
        mm = s20["mfe_20d"].mean() / abs(s20["mae_20d"].mean()) if len(s20) else np.nan
        return (len(sub), round(sub["net_ret"].mean(), 2), round(pf, 2), round(mm, 2))

    is_df = tdf[tdf["date"] <= "2021-12-31"]
    oos_df = tdf[tdf["date"] >= "2022-01-01"]
    oos24 = tdf[tdf["date"] >= "2024-01-01"]

    n1, r1, pf1, mm1 = _calc(is_df)
    n2, r2, pf2, mm2 = _calc(oos_df)
    n3, r3, pf3, mm3 = _calc(oos24)
    return {
        "Parametre": label,
        "IS_16-21_N": n1, "IS_Net%": r1, "IS_PF": pf1,
        "OOS_22-26_N": n2, "OOS_Net%": r2, "OOS_PF": pf2, "OOS_M/M": mm2,
        "24-26_Net%": r3, "24-26_PF": pf3,
    }


def main():
    data = precompute_universe()
    print(f"Loaded {len(data)} cached BIST stocks for Plateau + Walk-Forward test.\n")

    # 1. BBTS Threshold Plateau
    print("=== 1. BBTS EŞİK PLATOSU (50 / 55 / 60* / 65 / 70) ===")
    r1 = [stats_split(sim_trades_multi(data, bbts_th=th), f"BBTS >= {th}" + (" *" if th == 60 else "")) for th in [50, 55, 60, 65, 70]]
    print(pd.DataFrame(r1).to_string(index=False))

    # 2. HMM Bull % Plateau
    print("\n=== 2. HMM YÜKSELİŞ % EŞİK PLATOSU (0 / 30 / 50* / 70 / 85) ===")
    r2 = [stats_split(sim_trades_multi(data, hmm_th=th), f"HMM >= {th}%" + (" *" if th == 50 else "")) for th in [0, 30, 50, 70, 85]]
    print(pd.DataFrame(r2).to_string(index=False))

    # 3. Min Pillars Plateau
    print("\n=== 3. MİN ONAYLI SÜTUN PLATOSU (3 / 4* / 5) ===")
    r3 = [stats_split(sim_trades_multi(data, min_pil=p), f"Sütun >= {p}/5" + (" *" if p == 4 else "")) for p in [3, 4, 5]]
    print(pd.DataFrame(r3).to_string(index=False))

    # 4. Exit / Trailing Stop & Partial Profit Plateau
    print("\n=== 4. ÇIKIŞ / TRAILING STOP & KADEMELİ KÂR AL PLATOSU ===")
    r4 = []
    for m in [1.5, 2.0, 2.5, 3.0, 3.5]:
        r4.append(stats_split(sim_trades_multi(data, atr_mult=m), f"Trail {m:.1f}x ATR" + (" *" if m == 2.5 else "")))
    for tp in [8.0, 10.0]:
        r4.append(stats_split(sim_trades_multi(data, atr_mult=2.5, partial_tp_pct=tp), f"%50 Kâr Al (+{tp:.0f}%) + 2.5 ATR"))
    print(pd.DataFrame(r4).to_string(index=False))


if __name__ == "__main__":
    main()
