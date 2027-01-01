"""
Stage 2: Single-Feature Ablation & Signal Power Study on BIST100 (2010-2026).

Evaluates every proposed mathematical feature independently inside the Bottom/Pullback Zone
using strictly causal next-open execution (entry = Open[t+1]) and non-overlapping signal
events (cooldown = 15 trading days) so consecutive days of one rally aren't double-counted.

Metrics:
  - n_events: Number of independent bottom-zone triggers
  - fwd_10d, fwd_20d, fwd_40d: Mean simple forward return (%)
  - excess_20d: Mean 20d return minus unconditional bottom-zone 20d return (%)
  - win_20d: % of triggers with positive 20d return
  - mfe_20d: Mean Maximum Favorable Excursion over next 20 bars (%)
  - mae_20d: Mean Maximum Adverse Excursion over next 20 bars (%)
  - mfe_mae_ratio: MFE / |MAE| (higher = cleaner, asymmetric upside)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from data_loader import load_clean
from breadth_basket import load_or_download_basket
from features import build_feature_table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def compute_forward_outcomes(xu100: pd.DataFrame) -> pd.DataFrame:
    """
    Strictly causal execution outcomes if signal fires at Close[t]:
      Entry = Open[t+1]
      Exit_h = Close[t+h]
      MFE_20 = max(High[t+1 .. t+20]) / Entry - 1
      MAE_20 = min(Low[t+1 .. t+20]) / Entry - 1
    """
    entry = xu100["Open"].shift(-1)
    out = pd.DataFrame(index=xu100.index)
    for h in [5, 10, 20, 40]:
        out[f"fwd_{h}d"] = (xu100["Close"].shift(-h) / entry - 1.0) * 100.0

    # Rolling future High/Low over [t+1 .. t+20]
    n = len(xu100)
    highs = xu100["High"].values
    lows = xu100["Low"].values
    entries = entry.values
    mfe = np.full(n, np.nan)
    mae = np.full(n, np.nan)
    for i in range(n - 20):
        e = entries[i]
        if np.isnan(e) or e <= 0:
            continue
        mfe[i] = (np.max(highs[i + 1 : i + 21]) / e - 1.0) * 100.0
        mae[i] = (np.min(lows[i + 1 : i + 21]) / e - 1.0) * 100.0
    out["mfe_20d"] = mfe
    out["mae_20d"] = mae
    return out


def decluster_signals(mask: pd.Series, cooldown: int = 15) -> pd.Series:
    """Keep only fresh triggers separated by at least `cooldown` trading days."""
    vals = mask.fillna(False).values.astype(bool)
    out = np.zeros(len(vals), dtype=bool)
    last_idx = -9999
    for i, flag in enumerate(vals):
        if flag and (i - last_idx >= cooldown):
            out[i] = True
            last_idx = i
    return pd.Series(out, index=mask.index)


def summarize_mask(name: str, mask: pd.Series, outcomes: pd.DataFrame, base_20d: float, cooldown: int = 15) -> dict:
    ev = decluster_signals(mask, cooldown=cooldown)
    sub = outcomes.loc[ev].dropna(subset=["fwd_20d", "mfe_20d", "mae_20d"])
    if len(sub) == 0:
        return {"feature": name, "n_events": 0}
    mfe = sub["mfe_20d"].mean()
    mae = sub["mae_20d"].mean()
    return {
        "feature": name,
        "n_events": len(sub),
        "fwd_10d_%": round(sub["fwd_10d"].mean(), 2),
        "fwd_20d_%": round(sub["fwd_20d"].mean(), 2),
        "excess_20d_%": round(sub["fwd_20d"].mean() - base_20d, 2),
        "fwd_40d_%": round(sub["fwd_40d"].mean(), 2),
        "win_20d_%": round((sub["fwd_20d"] > 0).mean() * 100.0, 1),
        "mfe_20d_%": round(mfe, 2),
        "mae_20d_%": round(mae, 2),
        "mfe/mae": round(mfe / abs(mae) if mae != 0 else np.nan, 2),
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    xu100 = load_clean("XU100")
    xu030 = load_clean("XU030")
    xbank = load_clean("XBANK")
    xusin = load_clean("XUSIN")
    basket = load_or_download_basket()

    feat = build_feature_table(xu100, xu030, xbank, xusin, basket)
    outcomes = compute_forward_outcomes(xu100)

    # Filter to valid warmup period (2010-06-01 onwards)
    valid_idx = feat.index >= "2010-06-01"
    feat = feat.loc[valid_idx]
    outcomes = outcomes.loc[valid_idx]

    bz = feat["in_bottom_zone"] == 1
    base_all_20d = outcomes["fwd_20d"].dropna().mean()
    base_bz_20d = outcomes.loc[bz, "fwd_20d"].dropna().mean()
    base_bz_win = (outcomes.loc[bz, "fwd_20d"].dropna() > 0).mean() * 100.0
    base_bz_mfe = outcomes.loc[bz, "mfe_20d"].dropna().mean()
    base_bz_mae = outcomes.loc[bz, "mae_20d"].dropna().mean()

    print("\n=== BASELINES (2010-06 -> 2026-12, Next-Open Execution) ===")
    print(f"All Days (N={outcomes['fwd_20d'].notna().sum()}): 20d avg = {base_all_20d:.2f}%")
    print(
        f"Bottom Zone Days (N={bz.sum()}, {bz.mean()*100:.1f}% of days): "
        f"20d avg = {base_bz_20d:.2f}% | win = {base_bz_win:.1f}% | "
        f"MFE = {base_bz_mfe:.2f}% | MAE = {base_bz_mae:.2f}% | MFE/MAE = {base_bz_mfe/abs(base_bz_mae):.2f}"
    )

    # Individual feature rules evaluated INSIDE Bottom Zone (strictly causal)
    tests = {
        "F1a: Kaufman ER_signed_10 > 0.35": bz & (feat["er_signed_10"] > 0.35),
        "F1b: Kaufman ER_signed_14 > 0.30": bz & (feat["er_signed_14"] > 0.30),
        "F1c: ER Impulse > 0.15 (chop->trend)": bz & (feat["er_impulse"] > 0.15) & (feat["er_signed_10"] > 0.25),
        "F2a: Semivariance log_svr > 0.50": bz & (feat["log_svr"] > 0.50),
        "F2b: Downside Pressure Decay > 0.35": bz & (feat["dp_decay"] > 0.35) & (feat["er_signed_10"] > 0.10),
        "F3:  Norm Momentum Acc (NMA_5 > 0.8)": bz & (feat["nma_5"] > 0.80),
        "F4a: DC Confirm Up (ATR*2.0 fresh turn)": bz & (feat["dc_confirm_up"] == 1),
        "F4b: Zigzag Asymmetry (ZAI > 1.1 & DC up)": bz & (feat["dc_dir"] == 1) & (feat["zai"] > 1.10),
        "F5:  Failed Breakdown Reclaim (20d low)": bz & (feat["fb_trigger"] == 1),
        "F6a: Positive CUSUM > 1.5": bz & (feat["cusum_pos"] > 1.5),
        "F6b: Positive CUSUM > 2.5": bz & (feat["cusum_pos"] > 2.5),
        "F7:  Up/Down Volume Ratio > 0.40": bz & (feat["up_dn_vol_ratio"] > 0.40),
        "F8a: Sector Breadth > 0.70 (TV-ready)": bz & (feat["sector_breadth"] > 0.70),
        "F8b: Bank+Ind Sync > 0.30 (TV-ready)": bz & (feat["bank_ind_sync"] > 0.30),
        "F9a: 30-Stock %Above20DMA > 0.60": bz & (feat["pct_above_20dma"] > 0.60),
        "F9b: 30-Stock Breadth Thrust > +0.25": bz & (feat["breadth_thrust_5d"] > 0.25),
        "F9c: Equal-Weight > XU100 (10d) + Up": bz & (feat["ew_vs_xu100_10d"] > 0.01) & (feat["er_signed_10"] > 0.20),
    }

    rows = [summarize_mask(name, mask, outcomes, base_bz_20d, cooldown=15) for name, mask in tests.items()]
    res_df = pd.DataFrame(rows).sort_values("mfe/mae", ascending=False)
    print("\n=== STAGE 2 SINGLE-FEATURE ABLATION (Inside Bottom Zone, 15d Cooldown) ===")
    print(res_df.to_string(index=False))
    res_df.to_csv(RESULTS_DIR / "stage2_feature_ablation.csv", index=False)

    # Feature correlation matrix inside bottom zone
    corr_cols = [
        "er_signed_10", "log_svr", "dp_decay", "nma_5", "zai",
        "fb_recent", "cusum_pos", "up_dn_vol_ratio", "sector_breadth", "pct_above_20dma"
    ]
    corr = feat.loc[bz, corr_cols].corr().round(2)
    print("\n=== FEATURE CORRELATION MATRIX (Inside Bottom Zone) ===")
    print(corr.to_string())
    corr.to_csv(RESULTS_DIR / "stage2_feature_correlation.csv")

    # Save enriched dataset for Stage 3
    full = pd.concat([feat, outcomes], axis=1)
    full.to_csv(RESULTS_DIR / "stage2_features_full.csv")


if __name__ == "__main__":
    main()
