"""
Stage 3: BIST100 Bottom-to-Bullish Transition Score (BBTS 0-100)
Strictly causal, zero look-ahead bias, 100% translatable to TradingView Pine Script v6.

Built directly from Stage 2 empirical ablation findings (prioritizing orthogonal winners):
  P1. Structure & Trap Reclaim (25%): Failed Breakdown (20d floor) + Causal DC/Higher-Low structure
  P2. CUSUM Regime Shift       (25%): Volatility-normalized positive CUSUM
  P3. Momentum & Seller Decay  (20%): NMA_5 + Downside Pressure Decay + ER Impulse
  P4. Volume Flow Quality      (15%): Up-day vs Down-day Volume log-ratio
  P5. BIST Sector Breadth      (15%): XU100/XU030/XBANK/XUSIN alignment & Bank+Ind sync

Generates two signals inside Bottom/Pullback Context:
  - Early Signal:     Early bottom spark (trap reclaim / momentum & decay ignition)
  - Confirmed Signal: Multi-pillar transition confirmation (strong upward regime)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from data_loader import load_clean
from features import build_feature_table
from evaluate_features import compute_forward_outcomes, decluster_signals

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def _scale_linear(s: pd.Series, lo: float, hi: float) -> pd.Series:
    """Map series linearly from [lo, hi] into [0, 100], clipped."""
    return (((s - lo) / (hi - lo)) * 100.0).clip(0.0, 100.0)


def compute_bbts(feat: pd.DataFrame, xu100: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal 0-100 BBTS sub-scores, total score, and Early/Confirmed signals."""
    out = pd.DataFrame(index=feat.index)
    close = xu100["Close"]

    # --- Additional strictly causal structure helper: reclaim of 10-day EMA & higher low ---
    ema10 = close.ewm(span=10, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    above_ema10 = (close > ema10).astype(float)
    above_ema20 = (close > ema20).astype(float)

    # Higher-low proxy: 5-day low > prior 15-day low (strictly causal)
    low_5 = xu100["Low"].rolling(5, min_periods=5).min()
    low_prev_15 = xu100["Low"].shift(5).rolling(15, min_periods=10).min()
    higher_low = (low_5 > low_prev_15).astype(float)

    # P1: Structure & Failed Breakdown (0-100)
    # Rewards: Failed Breakdown reclaim (strongest Stage 2 feature), DC UP state, Higher Low, EMA10/20 reclaim
    dc_up_score = np.where(feat["dc_dir"] == 1, 100.0, 0.0)
    p1_struct = (
        0.35 * (feat["fb_recent"] * 100.0)
        + 0.25 * dc_up_score
        + 0.20 * (higher_low * 100.0)
        + 0.10 * (above_ema10 * 100.0)
        + 0.10 * (above_ema20 * 100.0)
    )

    # P2: CUSUM Positive Regime Shift (0-100)
    # Stage 2 strongest 40d trend predictor: cusum_pos rising from 0 -> 3.5+
    p2_cusum = _scale_linear(feat["cusum_pos"], 0.0, 3.5)

    # P3: Momentum Acceleration + Seller Pressure Decay + ER Impulse (0-100)
    s_nma = _scale_linear(feat["nma_5"], -0.5, 1.5)
    s_dp = _scale_linear(feat["dp_decay"], -0.3, 0.7)
    s_eri = _scale_linear(feat["er_impulse"], -0.15, 0.35)
    p3_mom_decay = 0.40 * s_nma + 0.35 * s_dp + 0.25 * s_eri

    # P4: Volume Flow Quality (0-100)
    # Up-day vs Down-day volume log-ratio over 10 days (Stage 2 top-3 20d winner)
    p4_vol = _scale_linear(feat["up_dn_vol_ratio"], -0.5, 0.8)

    # P5: BIST Sector Breadth (0-100) - 100% TradingView compatible (XU100, XU030, XBANK, XUSIN)
    s_sec = _scale_linear(feat["sector_breadth"], 0.20, 0.90)
    s_sync = _scale_linear(feat["bank_ind_sync"], -0.8, 0.8)
    p5_breadth = 0.55 * s_sec + 0.45 * s_sync

    # Weighted BBTS (0-100)
    bbts_raw = (
        0.25 * p1_struct
        + 0.25 * p2_cusum
        + 0.20 * p3_mom_decay
        + 0.15 * p4_vol
        + 0.15 * p5_breadth
    )
    # Mild 3-day EMA smoothing to suppress single-bar noise without adding meaningful lag
    bbts = bbts_raw.ewm(span=3, adjust=False).mean()

    out["P1_struct"] = p1_struct
    out["P2_cusum"] = p2_cusum
    out["P3_mom_decay"] = p3_mom_decay
    out["P4_vol"] = p4_vol
    out["P5_breadth"] = p5_breadth
    out["BBTS_raw"] = bbts_raw
    out["BBTS"] = bbts

    # --- Bottom / Base Recovery Context ---
    # We had a meaningful drawdown (>= 3.5 ATR from 60d high) within last 25 bars,
    # and we are NOT already chasing a runaway breakout at the very top (> 80% of 60d range).
    recent_dd_25 = feat["dd_in_atr"].rolling(25, min_periods=5).min()
    bottom_ctx = (recent_dd_25 <= -3.5) & (feat["pos_in_60d"] <= 0.80)
    out["bottom_ctx"] = bottom_ctx.astype(int)

    # Count how many independent pillars are bullish (>= 55)
    n_pillars_bull = (
        (p1_struct >= 50).astype(int)
        + (p2_cusum >= 45).astype(int)
        + (p3_mom_decay >= 55).astype(int)
        + (p4_vol >= 55).astype(int)
        + (p5_breadth >= 55).astype(int)
    )
    out["n_pillars_bull"] = n_pillars_bull

    # --- Early Signal ---
    # Fires inside bottom_ctx when BBTS crosses above 50 from a weak base (< 42 in last 10 bars)
    # backed by either a Failed Breakdown reclaim OR strong Momentum/Decay ignition.
    was_weak_base = bbts.shift(1).rolling(10, min_periods=3).min() < 42.0
    early_cross = (bbts >= 50.0) & (bbts.shift(1) < 50.0)
    early_spark = (feat["fb_recent"] == 1) | (p3_mom_decay >= 62.0)
    out["early_signal_raw"] = (bottom_ctx & was_weak_base & early_cross & early_spark).astype(int)

    # --- Confirmed Signal ---
    # Fires inside bottom_ctx when BBTS crosses >= 60 (or >= 62) with >= 3 independent pillars aligned
    # and positive CUSUM + EMA10 reclaim (so we don't fire into falling knives).
    was_below_55 = bbts.shift(1).rolling(15, min_periods=5).min() < 50.0
    conf_cross = (bbts >= 60.0) & (bbts.shift(1) < 60.0)
    out["confirmed_signal_raw"] = (
        bottom_ctx
        & was_below_55
        & conf_cross
        & (n_pillars_bull >= 3)
        & (p2_cusum >= 35.0)
        & (close > ema10)
    ).astype(int)

    # Also store strict confirmed (>= 65) for threshold sensitivity comparison
    conf_cross_65 = (bbts >= 65.0) & (bbts.shift(1) < 65.0)
    out["confirmed_65_raw"] = (
        bottom_ctx
        & was_below_55
        & conf_cross_65
        & (n_pillars_bull >= 3)
        & (p2_cusum >= 45.0)
        & (close > ema10)
    ).astype(int)

    return out


def eval_signal_set(
    label: str,
    mask: pd.Series,
    outcomes: pd.DataFrame,
    base_20d: float,
    cooldown: int = 15,
) -> dict:
    ev = decluster_signals(mask.astype(bool), cooldown=cooldown)
    sub = outcomes.loc[ev].dropna(subset=["fwd_20d", "mfe_20d", "mae_20d"])
    if len(sub) == 0:
        return {"signal": label, "n": 0}
    mfe = sub["mfe_20d"].mean()
    mae = sub["mae_20d"].mean()
    return {
        "signal": label,
        "n": len(sub),
        "fwd_5d_%": round(sub["fwd_5d"].mean(), 2),
        "fwd_10d_%": round(sub["fwd_10d"].mean(), 2),
        "fwd_20d_%": round(sub["fwd_20d"].mean(), 2),
        "excess_20d_%": round(sub["fwd_20d"].mean() - base_20d, 2),
        "fwd_40d_%": round(sub["fwd_40d"].mean(), 2),
        "win_20d_%": round((sub["fwd_20d"] > 0).mean() * 100.0, 1),
        "win_40d_%": round((sub["fwd_40d"].dropna() > 0).mean() * 100.0, 1),
        "mfe_20d_%": round(mfe, 2),
        "mae_20d_%": round(mae, 2),
        "mfe/mae": round(mfe / abs(mae), 2),
    }


def simulate_swing_strategy(
    xu100: pd.DataFrame,
    bbts_df: pd.DataFrame,
    entry_col: str = "confirmed_signal_raw",
    exit_bbts: float = 38.0,
    atr_stop_mult: float = 2.5,
    max_hold: int = 60,
    cost_bps_rt: float = 20.0,
) -> tuple[pd.DataFrame, dict]:
    """
    Realistic single-position swing simulation on XU100 (strictly causal):
      - Signal at Close[t] -> Enter at Open[t+1]
      - Trailing stop = highest Close since entry - atr_stop_mult * ATR14 (checked on Close, exit next Open)
      - Regime exit if BBTS drops < exit_bbts (exit next Open)
      - Max hold = max_hold trading days
      - Round-trip transaction cost + slippage = cost_bps_rt (default 20 bps = 0.20%)
    """
    from features import compute_atr

    atr = compute_atr(xu100, 14)
    opens = xu100["Open"].values
    closes = xu100["Close"].values
    dates = xu100.index
    entries = bbts_df[entry_col].values
    bbts = bbts_df["BBTS"].values
    atr_v = atr.values

    trades = []
    n = len(xu100)
    i = 1
    while i < n - 2:
        if entries[i] == 1:
            entry_idx = i + 1
            entry_px = opens[entry_idx]
            peak_close = closes[entry_idx]
            exit_idx = min(n - 1, entry_idx + max_hold)
            reason = "max_hold"

            for j in range(entry_idx, min(n - 1, entry_idx + max_hold)):
                if closes[j] > peak_close:
                    peak_close = closes[j]
                trail_stop = peak_close - atr_stop_mult * atr_v[j]
                if closes[j] < trail_stop:
                    exit_idx = j + 1
                    reason = "atr_trail"
                    break
                if (j - entry_idx >= 5) and (bbts[j] < exit_bbts):
                    exit_idx = j + 1
                    reason = "bbts_exit"
                    break

            exit_px = opens[exit_idx]
            gross_ret = (exit_px / entry_px - 1.0) * 100.0
            net_ret = gross_ret - (cost_bps_rt / 100.0)
            trades.append(
                {
                    "signal_date": dates[i],
                    "entry_date": dates[entry_idx],
                    "exit_date": dates[exit_idx],
                    "entry_px": round(entry_px, 2),
                    "exit_px": round(exit_px, 2),
                    "hold_days": exit_idx - entry_idx,
                    "gross_ret_%": round(gross_ret, 2),
                    "net_ret_%": round(net_ret, 2),
                    "exit_reason": reason,
                    "bbts_at_sig": round(bbts[i], 1),
                }
            )
            i = exit_idx + 1
        else:
            i += 1

    tdf = pd.DataFrame(trades)
    if len(tdf) == 0:
        return tdf, {}

    wins = tdf["net_ret_%"] > 0
    gross_win = tdf.loc[wins, "net_ret_%"].sum()
    gross_loss = abs(tdf.loc[~wins, "net_ret_%"].sum())
    pf = gross_win / gross_loss if gross_loss > 0 else np.inf

    # Equity curve of strategy trades (compounded)
    eq = (1.0 + tdf["net_ret_%"] / 100.0).cumprod()
    peak_eq = eq.cummax()
    max_dd = ((eq / peak_eq - 1.0).min()) * 100.0
    total_ret = (eq.iloc[-1] - 1.0) * 100.0
    exposure_pct = (tdf["hold_days"].sum() / len(xu100)) * 100.0

    stats = {
        "trades": len(tdf),
        "win_rate_%": round(wins.mean() * 100.0, 1),
        "avg_net_ret_%": round(tdf["net_ret_%"].mean(), 2),
        "median_ret_%": round(tdf["net_ret_%"].median(), 2),
        "avg_hold_days": round(tdf["hold_days"].mean(), 1),
        "profit_factor": round(pf, 2),
        "compounded_ret_%": round(total_ret, 1),
        "max_trade_dd_%": round(max_dd, 1),
        "time_in_market_%": round(exposure_pct, 1),
    }
    return tdf, stats


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    xu100 = load_clean("XU100")
    xu030 = load_clean("XU030")
    xbank = load_clean("XBANK")
    xusin = load_clean("XUSIN")

    feat = build_feature_table(xu100, xu030, xbank, xusin, basket_close=None)
    bbts_df = compute_bbts(feat, xu100)
    outcomes = compute_forward_outcomes(xu100)

    # Warmup cut
    valid = bbts_df.index >= "2010-06-01"
    feat = feat.loc[valid]
    bbts_df = bbts_df.loc[valid]
    outcomes = outcomes.loc[valid]
    xu_v = xu100.loc[valid]

    ctx_mask = bbts_df["bottom_ctx"] == 1
    base_20d = outcomes.loc[ctx_mask, "fwd_20d"].dropna().mean()
    base_40d = outcomes.loc[ctx_mask, "fwd_40d"].dropna().mean()
    base_win = (outcomes.loc[ctx_mask, "fwd_20d"].dropna() > 0).mean() * 100.0
    base_mfe = outcomes.loc[ctx_mask, "mfe_20d"].dropna().mean()
    base_mae = outcomes.loc[ctx_mask, "mae_20d"].dropna().mean()

    print("\n=== BOTTOM CONTEXT BASELINE (2010-06 -> 2026-12) ===")
    print(
        f"Context days: {ctx_mask.sum()} ({ctx_mask.mean()*100:.1f}%) | "
        f"20d={base_20d:.2f}% | 40d={base_40d:.2f}% | win20={base_win:.1f}% | "
        f"MFE={base_mfe:.2f}% | MAE={base_mae:.2f}% | MFE/MAE={base_mfe/abs(base_mae):.2f}"
    )

    # 1. Threshold sensitivity & Signal Comparison
    sig_tests = {
        "Early Signal (BBTS>=50 + spark)": bbts_df["early_signal_raw"],
        "Confirmed Signal (BBTS>=60, 3+ pillars)": bbts_df["confirmed_signal_raw"],
        "Strict Confirmed (BBTS>=65, 3+ pillars)": bbts_df["confirmed_65_raw"],
        "BBTS >= 55 (raw cross in ctx)": ctx_mask & (bbts_df["BBTS"] >= 55) & (bbts_df["BBTS"].shift(1) < 55),
        "BBTS >= 60 (raw cross in ctx)": ctx_mask & (bbts_df["BBTS"] >= 60) & (bbts_df["BBTS"].shift(1) < 60),
        "BBTS >= 70 (raw cross in ctx)": ctx_mask & (bbts_df["BBTS"] >= 70) & (bbts_df["BBTS"].shift(1) < 70),
    }
    comp_rows = [eval_signal_set(k, v, outcomes, base_20d, cooldown=15) for k, v in sig_tests.items()]
    comp_df = pd.DataFrame(comp_rows)
    print("\n=== STAGE 3 BBTS SIGNAL & THRESHOLD COMPARISON ===")
    print(comp_df.to_string(index=False))
    comp_df.to_csv(RESULTS_DIR / "stage3_signal_comparison.csv", index=False)

    # 2. Era-by-Era / Walk-Forward Stability for Confirmed Signal & Early Signal
    eras = [
        ("2010-2015", "2010-06-01", "2015-12-31"),
        ("2016-2020", "2016-01-01", "2020-12-31"),
        ("2021-2023", "2021-01-01", "2023-12-31"),
        ("2024-2026 (OOS)", "2024-01-01", "2026-12-31"),
    ]
    print("\n=== ERA-BY-ERA STABILITY (Confirmed Signal BBTS>=60) ===")
    era_rows = []
    for era_name, s, e in eras:
        sl = (bbts_df.index >= s) & (bbts_df.index <= e)
        era_base = outcomes.loc[sl & ctx_mask, "fwd_20d"].dropna().mean()
        r = eval_signal_set(era_name, bbts_df.loc[sl, "confirmed_signal_raw"], outcomes.loc[sl], era_base, cooldown=15)
        r["era_base_20d_%"] = round(era_base, 2)
        era_rows.append(r)
    era_df = pd.DataFrame(era_rows)
    print(era_df.to_string(index=False))
    era_df.to_csv(RESULTS_DIR / "stage3_era_stability.csv", index=False)

    # 3. Realistic Swing Backtest (with 0.20% round-trip cost)
    print("\n=== SWING STRATEGY SIMULATION (Next-Open, 0.20% RT Cost, 2.5x ATR Trail) ===")
    for col, title in [
        ("early_signal_raw", "Early Signal Swing"),
        ("confirmed_signal_raw", "Confirmed (60) Swing"),
        ("confirmed_65_raw", "Strict Confirmed (65) Swing"),
    ]:
        tdf, st = simulate_swing_strategy(xu_v, bbts_df, entry_col=col)
        print(f"\n[{title}]")
        for k, v in st.items():
            print(f"  {k:20s}: {v}")
        if col == "confirmed_signal_raw":
            tdf.to_csv(RESULTS_DIR / "stage3_confirmed_trades.csv", index=False)
            print("\nRecent Confirmed Trades (2023-2026) — Verify on your TradingView Chart:")
            recent = tdf[tdf["signal_date"] >= "2023-01-01"]
            print(recent.to_string(index=False))

    # 4. Also print BBTS score bucket monotonicity (0-25, 25-40, 40-55, 55-70, 70-100)
    print("\n=== BBTS SCORE BUCKETS (All Days Inside Bottom Context) ===")
    bins = [0, 25, 40, 55, 70, 101]
    labels = ["0-25 (Weak/Bear)", "25-40 (Base Search)", "40-55 (Early Recovery)", "55-70 (Confirmed Turn)", "70-100 (Strong Bull)"]
    tmp = outcomes.loc[ctx_mask, ["fwd_10d", "fwd_20d", "fwd_40d", "mfe_20d", "mae_20d"]].copy()
    tmp["bucket"] = pd.cut(bbts_df.loc[ctx_mask, "BBTS"], bins=bins, labels=labels, right=False)
    bstats = tmp.groupby("bucket", observed=False).agg(
        days=("fwd_20d", "count"),
        fwd_10d=("fwd_10d", "mean"),
        fwd_20d=("fwd_20d", "mean"),
        fwd_40d=("fwd_40d", "mean"),
        win_20d=("fwd_20d", lambda x: (x > 0).mean() * 100.0),
        mfe_20d=("mfe_20d", "mean"),
        mae_20d=("mae_20d", "mean"),
    ).round(2)
    bstats["mfe/mae"] = (bstats["mfe_20d"] / bstats["mae_20d"].abs()).round(2)
    print(bstats.to_string())
    bstats.to_csv(RESULTS_DIR / "stage3_bbts_buckets.csv")

    # Save full BBTS series for Stage 4 (HMM comparison) & Stage 5 (Pine verification)
    merged = pd.concat([xu_v[["Open", "High", "Low", "Close", "Volume"]], feat, bbts_df, outcomes], axis=1)
    merged = merged.loc[:, ~merged.columns.duplicated()]
    merged.to_csv(RESULTS_DIR / "stage3_bbts_full.csv")


if __name__ == "__main__":
    main()
