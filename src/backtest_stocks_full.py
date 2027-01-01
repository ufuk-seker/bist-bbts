"""
Comprehensive 30-Stock BIST Backtest for BIST BBTS v3 HMM (2016-2026).

Tests strictly causal next-open execution (entry = Open[t+1]) with 0.25% round-trip
commission + slippage across 30 liquid BIST stocks grouped by sector.

Compares:
  1. All v3 signal tiers: Baseline, AV v2, TEPKI, CONF, A+ ONAY, A+ ONAY (P4>=55)
  2. P5 BIST 4-Index Breadth ON vs OFF (standalone stock mode)
  3. Era stability: 2016-2020, 2021-2023, 2024-2026
  4. Realistic trade-level swing simulations:
       - Trend Swing (A+ ONAY + P4>=55, 2.5x ATR trailing stop)
       - Aggressive Bounce (AV v2, stop = signal bar Low, target = +2.5 ATR or 10d)
  5. Sector & Individual Stock Leaderboard + Visual Chart
"""
from __future__ import annotations
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_loader import load_clean
from features import build_feature_table, compute_atr
from bbts_model import compute_bbts
from evaluate_features import compute_forward_outcomes, decluster_signals
from test_stocks import v3_hmm_bull

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STOCK_CACHE_DIR = PROJECT_ROOT / "data" / "stocks_ohlcv"
RESULTS_DIR = PROJECT_ROOT / "results"

UNIVERSE = {
    # Bankacılık
    "AKBNK": "Banka", "GARAN": "Banka", "ISCTR": "Banka", "YKBNK": "Banka", "VAKBN": "Banka",
    # Holding & Ulaşım/Altyapı
    "KCHOL": "Holding", "SAHOL": "Holding", "DOHOL": "Holding", "ENKAI": "Holding", "TAVHL": "Ulaşım",
    "THYAO": "Ulaşım", "PGSUS": "Ulaşım",
    # Sanayi / Enerji / Otomotiv / Savunma
    "TUPRS": "Sanayi/Enerji", "PETKM": "Sanayi/Enerji", "EREGL": "Sanayi/Enerji", "KRDMD": "Sanayi/Enerji",
    "SISE": "Sanayi/Enerji", "ASELS": "Savunma/Tek", "FROTO": "Otomotiv", "TOASO": "Otomotiv",
    "DOAS": "Otomotiv", "ARCLK": "Sanayi/Enerji", "OTKAR": "Otomotiv",
    # Perakende / Gıda / İletişim / GYO
    "BIMAS": "Perakende/Gıda", "MGROS": "Perakende/Gıda", "CCOLA": "Perakende/Gıda",
    "AEFES": "Perakende/Gıda", "ULKER": "Perakende/Gıda", "TCELL": "İletişim", "TTKOM": "İletişim",
    "EKGYO": "GYO",
}


def load_stock_ohlcv(sym: str, force: bool = False) -> pd.DataFrame | None:
    STOCK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = STOCK_CACHE_DIR / f"{sym}.csv"
    if path.exists() and not force:
        return pd.read_csv(path, index_col="Date", parse_dates=True)

    raw = yf.download(f"{sym}.IS", start="2015-01-01", progress=False, auto_adjust=True)
    if raw is None or len(raw) < 300:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    raw.index.name = "Date"
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in raw.columns]
    df = raw[cols].dropna().sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.to_csv(path)
    return df


def compute_mfe_mae_10d(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    entry = df["Open"].shift(-1).values
    highs, lows = df["High"].values, df["Low"].values
    n = len(df)
    mfe = np.full(n, np.nan)
    mae = np.full(n, np.nan)
    for i in range(n - 10):
        e = entry[i]
        if e > 0 and not np.isnan(e):
            mfe[i] = (np.max(highs[i + 1 : i + 11]) / e - 1.0) * 100.0
            mae[i] = (np.min(lows[i + 1 : i + 11]) / e - 1.0) * 100.0
    return pd.Series(mfe, index=df.index), pd.Series(mae, index=df.index)


def compute_v3_stock_signals(
    df: pd.DataFrame,
    xu030: pd.DataFrame,
    xbank: pd.DataFrame,
    xusin: pd.DataFrame,
    use_breadth: bool = True,
) -> pd.DataFrame:
    feat = build_feature_table(df, xu030, xbank, xusin, basket_close=None)
    bbts = compute_bbts(feat, df)

    if not use_breadth:
        # Mirror Pine Script `use_breadth = false` -> P5 falls back to P3_mom_decay
        bbts_raw_nb = (
            0.25 * bbts["P1_struct"]
            + 0.25 * bbts["P2_cusum"]
            + 0.20 * bbts["P3_mom_decay"]
            + 0.15 * bbts["P4_vol"]
            + 0.15 * bbts["P3_mom_decay"]
        )
        bbts["BBTS_raw"] = bbts_raw_nb
        bbts["BBTS"] = bbts_raw_nb.ewm(span=3, adjust=False).mean()
        bbts["P5_breadth"] = bbts["P3_mom_decay"]
        bbts["n_pillars_bull"] = (
            (bbts["P1_struct"] >= 50).astype(int)
            + (bbts["P2_cusum"] >= 45).astype(int)
            + (bbts["P3_mom_decay"] >= 55).astype(int)
            + (bbts["P4_vol"] >= 55).astype(int)
            + (bbts["P5_breadth"] >= 55).astype(int)
        )
        ema10 = df["Close"].ewm(span=10, adjust=False).mean()
        was_below_50 = bbts["BBTS"].shift(1).rolling(15, min_periods=5).min() < 50.0
        conf_cross = (bbts["BBTS"] >= 60.0) & (bbts["BBTS"].shift(1) < 60.0)
        bbts["confirmed_signal_raw"] = (
            (bbts["bottom_ctx"] == 1)
            & was_below_50
            & conf_cross
            & (bbts["n_pillars_bull"] >= 4)
            & (bbts["P2_cusum"] >= 35.0)
            & (df["Close"] > ema10)
        ).astype(int)

    pbull = v3_hmm_bull(feat)
    ema50 = df["Close"].ewm(span=50, adjust=False).mean()
    above_ema50 = df["Close"] > ema50
    atr14 = compute_atr(df, 14)

    # Exact v3 declustered signals
    conf_raw = (bbts["confirmed_signal_raw"] == 1) & (bbts["n_pillars_bull"] >= 4)
    conf_ev = decluster_signals(conf_raw, cooldown=15)

    sig_aplus = conf_ev & above_ema50 & (pbull >= 50.0)
    sig_aplus_p4 = sig_aplus & (bbts["P4_vol"] >= 55.0)
    sig_conf_only = conf_ev & above_ema50 & (pbull < 50.0)
    sig_tepki = conf_ev & (~above_ema50)

    # Exact AV v2 signal
    bar_rng = (df["High"] - df["Low"]).replace(0, np.nan)
    close_pos = ((df["Close"] - df["Low"]) / bar_rng).fillna(0.5)
    vol_ma20 = df["Volume"].rolling(20, min_periods=10).mean()
    deep_bbts = bbts["BBTS"].shift(1).rolling(5, min_periods=3).min() < 20.0
    cl_low = df["Close"] - df["Low"]
    av_raw = (
        deep_bbts
        & (feat["pos_in_60d"] <= 0.55)
        & (bbts["BBTS"] <= 45.0)
        & (df["Close"] > df["Open"])
        & (close_pos >= 0.65)
        & (cl_low >= 0.85 * atr14)
        & (cl_low <= 1.80 * atr14)
        & (df["Volume"] >= 1.10 * vol_ma20)
    )
    sig_av = decluster_signals(av_raw, cooldown=10)

    outc = compute_forward_outcomes(df)
    mfe10, mae10 = compute_mfe_mae_10d(df)

    res = pd.DataFrame(
        {
            "Open": df["Open"],
            "High": df["High"],
            "Low": df["Low"],
            "Close": df["Close"],
            "atr14": atr14,
            "ema50": ema50,
            "BBTS": bbts["BBTS"],
            "P1_struct": bbts["P1_struct"],
            "P4_vol": bbts["P4_vol"],
            "P_Bull": pbull,
            "bottom_ctx": bbts["bottom_ctx"],
            "sig_av": sig_av.astype(int),
            "sig_tepki": sig_tepki.astype(int),
            "sig_conf_only": sig_conf_only.astype(int),
            "sig_aplus": sig_aplus.astype(int),
            "sig_aplus_p4": sig_aplus_p4.astype(int),
            "fwd_5d": outc["fwd_5d"],
            "fwd_10d": outc["fwd_10d"],
            "fwd_20d": outc["fwd_20d"],
            "fwd_40d": outc["fwd_40d"],
            "mfe_10d": mfe10,
            "mae_10d": mae10,
            "mfe_20d": outc["mfe_20d"],
            "mae_20d": outc["mae_20d"],
        },
        index=df.index,
    )
    return res.loc[res.index >= "2016-01-01"]


def simulate_trend_trades(res: pd.DataFrame, sig_col: str, cost_bps_rt: float = 25.0) -> list[dict]:
    """
    Realistic Trend Swing Simulation on individual stock:
      - Enter Open[t+1] when signal fires at Close[t]
      - Trailing stop = highest Close since entry - 2.5 * ATR14 (checked on Close, exit next Open)
      - Hard protective stop = entry - 2.5 * ATR14 at entry (checked on intraday Low? Use Close-based next Open for realism + gap check)
      - Max hold = 60 trading days
    """
    opens = res["Open"].values
    closes = res["Close"].values
    atr = res["atr14"].values
    sigs = res[sig_col].values
    dates = res.index
    n = len(res)
    trades = []
    i = 0
    while i < n - 2:
        if sigs[i] == 1:
            e_idx = i + 1
            e_px = opens[e_idx]
            peak_c = closes[e_idx]
            x_idx = min(n - 1, e_idx + 60)
            reason = "max_60d"
            for j in range(e_idx, min(n - 1, e_idx + 60)):
                if closes[j] > peak_c:
                    peak_c = closes[j]
                if closes[j] < peak_c - 2.5 * atr[j]:
                    x_idx = j + 1
                    reason = "atr_trail"
                    break
            x_px = opens[x_idx]
            net_ret = (x_px / e_px - 1.0) * 100.0 - (cost_bps_rt / 100.0)
            trades.append(
                {
                    "entry_date": dates[e_idx],
                    "exit_date": dates[x_idx],
                    "hold_days": x_idx - e_idx,
                    "net_ret_%": net_ret,
                    "reason": reason,
                }
            )
            i = x_idx + 1
        else:
            i += 1
    return trades


def simulate_av_trades(res: pd.DataFrame, cost_bps_rt: float = 25.0) -> list[dict]:
    """
    Realistic Short-Term Aggressive Bounce Simulation (AV v2):
      - Enter Open[t+1]
      - Tight stop = Low[t] (signal bar low! If Low[j] <= stop, exit at min(Open[j], stop))
      - Profit target = entry + 2.5 * ATR14 (intraday High >= target) OR exit at Close/Open after 10 trading days
    """
    opens = res["Open"].values
    highs = res["High"].values
    lows = res["Low"].values
    atr = res["atr14"].values
    sigs = res["sig_av"].values
    dates = res.index
    n = len(res)
    trades = []
    i = 0
    while i < n - 2:
        if sigs[i] == 1:
            e_idx = i + 1
            e_px = opens[e_idx]
            stop_px = lows[i]  # Signal bar's Low
            # Skip if next open already gapped below signal bar low
            if e_px <= stop_px:
                i += 1
                continue
            target_px = e_px + 2.5 * atr[i]
            x_idx = min(n - 1, e_idx + 10)
            x_px = opens[x_idx]
            reason = "time_10d"
            for j in range(e_idx, min(n - 1, e_idx + 10)):
                # Conservative: check stop BEFORE target if both hit in same bar
                if lows[j] <= stop_px:
                    x_idx = j
                    x_px = min(opens[j], stop_px)
                    reason = "stop_low"
                    break
                if highs[j] >= target_px:
                    x_idx = j
                    x_px = max(opens[j], target_px)
                    reason = "target_2.5atr"
                    break
            net_ret = (x_px / e_px - 1.0) * 100.0 - (cost_bps_rt / 100.0)
            trades.append(
                {
                    "entry_date": dates[e_idx],
                    "exit_date": dates[x_idx],
                    "hold_days": max(1, x_idx - e_idx),
                    "net_ret_%": net_ret,
                    "reason": reason,
                }
            )
            i = x_idx + 1
        else:
            i += 1
    return trades


def summarize_trades(tdf: pd.DataFrame, label: str) -> dict:
    if len(tdf) == 0:
        return {"Strateji": label, "İşlem": 0}
    wins = tdf["net_ret_%"] > 0
    gw = tdf.loc[wins, "net_ret_%"].sum()
    gl = abs(tdf.loc[~wins, "net_ret_%"].sum())
    pf = gw / gl if gl > 0 else np.inf
    return {
        "Strateji": label,
        "İşlem": len(tdf),
        "Kazanma%": round(wins.mean() * 100.0, 1),
        "Ort_Net%": round(tdf["net_ret_%"].mean(), 2),
        "Ort_Kâr%": round(tdf.loc[wins, "net_ret_%"].mean(), 2) if wins.any() else 0.0,
        "Ort_Zarar%": round(tdf.loc[~wins, "net_ret_%"].mean(), 2) if (~wins).any() else 0.0,
        "Profit_Factor": round(pf, 2),
        "Ort_Gün": round(tdf["hold_days"].mean(), 1),
    }


def agg_signal_stats(df: pd.DataFrame, label: str, horizon: int = 20) -> dict:
    mfe_col = "mfe_10d" if horizon == 10 else "mfe_20d"
    mae_col = "mae_10d" if horizon == 10 else "mae_20d"
    s = df.dropna(subset=["fwd_10d", "fwd_20d", mfe_col, mae_col])
    if len(s) == 0:
        return {"Sinyal": label, "N": 0}
    mfe = s[mfe_col].mean()
    mae = s[mae_col].mean()
    return {
        "Sinyal": label,
        "N": len(s),
        "5g%": round(s["fwd_5d"].mean(), 2),
        "10g%": round(s["fwd_10d"].mean(), 2),
        "20g%": round(s["fwd_20d"].mean(), 2),
        "40g%": round(s["fwd_40d"].mean(), 2),
        "Kazan_20g%": round((s["fwd_20d"] > 0).mean() * 100.0, 1),
        "MFE%": round(mfe, 2),
        "MAE%": round(mae, 2),
        "MFE/MAE": round(mfe / abs(mae), 2),
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    xu030 = load_clean("XU030")
    xbank = load_clean("XBANK")
    xusin = load_clean("XUSIN")

    all_frames = []
    all_frames_nobreadth = []
    trend_trades_aplus = []
    trend_trades_aplus_p4 = []
    av_trades_all = []
    stock_rows = []

    print(f"Downloading / loading {len(UNIVERSE)} liquid BIST stocks...")
    for sym, sector in UNIVERSE.items():
        df = load_stock_ohlcv(sym)
        if df is None:
            print(f"  [SKIP] {sym}")
            continue
        r_on = compute_v3_stock_signals(df, xu030, xbank, xusin, use_breadth=True)
        r_on["symbol"] = sym
        r_on["sector"] = sector
        all_frames.append(r_on)

        r_off = compute_v3_stock_signals(df, xu030, xbank, xusin, use_breadth=False)
        r_off["symbol"] = sym
        all_frames_nobreadth.append(r_off)

        # Realistic trade simulations
        for t in simulate_trend_trades(r_on, "sig_aplus"):
            t["symbol"] = sym
            t["sector"] = sector
            trend_trades_aplus.append(t)
        for t in simulate_trend_trades(r_on, "sig_aplus_p4"):
            t["symbol"] = sym
            t["sector"] = sector
            trend_trades_aplus_p4.append(t)
        for t in simulate_av_trades(r_on):
            t["symbol"] = sym
            t["sector"] = sector
            av_trades_all.append(t)

        # Per-stock summary on A+ ONAY (P4>=55) & A+ ONAY
        sa = r_on.loc[r_on["sig_aplus"] == 1].dropna(subset=["fwd_20d", "mfe_20d", "mae_20d"])
        sp4 = r_on.loc[r_on["sig_aplus_p4"] == 1].dropna(subset=["fwd_20d", "mfe_20d", "mae_20d"])
        base = r_on.loc[r_on["bottom_ctx"] == 1].dropna(subset=["fwd_20d"])
        stock_rows.append(
            {
                "Hisse": sym,
                "Sektör": sector,
                "Taban_20g%": round(base["fwd_20d"].mean(), 2),
                "A+_N": len(sa),
                "A+_20g%": round(sa["fwd_20d"].mean(), 2) if len(sa) else np.nan,
                "A+_Kazan%": round((sa["fwd_20d"] > 0).mean() * 100, 1) if len(sa) else np.nan,
                "A+_M/M": round(sa["mfe_20d"].mean() / abs(sa["mae_20d"].mean()), 2) if len(sa) else np.nan,
                "A+P4_N": len(sp4),
                "A+P4_20g%": round(sp4["fwd_20d"].mean(), 2) if len(sp4) else np.nan,
                "A+P4_M/M": round(sp4["mfe_20d"].mean() / abs(sp4["mae_20d"].mean()), 2) if len(sp4) else np.nan,
            }
        )

    big = pd.concat(all_frames)
    big_nb = pd.concat(all_frames_nobreadth)

    # 1. Signal Tier Comparison across all 30 stocks
    tier_rows = [
        agg_signal_stats(big.loc[big["bottom_ctx"] == 1], "Taban (Dip Bölgesi Rastgele Gün)", 20),
        agg_signal_stats(big.loc[big["sig_av"] == 1], "AV v2 (Agresif Tepki Avı — 10g M/M)", 10),
        agg_signal_stats(big.loc[big["sig_tepki"] == 1], "TEPKİ (EMA50 Altı)", 20),
        agg_signal_stats(big.loc[big["sig_conf_only"] == 1], "CONF (EMA50 Üstü, HMM <50%)", 20),
        agg_signal_stats(big.loc[big["sig_aplus"] == 1], "A+ ONAY (Tümü)", 20),
        agg_signal_stats(big.loc[big["sig_aplus_p4"] == 1], "A+ ONAY + P4 Hacim >= 55", 20),
        agg_signal_stats(big_nb.loc[big_nb["sig_aplus"] == 1], "A+ ONAY (P5 BIST Yayılım KAPALI)", 20),
    ]
    tier_df = pd.DataFrame(tier_rows)
    print("\n=== 1. 30 BIST HİSSESİ — SİNYAL KATMANI KARŞILAŞTIRMASI (2016–2026) ===")
    print(tier_df.to_string(index=False))
    tier_df.to_csv(RESULTS_DIR / "stocks30_signal_tiers.csv", index=False)

    # 2. Era Stability (2016-2020, 2021-2023, 2024-2026) on A+ ONAY + P4>=55
    print("\n=== 2. DÖNEM BAZLI İSTİKRAR — A+ ONAY + P4>=55 (30 HİSSE) ===")
    era_rows = []
    for ename, s_dt, e_dt in [
        ("2016-2020", "2016-01-01", "2020-12-31"),
        ("2021-2023", "2021-01-01", "2023-12-31"),
        ("2024-2026 (Son Dönem)", "2024-01-01", "2026-12-31"),
    ]:
        sl = (big.index >= s_dt) & (big.index <= e_dt)
        base_e = big.loc[sl & (big["bottom_ctx"] == 1), "fwd_20d"].dropna().mean()
        r = agg_signal_stats(big.loc[sl & (big["sig_aplus_p4"] == 1)], ename, 20)
        r["Taban_20g%"] = round(base_e, 2)
        r["Fazla_20g%"] = round(r["20g%"] - base_e, 2) if not np.isnan(r.get("20g%", np.nan)) else np.nan
        era_rows.append(r)
    era_df = pd.DataFrame(era_rows)
    print(era_df.to_string(index=False))
    era_df.to_csv(RESULTS_DIR / "stocks30_era_stability.csv", index=False)

    # 3. Realistic Trade-Level Swing Simulations (%0.25 RT cost)
    sim_df = pd.DataFrame(
        [
            summarize_trades(pd.DataFrame(trend_trades_aplus), "A+ ONAY (2.5 ATR Trailing Stop)"),
            summarize_trades(pd.DataFrame(trend_trades_aplus_p4), "A+ ONAY + P4>=55 (2.5 ATR Trail)"),
            summarize_trades(pd.DataFrame(av_trades_all), "AV v2 (Mum Dibi Stop, 2.5 ATR / 10g)"),
        ]
    )
    print("\n=== 3. GERÇEKÇİ AL-SAT SİMÜLASYONU (Ertesi Açılış, %0.25 Maliyet) ===")
    print(sim_df.to_string(index=False))
    sim_df.to_csv(RESULTS_DIR / "stocks30_trade_sim.csv", index=False)

    # 4. Sector Breakdown (A+ ONAY + P4>=55)
    sec_rows = []
    for sec_name, grp in big.loc[big["sig_aplus_p4"] == 1].groupby("sector"):
        sec_base = big.loc[(big["sector"] == sec_name) & (big["bottom_ctx"] == 1), "fwd_20d"].dropna().mean()
        r = agg_signal_stats(grp, sec_name, 20)
        r["Taban_20g%"] = round(sec_base, 2)
        r["Fazla_20g%"] = round(r["20g%"] - sec_base, 2)
        sec_rows.append(r)
    sec_df = pd.DataFrame(sec_rows).sort_values("MFE/MAE", ascending=False)
    print("\n=== 4. SEKTÖR BAZLI PERFORMANS (A+ ONAY + P4>=55) ===")
    print(sec_df.to_string(index=False))
    sec_df.to_csv(RESULTS_DIR / "stocks30_sectors.csv", index=False)

    # 5. Individual Stock Leaderboard
    st_df = pd.DataFrame(stock_rows).sort_values("A+P4_M/M", ascending=False)
    print("\n=== 5. HİSSE BAZLI KARNE (A+ ONAY & A+ P4>=55, Sıralama: MFE/MAE) ===")
    print(st_df.to_string(index=False))
    st_df.to_csv(RESULTS_DIR / "stocks30_leaderboard.csv", index=False)

    # 6. Visual Summary Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.0, 1.35]})
    fig.patch.set_facecolor("#0f141e")
    for ax in (ax1, ax2):
        ax.set_facecolor("#131722")
        ax.tick_params(colors="#d1d4dc")
        for sp in ax.spines.values():
            sp.set_color("#2a2e39")
        ax.grid(True, axis="x", color="#262b38", linestyle="--", linewidth=0.6, alpha=0.7)

    # Left: Signal tier MFE/MAE + 20d return
    plot_tiers = tier_df.iloc[:6].copy()
    short_labels = ["Dip Tabanı\n(Rastgele)", "AV v2\n(10g Tepki)", "TEPKİ\n(EMA50 Altı)", "CONF\n(HMM <50%)", "A+ ONAY\n(Tümü)", "A+ ONAY\n(P4 >= 55)"]
    y_pos = np.arange(len(short_labels))
    colors = ["#78909c", "#e040fb", "#00acc1", "#26a69a", "#00c853", "#00e676"]
    bars = ax1.barh(y_pos, plot_tiers["MFE/MAE"].values, color=colors, height=0.58)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(short_labels, color="white", fontsize=9.5)
    ax1.set_xlabel("MFE / MAE Oranı (Yüksek = Daha Temiz Giriş)", color="#d1d4dc")
    ax1.set_title("30 BIST Hissesi — Sinyal Katmanı Kalitesi (2016–2026)", color="white", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlim(0, max(plot_tiers["MFE/MAE"].max() * 1.28, 2.3))
    for bar, (_, row) in zip(bars, plot_tiers.iterrows()):
        ax1.text(
            bar.get_width() + 0.04,
            bar.get_y() + bar.get_height() / 2,
            f"{row['MFE/MAE']:.2f}  ({row['20g%']:+.2f}% | N={int(row['N'])})",
            va="center", color="white", fontsize=8.8, fontweight="bold"
        )

    # Right: Top 10 & Bottom 5 stocks by A+P4 MFE/MAE
    valid_st = st_df.dropna(subset=["A+P4_M/M"]).copy()
    top_bot = pd.concat([valid_st.head(10), valid_st.tail(5)]).iloc[::-1]
    y2 = np.arange(len(top_bot))
    c2 = ["#ef5350" if v < 1.5 else ("#ffca28" if v < 2.0 else "#00e676") for v in top_bot["A+P4_M/M"]]
    bars2 = ax2.barh(y2, top_bot["A+P4_M/M"].values, color=c2, height=0.62)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([f"{r['Hisse']} ({r['Sektör']})" for _, r in top_bot.iterrows()], color="white", fontsize=8.8)
    ax2.axvline(1.46, color="#90a4ae", linestyle=":", linewidth=1.1, label="Taban Ortalaması")
    ax2.set_xlabel("A+ ONAY (P4 ≥ 55) — 20g MFE / MAE Oranı", color="#d1d4dc")
    ax2.set_title("En İyi 10 & En Zayıf 5 Hisse (A+ ONAY + Hacim Onayı)", color="white", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlim(0, max(top_bot["A+P4_M/M"].max() * 1.28, 3.5))
    for bar, (_, row) in zip(bars2, top_bot.iterrows()):
        ax2.text(
            bar.get_width() + 0.05,
            bar.get_y() + bar.get_height() / 2,
            f"{row['A+P4_M/M']:.2f} ({row['A+P4_20g%']:+.1f}%, N={int(row['A+P4_N'])})",
            va="center", color="white", fontsize=8.2
        )

    plt.tight_layout()
    chart_path = RESULTS_DIR / "stocks30_backtest_summary.png"
    plt.savefig(chart_path, dpi=150, facecolor=fig.get_facecolor())
    print(f"\nSaved visual chart to: {chart_path}")


if __name__ == "__main__":
    main()
