"""
Live Daily BIST100 BBTS + Causal Walk-Forward HMM Scanner.

Fetches the latest daily BIST100/XU030/XBANK/XUSIN data, computes the exact BBTS v2
5-pillar score, EMA50 regime status, AND strictly causal 3-state Gaussian HMM regime
probabilities (P_Bear, P_Base, P_Bull) to deliver the validated 84% OOS confirmation check.

Usage:
    F:\python\WPy64-3980\python-3.9.8.amd64\python.exe src\daily_scanner.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from data_loader import download_all
from features import build_feature_table
from bbts_model import compute_bbts
from hmm_regime_test import CausalGaussianHMM


def run_live_scan(refresh_data: bool = True) -> None:
    if refresh_data:
        print("Güncel BIST verileri çekiliyor (XU100, XU030, XBANK, XUSIN)...")
        datasets = download_all(force=True)
    else:
        datasets = download_all(force=False)

    xu100 = datasets["XU100"]
    xu030 = datasets["XU030"]
    xbank = datasets["XBANK"]
    xusin = datasets["XUSIN"]

    feat = build_feature_table(xu100, xu030, xbank, xusin, basket_close=None)
    bbts = compute_bbts(feat, xu100)

    # EMA50 regime
    ema50 = xu100["Close"].ewm(span=50, adjust=False).mean()
    above_ema50 = xu100["Close"] > ema50

    # Fit strictly causal 3-state HMM on all completed prior years (< current year)
    # and run online forward filter up to today (ZERO look-ahead!)
    vol20 = feat["log_ret"].rolling(20, min_periods=20).std().shift(1)
    z_ret5 = (np.log(xu100["Close"] / xu100["Close"].shift(5)) / (vol20 * np.sqrt(5) + 1e-10)).clip(-4.0, 4.0)
    obs = pd.DataFrame(
        {
            "z_ret5": z_ret5,
            "log_svr": feat["log_svr"].clip(-4.0, 4.0),
            "sector_breadth": feat["sector_breadth"],
        },
        index=xu100.index,
    ).dropna()

    latest_year = obs.index.max().year
    train_mask = obs.index < f"{latest_year}-01-01"
    X_train = obs.loc[train_mask].values
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0) + 1e-8

    hmm = CausalGaussianHMM(n_states=3, n_iter=40)
    hmm.fit((X_train - mu) / sd)
    probs = hmm.filter_causal((obs.values - mu) / sd)

    hmm_df = pd.DataFrame(probs, index=obs.index, columns=["P_Bear", "P_Base", "P_Bull"]) * 100.0

    # Combine last 10 trading days
    summary = pd.DataFrame(
        {
            "Close": xu100["Close"],
            "BBTS": bbts["BBTS"],
            "DipBölge": bbts["bottom_ctx"],
            "EMA50+": above_ema50.astype(int),
            "Sütun": bbts["n_pillars_bull"],
            "P1_Yapı": bbts["P1_struct"],
            "P2_CUSUM": bbts["P2_cusum"],
            "P3_Mom": bbts["P3_mom_decay"],
            "P4_Hacim": bbts["P4_vol"],
            "P5_Yayılım": bbts["P5_breadth"],
        },
        index=xu100.index,
    ).join(hmm_df)

    last10 = summary.tail(10)
    today = summary.iloc[-1]
    today_dt = summary.index[-1].strftime("%Y-%m-%d")

    print("\n" + "=" * 78)
    print(f"  BIST100 CANLI BBTS + HMM REJİM RAPORU  |  Son Bar: {today_dt}")
    print("=" * 78)
    print(f"  XU100 Kapanış   : {today['Close']:.2f}  |  EMA50: {ema50.iloc[-1]:.2f} ({'ÜSTÜNDE (Güçlü)' if today['EMA50+'] else 'ALTINDA (Tepki Bölgesi)'})")
    print(f"  BBTS Skor (0-100): {today['BBTS']:.1f}  |  Dip Bölgesi: {'AKTİF' if today['DipBölge'] else 'PASİF'}  |  Onaylı Sütun: {int(today['Sütun'])} / 5")
    print("-" * 78)
    print(f"  P1 Yapı / Tuzak : {today['P1_Yapı']:5.1f}  (>= 50 onay)")
    print(f"  P2 CUSUM Rejim  : {today['P2_CUSUM']:5.1f}  (>= 45 onay)")
    print(f"  P3 Mom & Baskı  : {today['P3_Mom']:5.1f}  (>= 55 onay)")
    print(f"  P4 Hacim Akışı  : {today['P4_Hacim']:5.1f}  (>= 55 onay)")
    print(f"  P5 BIST Yayılım : {today['P5_Yayılım']:5.1f}  (>= 55 onay)")
    print("-" * 78)
    print(
        f"  HMM Rejim Olasılıkları (Sıfır Look-Ahead, {latest_year-1} sonuna kadar eğitimli):"
    )
    print(
        f"    Düşüş (Bear) : %{today['P_Bear']:5.1f}  |  "
        f"Taban (Base) : %{today['P_Base']:5.1f}  |  "
        f"Yükseliş (Bull) : %{today['P_Bull']:5.1f}"
    )
    print("-" * 78)

    # Final combined verdict (BBTS v2 + HMM)
    bbts_val = today["BBTS"]
    pillars = int(today["Sütun"])
    p_bull = today["P_Bull"]
    in_dip = bool(today["DipBölge"])
    abv50 = bool(today["EMA50+"])

    if bbts_val < 25:
        verdict = "UZAK DUR — Güçlü düşüş / satıcı kontrolü."
    elif in_dip and bbts_val >= 60 and pillars >= 4 and p_bull >= 50:
        if abv50:
            verdict = "A+ GÜÇLÜ ONAY — BBTS (4+ sütun) + EMA50 üstü + HMM Bull (>=%50) hizalı!"
        else:
            verdict = "GÜÇLÜ DİP DÖNÜŞÜ (EMA50 Altı) — BBTS + HMM onaylı, üst kanal direncine dikkat."
    elif in_dip and bbts_val >= 60 and pillars >= 4:
        verdict = "TEYİTLİ BBTS (HMM Beklemede) — BBTS güçlü ama HMM Bull henüz <%50; kademeli izle."
    elif in_dip and bbts_val >= 50:
        verdict = "TABAN / HAZIRLAN — Dip toplama işaretleri var; BBTS>=60, 4+ sütun ve HMM Bull>=%50 bekle."
    elif not in_dip and bbts_val >= 60:
        verdict = "MEVCUT TREND DEVAM — Dip bölgesi geride kaldı; yeni dip girişi değil, trend takibi."
    else:
        verdict = "DİP ARAYIŞI / BEKLE — Henüz istatistiksel kalkış teyidi yok."

    print(f"  CANLI KARAR     : {verdict}")
    print("=" * 78)
    print("\nSon 10 İş Günü Gelişimi:")
    disp = last10[["Close", "BBTS", "Sütun", "P2_CUSUM", "P3_Mom", "P4_Hacim", "P_Bear", "P_Base", "P_Bull"]].copy()
    disp.index = disp.index.strftime("%Y-%m-%d")
    print(disp.round(1).to_string())


if __name__ == "__main__":
    refresh = "--cached" not in sys.argv
    run_live_scan(refresh_data=refresh)
