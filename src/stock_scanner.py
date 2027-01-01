"""
All-BIST Daily Stock Scanner for BIST BBTS v3 HMM (~620 active BIST stocks).

Downloads latest 14-month daily OHLCV for XU100/XU030/XBANK/XUSIN and all active BIST
stocks in fast parallel chunks, computes exact v3 BBTS + 5 Pillars + Causal HMM + AV v2
+ SMA200 distance + 20d Avg TL Volume (liquidity), prints a concise terminal summary,
and exports:
  - results/bist_tum_tarama.csv
  - results/bist_tum_tarama.html (interactive dark-mode dashboard with filters & direct TV links)

Usage:
    F:\python\WPy64-3980\python-3.9.8.amd64\python.exe src\stock_scanner.py
"""
from __future__ import annotations
from pathlib import Path
import json
import sys
import time
import warnings
import webbrowser
import numpy as np
import pandas as pd
import requests
import yfinance as yf

from features import build_feature_table, compute_atr
from bbts_model import compute_bbts
from evaluate_features import decluster_signals
from test_stocks import v3_hmm_bull

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
DOCS_DIR = PROJECT_ROOT / "docs"
TICKER_CACHE = DATA_DIR / "bist_all_tickers.csv"
JOURNAL_PATH = RESULTS_DIR / "sinyal_gunlugu.csv"


def fetch_bist_ticker_list() -> pd.DataFrame:
    """Fetch complete list of active BIST equities (name, description, sector)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    url = "https://scanner.tradingview.com/turkey/scan"
    payload = {
        "filter": [
            {"left": "exchange", "operation": "equal", "right": "BIST"},
            {"left": "type", "operation": "equal", "right": "stock"},
        ],
        "columns": ["name", "description", "sector"],
        "range": [0, 1000],
    }
    try:
        r = requests.post(url, json=payload, timeout=15)
        if r.status_code == 200:
            rows = []
            for item in r.json().get("data", []):
                d = item.get("d", [])
                if len(d) >= 1 and d[0]:
                    rows.append(
                        {
                            "symbol": str(d[0]).strip().upper(),
                            "name": str(d[1] or "").strip(),
                            "sector": str(d[2] or "Diğer").strip(),
                        }
                    )
            if len(rows) > 100:
                tdf = pd.DataFrame(rows).drop_duplicates(subset=["symbol"]).sort_values("symbol")
                tdf.to_csv(TICKER_CACHE, index=False)
                return tdf
    except Exception:
        pass

    if TICKER_CACHE.exists():
        return pd.read_csv(TICKER_CACHE)
    raise RuntimeError("BIST hisse listesi alınamadı ve yerel önbellek bulunamadı.")


def download_index_14m(ticker: str) -> pd.DataFrame:
    raw = yf.download(ticker, period="15mo", progress=False, auto_adjust=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    raw = raw[["Open", "High", "Low", "Close", "Volume"]].dropna().sort_index()
    return raw[~raw.index.duplicated(keep="last")]


def analyze_single_df(
    df: pd.DataFrame,
    xu030: pd.DataFrame,
    xbank: pd.DataFrame,
    xusin: pd.DataFrame,
    sym: str,
    sector: str,
) -> dict | None:
    if df is None or len(df) < 90:
        return None
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if len(df) < 90 or df["Close"].iloc[-1] <= 0:
        return None

    feat = build_feature_table(df, xu030, xbank, xusin, basket_close=None)
    bbts = compute_bbts(feat, df)
    pbull = v3_hmm_bull(feat)

    close = df["Close"]
    ema10 = close.ewm(span=10, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    sma200 = close.rolling(200, min_periods=150).mean()
    atr14 = compute_atr(df, 14)

    # Exact v3 signals on last 2 bars (index -1 = today, -2 = yesterday)
    was_b50 = bbts["BBTS"].shift(1).rolling(15, min_periods=5).min() < 50.0
    cross60 = (bbts["BBTS"] >= 60.0) & (bbts["BBTS"].shift(1) < 60.0)
    conf_raw = (
        (bbts["bottom_ctx"] == 1)
        & was_b50
        & cross60
        & (bbts["n_pillars_bull"] >= 4)
        & (bbts["P2_cusum"] >= 35.0)
        & (close > ema10)
    )
    above50 = close > ema50
    sig_aplus_raw = conf_raw & above50 & (pbull >= 50.0)
    sig_tepki_raw = conf_raw & (~above50)
    sig_70_raw = (bbts["bottom_ctx"] == 1) & (bbts["BBTS"] >= 70.0) & (bbts["BBTS"].shift(1) < 70.0)

    # Independent cooldowns matching Pine Script v3 1-to-1
    sig_aplus = decluster_signals(sig_aplus_raw, cooldown=15)
    sig_aplus_p4 = sig_aplus & (bbts["P4_vol"] >= 55.0)
    sig_tepki = decluster_signals(sig_tepki_raw, cooldown=15) & (~sig_aplus)
    sig_70 = decluster_signals(sig_70_raw, cooldown=15)

    # Exact AV v2
    bar_rng = (df["High"] - df["Low"]).replace(0, np.nan)
    close_pos = ((close - df["Low"]) / bar_rng).fillna(0.5)
    vol_ma20 = df["Volume"].rolling(20, min_periods=10).mean()
    deep_bbts = bbts["BBTS"].shift(1).rolling(5, min_periods=3).min() < 20.0
    cl_low = close - df["Low"]
    sig_av_raw = (
        deep_bbts
        & (feat["pos_in_60d"] <= 0.55)
        & (bbts["BBTS"] <= 45.0)
        & (close > df["Open"])
        & (close_pos >= 0.65)
        & (cl_low >= 0.85 * atr14)
        & (cl_low <= 1.80 * atr14)
        & (df["Volume"] >= 1.10 * vol_ma20)
    )
    sig_av = decluster_signals(sig_av_raw, cooldown=10)

    # Gizli Toplama (Fiyat 10g yatay ±3%, dip alt yari, BBTS +15p yukseliyor, P4 >= 60)
    ret10 = (close / close.shift(10) - 1.0) * 100.0
    bbts_chg10 = bbts["BBTS"] - bbts["BBTS"].shift(10)
    gizli_top = (
        (feat["pos_in_60d"].iloc[-1] <= 0.55)
        and (-3.0 <= ret10.iloc[-1] <= 3.5)
        and (bbts_chg10.iloc[-1] >= 15.0)
        and (bbts["BBTS"].iloc[-1] >= 35.0)
        and (bbts["P4_vol"].iloc[-1] >= 60.0)
    )

    # Liquidity: 20-day average daily TL turnover in millions
    tl_vol_20m = float((close * df["Volume"]).tail(20).mean() / 1e6)

    # Latest bar metrics
    c_last = float(close.iloc[-1])
    c_prev = float(close.iloc[-2]) if len(close) >= 2 else c_last
    day_chg = (c_last / c_prev - 1.0) * 100.0 if c_prev > 0 else 0.0
    s200_val = float(sma200.iloc[-1]) if not np.isnan(sma200.iloc[-1]) else np.nan
    sma200_diff = ((c_last / s200_val) - 1.0) * 100.0 if (not np.isnan(s200_val) and s200_val > 0) else np.nan

    # Check today (-1) or yesterday (-2) for fresh actionable signals
    def _when(s: pd.Series) -> str:
        if bool(s.iloc[-1]):
            return "BUGÜN"
        if len(s) >= 2 and bool(s.iloc[-2]):
            return "DÜN"
        return ""

    tags = []
    w_ap4 = _when(sig_aplus_p4)
    w_ap = _when(sig_aplus)
    w_av = _when(sig_av)
    w_tep = _when(sig_tepki)
    w_70 = _when(sig_70)

    if w_ap4:
        tags.append(f"A+ ONAY ({w_ap4})")
    elif w_ap:
        tags.append(f"A+ ZayıfHacim ({w_ap})")
    if w_av:
        tags.append(f"AV ({w_av})")
    if w_tep:
        tags.append(f"TEPKİ ({w_tep})")
    if w_70:
        tags.append(f"70+ ({w_70})")
    if gizli_top:
        tags.append("GİZLİ TOPLAMA")

    near_sma200 = (not np.isnan(sma200_diff)) and (-4.0 <= sma200_diff <= 6.0)

    is_sniper = int(bool(w_ap4) and (tl_vol_20m >= 200.0))

    return {
        "Hisse": sym,
        "Sektör": sector,
        "Tarih": str(df.index[-1].date()),
        "Fiyat": round(c_last, 2),
        "Gün%": round(day_chg, 2),
        "BBTS": round(float(bbts["BBTS"].iloc[-1]), 1),
        "Dip": int(bbts["bottom_ctx"].iloc[-1]),
        "EMA50+": int(above50.iloc[-1]),
        "SMA200%": round(sma200_diff, 1) if not np.isnan(sma200_diff) else None,
        "SMA200_Yakın": int(near_sma200),
        "P1": round(float(bbts["P1_struct"].iloc[-1]), 0),
        "P2": round(float(bbts["P2_cusum"].iloc[-1]), 0),
        "P3": round(float(bbts["P3_mom_decay"].iloc[-1]), 0),
        "P4": round(float(bbts["P4_vol"].iloc[-1]), 0),
        "P5": round(float(bbts["P5_breadth"].iloc[-1]), 0),
        "Sütun": int(bbts["n_pillars_bull"].iloc[-1]),
        "HMM_Bull%": round(float(pbull.iloc[-1]), 1) if not np.isnan(pbull.iloc[-1]) else 0.0,
        "Hacim_M_TL": round(tl_vol_20m, 1),
        "is_sniper": is_sniper,
        "is_aplus_p4": int(bool(w_ap4)),
        "is_aplus": int(bool(w_ap)),
        "is_av": int(bool(w_av)),
        "is_tepki": int(bool(w_tep)),
        "is_gizli": int(gizli_top),
        "Sinyal": " | ".join(tags) if tags else "",
    }


def update_forward_journal(
    res_df: pd.DataFrame,
    price_history: dict[str, pd.DataFrame],
    xu_info: dict,
) -> pd.DataFrame:
    """
    Auto-log ALL fresh BIST signals (no volume cutoff!) and update live forward-test
    performance (current %, 5d/10d/20d %, MFE %, MAE %) from real daily OHLCV bars.
    Volume filtering is done dynamically in the HTML Performance tab.
    """
    cols = [
        "Sinyal_Tarihi", "Hisse", "Kategori", "Giris_Fiyati", "BBTS", "P4", "HMM_Bull%",
        "Hacim_M_TL", "XU100_EMA50", "Guncel_Fiyat", "Is_Gunu",
        "Guncel%", "5g%", "10g%", "20g%", "MFE%", "MAE%",
        "XU_Guncel%", "XU_5g%", "XU_10g%", "XU_20g%",
    ]
    if JOURNAL_PATH.exists():
        jdf = pd.read_csv(JOURNAL_PATH)
        for c in cols:
            if c not in jdf.columns:
                jdf[c] = np.nan
    else:
        jdf = pd.DataFrame(columns=cols)

    # 1. Append ALL fresh signals across the entire BIST universe (dedup within 10 days per Hisse+Kategori)
    new_rows = []
    for _, r in res_df.iterrows():
        cats = []
        if r["is_aplus_p4"] == 1:
            cats.append("A+ ONAY (P4≥55)")
        if r["is_tepki"] == 1 and r["P4"] >= 60:
            cats.append("TEPKİ (P4≥60)")
        if r["is_gizli"] == 1:
            cats.append("Gizli Toplama")
        if r["is_av"] == 1:
            cats.append("AV v2")

        if not cats:
            continue

        sig_dt = pd.Timestamp(r["Tarih"])
        for cat in cats:
            dup = False
            if len(jdf) > 0:
                same = jdf[(jdf["Hisse"] == r["Hisse"]) & (jdf["Kategori"] == cat)]
                if len(same) > 0:
                    last_dt = pd.to_datetime(same["Sinyal_Tarihi"]).max()
                    if abs((sig_dt - last_dt).days) <= 10:
                        dup = True
            if not dup:
                new_rows.append(
                    {
                        "Sinyal_Tarihi": str(sig_dt.date()),
                        "Hisse": r["Hisse"],
                        "Kategori": cat,
                        "Giris_Fiyati": float(r["Fiyat"]),
                        "BBTS": float(r["BBTS"]),
                        "P4": float(r["P4"]),
                        "HMM_Bull%": float(r["HMM_Bull%"]),
                        "Hacim_M_TL": float(r["Hacim_M_TL"]),
                        "XU100_EMA50": "ÜSTÜ" if xu_info.get("EMA50+", 0) else "ALTI",
                        "Guncel_Fiyat": float(r["Fiyat"]),
                        "Is_Gunu": 0,
                        "Guncel%": 0.0,
                        "5g%": np.nan,
                        "10g%": np.nan,
                        "20g%": np.nan,
                        "MFE%": 0.0,
                        "MAE%": 0.0,
                        "XU_Guncel%": 0.0,
                        "XU_5g%": np.nan,
                        "XU_10g%": np.nan,
                        "XU_20g%": np.nan,
                    }
                )

    if new_rows:
        jdf = pd.concat([jdf, pd.DataFrame(new_rows)], ignore_index=True)

    # 2. Recompute live performance for every row from actual daily OHLCV bars (+ exact same-period XU100 benchmark)
    latest_px_map = dict(zip(res_df["Hisse"], res_df["Fiyat"]))
    xu_df = price_history.get("XU100")
    for idx, row in jdf.iterrows():
        sym = row["Hisse"]
        sig_dt = pd.Timestamp(row["Sinyal_Tarihi"])
        entry_px = float(row["Giris_Fiyati"])
        if entry_px <= 0:
            continue

        sdf = price_history.get(sym)
        if sdf is not None and len(sdf) > 0:
            after = sdf.loc[sdf.index > sig_dt]
            n_days = len(after)
            jdf.at[idx, "Is_Gunu"] = int(n_days)
            if n_days > 0:
                last_c = float(after["Close"].iloc[-1])
                jdf.at[idx, "Guncel_Fiyat"] = round(last_c, 2)
                jdf.at[idx, "Guncel%"] = round((last_c / entry_px - 1.0) * 100.0, 2)

                win = after.iloc[:20]
                jdf.at[idx, "MFE%"] = round((float(win["High"].max()) / entry_px - 1.0) * 100.0, 2)
                jdf.at[idx, "MAE%"] = round((float(win["Low"].min()) / entry_px - 1.0) * 100.0, 2)

                for h, col_name in [(5, "5g%"), (10, "10g%"), (20, "20g%")]:
                    if n_days >= h:
                        hc = float(after["Close"].iloc[h - 1])
                        jdf.at[idx, col_name] = round((hc / entry_px - 1.0) * 100.0, 2)
        elif sym in latest_px_map:
            lc = float(latest_px_map[sym])
            jdf.at[idx, "Guncel_Fiyat"] = round(lc, 2)
            jdf.at[idx, "Guncel%"] = round((lc / entry_px - 1.0) * 100.0, 2)

        # Same-period XU100 benchmark return (from signal date close)
        if xu_df is not None and len(xu_df) > 0:
            xu_on_or_before = xu_df.loc[xu_df.index <= sig_dt]
            xu_after = xu_df.loc[xu_df.index > sig_dt]
            if len(xu_on_or_before) > 0 and len(xu_after) > 0:
                xu_e = float(xu_on_or_before["Close"].iloc[-1])
                if xu_e > 0:
                    jdf.at[idx, "XU_Guncel%"] = round((float(xu_after["Close"].iloc[-1]) / xu_e - 1.0) * 100.0, 2)
                    for h, xcol in [(5, "XU_5g%"), (10, "XU_10g%"), (20, "XU_20g%")]:
                        if len(xu_after) >= h:
                            jdf.at[idx, xcol] = round((float(xu_after["Close"].iloc[h - 1]) / xu_e - 1.0) * 100.0, 2)

    jdf = jdf[cols].sort_values(["Sinyal_Tarihi", "Hacim_M_TL"], ascending=[False, False])
    jdf.to_csv(JOURNAL_PATH, index=False, encoding="utf-8-sig")
    return jdf


def write_html_dashboard(df: pd.DataFrame, xu_info: dict, out_path: Path, journal_df: pd.DataFrame | None = None) -> None:
    records_json = df.to_json(orient="records", force_ascii=False)
    journal_json = journal_df.to_json(orient="records", force_ascii=False) if journal_df is not None else "[]"
    xu_json = json.dumps(xu_info, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>BIST Tüm Hisseler — BBTS v3 HMM Günlük Tarama</title>
<style>
  body {{ background:#0f141e; color:#e0e3eb; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin:0; padding:14px; }}
  h1 {{ margin:0 0 8px 0; font-size:19px; color:#fff; }}
  .xu-bar {{ display:flex; flex-wrap:wrap; gap:10px 14px; background:#171c28; border:1px solid #2a2e39; border-radius:10px; padding:10px 14px; margin-bottom:12px; align-items:center; }}
  .xu-item {{ font-size:13px; }}
  .xu-item b {{ color:#fff; }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:12px; font-weight:600; font-size:12px; }}
  .ok {{ background:#00c85322; color:#00e676; border:1px solid #00e67655; }}
  .warn {{ background:#ffca2822; color:#ffca28; border:1px solid #ffca2855; }}
  .bad {{ background:#ef535022; color:#ef5350; border:1px solid #ef535055; }}
  .cyan {{ background:#00acc122; color:#26c6da; border:1px solid #26c6da55; }}
  .purp {{ background:#e040fb22; color:#ea80fc; border:1px solid #ea80fc55; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:7px; margin-bottom:10px; align-items:center; }}
  button.flt {{ background:#1e222d; color:#d1d4dc; border:1px solid #363a45; padding:7px 11px; border-radius:7px; cursor:pointer; font-size:12.5px; font-weight:600; }}
  button.flt:hover {{ border-color:#2962ff; color:#fff; }}
  button.flt.active {{ background:#2962ff; color:#fff; border-color:#2962ff; }}
  input, select {{ background:#1e222d; color:#fff; border:1px solid #363a45; padding:7px 9px; border-radius:7px; font-size:12.5px; }}
  .meta {{ font-size:12px; color:#90a4ae; margin-bottom:8px; }}
  .tbl-wrap {{ width:100%; overflow-x:auto; -webkit-overflow-scrolling:touch; border-radius:8px; border:1px solid #202534; }}
  table {{ width:100%; border-collapse:collapse; background:#131722; font-size:12.5px; }}
  th, td {{ padding:7px 8px; text-align:right; border-bottom:1px solid #202534; white-space:nowrap; }}
  th {{ background:#1b202e; color:#b2b5be; cursor:pointer; position:sticky; top:0; user-select:none; z-index:2; }}
  th:hover {{ color:#fff; }}
  tr.flt-row th {{ background:#151a26; cursor:default; padding:4px 5px; top:32px; z-index:1; }}
  tr.flt-row input, tr.flt-row select {{ width:100%; min-width:54px; box-sizing:border-box; padding:4px 5px; font-size:11.5px; background:#0f141e; color:#e0e3eb; border:1px solid #2b3142; border-radius:4px; }}
  tr.flt-row input:focus, tr.flt-row select:focus {{ outline:none; border-color:#2962ff; }}
  button.reset-btn {{ background:#2a1f24; color:#ff8a80; border:1px solid #ef535066; padding:7px 11px; border-radius:7px; cursor:pointer; font-size:12.5px; font-weight:600; }}
  button.reset-btn:hover {{ background:#ef535033; color:#fff; }}
  td:first-child, th:first-child {{ position:sticky; left:0; z-index:3; background:#131722; }}
  th:first-child {{ background:#1b202e; z-index:4; }}
  tr.flt-row th:first-child {{ background:#151a26; z-index:3; }}
  td:first-child, th:first-child, td:nth-child(2), th:nth-child(2), td:last-child, th:last-child {{ text-align:left; }}
  tr:hover td {{ background:#1c2233; }}
  a.sym {{ color:#4fc3f7; font-weight:700; text-decoration:none; }}
  a.sym:hover {{ text-decoration:underline; color:#81d4fa; }}
  .pos {{ color:#00e676; }} .neg {{ color:#ef5350; }} .muted {{ color:#78909c; }}
  .kpi-grid {{ display:flex; flex-wrap:wrap; gap:10px; margin-bottom:14px; }}
  .kpi-card {{ background:#171c28; border:1px solid #2a2e39; border-radius:9px; padding:10px 14px; min-width:170px; flex:1 1 170px; }}
  .kpi-title {{ font-size:12px; color:#90a4ae; margin-bottom:4px; font-weight:600; }}
  .kpi-val {{ font-size:16px; font-weight:700; color:#fff; }}
  .kpi-sub {{ font-size:11.5px; color:#b2b5be; margin-top:3px; }}
  .hidden {{ display:none; }}
  @media (max-width: 768px) {{
    body {{ padding:10px; }}
    h1 {{ font-size:16px; }}
    button.flt {{ padding:6px 9px; font-size:12px; }}
    .xu-item {{ font-size:12px; }}
  }}
</style>
</head>
<body>
<h1>BIST Tüm Hisseler — BBTS v3 HMM Günlük Tarama Panosu</h1>
<div id="xuBar" class="xu-bar"></div>
<div class="controls">
  <button class="flt active" data-mode="sniper">★ En Garanti (Sniper)</button>
  <button class="flt" data-mode="aplus_p4">A+ ONAY (P4≥55)</button>
  <button class="flt" data-mode="av">AV v2 (Agresif)</button>
  <button class="flt" data-mode="tepki">TEPKİ</button>
  <button class="flt" data-mode="gizli">Gizli Toplama</button>
  <button class="flt" data-mode="sma200">SMA200 Yakını (±%5)</button>
  <button class="flt" data-mode="action">Tüm Sinyalliler</button>
  <button class="flt" data-mode="all">Tüm Hisseler</button>
  <button class="flt" data-mode="journal" style="border-color:#00e67688;color:#00e676;">📈 Canlı Performans</button>
  <select id="minVol">
    <option value="0">Min Hacim: Tümü</option>
    <option value="50">Min Hacim: ≥ 50M TL</option>
    <option value="100">Min Hacim: ≥ 100M TL</option>
    <option value="200" selected>Min Hacim: ≥ 200M TL</option>
    <option value="500">Min Hacim: ≥ 500M TL</option>
  </select>
  <input id="search" type="text" placeholder="Hızlı arama (hisse / sektör)...">
  <button id="resetBtn" class="reset-btn">Filtreleri Temizle</button>
</div>
<div id="meta" class="meta"></div>
<div id="scanWrap">
<div class="tbl-wrap">
<table>
  <thead>
    <tr>
      <th data-col="Hisse">Hisse (TV)</th>
      <th data-col="Sektör">Sektör</th>
      <th data-col="Fiyat">Fiyat</th>
      <th data-col="Gün%">Gün%</th>
      <th data-col="BBTS">BBTS</th>
      <th data-col="P1">P1</th>
      <th data-col="P2">P2</th>
      <th data-col="P4">P4 Hacim</th>
      <th data-col="Sütun">Sütun</th>
      <th data-col="HMM_Bull%">HMM Bull%</th>
      <th data-col="EMA50+">EMA50</th>
      <th data-col="SMA200%">SMA200%</th>
      <th data-col="Hacim_M_TL">Ort.Hacim (M TL)</th>
      <th data-col="Sinyal">Sinyal / Durum</th>
    </tr>
    <tr class="flt-row">
      <th><input class="cflt" data-col="Hisse" data-type="txt" placeholder="Ara..."></th>
      <th><input class="cflt" data-col="Sektör" data-type="txt" placeholder="Sektör..."></th>
      <th><input class="cflt" data-col="Fiyat" data-type="num" placeholder="ör: 10..500"></th>
      <th><input class="cflt" data-col="Gün%" data-type="num" placeholder="ör: >0"></th>
      <th><input class="cflt" data-col="BBTS" data-type="num" placeholder="ör: >=50"></th>
      <th><input class="cflt" data-col="P1" data-type="num" placeholder=">=50"></th>
      <th><input class="cflt" data-col="P2" data-type="num" placeholder=">=45"></th>
      <th><input class="cflt" data-col="P4" data-type="num" placeholder=">=60"></th>
      <th>
        <select class="cflt" data-col="Sütun" data-type="minsel">
          <option value="">Tümü</option>
          <option value="3">≥ 3/5</option>
          <option value="4">≥ 4/5</option>
          <option value="5">5/5</option>
        </select>
      </th>
      <th><input class="cflt" data-col="HMM_Bull%" data-type="num" placeholder=">=50"></th>
      <th>
        <select class="cflt" data-col="EMA50+" data-type="eq">
          <option value="">Tümü</option>
          <option value="1">ÜSTÜ</option>
          <option value="0">ALTI</option>
        </select>
      </th>
      <th><input class="cflt" data-col="SMA200%" data-type="num" placeholder="-5..5"></th>
      <th><input class="cflt" data-col="Hacim_M_TL" data-type="num" placeholder=">=200"></th>
      <th><input class="cflt" data-col="Sinyal" data-type="txt" placeholder="BUGÜN / GİZLİ..."></th>
    </tr>
  </thead>
  <tbody id="tbody"></tbody>
</table>
</div>
</div>

<div id="journalWrap" class="hidden">
  <div id="kpiGrid" class="kpi-grid"></div>
  <div class="controls" style="margin-bottom:8px;">
    <select id="jCat">
      <option value="">Tüm Kategoriler</option>
      <option value="A+ ONAY (P4≥55)">A+ ONAY (P4≥55)</option>
      <option value="TEPKİ (P4≥60)">TEPKİ (P4≥60)</option>
      <option value="Gizli Toplama">Gizli Toplama</option>
      <option value="AV v2">AV v2</option>
    </select>
    <select id="jVol">
      <option value="all">Hacim Dilimi: Tüm Hisseler</option>
      <option value="lt200">Sadece Orta/Küçük (&lt; 200M TL)</option>
      <option value="50">Likit: ≥ 50M TL</option>
      <option value="100">Likit: ≥ 100M TL</option>
      <option value="200" selected>Büyük / Sniper: ≥ 200M TL</option>
      <option value="500">Dev Tahtalar: ≥ 500M TL</option>
    </select>
    <select id="jMetric">
      <option value="auto" selected>Cetvel: Otomatik (20g Kilitli / Canlı)</option>
      <option value="20g%">Cetvel: 20g% (Kilitli — En Adil)</option>
      <option value="10g%">Cetvel: 10g% (Kilitli — 2 Hafta)</option>
      <option value="5g%">Cetvel: 5g% (Kilitli — 1 Hafta)</option>
      <option value="Guncel%">Cetvel: Güncel% (Canlı)</option>
    </select>
    <span class="meta" style="margin:0;">Tüm 619 hissenin sinyali limitsiz kaydedilir; üstteki hacim dilimi kartları ve tabloyu anlık yeniden hesaplar.</span>
  </div>
  <div class="tbl-wrap">
  <table>
    <thead>
      <tr>
        <th>Sinyal Tarihi</th>
        <th>Hisse (TV)</th>
        <th>Kategori</th>
        <th>Ort.Hacim (M)</th>
        <th>Giriş</th>
        <th>Güncel</th>
        <th>İş Günü</th>
        <th>Güncel%</th>
        <th>5g%</th>
        <th>10g%</th>
        <th>20g%</th>
        <th>XU100%</th>
        <th>Alfa%</th>
        <th>MFE%</th>
        <th>MAE%</th>
        <th>XU100 EMA50</th>
      </tr>
    </thead>
    <tbody id="jbody"></tbody>
  </table>
  </div>
</div>

<script>
const DATA = {records_json};
const JOURNAL = {journal_json};
const XU = {xu_json};
let mode = "sniper";
let sortCol = "Hacim_M_TL";
let sortAsc = false;

const xuBar = document.getElementById("xuBar");
const emaCls = XU["EMA50+"] ? "ok" : "warn";
const hmmCls = XU["HMM_Bull%"] >= 50 ? "ok" : "warn";
xuBar.innerHTML = `
  <div class="xu-item"><b>XU100 (${{XU.Tarih}}):</b> ${{XU.Fiyat}} (${{XU["Gün%"] >= 0 ? "+" : ""}}${{XU["Gün%"]}}%)</div>
  <div class="xu-item"><b>BBTS:</b> <span class="pill ${{XU.BBTS>=60?'ok':(XU.BBTS>=50?'warn':'bad')}}">${{XU.BBTS}}</span></div>
  <div class="xu-item"><b>EMA50:</b> <span class="pill ${{emaCls}}">${{XU["EMA50+"] ? "ÜSTÜNDE (Güçlü)" : "ALTINDA (Dikkat!)"}}</span></div>
  <div class="xu-item"><b>P4 Hacim:</b> ${{XU.P4}}</div>
  <div class="xu-item"><b>HMM Bull:</b> <span class="pill ${{hmmCls}}">%${{XU["HMM_Bull%"]}}</span></div>
  <div class="xu-item"><b>Taranan:</b> ${{DATA.length}} hisse</div>
`;

function badgeHtml(sig) {{
  if (!sig) return '<span class="muted">—</span>';
  return sig.split(" | ").map(t => {{
    let cls = "warn";
    if (t.startsWith("A+ ONAY")) cls = "ok";
    else if (t.startsWith("AV")) cls = "purp";
    else if (t.startsWith("TEPKİ")) cls = "cyan";
    else if (t.startsWith("70+")) cls = "ok";
    return `<span class="pill ${{cls}}" style="margin-right:4px">${{t}}</span>`;
  }}).join("");
}}

function matchNumExpr(val, raw) {{
  const s = raw.trim().replace(",", ".");
  if (!s) return true;
  if (val === null || val === undefined || isNaN(val)) return false;
  if (s.includes("..")) {{
    const parts = s.split("..");
    const lo = parts[0].trim() === "" ? -Infinity : parseFloat(parts[0]);
    const hi = parts[1].trim() === "" ? Infinity : parseFloat(parts[1]);
    return val >= lo && val <= hi;
  }}
  if (s.startsWith(">=")) return val >= parseFloat(s.slice(2));
  if (s.startsWith("<=")) return val <= parseFloat(s.slice(2));
  if (s.startsWith(">"))  return val >  parseFloat(s.slice(1));
  if (s.startsWith("<"))  return val <  parseFloat(s.slice(1));
  const num = parseFloat(s);
  return isNaN(num) ? true : val >= num;
}}

function fmtPct(v) {{
  if (v === null || v === undefined || isNaN(v)) return '<span class="muted">—</span>';
  const cls = v > 0 ? 'pos' : (v < 0 ? 'neg' : 'muted');
  return `<span class="${{cls}}">${{v>=0?'+':''}}${{Number(v).toFixed(2)}}%</span>`;
}}

function jVolMatch(v, modeV) {{
  const num = Number(v) || 0;
  if (modeV === "all") return true;
  if (modeV === "lt200") return num < 200;
  return num >= parseFloat(modeV);
}}

function renderJournal() {{
  const catFilter = document.getElementById("jCat").value;
  const volFilter = document.getElementById("jVol").value;
  const metricSel = document.getElementById("jMetric").value;
  const q = document.getElementById("search").value.trim().toUpperCase();
  const cats = ["A+ ONAY (P4≥55)", "TEPKİ (P4≥60)", "Gizli Toplama", "AV v2"];
  const volPool = JOURNAL.filter(x => jVolMatch(x.Hacim_M_TL, volFilter));
  const kpi = document.getElementById("kpiGrid");
  kpi.innerHTML = cats.map(c => {{
    const sub = volPool.filter(x => x.Kategori === c);
    let col = metricSel;
    let tagTxt = metricSel;
    if (metricSel === "auto") {{
      const has20 = sub.some(x => x["20g%"] !== null && x["20g%"] !== undefined && !isNaN(x["20g%"]));
      col = has20 ? "20g%" : "Guncel%";
      tagTxt = has20 ? "20g Kilitli" : "Canlı";
    }}
    const active = sub.filter(x => {{
      if (col === "Guncel%") return x.Is_Gunu > 0;
      return x[col] !== null && x[col] !== undefined && !isNaN(x[col]);
    }});
    const avg = active.length ? (active.reduce((a, b) => a + Number(b[col]), 0) / active.length) : null;
    const xuCol = "XU_" + col;
    const xuActive = active.filter(x => x[xuCol] !== null && x[xuCol] !== undefined && !isNaN(x[xuCol]));
    const alfa = xuActive.length ? (xuActive.reduce((a, b) => a + (Number(b[col]) - Number(b[xuCol])), 0) / xuActive.length) : null;
    const win = active.length ? (active.filter(x => Number(x[col]) > 0).length / active.length * 100) : null;
    const mfe = active.length ? (active.reduce((a, b) => a + (Number(b["MFE%"]) || 0), 0) / active.length) : null;
    const mae = active.length ? (active.reduce((a, b) => a + (Number(b["MAE%"]) || 0), 0) / active.length) : null;
    return `
      <div class="kpi-card">
        <div class="kpi-title">${{c}} (${{active.length}}/${{sub.length}} · ${{tagTxt}})</div>
        <div class="kpi-val">${{avg !== null ? fmtPct(avg) : '<span class="muted">Bekleniyor</span>'}} ${{alfa !== null ? `<span style="font-size:12px;margin-left:6px;">(Alfa ${{fmtPct(alfa)}})</span>` : ''}}</div>
        <div class="kpi-sub">${{win !== null ? `Kazanma: %${{win.toFixed(0)}} · MFE +${{mfe.toFixed(1)}}% / MAE ${{mae.toFixed(1)}}%` : (col === "Guncel%" ? 'Sonraki iş günlerinde dolacak' : `${{col}} süresi henüz dolmadı`)}}</div>
      </div>`;
  }}).join("");

  let rows = volPool.filter(r => {{
    if (catFilter && r.Kategori !== catFilter) return false;
    if (q && !r.Hisse.includes(q)) return false;
    return true;
  }});

  document.getElementById("meta").textContent = `Canlı Performans Defteri: ${{rows.length}} kayıt gösteriliyor (Toplam arşiv: ${{JOURNAL.length}}) — Alfa% = Hisse Getirisi − Aynı Dönem XU100 Getirisi.`;
  const tblCol = (metricSel === "auto") ? "Guncel%" : metricSel;
  const tblXuCol = "XU_" + tblCol;
  document.getElementById("jbody").innerHTML = rows.map(r => {{
    const sVal = (r[tblCol] !== null && r[tblCol] !== undefined && !isNaN(r[tblCol])) ? Number(r[tblCol]) : null;
    const xVal = (r[tblXuCol] !== null && r[tblXuCol] !== undefined && !isNaN(r[tblXuCol])) ? Number(r[tblXuCol]) : null;
    const aVal = (sVal !== null && xVal !== null && r.Is_Gunu > 0) ? (sVal - xVal) : null;
    return `
    <tr>
      <td>${{r.Sinyal_Tarihi}}</td>
      <td><a class="sym" target="_blank" href="https://tr.tradingview.com/chart/?symbol=BIST%3A${{r.Hisse}}">${{r.Hisse}}</a></td>
      <td>${{badgeHtml(r.Kategori)}}</td>
      <td>${{Number(r.Hacim_M_TL).toFixed(1)}}</td>
      <td>${{Number(r.Giris_Fiyati).toFixed(2)}}</td>
      <td>${{Number(r.Guncel_Fiyat).toFixed(2)}}</td>
      <td>${{r.Is_Gunu}}</td>
      <td><b>${{fmtPct(r["Guncel%"])}}</b></td>
      <td>${{fmtPct(r["5g%"])}}</td>
      <td>${{fmtPct(r["10g%"])}}</td>
      <td>${{fmtPct(r["20g%"])}}</td>
      <td>${{r.Is_Gunu > 0 ? fmtPct(xVal) : '<span class="muted">—</span>'}}</td>
      <td><b>${{fmtPct(aVal)}}</b></td>
      <td>${{fmtPct(r["MFE%"])}}</td>
      <td>${{fmtPct(r["MAE%"])}}</td>
      <td class="${{r.XU100_EMA50==='ÜSTÜ'?'pos':'neg'}}">${{r.XU100_EMA50}}</td>
    </tr>`;
  }}).join("");
}}

function render() {{
  const isJ = (mode === "journal");
  document.getElementById("scanWrap").classList.toggle("hidden", isJ);
  document.getElementById("journalWrap").classList.toggle("hidden", !isJ);
  if (isJ) {{ renderJournal(); return; }}

  const minVol = parseFloat(document.getElementById("minVol").value) || 0;
  const q = document.getElementById("search").value.trim().toUpperCase();
  const colFilters = Array.from(document.querySelectorAll(".cflt")).map(el => ({{
    col: el.dataset.col,
    type: el.dataset.type,
    val: el.value.trim()
  }})).filter(f => f.val !== "");

  let rows = DATA.filter(r => {{
    if (r.Hacim_M_TL < minVol) return false;
    if (q && !r.Hisse.includes(q) && !r["Sektör"].toUpperCase().includes(q)) return false;
    if (mode === "sniper" && r.is_sniper !== 1) return false;
    if (mode === "action" && r.Sinyal === "") return false;
    if (mode === "aplus_p4" && r.is_aplus_p4 !== 1) return false;
    if (mode === "av" && r.is_av !== 1) return false;
    if (mode === "tepki" && r.is_tepki !== 1) return false;
    if (mode === "gizli" && r.is_gizli !== 1) return false;
    if (mode === "sma200" && r.SMA200_Yakın !== 1) return false;

    for (const f of colFilters) {{
      const v = r[f.col];
      if (f.type === "txt") {{
        if (!String(v || "").toUpperCase().includes(f.val.toUpperCase())) return false;
      }} else if (f.type === "eq") {{
        if (String(v) !== f.val) return false;
      }} else if (f.type === "minsel") {{
        if (Number(v) < Number(f.val)) return false;
      }} else if (f.type === "num") {{
        if (!matchNumExpr(v, f.val)) return false;
      }}
    }}
    return true;
  }});

  rows.sort((a, b) => {{
    let va = a[sortCol], vb = b[sortCol];
    if (va === null || va === undefined) va = -999999;
    if (vb === null || vb === undefined) vb = -999999;
    if (typeof va === "string") return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
    return sortAsc ? va - vb : vb - va;
  }});

  document.getElementById("meta").textContent = `Gösterilen: ${{rows.length}} hisse (Sıralama: ${{sortCol}} ${{sortAsc ? "↑" : "↓"}}) — Sayı kolonlarına doğrudan "60", ">0", "<10" veya "-5..5" yazabilirsin. Hisse adına tıklayınca TradingView açılır.`;
  const tb = document.getElementById("tbody");
  tb.innerHTML = rows.map(r => `
    <tr>
      <td><a class="sym" target="_blank" href="https://tr.tradingview.com/chart/?symbol=BIST%3A${{r.Hisse}}">${{r.Hisse}}</a></td>
      <td class="muted">${{r["Sektör"]}}</td>
      <td>${{r.Fiyat.toFixed(2)}}</td>
      <td class="${{r["Gün%"]>=0?'pos':'neg'}}">${{r["Gün%"]>=0?'+':''}}${{r["Gün%"].toFixed(2)}}%</td>
      <td><b>${{r.BBTS.toFixed(1)}}</b></td>
      <td>${{r.P1}}</td>
      <td>${{r.P2}}</td>
      <td class="${{r.P4>=55?'pos':'muted'}}">${{r.P4}}</td>
      <td>${{r["Sütun"]}}/5</td>
      <td class="${{r["HMM_Bull%"]>=50?'pos':'muted'}}">%${{r["HMM_Bull%"].toFixed(0)}}</td>
      <td class="${{r["EMA50+"]?'pos':'neg'}}">${{r["EMA50+"]?'ÜSTÜ':'ALTI'}}</td>
      <td class="${{r.SMA200_Yakın?'pos':'muted'}}">${{r["SMA200%"]!==null ? (r["SMA200%"]>=0?'+':'')+r["SMA200%"].toFixed(1)+'%' : '—'}}</td>
      <td>${{r.Hacim_M_TL.toFixed(1)}}</td>
      <td>${{badgeHtml(r.Sinyal)}}</td>
    </tr>
  `).join("");
}}

document.querySelectorAll("button.flt").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("button.flt").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    mode = btn.dataset.mode;
    render();
  }});
}});
document.getElementById("minVol").addEventListener("change", render);
document.getElementById("jCat").addEventListener("change", render);
document.getElementById("jVol").addEventListener("change", render);
document.getElementById("jMetric").addEventListener("change", render);
document.getElementById("search").addEventListener("input", render);
document.querySelectorAll(".cflt").forEach(el => {{
  el.addEventListener(el.tagName === "SELECT" ? "change" : "input", render);
}});
document.getElementById("resetBtn").addEventListener("click", () => {{
  document.getElementById("search").value = "";
  document.getElementById("minVol").value = "0";
  document.querySelectorAll(".cflt").forEach(el => {{ el.value = ""; }});
  render();
}});
document.querySelectorAll("th[data-col]").forEach(th => {{
  th.addEventListener("click", () => {{
    const col = th.dataset.col;
    if (sortCol === col) sortAsc = !sortAsc; else {{ sortCol = col; sortAsc = false; }}
    render();
  }});
}});
render();
</script>
</body>
</html>"""
    out_path.write_text(html, encoding="utf-8")


def run_full_scan(open_browser: bool = True) -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1/3 BIST aktif hisse listesi ve ana endeksler alınıyor...")
    tickers_df = fetch_bist_ticker_list()
    sector_map = dict(zip(tickers_df["symbol"], tickers_df["sector"]))
    all_syms = tickers_df["symbol"].tolist()

    xu100 = download_index_14m("XU100.IS")
    xu030 = download_index_14m("XU030.IS")
    xbank = download_index_14m("XBANK.IS")
    xusin = download_index_14m("XUSIN.IS")

    xu_info = analyze_single_df(xu100, xu030, xbank, xusin, "XU100", "Endeks")

    print(f"2/3 {len(all_syms)} BIST hissesi toplu indiriliyor ve taranıyor...")
    results = []
    price_history: dict[str, pd.DataFrame] = {"XU100": xu100[["Open", "High", "Low", "Close"]]}
    chunk_size = 90
    for start in range(0, len(all_syms), chunk_size):
        chunk = all_syms[start : start + chunk_size]
        yf_syms = [f"{s}.IS" for s in chunk]
        try:
            raw = yf.download(
                yf_syms,
                period="15mo",
                group_by="ticker",
                threads=True,
                progress=False,
                auto_adjust=True,
            )
        except Exception:
            continue

        for sym in chunk:
            yf_s = f"{sym}.IS"
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if yf_s not in raw.columns.get_level_values(0):
                        continue
                    sdf = raw[yf_s].copy()
                else:
                    sdf = raw.copy()
                sdf.index = pd.to_datetime(sdf.index).tz_localize(None)
                sdf = sdf[["Open", "High", "Low", "Close", "Volume"]].dropna().sort_index()
                sdf = sdf[~sdf.index.duplicated(keep="last")]
                row = analyze_single_df(sdf, xu030, xbank, xusin, sym, sector_map.get(sym, "Diğer"))
                if row is not None:
                    results.append(row)
                    price_history[sym] = sdf[["Open", "High", "Low", "Close"]]
            except Exception:
                continue
        done = min(start + chunk_size, len(all_syms))
        print(f"    İlerleme: {done}/{len(all_syms)} ({len(results)} hisse analiz edildi)")

    res_df = pd.DataFrame(results).sort_values(["Hacim_M_TL", "BBTS"], ascending=[False, False])
    journal_df = update_forward_journal(res_df, price_history, xu_info)
    csv_path = RESULTS_DIR / "bist_tum_tarama.csv"
    html_path = RESULTS_DIR / "bist_tum_tarama.html"
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    docs_html_path = DOCS_DIR / "index.html"
    res_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    write_html_dashboard(res_df, xu_info, html_path, journal_df=journal_df)
    write_html_dashboard(res_df, xu_info, docs_html_path, journal_df=journal_df)

    elapsed = time.time() - t0
    print("\n" + "=" * 86)
    print(f"  BIST TÜM HİSSELER TARAMASI TAMAMLANDI ({elapsed:.1f} sn | {len(res_df)} hisse | Bar: {xu_info['Tarih']})")
    print(
        f"  XU100: {xu_info['Fiyat']} ({xu_info['Gün%']:+.2f}%) | BBTS={xu_info['BBTS']} | "
        f"EMA50={'ÜSTÜ' if xu_info['EMA50+'] else 'ALTI (DİKKAT!)'} | "
        f"P4={xu_info['P4']} | HMM Bull=%{xu_info['HMM_Bull%']}"
    )
    print("=" * 86)

    disp_cols = ["Hisse", "Fiyat", "Gün%", "BBTS", "P4", "Sütun", "HMM_Bull%", "SMA200%", "Hacim_M_TL", "Sinyal"]

    def _show(title: str, sub: pd.DataFrame, limit: int = 15):
        print(f"\n--- {title} (Toplam: {len(sub)}, en likit ilk {min(len(sub), limit)}) ---")
        if len(sub) == 0:
            print("  (Bugün/dün sinyal yok)")
        else:
            print(sub[disp_cols].head(limit).to_string(index=False))

    _show("★ EN GARANTİ / SNIPER (Hacim >= 200M TL + A+ ONAY P4>=55)", res_df[res_df["is_sniper"] == 1])
    _show("A+ ONAY (P4 Hacim >= 55)", res_df[res_df["is_aplus_p4"] == 1])
    _show("AV v2 (Agresif Tepki Avı)", res_df[res_df["is_av"] == 1])
    _show("TEPKİ (EMA50 Altı Dip Dönüşü)", res_df[res_df["is_tepki"] == 1])
    _show("GİZLİ TOPLAMA (Fiyat Yatay + P4 >= 60, Hacim >= 50M TL)", res_df[(res_df["is_gizli"] == 1) & (res_df["Hacim_M_TL"] >= 50)])

    print(f"\nCSV Rapor  : {csv_path}")
    print(f"HTML Pano  : {html_path}")
    if open_browser:
        webbrowser.open(html_path.as_uri())


if __name__ == "__main__":
    no_open = "--no-browser" in sys.argv
    run_full_scan(open_browser=not no_open)
