"""
Stage 1: BIST100 & Sub-Index Data Infrastructure
Downloads, audits, cleans, and caches daily OHLCV data for XU100 and companion BIST indices.
Also supports loading TradingView CSV exports for seamless upgrades.
"""
from __future__ import annotations
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "clean"

CORE_TICKERS = {
    "XU100": "XU100.IS",
    "XU030": "XU030.IS",
    "XBANK": "XBANK.IS",
    "XUSIN": "XUSIN.IS",
    "USDTRY": "TRY=X",
}

# BIST removed two zeros on 2020-07-27. Yahoo Finance adjusted prices,
# but index volume dropped by ~100x on that exact date.
BIST_ZERO_REMOVAL_DATE = pd.Timestamp("2020-07-27")


def _flatten_yf(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    out = df[cols].copy()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out.index.name = "Date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def audit_and_clean(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict]:
    """Audit OHLCV integrity and apply documented fixes (e.g. 2020-07-27 volume scale break)."""
    clean = df.copy()
    clean = clean.dropna(subset=["Open", "High", "Low", "Close"])

    # Enforce basic OHLC envelope consistency if minor feed glitches occur
    ohlc_bad = int(
        (
            (clean["High"] < clean[["Open", "Close"]].max(axis=1))
            | (clean["Low"] > clean[["Open", "Close"]].min(axis=1))
        ).sum()
    )
    if ohlc_bad > 0:
        clean["High"] = clean[["High", "Open", "Close"]].max(axis=1)
        clean["Low"] = clean[["Low", "Open", "Close"]].min(axis=1)

    # Check & fix the 2020-07-27 ~100x volume scale break on BIST indices
    vol_break_fixed = False
    if name != "USDTRY" and "Volume" in clean.columns:
        pre = clean.loc[(clean.index >= "2020-06-01") & (clean.index < BIST_ZERO_REMOVAL_DATE), "Volume"]
        post = clean.loc[(clean.index >= BIST_ZERO_REMOVAL_DATE) & (clean.index <= "2020-09-01"), "Volume"]
        if len(pre) > 5 and len(post) > 5 and post.median() > 0:
            ratio = pre.median() / post.median()
            if ratio > 30:
                clean.loc[clean.index < BIST_ZERO_REMOVAL_DATE, "Volume"] = (
                    clean.loc[clean.index < BIST_ZERO_REMOVAL_DATE, "Volume"] / 100.0
                )
                vol_break_fixed = True

    ret = np.log(clean["Close"] / clean["Close"].shift(1))
    report = {
        "symbol": name,
        "rows": len(clean),
        "start": str(clean.index.min().date()),
        "end": str(clean.index.max().date()),
        "ohlc_fixes": ohlc_bad,
        "vol_break_fixed": vol_break_fixed,
        "zero_vol_pct": float((clean["Volume"] <= 0).mean() * 100.0) if "Volume" in clean.columns else 100.0,
        "min_daily_ret_pct": float((np.exp(ret.min()) - 1) * 100.0),
        "max_daily_ret_pct": float((np.exp(ret.max()) - 1) * 100.0),
    }
    return clean, report


def download_all(start: str = "2010-01-01", force: bool = False) -> dict[str, pd.DataFrame]:
    """Download, audit, and cache core BIST datasets."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    datasets = {}
    reports = []

    for name, yf_ticker in CORE_TICKERS.items():
        raw_path = RAW_DIR / f"{name}.csv"
        clean_path = CLEAN_DIR / f"{name}.csv"

        if clean_path.exists() and not force:
            df_clean = pd.read_csv(clean_path, index_col="Date", parse_dates=True)
            datasets[name] = df_clean
            continue

        df_raw = yf.download(yf_ticker, start=start, progress=False, auto_adjust=False)
        df_raw = _flatten_yf(df_raw)
        df_raw.to_csv(raw_path)

        df_clean, rep = audit_and_clean(df_raw, name)
        df_clean.to_csv(clean_path)
        datasets[name] = df_clean
        reports.append(rep)

    if reports:
        rep_df = pd.DataFrame(reports)
        rep_df.to_csv(DATA_DIR / "audit_report.csv", index=False)
        print("\n=== STAGE 1 DATA AUDIT REPORT ===")
        print(rep_df.to_string(index=False))

    return datasets


def load_tradingview_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load a TradingView exported daily CSV (time, open, high, low, close, Volume)."""
    df = pd.read_csv(csv_path)
    col_map = {c.lower(): c for c in df.columns}
    time_col = col_map.get("time") or col_map.get("date")
    if time_col is None:
        raise ValueError("CSV must have a 'time' or 'Date' column.")
    # Handle unix timestamps or ISO date strings
    if np.issubdtype(df[time_col].dtype, np.number):
        dt = pd.to_datetime(df[time_col], unit="s").dt.normalize()
    else:
        dt = pd.to_datetime(df[time_col]).dt.tz_localize(None).dt.normalize()
    out = pd.DataFrame(index=dt)
    out.index.name = "Date"
    for std_name in ["Open", "High", "Low", "Close", "Volume"]:
        src = col_map.get(std_name.lower())
        if src is not None:
            out[std_name] = pd.to_numeric(df[src], errors="coerce")
    return out.sort_index()


def load_clean(name: str = "XU100") -> pd.DataFrame:
    path = CLEAN_DIR / f"{name}.csv"
    if not path.exists():
        download_all()
    return pd.read_csv(path, index_col="Date", parse_dates=True)


if __name__ == "__main__":
    download_all(force=True)
