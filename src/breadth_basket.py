"""
Optional Python-side BIST30/liquid stock basket downloader for Market Breadth testing.
NOTE: Using today's liquid constituents across 2010-2026 introduces survivorship bias in
early years; we use this ONLY as an experimental benchmark alongside our zero-bias
4-index sector breadth proxy (XU100, XU030, XBANK, XUSIN) which also works 1:1 in Pine Script.
"""
from __future__ import annotations
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASKET_PATH = PROJECT_ROOT / "data" / "clean" / "bist_basket_close.csv"

BIST_BASKET = [
    "AKBNK.IS", "GARAN.IS", "ISCTR.IS", "YKBNK.IS", "VAKBN.IS", "HALKB.IS",
    "KCHOL.IS", "SAHOL.IS", "DOHOL.IS", "SISE.IS", "ENKAI.IS", "TAVHL.IS",
    "THYAO.IS", "PGSUS.IS", "EREGL.IS", "KRDMD.IS", "TUPRS.IS", "PETKM.IS",
    "ASELS.IS", "FROTO.IS", "TOASO.IS", "ARCLK.IS", "OTKAR.IS", "VESTL.IS",
    "BIMAS.IS", "MGROS.IS", "AEFES.IS", "CCOLA.IS", "ULKER.IS", "TCELL.IS",
    "TTKOM.IS", "EKGYO.IS",
]


def load_or_download_basket(start: str = "2010-01-01", force: bool = False) -> pd.DataFrame:
    if BASKET_PATH.exists() and not force:
        return pd.read_csv(BASKET_PATH, index_col="Date", parse_dates=True)

    BASKET_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = yf.download(BIST_BASKET, start=start, progress=False, auto_adjust=True)
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].copy()
    else:
        close = raw.copy()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.index.name = "Date"
    close = close.sort_index()
    close.to_csv(BASKET_PATH)
    print(f"Downloaded BIST basket: {close.shape[1]} stocks, {len(close)} rows ({close.index.min().date()} -> {close.index.max().date()})")
    return close


if __name__ == "__main__":
    load_or_download_basket(force=True)
