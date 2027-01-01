"""
Generate a clean visual diagnostic chart of BIST100 (2022-2026) with BBTS 0-100 score
and strictly causal Early / Confirmed / Strong signals.
"""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

from evaluate_features import decluster_signals

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def main():
    df = pd.read_csv(RESULTS_DIR / "stage3_bbts_full.csv", index_col="Date", parse_dates=True)
    sub = df.loc[df.index >= "2022-01-01"].copy()

    early = decluster_signals(sub["early_signal_raw"].astype(bool), cooldown=15)
    conf = decluster_signals(sub["confirmed_signal_raw"].astype(bool), cooldown=15)
    strong = decluster_signals(
        (sub["bottom_ctx"] == 1) & (sub["BBTS"] >= 70.0) & (sub["BBTS"].shift(1) < 70.0),
        cooldown=15,
    )

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(15, 9), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.1]}
    )
    fig.patch.set_facecolor("#0f141e")
    for ax in (ax1, ax2):
        ax.set_facecolor("#131722")
        ax.grid(True, color="#262b38", linestyle="--", linewidth=0.6, alpha=0.7)
        ax.tick_params(colors="#b2b5be")
        for sp in ax.spines.values():
            sp.set_color("#2a2e39")

    dates = sub.index.to_numpy()
    close_np = sub["Close"].to_numpy()
    bbts_np = sub["BBTS"].to_numpy()
    ctx_np = (sub["bottom_ctx"] == 1).to_numpy()
    early_np = early.to_numpy()
    conf_np = conf.to_numpy()
    strong_np = strong.to_numpy()

    # Top panel: XU100 log-scale price + signals
    ax1.plot(dates, close_np, color="#d1d4dc", linewidth=1.4, label="XU100 Close (TL)")
    ax1.set_yscale("log")
    ax1.scatter(
        dates[early_np], close_np[early_np] * 0.96,
        marker="^", s=55, color="#ffca28", zorder=5, label=f"Early Signal (N={early.sum()})"
    )
    ax1.scatter(
        dates[conf_np], close_np[conf_np] * 0.94,
        marker="^", s=95, color="#00e676", edgecolor="#0f141e", linewidth=0.7, zorder=6,
        label=f"Confirmed BBTS>=60 (N={conf.sum()})"
    )
    ax1.scatter(
        dates[strong_np], close_np[strong_np] * 1.03,
        marker="D", s=45, color="#29b6f6", zorder=6, label=f"Strong 70+ (N={strong.sum()})"
    )
    ax1.set_title(
        "BIST100 (XU100 TL) — BBTS Bottom-to-Bullish Transition Model (2022–2026, Zero Look-Ahead)",
        color="white", fontsize=13, fontweight="bold", pad=12
    )
    ax1.set_ylabel("XU100 (Log Ölçek)", color="#d1d4dc")
    ax1.legend(loc="upper left", facecolor="#1e222d", edgecolor="#363a45", labelcolor="white", fontsize=9)

    # Bottom panel: BBTS 0-100 score + context shading
    ax2.fill_between(
        dates, 0, 100, where=ctx_np,
        color="#2962ff", alpha=0.10, label="Dip/Düzeltme Bölgesi"
    )
    ax2.plot(dates, bbts_np, color="#26a69a", linewidth=1.5, label="BBTS (0–100)")
    ax2.axhline(70, color="#29b6f6", linestyle=":", linewidth=1.0, alpha=0.8)
    ax2.axhline(60, color="#00e676", linestyle="--", linewidth=1.0, alpha=0.85)
    ax2.axhline(50, color="#ffca28", linestyle=":", linewidth=0.9, alpha=0.7)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("BBTS Skor", color="#d1d4dc")
    ax2.legend(loc="upper left", facecolor="#1e222d", edgecolor="#363a45", labelcolor="white", fontsize=8)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    plt.tight_layout()
    out_path = RESULTS_DIR / "bbts_bist100_2022_2026.png"
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    print(f"Saved chart to: {out_path}")


if __name__ == "__main__":
    main()
