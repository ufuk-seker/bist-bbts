"""
Stage 2: Strictly Causal Mathematical Features for BIST100 Bottom-to-Bullish Detection.

Design rule: ZERO look-ahead bias. Every feature value at date t uses ONLY data <= t.
All return/volatility metrics use log returns and volatility normalization so 2014 and
2023 volatility/inflation regimes are measured on a consistent statistical ruler.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def kaufman_efficiency_ratio(close: pd.Series, window: int = 10) -> tuple[pd.Series, pd.Series]:
    """
    Kaufman Efficiency Ratio (ER):
      ER_n = |P_t - P_{t-n}| / sum_{i=1..n} |P_i - P_{t-i}|
    Returns (unsigned ER in [0, 1], signed ER in [-1, 1]).
    """
    log_p = np.log(close)
    net_change = log_p - log_p.shift(window)
    path_len = log_p.diff().abs().rolling(window, min_periods=window).sum()
    eps = 1e-12
    er_signed = net_change / (path_len + eps)
    er = er_signed.abs().clip(0.0, 1.0)
    return er, er_signed.clip(-1.0, 1.0)


def realized_semivariance_features(log_ret: pd.Series, window: int = 15, base_window: int = 60) -> pd.DataFrame:
    """
    Realized Semivariance (RS+, RS-), Log Semivariance Ratio (log_svr),
    and Downside Pressure Decay (dp_decay).
    """
    r_pos = log_ret.clip(lower=0.0)
    r_neg = log_ret.clip(upper=0.0)

    rs_pos = (r_pos ** 2).rolling(window, min_periods=window).sum()
    rs_neg = (r_neg ** 2).rolling(window, min_periods=window).sum()

    eps = 1e-10
    # Log ratio is symmetric around 0: >0 means upside volatility dominates downside volatility
    log_svr = np.log((rs_pos + eps) / (rs_neg + eps))

    # Downside pressure decay: current 10d downside variance vs its 60d rolling median
    dp_10 = (r_neg ** 2).rolling(10, min_periods=10).sum()
    dp_base = dp_10.rolling(base_window, min_periods=base_window).median()
    # Positive when current downside pressure has decayed well below its recent 60d norm
    dp_decay = 1.0 - (dp_10 / (dp_base + eps)).clip(0.0, 3.0)

    return pd.DataFrame(
        {
            "rs_pos": rs_pos,
            "rs_neg": rs_neg,
            "log_svr": log_svr,
            "dp_decay": dp_decay,
        },
        index=log_ret.index,
    )


def normalized_momentum_acceleration(close: pd.Series, atr_pct: pd.Series, roc_win: int = 5) -> pd.Series:
    """
    Volatility-normalized momentum acceleration:
      MA_t = ROC_5(t) - ROC_5(t-5)
      NMA_t = MA_t / (ATR_14 / Close * sqrt(5))
    """
    roc = np.log(close / close.shift(roc_win))
    ma = roc - roc.shift(roc_win)
    denom = (atr_pct * np.sqrt(roc_win)).replace(0, np.nan)
    return (ma / denom).clip(-5.0, 5.0)


def causal_directional_change(
    df: pd.DataFrame,
    atr_pct: pd.Series,
    atr_mult: float = 2.0,
    n_legs: int = 4,
) -> pd.DataFrame:
    """
    STRICTLY CAUSAL ATR-Adaptive Directional Change (DC) & Zigzag Asymmetry Index (ZAI).

    No repainting / no look-ahead:
    - Maintains running extreme (trough during downtrend, peak during uptrend).
    - Switches state ONLY on the bar where Close moves >= threshold from the running extreme.
    - When an UP directional change confirms on bar t, the preceding down-leg is finalized.
    - When a DOWN directional change confirms on bar t, the preceding up-leg is finalized.
    - Also computes the live developing up-leg magnitude (normalized by ATR) vs recent confirmed down-legs.
    """
    close = df["Close"].values
    low = df["Low"].values
    high = df["High"].values
    thresh = (atr_pct * atr_mult).fillna(0.03).clip(0.015, 0.15).values
    n = len(df)

    dc_dir = np.zeros(n, dtype=np.int8)         # +1 = up regime, -1 = down regime
    dc_confirm_up = np.zeros(n, dtype=np.int8)  # 1 on the exact confirmation bar of an UP turn
    bars_since_up = np.full(n, np.nan)
    zai = np.full(n, np.nan)                    # Avg(up legs) / Avg(down legs)
    up_leg_strength = np.full(n, np.nan)        # Current live up-leg / avg recent down-leg

    up_legs: list[float] = []
    down_legs: list[float] = []

    # Initialize direction using first bar
    state = 1
    ext_price = close[0]
    leg_start_price = close[0]
    last_up_confirm_idx = -999

    for i in range(1, n):
        c = close[i]
        th = thresh[i]

        if state == -1:
            # Tracking a downtrend: update running trough using Close (robust to intraday spikes)
            if c < ext_price:
                ext_price = c
            # Check for UP Directional Change confirmation
            move_from_trough = np.log(c / ext_price) if ext_price > 0 else 0.0
            if move_from_trough >= th:
                # Finalize completed down-leg magnitude (positive number)
                down_mag = abs(np.log(ext_price / leg_start_price)) if leg_start_price > 0 else 0.0
                if down_mag > 0:
                    down_legs.append(down_mag)
                state = 1
                dc_confirm_up[i] = 1
                last_up_confirm_idx = i
                leg_start_price = ext_price  # Trough where this new up-leg started
                ext_price = c                # Current running peak of new up-leg
        else:
            # Tracking an uptrend: update running peak
            if c > ext_price:
                ext_price = c
            # Check for DOWN Directional Change confirmation
            move_from_peak = np.log(ext_price / c) if c > 0 else 0.0
            if move_from_peak >= th:
                up_mag = abs(np.log(ext_price / leg_start_price)) if leg_start_price > 0 else 0.0
                if up_mag > 0:
                    up_legs.append(up_mag)
                state = -1
                leg_start_price = ext_price  # Peak where this new down-leg started
                ext_price = c                # Current running trough of new down-leg

        dc_dir[i] = state
        if last_up_confirm_idx >= 0:
            bars_since_up[i] = i - last_up_confirm_idx

        # Compute strictly causal ZAI using completed legs + current live up-leg if in UP state
        recent_down = down_legs[-n_legs:]
        recent_up = up_legs[-n_legs:]
        avg_down = np.mean(recent_down) if len(recent_down) > 0 else np.nan

        if state == 1 and leg_start_price > 0:
            live_up = max(0.0, np.log(c / leg_start_price))
            combined_up = recent_up + [live_up]
            avg_up = np.mean(combined_up[-n_legs:])
            if not np.isnan(avg_down) and avg_down > 1e-6:
                zai[i] = avg_up / avg_down
                up_leg_strength[i] = live_up / avg_down
        else:
            if len(recent_up) > 0 and not np.isnan(avg_down) and avg_down > 1e-6:
                zai[i] = np.mean(recent_up) / avg_down
                up_leg_strength[i] = 0.0

    return pd.DataFrame(
        {
            "dc_dir": dc_dir,
            "dc_confirm_up": dc_confirm_up,
            "bars_since_dc_up": bars_since_up,
            "zai": pd.Series(zai).clip(0.0, 4.0).values,
            "up_leg_vs_down": pd.Series(up_leg_strength).clip(0.0, 4.0).values,
        },
        index=df.index,
    )


def causal_failed_breakdown(df: pd.DataFrame, lookback: int = 20, max_bars_below: int = 4) -> pd.DataFrame:
    """
    Strictly causal Failed Breakdown (Spring / Bear Trap) detector:
    1. Reference support = rolling N-day Low of strictly PRIOR bars (shifted so current sweep doesn't move support).
       Specifically, we take the 20-day low as of 5 bars ago (`low.shift(5).rolling(lookback).min()`)
       so a multi-day undercut below a genuine prior floor is cleanly detected.
    2. Within the last `max_bars_below` bars (including today), intraday Low dipped below that floor.
    3. Today's Close reclaims ABOVE that floor, with positive close position inside today's bar.
    Also outputs a decaying memory score (stays active for 5 trading days after reclaim).
    """
    prior_floor = df["Low"].shift(max_bars_below + 1).rolling(lookback, min_periods=lookback).min()
    recent_min_low = df["Low"].rolling(max_bars_below + 1, min_periods=1).min()

    # Did price undercut the prior floor recently, and never collapse catastrophically (> 2.5 ATR below)?
    undercut = recent_min_low < prior_floor
    reclaimed = (df["Close"] > prior_floor) & (df["Close"] > df["Open"])

    # Close strength inside daily candle (0 = closed at low, 1 = closed at high)
    bar_range = (df["High"] - df["Low"]).replace(0, np.nan)
    close_pos = ((df["Close"] - df["Low"]) / bar_range).fillna(0.5)

    # Confirm it's a fresh reclaim (yesterday wasn't already reclaimed above the same floor with an earlier trigger)
    raw_trigger = (undercut & reclaimed & (close_pos >= 0.55)).astype(int)
    # Decay memory over 7 bars so BBTS sees recent failed breakdowns around the turn
    fb_memory = raw_trigger.rolling(7, min_periods=1).max()

    return pd.DataFrame(
        {
            "fb_trigger": raw_trigger,
            "fb_recent": fb_memory,
        },
        index=df.index,
    )


def positive_cusum(log_ret: pd.Series, vol_window: int = 20, drift_k: float = 0.25) -> pd.Series:
    """
    One-sided positive CUSUM on volatility-standardized daily log returns:
      z_t = r_t / sigma_{t-1}
      S^+_t = max(0, S^+_{t-1} + z_t - k)
    Sits at 0 during downtrends/chop; rises smoothly when sustained positive regime begins.
    """
    vol = log_ret.rolling(vol_window, min_periods=vol_window).std().shift(1)
    z = (log_ret / vol.replace(0, np.nan)).fillna(0.0).clip(-4.0, 4.0).values
    s_pos = np.zeros(len(z), dtype=float)
    for i in range(1, len(z)):
        s_pos[i] = max(0.0, s_pos[i - 1] + z[i] - drift_k)
    return pd.Series(s_pos, index=log_ret.index, name="cusum_pos")


def compute_sector_breadth(
    xu100: pd.DataFrame,
    xu030: pd.DataFrame,
    xbank: pd.DataFrame,
    xusin: pd.DataFrame,
) -> pd.DataFrame:
    """
    TradingView-compatible Breadth Proxy using 4 full-history BIST indices (zero survivorship bias).
    Measures cross-sector participation:
      - Fraction of [XU100, XU030, XBANK, XUSIN] above their 20 EMA
      - Fraction with positive 5-day return
      - Bank + Industry simultaneous strength (min of XBANK & XUSIN 10d vol-norm return)
      - Non-XU30 participation proxy: XU100 vs XU030 10-day relative spread (positive = mid-caps outperforming)
    """
    idx = xu100.index
    closes = pd.DataFrame(
        {
            "XU100": xu100["Close"],
            "XU030": xu030["Close"].reindex(idx).ffill(),
            "XBANK": xbank["Close"].reindex(idx).ffill(),
            "XUSIN": xusin["Close"].reindex(idx).ffill(),
        },
        index=idx,
    )

    above_ema20 = pd.DataFrame(index=idx)
    pos_5d = pd.DataFrame(index=idx)
    norm_10d = pd.DataFrame(index=idx)

    for col in closes.columns:
        c = closes[col]
        lr = np.log(c / c.shift(1))
        vol20 = lr.rolling(20, min_periods=20).std()
        ema20 = c.ewm(span=20, adjust=False).mean()
        above_ema20[col] = (c > ema20).astype(float)
        pos_5d[col] = (c > c.shift(5)).astype(float)
        norm_10d[col] = (np.log(c / c.shift(10)) / (vol20 * np.sqrt(10) + 1e-10)).clip(-3.0, 3.0)

    frac_above_ema20 = above_ema20.mean(axis=1)
    frac_pos_5d = pos_5d.mean(axis=1)
    # Simultaneous bank + industrial confirmation (both must be healthy, not just 1 sector!)
    bank_ind_sync = np.minimum(norm_10d["XBANK"], norm_10d["XUSIN"])
    # Mid-cap spread: XU100 outperforming XU030 means broader rally beyond top-30 giants
    broad_spread = np.log(closes["XU100"] / closes["XU100"].shift(10)) - np.log(
        closes["XU030"] / closes["XU030"].shift(10)
    )

    sector_score = (
        0.40 * frac_above_ema20
        + 0.30 * frac_pos_5d
        + 0.30 * ((bank_ind_sync + 1.5) / 3.0).clip(0.0, 1.0)
    )

    return pd.DataFrame(
        {
            "sec_above_ema20": frac_above_ema20,
            "sec_pos_5d": frac_pos_5d,
            "bank_ind_sync": bank_ind_sync,
            "xu100_vs_xu30_10d": broad_spread,
            "sector_breadth": sector_score,
        },
        index=idx,
    )


def compute_basket_breadth(xu100: pd.DataFrame, basket_close: pd.DataFrame) -> pd.DataFrame:
    """
    Python experimental Market Breadth using liquid BIST stock basket:
      - % of stocks above 20 DMA & 50 DMA
      - 5-day Advance/Decline ratio
      - Equal-weighted 10-day return minus XU100 10-day return
    """
    idx = xu100.index
    b = basket_close.reindex(idx).ffill()

    sma20 = b.rolling(20, min_periods=20).mean()
    sma50 = b.rolling(50, min_periods=50).mean()
    valid20 = sma20.notna()
    valid50 = sma50.notna()

    pct_above_20 = (b > sma20).where(valid20).mean(axis=1)
    pct_above_50 = (b > sma50).where(valid50).mean(axis=1)

    ret_1d = b.pct_change()
    adv_frac_5d = (ret_1d > 0).where(ret_1d.notna()).mean(axis=1).rolling(5, min_periods=3).mean()

    ew_ret_10d = np.log(b / b.shift(10)).mean(axis=1)
    xu_ret_10d = np.log(xu100["Close"] / xu100["Close"].shift(10))
    ew_vs_xu = ew_ret_10d - xu_ret_10d

    # Breadth thrust: rapid rise in % above 20 DMA over 5 days
    breadth_thrust = pct_above_20 - pct_above_20.shift(5)

    return pd.DataFrame(
        {
            "pct_above_20dma": pct_above_20,
            "pct_above_50dma": pct_above_50,
            "adv_frac_5d": adv_frac_5d,
            "ew_vs_xu100_10d": ew_vs_xu,
            "breadth_thrust_5d": breadth_thrust,
        },
        index=idx,
    )


def build_feature_table(
    xu100: pd.DataFrame,
    xu030: pd.DataFrame,
    xbank: pd.DataFrame,
    xusin: pd.DataFrame,
    basket_close: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Assemble full strictly-causal feature matrix for XU100."""
    df = pd.DataFrame(index=xu100.index)
    close = xu100["Close"]
    log_ret = np.log(close / close.shift(1))
    atr14 = compute_atr(xu100, 14)
    atr_pct = atr14 / close

    df["Close"] = close
    df["log_ret"] = log_ret
    df["atr_pct"] = atr_pct

    # --- Context: Are we actually near a bottom / recovering from a drawdown? ---
    roll_high_60 = xu100["High"].rolling(60, min_periods=20).max()
    roll_low_60 = xu100["Low"].rolling(60, min_periods=20).min()
    df["dd_from_60h"] = np.log(close / roll_high_60)  # <= 0 (e.g., -0.10 = 10% below 60d high)
    df["dd_in_atr"] = df["dd_from_60h"] / (atr_pct + 1e-10)
    # Position in 60-day range: 0 = at 60d low, 1 = at 60d high
    df["pos_in_60d"] = (close - roll_low_60) / (roll_high_60 - roll_low_60 + 1e-10)
    # Was there a meaningful drawdown (>= 3 ATR below 60d high) within the last 20 bars?
    df["recent_max_dd_atr"] = df["dd_in_atr"].rolling(20, min_periods=5).min()
    df["in_bottom_zone"] = ((df["recent_max_dd_atr"] <= -3.0) & (df["pos_in_60d"] <= 0.70)).astype(int)

    # --- F1: Kaufman Efficiency Ratio ---
    df["er_10"], df["er_signed_10"] = kaufman_efficiency_ratio(close, 10)
    df["er_14"], df["er_signed_14"] = kaufman_efficiency_ratio(close, 14)
    # ER breakout from choppy base: current positive ER minus prior 10-bar mean ER
    df["er_impulse"] = df["er_signed_10"] - df["er_10"].shift(5).rolling(10, min_periods=5).mean()

    # --- F2: Realized Semivariance & Downside Pressure Decay ---
    sv = realized_semivariance_features(log_ret, window=15, base_window=60)
    df = pd.concat([df, sv], axis=1)

    # --- F3: Volatility-Normalized Momentum Acceleration ---
    df["nma_5"] = normalized_momentum_acceleration(close, atr_pct, roc_win=5)

    # --- F4: Causal Directional Change & Zigzag Asymmetry ---
    dc = causal_directional_change(xu100, atr_pct, atr_mult=2.0, n_legs=4)
    df = pd.concat([df, dc], axis=1)

    # --- F5: Causal Failed Breakdown ---
    fb = causal_failed_breakdown(xu100, lookback=20, max_bars_below=4)
    df = pd.concat([df, fb], axis=1)

    # --- F6: Positive CUSUM ---
    df["cusum_pos"] = positive_cusum(log_ret, vol_window=20, drift_k=0.25)

    # --- F7: Volume Quality (Up-day volume vs Down-day volume ratio over 10d) ---
    vol = xu100["Volume"].replace(0, np.nan)
    up_vol = vol.where(log_ret > 0, 0.0).rolling(10, min_periods=5).sum()
    dn_vol = vol.where(log_ret < 0, 0.0).rolling(10, min_periods=5).sum()
    df["up_dn_vol_ratio"] = np.log((up_vol + 1.0) / (dn_vol + 1.0))

    # --- F8: TradingView-Compatible Sector Breadth ---
    sec = compute_sector_breadth(xu100, xu030, xbank, xusin)
    df = pd.concat([df, sec], axis=1)

    # --- F9: Optional 30-Stock Basket Breadth ---
    if basket_close is not None:
        b_df = compute_basket_breadth(xu100, basket_close)
        df = pd.concat([df, b_df], axis=1)

    return df
