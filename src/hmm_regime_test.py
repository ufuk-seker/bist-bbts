"""
Stage 4: Strictly Causal Walk-Forward Gaussian HMM vs BBTS (CUSUM) Comparison.

Crucial anti-leakage safeguards:
  1. Expanding yearly walk-forward training: for test year Y (2016..2026), HMM parameters
     are fitted ONLY on data strictly before Jan 1 of year Y (2010 .. Y-1).
  2. Strictly CAUSAL Forward-only filtering P(S_t | y_{1:t}) — NEVER Forward-Backward smoothing,
     which leaks future bars into past regime probabilities!
  3. States are sorted strictly on training-set mean standardized return:
       State 0 = Bear / Weak
       State 1 = Base / Neutral-Chop
       State 2 = Bull / Recovery
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from evaluate_features import decluster_signals

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


class CausalGaussianHMM:
    """Minimal, self-contained 3-state diagonal Gaussian HMM with causal forward filter."""

    def __init__(self, n_states: int = 3, n_iter: int = 40, reg_covar: float = 1e-3, seed: int = 42):
        self.K = n_states
        self.n_iter = n_iter
        self.reg_covar = reg_covar
        self.seed = seed

    def _log_emission(self, X: np.ndarray) -> np.ndarray:
        # X: (T, D), means: (K, D), vars: (K, D)
        T, D = X.shape
        log_b = np.empty((T, self.K))
        for k in range(self.K):
            diff = X - self.means_[k]
            log_b[:, k] = -0.5 * (
                np.sum(np.log(2.0 * np.pi * self.vars_[k]))
                + np.sum((diff ** 2) / self.vars_[k], axis=1)
            )
        return log_b

    def fit(self, X: np.ndarray) -> "CausalGaussianHMM":
        T, D = X.shape
        # Deterministic quantile initialization on feature 0 (standardized return)
        q = np.quantile(X[:, 0], np.linspace(0.15, 0.85, self.K))
        self.means_ = np.zeros((self.K, D))
        self.vars_ = np.ones((self.K, D))
        for k in range(self.K):
            if k == 0:
                mask = X[:, 0] <= np.quantile(X[:, 0], 1 / 3)
            elif k == self.K - 1:
                mask = X[:, 0] >= np.quantile(X[:, 0], 2 / 3)
            else:
                mask = (X[:, 0] > np.quantile(X[:, 0], 1 / 3)) & (X[:, 0] < np.quantile(X[:, 0], 2 / 3))
            if mask.sum() > 5:
                self.means_[k] = X[mask].mean(axis=0)
                self.vars_[k] = X[mask].var(axis=0) + self.reg_covar
            else:
                self.means_[k, 0] = q[k]

        self.pi_ = np.full(self.K, 1.0 / self.K)
        # Persistent diagonal transition prior (regimes tend to persist)
        self.A_ = np.full((self.K, self.K), 0.05 / (self.K - 1))
        np.fill_diagonal(self.A_, 0.95)

        eps = 1e-15
        for _ in range(self.n_iter):
            log_b = self._log_emission(X)
            # Shift per-step max for numerical stability before exp
            b = np.exp(log_b - log_b.max(axis=1, keepdims=True))
            A = self.A_

            # Fast Rabiner-scaled Forward pass
            alpha = np.empty((T, self.K))
            scale = np.empty(T)
            alpha[0] = self.pi_ * b[0]
            scale[0] = alpha[0].sum() + eps
            alpha[0] /= scale[0]
            for t in range(1, T):
                alpha[t] = (alpha[t - 1] @ A) * b[t]
                scale[t] = alpha[t].sum() + eps
                alpha[t] /= scale[t]

            # Fast Rabiner-scaled Backward pass (ONLY inside training fit!)
            beta = np.ones((T, self.K))
            for t in range(T - 2, -1, -1):
                beta[t] = A @ (b[t + 1] * beta[t + 1])
                beta[t] /= scale[t + 1]

            gamma = alpha * beta
            gamma /= gamma.sum(axis=1, keepdims=True) + eps

            # Vectorized expected transitions xi_sum: sum_t alpha[t]^T * A * (b[t+1]*beta[t+1]) / scale[t+1]
            weighted_next = (b[1:] * beta[1:]) / scale[1:, None]
            xi_sum = (alpha[:-1].T @ weighted_next) * A

            # M-step
            self.pi_ = np.clip(gamma[0], eps, 1.0)
            self.pi_ /= self.pi_.sum()
            self.A_ = np.clip(xi_sum + 1e-3, eps, None)
            self.A_ /= self.A_.sum(axis=1, keepdims=True)

            nk = gamma.sum(axis=0) + eps
            for k in range(self.K):
                self.means_[k] = (gamma[:, k : k + 1] * X).sum(axis=0) / nk[k]
                diff = X - self.means_[k]
                self.vars_[k] = (gamma[:, k : k + 1] * (diff ** 2)).sum(axis=0) / nk[k] + self.reg_covar

        # Sort states by mean standardized return (feature 0): 0=Bear, 1=Base, 2=Bull
        order = np.argsort(self.means_[:, 0])
        self.means_ = self.means_[order]
        self.vars_ = self.vars_[order]
        self.pi_ = self.pi_[order]
        self.A_ = self.A_[np.ix_(order, order)]
        return self

    def filter_causal(self, X: np.ndarray) -> np.ndarray:
        """Strictly causal online forward filter: returns P(S_t = k | y_{1:t})."""
        T = X.shape[0]
        eps = 1e-15
        log_b = self._log_emission(X)
        b = np.exp(log_b - log_b.max(axis=1, keepdims=True))
        A = self.A_

        probs = np.empty((T, self.K))
        a = self.pi_ * b[0]
        a /= a.sum() + eps
        probs[0] = a
        for t in range(1, T):
            a = (a @ A) * b[t]
            a /= a.sum() + eps
            probs[t] = a
        return probs


def eval_mask(label: str, mask: pd.Series, df: pd.DataFrame, base_20d: float, cooldown: int = 15) -> dict:
    ev = decluster_signals(mask.astype(bool), cooldown=cooldown)
    sub = df.loc[ev].dropna(subset=["fwd_20d", "mfe_20d", "mae_20d"])
    if len(sub) == 0:
        return {"model": label, "n": 0}
    mfe = sub["mfe_20d"].mean()
    mae = sub["mae_20d"].mean()
    return {
        "model": label,
        "n": len(sub),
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


def main():
    df = pd.read_csv(RESULTS_DIR / "stage3_bbts_full.csv", index_col="Date", parse_dates=True)

    # 3 stationary, volatility-normalized observable inputs for the HMM
    vol20 = df["log_ret"].rolling(20, min_periods=20).std().shift(1)
    z_ret5 = (np.log(df["Close"] / df["Close"].shift(5)) / (vol20 * np.sqrt(5) + 1e-10)).clip(-4.0, 4.0)
    obs = pd.DataFrame(
        {
            "z_ret5": z_ret5,
            "log_svr": df["log_svr"].clip(-4.0, 4.0),
            "sector_breadth": df["sector_breadth"],
        },
        index=df.index,
    ).dropna()

    # Expanding-window walk-forward over 2016..2026 (strictly out-of-sample parameter estimation)
    p_bear = pd.Series(np.nan, index=obs.index)
    p_base = pd.Series(np.nan, index=obs.index)
    p_bull = pd.Series(np.nan, index=obs.index)

    for year in range(2016, 2027):
        train_mask = obs.index < f"{year}-01-01"
        test_mask = (obs.index >= f"{year}-01-01") & (obs.index <= f"{year}-12-31")
        if test_mask.sum() == 0:
            continue

        X_train = obs.loc[train_mask].values
        mu = X_train.mean(axis=0)
        sd = X_train.std(axis=0) + 1e-8
        X_train_std = (X_train - mu) / sd

        hmm = CausalGaussianHMM(n_states=3, n_iter=35)
        hmm.fit(X_train_std)

        # Causal filter through end of test year using ONLY parameters trained before test year
        hist_plus_test = obs.index <= f"{year}-12-31"
        X_all_std = (obs.loc[hist_plus_test].values - mu) / sd
        probs_all = hmm.filter_causal(X_all_std)

        # Slice strictly the out-of-sample test year rows
        n_test = int(test_mask.sum())
        probs_test = probs_all[-n_test:]
        test_idx = obs.index[test_mask]
        p_bear.loc[test_idx] = probs_test[:, 0]
        p_base.loc[test_idx] = probs_test[:, 1]
        p_bull.loc[test_idx] = probs_test[:, 2]

    df["hmm_p_bear"] = p_bear
    df["hmm_p_base"] = p_base
    df["hmm_p_bull"] = p_bull

    # Evaluate strictly on Walk-Forward OOS period: 2016-01-01 -> 2026-12-25
    oos = df.loc[df.index >= "2016-01-01"].copy()
    ctx = oos["bottom_ctx"] == 1
    base_20d = oos.loc[ctx, "fwd_20d"].dropna().mean()
    base_40d = oos.loc[ctx, "fwd_40d"].dropna().mean()
    base_mfe = oos.loc[ctx, "mfe_20d"].dropna().mean()
    base_mae = oos.loc[ctx, "mae_20d"].dropna().mean()

    print("\n=== STAGE 4 WALK-FORWARD OOS COMPARISON (2016-01 -> 2026-12) ===")
    print(
        f"OOS Bottom Context Baseline: 20d={base_20d:.2f}% | 40d={base_40d:.2f}% | "
        f"MFE={base_mfe:.2f}% | MAE={base_mae:.2f}% | MFE/MAE={base_mfe/abs(base_mae):.2f}"
    )

    hmm_turn = ctx & (oos["hmm_p_bull"] >= 0.60) & (oos["hmm_p_bull"].shift(1) < 0.60)
    bbts_conf = oos["confirmed_signal_raw"] == 1
    bbts_70 = ctx & (oos["BBTS"] >= 70.0) & (oos["BBTS"].shift(1) < 70.0)
    bbts_plus_hmm = bbts_conf & (oos["hmm_p_bull"] >= 0.50)
    bbts_no_bear = bbts_conf & (oos["hmm_p_bear"] < 0.30)

    rows = [
        eval_mask("1. BBTS Confirmed (>=60, Pine-ready)", bbts_conf, oos, base_20d),
        eval_mask("2. BBTS Strong (>=70, Pine-ready)", bbts_70, oos, base_20d),
        eval_mask("3. Walk-Forward HMM Alone (P_bull>=60%)", hmm_turn, oos, base_20d),
        eval_mask("4. BBTS Confirmed + HMM P_bull>=50%", bbts_plus_hmm, oos, base_20d),
        eval_mask("5. BBTS Confirmed + HMM Not-Bear (<30%)", bbts_no_bear, oos, base_20d),
    ]
    res = pd.DataFrame(rows)
    print("\n" + res.to_string(index=False))
    res.to_csv(RESULTS_DIR / "stage4_hmm_vs_bbts.csv", index=False)


if __name__ == "__main__":
    main()
