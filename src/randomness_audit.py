"""Formal statistical and time-series randomness audit for PCSO lotto draws."""

from __future__ import annotations

from typing import Dict, Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox


def draw_indicator_matrix(df: pd.DataFrame, max_ball: int) -> np.ndarray:
    """Return binary (T, max_ball) matrix where entry (t, b-1) == 1 if ball b was drawn."""
    T = len(df)
    mat = np.zeros((T, max_ball), dtype=np.int8)
    balls = df[["b1", "b2", "b3", "b4", "b5", "b6"]].to_numpy(dtype=np.int32) - 1
    rows = np.repeat(np.arange(T), 6)
    mat[rows, balls.ravel()] = 1
    return mat


def wald_wolfowitz_runs_test(series: np.ndarray) -> tuple[float, float]:
    """Two-sided Wald-Wolfowitz runs test around the median."""
    med = np.median(series)
    above = series[series != med] > med
    n1 = int(np.sum(above))
    n2 = int(len(above) - n1)
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    runs = 1 + int(np.sum(above[1:] != above[:-1]))
    mean_runs = 1.0 + (2.0 * n1 * n2) / (n1 + n2)
    var_runs = (2.0 * n1 * n2 * (2.0 * n1 * n2 - n1 - n2)) / (((n1 + n2) ** 2) * (n1 + n2 - 1.0))
    if var_runs <= 0:
        return 0.0, 1.0
    z = (runs - mean_runs) / np.sqrt(var_runs)
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return float(z), p


def audit_game(df: pd.DataFrame, max_ball: int) -> Dict[str, Any]:
    """Run uniformity, autocorrelation, runs, and pair co-occurrence diagnostics."""
    T = len(df)
    mat = draw_indicator_matrix(df, max_ball)
    counts = mat.sum(axis=0).astype(float)
    expected = np.full(max_ball, T * 6.0 / max_ball, dtype=float)

    # 1. Chi-square uniformity test (Note: balls are sampled without replacement,
    # so multinomial chi-square slightly underestimates variance by factor (N-6)/(N-1),
    # known as the finite-population correction for hypergeometric sampling).
    fpc = (max_ball - 6.0) / (max_ball - 1.0)
    raw_chi2 = float(np.sum((counts - expected) ** 2 / expected))
    adj_chi2 = raw_chi2 / fpc
    chi2_p = float(1.0 - stats.chi2.cdf(adj_chi2, df=max_ball - 1))

    # 2. Ljung-Box autocorrelation test on draw sum (lags 1..10)
    sums = df["sum"].to_numpy(dtype=float)
    lb = acorr_ljungbox(sums, lags=[1, 5, 10], return_df=True)
    lb_lag1_p = float(lb.loc[1, "lb_pvalue"])
    lb_lag10_p = float(lb.loc[10, "lb_pvalue"])

    # 3. Lag-1 autocorrelation across individual ball series (share with p < 0.05)
    ball_lag1_ac = []
    ball_sig_count = 0
    for b in range(max_ball):
        s = mat[:, b].astype(float)
        if s.std() > 0:
            r = np.corrcoef(s[:-1], s[1:])[0, 1]
            ball_lag1_ac.append(float(r))
            # Approx SE under white noise is 1/sqrt(T)
            if abs(r) * np.sqrt(T - 1) > 1.96:
                ball_sig_count += 1
    expected_false_pos = 0.05 * max_ball

    # 4. Runs test on draw sum
    runs_z, runs_p = wald_wolfowitz_runs_test(sums)

    # 5. Pairwise co-occurrence max z-score (Bonferroni-corrected)
    cooc = mat.T.astype(np.float64) @ mat.astype(np.float64)
    p_pair = (6.0 / max_ball) * (5.0 / (max_ball - 1.0))
    exp_pair = T * p_pair
    sd_pair = np.sqrt(T * p_pair * (1.0 - p_pair))
    iu = np.triu_indices(max_ball, k=1)
    pair_counts = cooc[iu]
    pair_z = (pair_counts - exp_pair) / sd_pair
    max_idx = int(np.argmax(pair_z))
    max_pair = (int(iu[0][max_idx] + 1), int(iu[1][max_idx] + 1))
    max_pair_z = float(pair_z[max_idx])
    num_pairs = len(pair_z)
    pair_bonf_p = float(min(1.0, num_pairs * (1.0 - stats.norm.cdf(max_pair_z))))

    # Hottest & coldest balls
    hot_idx = np.argsort(counts)[::-1][:5]
    cold_idx = np.argsort(counts)[:5]

    return {
        "n_draws": T,
        "max_ball": max_ball,
        "expected_freq": float(expected[0]),
        "chi2_stat_fpc": adj_chi2,
        "chi2_pvalue": chi2_p,
        "lb_sum_lag1_p": lb_lag1_p,
        "lb_sum_lag10_p": lb_lag10_p,
        "ball_lag1_mean_ac": float(np.mean(ball_lag1_ac)),
        "ball_lag1_sig_5pct": ball_sig_count,
        "ball_lag1_expected_fp": expected_false_pos,
        "runs_z": runs_z,
        "runs_pvalue": runs_p,
        "top_pair": max_pair,
        "top_pair_count": int(pair_counts[max_idx]),
        "top_pair_expected": float(exp_pair),
        "top_pair_z": max_pair_z,
        "top_pair_bonf_p": pair_bonf_p,
        "hottest_balls": [(int(i + 1), int(counts[i])) for i in hot_idx],
        "coldest_balls": [(int(i + 1), int(counts[i])) for i in cold_idx],
        "counts": counts,
    }
