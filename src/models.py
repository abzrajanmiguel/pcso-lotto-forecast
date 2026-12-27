"""Time-series and ML forecasting models for PCSO 6-ball lottery draws.

Every model outputs a vector of length N (max_ball) representing estimated
marginal inclusion probabilities P(ball b is drawn at draw t) summing to 6.0,
strictly conditioned on draws 0..t-1 (zero data leakage).
"""

from __future__ import annotations

import warnings
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA


def normalize_to_six(raw_probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Clip and rescale marginal probabilities so they lie in (0, 1) and sum to 6.0."""
    p = np.asarray(raw_probs, dtype=np.float64)
    p = np.clip(p, eps, 1.0 - eps)
    # Iterative proportional scaling / softmax-safe normalization to sum to 6.0
    total = p.sum()
    if total <= 0 or not np.isfinite(total):
        return np.full_like(p, 6.0 / len(p))
    p = p * (6.0 / total)
    # Ensure no entry exceeds 0.99 after scaling
    for _ in range(5):
        over = p > 0.99
        if not np.any(over):
            break
        excess = np.sum(p[over] - 0.99)
        p[over] = 0.99
        under = ~over
        if np.any(under) and p[under].sum() > 0:
            p[under] += excess * (p[under] / p[under].sum())
    return np.clip(p, eps, 1.0 - eps)


def build_causal_panel_features(
    df: pd.DataFrame, mat: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, list[str]]:
    """Build strictly causal panel features X[t, b, f] predicting mat[t, b].

    Features at index t use ONLY information from draws 0..t-1 (and calendar
    metadata of draw t, which is known before draw t takes place).
    Also computes index T (the next unseen draw after the last historical row)
    by returning X of shape (T+1, N, F) and y of shape (T, N).
    """
    T, N = mat.shape
    base_p = 6.0 / N
    expected_gap = N / 6.0

    # Pre-allocate feature arrays of shape (T + 1, N)
    # Index t uses history mat[:t]
    roll_5 = np.full((T + 1, N), base_p, dtype=np.float32)
    roll_15 = np.full((T + 1, N), base_p, dtype=np.float32)
    roll_30 = np.full((T + 1, N), base_p, dtype=np.float32)
    roll_60 = np.full((T + 1, N), base_p, dtype=np.float32)
    roll_120 = np.full((T + 1, N), base_p, dtype=np.float32)
    expanding_freq = np.full((T + 1, N), base_p, dtype=np.float32)
    ewma_fast = np.full((T + 1, N), base_p, dtype=np.float32)
    ewma_slow = np.full((T + 1, N), base_p, dtype=np.float32)
    gap_draws = np.full((T + 1, N), expected_gap, dtype=np.float32)
    log_gap = np.full((T + 1, N), np.log1p(expected_gap), dtype=np.float32)
    gap_z = np.zeros((T + 1, N), dtype=np.float32)
    hit_prev1 = np.zeros((T + 1, N), dtype=np.float32)
    hit_prev2 = np.zeros((T + 1, N), dtype=np.float32)
    cooc_lift = np.ones((T + 1, N), dtype=np.float32)

    # Global draw-level lag features (broadcast across balls)
    prev_sum_z = np.zeros((T + 1, N), dtype=np.float32)
    prev_odd = np.full((T + 1, N), 3.0, dtype=np.float32)
    dow_sin = np.zeros((T + 1, N), dtype=np.float32)
    dow_cos = np.zeros((T + 1, N), dtype=np.float32)
    ball_pos_norm = np.broadcast_to(
        (np.arange(1, N + 1, dtype=np.float32) / N)[None, :], (T + 1, N)
    ).copy()

    # Prefix sums for O(1) rolling means
    csum = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(mat, axis=0, dtype=np.float64)])
    for w, arr in [(5, roll_5), (15, roll_15), (30, roll_30), (60, roll_60), (120, roll_120)]:
        for t in range(1, T + 1):
            start = max(0, t - w)
            cnt = t - start
            # Empirical Bayes smoothing toward base_p for tiny early windows
            arr[t] = (csum[t] - csum[start] + 2.0 * base_p) / (cnt + 2.0)

    # Expanding frequency, EWMA, gaps, and causal co-occurrence matrix
    cur_ewma_fast = np.full(N, base_p, dtype=np.float64)
    cur_ewma_slow = np.full(N, base_p, dtype=np.float64)
    cur_gap = np.full(N, expected_gap, dtype=np.float64)
    cooc_counts = np.zeros((N, N), dtype=np.float64)
    ball_counts = np.zeros(N, dtype=np.float64)

    sums = df["sum"].to_numpy(dtype=np.float64)
    odds = df["odd_count"].to_numpy(dtype=np.float64)
    # Theoretical sum mean and std for 6 balls out of N
    theo_sum_mean = 6.0 * (N + 1.0) / 2.0
    theo_sum_std = np.sqrt(6.0 * (N - 6.0) * (N + 1.0) / 12.0)

    dates = pd.to_datetime(df["draw_date"]).tolist()
    # Infer next draw date as +2 days from last draw for calendar encoding
    dates.append(dates[-1] + pd.Timedelta(days=2))

    for t in range(T + 1):
        dow = dates[t].dayofweek
        dow_sin[t] = np.sin(2.0 * np.pi * dow / 7.0)
        dow_cos[t] = np.cos(2.0 * np.pi * dow / 7.0)

        if t > 0:
            expanding_freq[t] = (ball_counts + 5.0 * base_p) / (t + 5.0)
            ewma_fast[t] = cur_ewma_fast
            ewma_slow[t] = cur_ewma_slow
            gap_draws[t] = cur_gap
            log_gap[t] = np.log1p(cur_gap)
            gap_z[t] = (cur_gap - expected_gap) / expected_gap
            hit_prev1[t] = mat[t - 1]
            if t > 1:
                hit_prev2[t] = mat[t - 2]
            prev_sum_z[t] = (sums[t - 1] - theo_sum_mean) / theo_sum_std
            prev_odd[t] = odds[t - 1]

            # Causal conditional lift given the 6 balls drawn at t-1
            prev_balls = np.flatnonzero(mat[t - 1])
            if t >= 20 and len(prev_balls) > 0:
                # Average empirical P(b at s | prev_ball at s-1) / base_p
                # Note: cooc_counts[a, b] counts transitions a at s-1 -> b at s
                denom = np.maximum(ball_counts[prev_balls], 1.0)
                trans_probs = (cooc_counts[prev_balls, :] + 1.0 * base_p) / (denom[:, None] + 1.0)
                cooc_lift[t] = np.mean(trans_probs, axis=0) / base_p

        if t < T:
            y_t = mat[t].astype(np.float64)
            # Update Markov transition matrix (t-1 -> t) strictly AFTER recording features for t
            if t > 0:
                prev_idx = np.flatnonzero(mat[t - 1])
                cur_idx = np.flatnonzero(mat[t])
                for a in prev_idx:
                    cooc_counts[a, cur_idx] += 1.0
            ball_counts += y_t
            cur_ewma_fast = 0.15 * y_t + 0.85 * cur_ewma_fast
            cur_ewma_slow = 0.05 * y_t + 0.95 * cur_ewma_slow
            cur_gap = np.where(y_t > 0.5, 0.0, cur_gap + 1.0)

    feature_names = [
        "roll_5",
        "roll_15",
        "roll_30",
        "roll_60",
        "roll_120",
        "expanding_freq",
        "ewma_fast",
        "ewma_slow",
        "gap_draws",
        "log_gap",
        "gap_z",
        "hit_prev1",
        "hit_prev2",
        "cooc_lift",
        "prev_sum_z",
        "prev_odd",
        "dow_sin",
        "dow_cos",
        "ball_pos_norm",
    ]

    X = np.stack(
        [
            roll_5,
            roll_15,
            roll_30,
            roll_60,
            roll_120,
            expanding_freq,
            ewma_fast,
            ewma_slow,
            gap_draws,
            log_gap,
            gap_z,
            hit_prev1,
            hit_prev2,
            cooc_lift,
            prev_sum_z,
            prev_odd,
            dow_sin,
            dow_cos,
            ball_pos_norm,
        ],
        axis=-1,
    )
    return X, mat.astype(np.int32), feature_names


class ARIMAPositionForecaster:
    """Classical Time-Series ARIMA(1,0,1) on the 6 sorted order-statistic series.

    Fits an ARIMA model to each sorted ball position b1..b6 up to t_fit,
    updates step-by-step via statsmodels `.apply()` without refitting parameters,
    and projects the 6 forecast Gaussian distributions onto balls 1..N.
    """

    def __init__(self, max_ball: int, order: tuple[int, int, int] = (1, 0, 1)):
        self.max_ball = max_ball
        self.order = order
        self.models = []
        self.stds = []

    def fit(self, df_train: pd.DataFrame) -> "ARIMAPositionForecaster":
        self.models = []
        self.stds = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for col in ["b1", "b2", "b3", "b4", "b5", "b6"]:
                y = df_train[col].to_numpy(dtype=np.float64)
                try:
                    res = ARIMA(y, order=self.order).fit()
                except Exception:
                    res = ARIMA(y, order=(1, 0, 0)).fit()
                self.models.append(res)
                resid_std = float(np.std(res.resid))
                self.stds.append(max(resid_std, 2.5))
        return self

    def predict_next(self, df_history: pd.DataFrame) -> np.ndarray:
        """Forecast marginal probabilities for the next draw after df_history."""
        balls = np.arange(1, self.max_ball + 1, dtype=np.float64)
        prob_not_drawn = np.ones(self.max_ball, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for idx, col in enumerate(["b1", "b2", "b3", "b4", "b5", "b6"]):
                y = df_history[col].to_numpy(dtype=np.float64)
                res = self.models[idx]
                if len(y) != res.nobs:
                    try:
                        res = res.apply(y)
                    except Exception:
                        pass
                mu = float(res.forecast(steps=1)[0])
                sigma = self.stds[idx]
                # Discrete Gaussian density over 1..max_ball for order statistic k
                w = np.exp(-0.5 * ((balls - mu) / sigma) ** 2)
                w /= w.sum()
                prob_not_drawn *= 1.0 - np.clip(w, 0.0, 0.95)
        raw_p = 1.0 - prob_not_drawn
        return normalize_to_six(raw_p)

    def forecast_sum_series(self, df_all: pd.DataFrame, steps: int = 5) -> Dict[str, np.ndarray]:
        """Fit ARIMA(1,0,1) to draw sum for time-series diagnostic visualization."""
        y = df_all["sum"].to_numpy(dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = ARIMA(y, order=self.order).fit()
            fc = res.get_forecast(steps=steps)
            mean = fc.predicted_mean
            ci = fc.conf_int(alpha=0.05)
        return {
            "fitted": res.fittedvalues,
            "forecast_mean": np.asarray(mean),
            "ci_low": np.asarray(ci[:, 0]),
            "ci_high": np.asarray(ci[:, 1]),
            "aic": float(res.aic),
            "params": res.params.tolist(),
        }


def predict_ewma_ts(X_t: np.ndarray, feature_names: list[str]) -> np.ndarray:
    """Simple Exponential Smoothing (EWMA slow) time-series forecast."""
    idx = feature_names.index("ewma_slow")
    return normalize_to_six(X_t[:, idx])


def predict_gap_hazard_ts(
    X_t: np.ndarray, feature_names: list[str], max_ball: int
) -> np.ndarray:
    """Inter-arrival gap hazard model (mild shrinkage toward uniform + due-ness)."""
    gap_z_idx = feature_names.index("gap_z")
    exp_idx = feature_names.index("expanding_freq")
    base_p = 6.0 / max_ball
    # Combine long-run empirical frequency with positive waiting-time hazard tilt
    # Logistic tilt kept modest so probabilities stay well-calibrated
    score = np.log(np.clip(X_t[:, exp_idx], 1e-4, 0.99)) + 0.12 * np.clip(X_t[:, gap_z_idx], -2.0, 3.0)
    raw = np.exp(score)
    # Blend 50/50 with base_p to emulate Empirical Bayes shrinkage
    p = 0.5 * normalize_to_six(raw) + 0.5 * base_p
    return normalize_to_six(p)


def make_ml_models(random_state: int = 42) -> Dict[str, object]:
    """Instantiate regularized ML models for panel probability estimation."""
    return {
        "LogReg_ML": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=0.1,
                        max_iter=300,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "HistGBDT_ML": HistGradientBoostingClassifier(
            max_iter=80,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=80,
            l2_regularization=5.0,
            random_state=random_state,
        ),
        "MLP_NeuralNet": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(32, 16),
                        alpha=1.0,
                        batch_size=256,
                        learning_rate_init=1e-3,
                        max_iter=40,
                        early_stopping=True,
                        n_iter_no_change=5,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }
