"""Walk-forward out-of-sample backtesting & next-draw forecasting for PCSO Lotto."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from scipy import stats

from data_loader import load_all_games, GAMES
from randomness_audit import draw_indicator_matrix, audit_game
from models import (
    ARIMAPositionForecaster,
    build_causal_panel_features,
    make_ml_models,
    normalize_to_six,
    predict_ewma_ts,
    predict_gap_hazard_ts,
)


def binary_log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-9) -> float:
    p = np.clip(y_prob, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_true - y_prob) ** 2))


def evaluate_predictions(
    y_test: np.ndarray, probs: np.ndarray, max_ball: int
) -> Dict[str, Any]:
    """Evaluate predicted probabilities (K, N) against true binary outcomes (K, N)."""
    K, N = y_test.shape
    base_p = 6.0 / N
    uniform_ll = -(base_p * np.log(base_p) + (1.0 - base_p) * np.log(1.0 - base_p))
    uniform_brier = base_p * (1.0 - base_p)

    ll = binary_log_loss(y_test, probs)
    bs = brier_score(y_test, probs)
    # Skill score: positive = beats uniform baseline, negative = worse than uniform (overfitting noise)
    ll_skill = 1.0 - (ll / uniform_ll)
    brier_skill = 1.0 - (bs / uniform_brier)

    # Top-6 discrete picks per draw
    hits = []
    for k in range(K):
        top6 = np.argsort(probs[k])[::-1][:6]
        hits.append(int(y_test[k, top6].sum()))
    hits_arr = np.asarray(hits, dtype=np.int32)

    # Exact theoretical hypergeometric mean & variance for 6 picks out of N with 6 winners
    theo_mean = 36.0 / N
    theo_var = 6.0 * (6.0 / N) * ((N - 6.0) / N) * ((N - 6.0) / (N - 1.0))
    se_mean = np.sqrt(theo_var / K)
    z_hits = (float(hits_arr.mean()) - theo_mean) / se_mean
    p_hits = float(2.0 * (1.0 - stats.norm.cdf(abs(z_hits))))

    return {
        "test_draws": K,
        "log_loss": ll,
        "uniform_log_loss": float(uniform_ll),
        "log_loss_skill_pct": float(100.0 * ll_skill),
        "brier_score": bs,
        "brier_skill_pct": float(100.0 * brier_skill),
        "mean_hits": float(hits_arr.mean()),
        "expected_random_hits": float(theo_mean),
        "hits_z_score": float(z_hits),
        "hits_pvalue": p_hits,
        "max_hits": int(hits_arr.max()),
        "prize_3plus_count": int(np.sum(hits_arr >= 3)),
        "hits_per_draw": hits_arr.tolist(),
    }


def run_game_experiment(
    code: str,
    df: pd.DataFrame,
    test_draws: int = 100,
    retrain_every: int = 25,
    warmup_draws: int = 60,
) -> Dict[str, Any]:
    spec = GAMES[code]
    N = spec.max_ball
    T = len(df)
    mat = draw_indicator_matrix(df, N)

    # 1. Statistical randomness audit
    audit = audit_game(df, N)

    # 2. Build causal panel features X of shape (T+1, N, F)
    X_all, y_all, feature_names = build_causal_panel_features(df, mat)
    F = X_all.shape[-1]

    test_start = T - test_draws
    assert test_start > warmup_draws + 50, f"Not enough history for {code}"

    model_names = [
        "Uniform_Baseline",
        "EWMA_TimeSeries",
        "ARIMA_OrderStats",
        "GapHazard_TS",
        "LogReg_ML",
        "HistGBDT_ML",
        "MLP_NeuralNet",
        "Ensemble_ML_TS",
    ]
    preds: Dict[str, np.ndarray] = {m: np.zeros((test_draws, N), dtype=np.float64) for m in model_names}

    # Walk-forward loop (expanding window, strictly causal)
    ml_models = None
    arima_model = None
    for step, t in enumerate(range(test_start, T)):
        # Retrain heavy ML & ARIMA parameter estimates on schedule
        if step % retrain_every == 0:
            X_tr = X_all[warmup_draws:t].reshape(-1, F)
            y_tr = y_all[warmup_draws:t].reshape(-1)
            ml_models = make_ml_models(random_state=42 + step)
            for m_obj in ml_models.values():
                m_obj.fit(X_tr, y_tr)
            arima_model = ARIMAPositionForecaster(N, order=(1, 0, 1)).fit(df.iloc[:t])

        # Uniform baseline
        preds["Uniform_Baseline"][step] = np.full(N, 6.0 / N)
        # Time-series models
        preds["EWMA_TimeSeries"][step] = predict_ewma_ts(X_all[t], feature_names)
        preds["ARIMA_OrderStats"][step] = arima_model.predict_next(df.iloc[:t])
        preds["GapHazard_TS"][step] = predict_gap_hazard_ts(X_all[t], feature_names, N)

        # ML models
        X_cur = X_all[t]
        for m_name, m_obj in ml_models.items():
            raw_p = m_obj.predict_proba(X_cur)[:, 1]
            preds[m_name][step] = normalize_to_six(raw_p)

        # Equal-weight ML + Time-Series Ensemble
        ens_members = [
            preds["EWMA_TimeSeries"][step],
            preds["ARIMA_OrderStats"][step],
            preds["GapHazard_TS"][step],
            preds["LogReg_ML"][step],
            preds["HistGBDT_ML"][step],
            preds["MLP_NeuralNet"][step],
        ]
        preds["Ensemble_ML_TS"][step] = normalize_to_six(np.mean(ens_members, axis=0))

    # Evaluate walk-forward test metrics
    y_test = y_all[test_start:T]
    metrics: Dict[str, Dict[str, Any]] = {}
    for m_name in model_names:
        metrics[m_name] = evaluate_predictions(y_test, preds[m_name], N)

    # 3. Fit on 100% of available history to produce Next-Draw Forecasts (index T)
    X_full = X_all[warmup_draws:T].reshape(-1, F)
    y_full = y_all[warmup_draws:T].reshape(-1)
    full_ml = make_ml_models(random_state=2026)
    for m_obj in full_ml.values():
        m_obj.fit(X_full, y_full)
    full_arima = ARIMAPositionForecaster(N, order=(1, 0, 1)).fit(df)

    next_probs: Dict[str, np.ndarray] = {
        "EWMA_TimeSeries": predict_ewma_ts(X_all[T], feature_names),
        "ARIMA_OrderStats": full_arima.predict_next(df),
        "GapHazard_TS": predict_gap_hazard_ts(X_all[T], feature_names, N),
    }
    for m_name, m_obj in full_ml.items():
        next_probs[m_name] = normalize_to_six(m_obj.predict_proba(X_all[T])[:, 1])
    next_probs["Ensemble_ML_TS"] = normalize_to_six(
        np.mean(list(next_probs.values()), axis=0)
    )

    next_picks: Dict[str, List[int]] = {
        m_name: sorted((np.argsort(p)[::-1][:6] + 1).tolist())
        for m_name, p in next_probs.items()
    }

    # Anti-popular / high-number contrarian pick from Ensemble (weights balls > 31 higher to reduce split risk)
    ens_p = next_probs["Ensemble_ML_TS"]
    anti_pop_weights = np.where(np.arange(1, N + 1) > 31, 1.35, 1.0)
    contrarian_pick = sorted((np.argsort(ens_p * anti_pop_weights)[::-1][:6] + 1).tolist())

    # Capture top feature importances from Logistic Regression (abs coef) for interpretability
    lr_coefs = full_ml["LogReg_ML"].named_steps["clf"].coef_[0]
    top_features = sorted(
        [(feature_names[i], float(lr_coefs[i])) for i in range(F)],
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )[:6]

    arima_sum_diag = full_arima.forecast_sum_series(df, steps=5)

    return {
        "code": code,
        "name": spec.name,
        "max_ball": N,
        "date_range": [str(df["draw_date"].min().date()), str(df["draw_date"].max().date())],
        "last_draw": {
            "date": str(df["draw_date"].iloc[-1].date()),
            "numbers": [int(df[f"b{i}"].iloc[-1]) for i in range(1, 7)],
            "jackpot": None if pd.isna(df["jackpot"].iloc[-1]) else float(df["jackpot"].iloc[-1]),
        },
        "audit": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in audit.items()},
        "metrics": metrics,
        "next_picks": next_picks,
        "contrarian_pick": contrarian_pick,
        "next_ensemble_probs": ens_p.tolist(),
        "top_lr_features": top_features,
        "arima_sum_diag": {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in arima_sum_diag.items()
        },
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    games = load_all_games(data_dir)
    all_results: Dict[str, Any] = {}

    for code in ["6-58", "6-55", "6-49", "6-45", "6-42"]:
        df = games[code]
        print(f"\n=== Running experiment for {GAMES[code].name} ({len(df)} draws) ===")
        res = run_game_experiment(code, df, test_draws=100, retrain_every=25)
        all_results[code] = res

        aud = res["audit"]
        print(
            f"  Audit: Chi2 p={aud['chi2_pvalue']:.3f} | "
            f"Ljung-Box(10) p={aud['lb_sum_lag10_p']:.3f} | "
            f"Runs p={aud['runs_pvalue']:.3f} | "
            f"Top pair {aud['top_pair']} Bonf p={aud['top_pair_bonf_p']:.3f}"
        )
        print("  Walk-forward backtest (last 100 draws):")
        print(f"    {'Model':18s} | {'MeanHits':>8s} (Exp)  | {'LL Skill':>9s} | {'Max':>3s} | {'3+':>2s}")
        for m_name, m in res["metrics"].items():
            print(
                f"    {m_name:18s} | {m['mean_hits']:8.3f} ({m['expected_random_hits']:.3f}) | "
                f"{m['log_loss_skill_pct']:+8.3f}% | {m['max_hits']:3d} | {m['prize_3plus_count']:2d}"
            )
        print(f"  Next-draw Ensemble Top-6: {res['next_picks']['Ensemble_ML_TS']}")
        print(f"  Anti-Popular (>31 tilt) : {res['contrarian_pick']}")

    out_json = out_dir / "experiment_results.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved full results to {out_json}")


if __name__ == "__main__":
    main()
