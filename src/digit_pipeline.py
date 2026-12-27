"""Full ML & Time-Series pipeline for PCSO ordered digit games (6D, 4D, 3D Swertres, 2D EZ2)."""

from __future__ import annotations

import csv
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA


@dataclass(frozen=True)
class DigitGameSpec:
    code: str
    name: str
    csv_slug: str
    json_filename: str
    n_pos: int
    min_val: int
    max_val: int
    slots_per_day: Tuple[str, ...]  # e.g. ("14:00", "17:00", "21:00") or ("21:00",)

    @property
    def vocab_size(self) -> int:
        return self.max_val - self.min_val + 1


DIGIT_GAMES: Dict[str, DigitGameSpec] = {
    "6d": DigitGameSpec("6d", "6D Lotto", "6d-lotto", "6d.json", 6, 0, 9, ("21:00",)),
    "4d": DigitGameSpec("4d", "4D Lotto", "4d-lotto", "4d.json", 4, 0, 9, ("21:00",)),
    "3d": DigitGameSpec(
        "3d", "3D Lotto (Swertres)", "3d-lotto", "swertres.json", 3, 0, 9, ("14:00", "17:00", "21:00")
    ),
    "2d": DigitGameSpec(
        "2d", "2D Lotto (EZ2)", "2d-lotto", "ez2.json", 2, 1, 31, ("14:00", "17:00", "21:00")
    ),
}

TIME_NORM = {
    "2PM": "14:00",
    "5PM": "17:00",
    "9PM": "21:00",
    "14:00": "14:00",
    "17:00": "17:00",
    "21:00": "21:00",
}
SLOT_ORDER = {"14:00": 0, "17:00": 1, "21:00": 2}


def _parse_digits(raw: str | List[str], spec: DigitGameSpec) -> List[int] | None:
    if isinstance(raw, list):
        parts = [str(x).strip() for x in raw]
    else:
        parts = [x.strip() for x in str(raw).replace(",", "-").split("-") if x.strip()]
    if len(parts) != spec.n_pos:
        return None
    try:
        vals = [int(p) for p in parts]
    except ValueError:
        return None
    if any(v < spec.min_val or v > spec.max_val for v in vals):
        return None
    return vals


def load_all_digit_games(data_dir: Path) -> Dict[str, pd.DataFrame]:
    csv_path = data_dir / "verified-pcso-draw-results-snapshot.csv"
    merged_dir = data_dir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)

    slug_to_code = {s.csv_slug: s.code for s in DIGIT_GAMES.values()}
    csv_records: Dict[str, Dict[Tuple[str, str], List[int]]] = {c: {} for c in DIGIT_GAMES}

    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                slug = (row.get("lottery_slug") or "").strip()
                if slug not in slug_to_code:
                    continue
                code = slug_to_code[slug]
                spec = DIGIT_GAMES[code]
                d = (row.get("draw_date") or "").strip()
                t_raw = (row.get("draw_time") or "9PM").strip().upper()
                t = TIME_NORM.get(t_raw, "21:00")
                vals = _parse_digits(row.get("winning_numbers", ""), spec)
                if d and vals is not None:
                    csv_records[code][(d, t)] = vals

    out: Dict[str, pd.DataFrame] = {}
    for code, spec in DIGIT_GAMES.items():
        json_records: Dict[Tuple[str, str], Tuple[List[int], float | None, int | None]] = {}
        jpath = data_dir / spec.json_filename
        if jpath.exists():
            with jpath.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            for item in payload.get("draws", []):
                d = str(item.get("date", "")).strip()
                t = TIME_NORM.get(str(item.get("time", "21:00")).strip().upper(), "21:00")
                vals = _parse_digits(item.get("numbers", []), spec)
                if d and vals is not None:
                    jp = item.get("jackpot")
                    wn = item.get("winners")
                    json_records[(d, t)] = (
                        vals,
                        float(jp) if jp is not None else None,
                        int(wn) if wn is not None else None,
                    )

        overlap = set(csv_records[code]).intersection(json_records)
        mismatches = sum(1 for k in overlap if csv_records[code][k] != json_records[k][0])
        all_keys = sorted(set(csv_records[code]).union(json_records), key=lambda x: (x[0], SLOT_ORDER.get(x[1], 2)))

        rows = []
        for d, t in all_keys:
            if (d, t) in json_records:
                vals, jp, wn = json_records[(d, t)]
                src = "pcso-json"
            else:
                vals = csv_records[code][(d, t)]
                jp, wn, src = None, None, "lottolens-csv"
            rec: Dict[str, Any] = {
                "draw_date": d,
                "draw_time": t,
                "slot_idx": SLOT_ORDER.get(t, 2),
                "sum": sum(vals),
                "jackpot": jp,
                "winners": wn,
                "source": src,
            }
            for i, v in enumerate(vals, 1):
                rec[f"d{i}"] = v
            rows.append(rec)

        df = pd.DataFrame(rows)
        df["draw_date"] = pd.to_datetime(df["draw_date"])
        df = df.sort_values(["draw_date", "slot_idx"]).reset_index(drop=True)
        df.attrs["spec"] = spec
        df.attrs["overlap"] = len(overlap)
        df.attrs["mismatches"] = mismatches
        df.to_csv(merged_dir / f"{code}_merged.csv", index=False)
        out[code] = df

    return out


def audit_digit_game(df: pd.DataFrame, spec: DigitGameSpec) -> Dict[str, Any]:
    T = len(df)
    V = spec.vocab_size
    cols = [f"d{i}" for i in range(1, spec.n_pos + 1)]
    arr = df[cols].to_numpy(dtype=np.int32) - spec.min_val

    # Combined positional chi-square uniformity test (df = n_pos * (V - 1))
    chi2_total = 0.0
    pos_pvals = []
    expected = T / float(V)
    for k in range(spec.n_pos):
        cnts = np.bincount(arr[:, k], minlength=V).astype(float)
        c2 = float(np.sum((cnts - expected) ** 2 / expected))
        chi2_total += c2
        pos_pvals.append(float(1.0 - stats.chi2.cdf(c2, df=V - 1)))
    overall_chi2_p = float(1.0 - stats.chi2.cdf(chi2_total, df=spec.n_pos * (V - 1)))

    # Ljung-Box on draw sum
    sums = df["sum"].to_numpy(dtype=float)
    lb = acorr_ljungbox(sums, lags=[1, 5, 10], return_df=True)
    lb_lag1_p = float(lb.loc[1, "lb_pvalue"])
    lb_lag10_p = float(lb.loc[10, "lb_pvalue"])

    # Exact repeat rate (consecutive identical draws)
    exact_consec = int(np.sum(np.all(arr[1:] == arr[:-1], axis=1)))
    exp_exact_consec = (T - 1) / (V ** spec.n_pos)

    return {
        "n_draws": T,
        "chi2_total": chi2_total,
        "chi2_pvalue": overall_chi2_p,
        "per_pos_chi2_pvalues": pos_pvals,
        "lb_sum_lag1_p": lb_lag1_p,
        "lb_sum_lag10_p": lb_lag10_p,
        "exact_consec_repeats": exact_consec,
        "expected_consec_repeats": float(exp_exact_consec),
    }


def _normalize_dist(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, None)
    s = p.sum(axis=-1, keepdims=True)
    return p / s


def build_digit_causal_features(
    df: pd.DataFrame, spec: DigitGameSpec, future_slots: List[Tuple[pd.Timestamp, int]]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Build strictly causal panel features for ordered digit games.

    Returns:
      X_panel: shape (T + M, K, V, F) predicting P(d_{t,k} == v)
      y_cls:   shape (T, K) true class indices in 0..V-1
      ewma_p:  shape (T + M, K, V) EWMA probability forecasts
      markov_p: shape (T + M, K, V) Lag-1 Markov transition forecasts
    """
    T = len(df)
    M = len(future_slots)
    K = spec.n_pos
    V = spec.vocab_size
    base_p = 1.0 / V

    cols = [f"d{i}" for i in range(1, K + 1)]
    y_cls = df[cols].to_numpy(dtype=np.int32) - spec.min_val  # (T, K)

    # One-hot (T, K, V)
    oh = np.zeros((T, K, V), dtype=np.float32)
    t_idx = np.repeat(np.arange(T), K)
    k_idx = np.tile(np.arange(K), T)
    oh[t_idx, k_idx, y_cls.ravel()] = 1.0

    # Prefix sums for rolling windows
    csum = np.concatenate([np.zeros((1, K, V), dtype=np.float64), np.cumsum(oh, axis=0, dtype=np.float64)], axis=0)

    def _roll(w: int) -> np.ndarray:
        arr = np.full((T + M, K, V), base_p, dtype=np.float32)
        for t in range(1, T + M):
            hi = min(t, T)
            lo = max(0, hi - w)
            cnt = hi - lo
            arr[t] = (csum[hi] - csum[lo] + 2.0 * base_p) / (cnt + 2.0)
        return arr

    roll_10 = _roll(10)
    roll_30 = _roll(30)
    roll_100 = _roll(100)
    roll_300 = _roll(300)

    exp_freq = np.full((T + M, K, V), base_p, dtype=np.float32)
    ewma_fast = np.full((T + M, K, V), base_p, dtype=np.float32)
    ewma_slow = np.full((T + M, K, V), base_p, dtype=np.float32)
    gap_norm = np.ones((T + M, K, V), dtype=np.float32)
    log_gap = np.full((T + M, K, V), np.log1p(V), dtype=np.float32)
    hit_prev1 = np.zeros((T + M, K, V), dtype=np.float32)
    hit_prev2 = np.zeros((T + M, K, V), dtype=np.float32)
    markov_p = np.full((T + M, K, V), base_p, dtype=np.float32)
    slot_feat = np.zeros((T + M, K, V), dtype=np.float32)
    dow_sin = np.zeros((T + M, K, V), dtype=np.float32)
    dow_cos = np.zeros((T + M, K, V), dtype=np.float32)
    pos_feat = np.broadcast_to((np.arange(K, dtype=np.float32) / max(K - 1, 1))[None, :, None], (T + M, K, V)).copy()
    val_feat = np.broadcast_to((np.arange(V, dtype=np.float32) / max(V - 1, 1))[None, None, :], (T + M, K, V)).copy()

    cur_ewma_f = np.full((K, V), base_p, dtype=np.float64)
    cur_ewma_s = np.full((K, V), base_p, dtype=np.float64)
    cur_gap = np.full((K, V), float(V), dtype=np.float64)
    val_counts = np.zeros((K, V), dtype=np.float64)
    trans_counts = np.zeros((K, V, V), dtype=np.float64)  # (pos, prev_v, next_v)

    all_dates = list(pd.to_datetime(df["draw_date"])) + [d for d, _ in future_slots]
    all_slots = list(df["slot_idx"].astype(int)) + [s for _, s in future_slots]

    for t in range(T + M):
        dow = all_dates[t].dayofweek
        dow_sin[t] = np.sin(2.0 * np.pi * dow / 7.0)
        dow_cos[t] = np.cos(2.0 * np.pi * dow / 7.0)
        slot_feat[t] = all_slots[t] / 2.0

        if t > 0:
            last_obs = min(t, T)
            exp_freq[t] = (val_counts + 5.0 * base_p) / (last_obs + 5.0)
            ewma_fast[t] = cur_ewma_f
            ewma_slow[t] = cur_ewma_s
            gap_norm[t] = cur_gap / float(V)
            log_gap[t] = np.log1p(cur_gap)
            hit_prev1[t] = oh[last_obs - 1]
            if last_obs > 1:
                hit_prev2[t] = oh[last_obs - 2]

            # Causal Markov transition probabilities per position
            prev_vals = y_cls[last_obs - 1]
            for k in range(K):
                pv = prev_vals[k]
                row_cnt = trans_counts[k, pv]
                # Empirical Bayes smoothing with prior weight = V
                markov_p[t, k] = (row_cnt + 1.0) / (row_cnt.sum() + V)

        if t < T:
            y_t = oh[t].astype(np.float64)
            if t > 0:
                for k in range(K):
                    trans_counts[k, y_cls[t - 1, k], y_cls[t, k]] += 1.0
            val_counts += y_t
            cur_ewma_f = 0.12 * y_t + 0.88 * cur_ewma_f
            cur_ewma_s = 0.04 * y_t + 0.96 * cur_ewma_s
            cur_gap = np.where(y_t > 0.5, 0.0, cur_gap + 1.0)

    fnames = [
        "roll_10",
        "roll_30",
        "roll_100",
        "roll_300",
        "exp_freq",
        "ewma_fast",
        "ewma_slow",
        "gap_norm",
        "log_gap",
        "hit_prev1",
        "hit_prev2",
        "markov_p",
        "slot_feat",
        "dow_sin",
        "dow_cos",
        "pos_feat",
        "val_feat",
    ]
    X_panel = np.stack(
        [
            roll_10,
            roll_30,
            roll_100,
            roll_300,
            exp_freq,
            ewma_fast,
            ewma_slow,
            gap_norm,
            log_gap,
            hit_prev1,
            hit_prev2,
            markov_p,
            slot_feat,
            dow_sin,
            dow_cos,
            pos_feat,
            val_feat,
        ],
        axis=-1,
    )
    return X_panel, y_cls, _normalize_dist(ewma_slow), _normalize_dist(markov_p), fnames


class ARIMADigitForecaster:
    """ARIMA(1,0,1) on each ordered digit position series."""

    def __init__(self, spec: DigitGameSpec):
        self.spec = spec
        self.models = []
        self.stds = []

    def fit(self, y_cls_train: np.ndarray) -> "ARIMADigitForecaster":
        self.models = []
        self.stds = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for k in range(self.spec.n_pos):
                s = y_cls_train[:, k].astype(np.float64)
                try:
                    res = ARIMA(s, order=(1, 0, 1)).fit()
                except Exception:
                    res = ARIMA(s, order=(1, 0, 0)).fit()
                self.models.append(res)
                self.stds.append(max(float(np.std(res.resid)), 1.5))
        return self

    def predict_next(self, y_cls_hist: np.ndarray) -> np.ndarray:
        V = self.spec.vocab_size
        grid = np.arange(V, dtype=np.float64)
        out = np.zeros((self.spec.n_pos, V), dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for k in range(self.spec.n_pos):
                s = y_cls_hist[:, k].astype(np.float64)
                res = self.models[k]
                if len(s) != res.nobs:
                    try:
                        res = res.apply(s)
                    except Exception:
                        pass
                mu = float(res.forecast(steps=1)[0])
                sigma = self.stds[k]
                w = np.exp(-0.5 * ((grid - mu) / sigma) ** 2)
                out[k] = w / w.sum()
        return out


def eval_digit_predictions(
    y_test: np.ndarray, probs: np.ndarray, spec: DigitGameSpec
) -> Dict[str, Any]:
    """Evaluate predicted positional distributions (N_test, K, V) vs true y_test (N_test, K)."""
    N_test, K, V = probs.shape
    p = np.clip(probs, 1e-9, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)

    # Multi-class cross-entropy (per position) vs Uniform log(V)
    rows = np.repeat(np.arange(N_test), K)
    pos = np.tile(np.arange(K), N_test)
    true_probs = p[rows, pos, y_test.ravel()]
    nll = float(-np.mean(np.log(true_probs)))
    unif_nll = float(np.log(V))
    ll_skill_pct = float(100.0 * (1.0 - nll / unif_nll))

    # Top-1 predicted combination per draw
    pred_cls = np.argmax(p, axis=-1)  # (N_test, K)
    pos_acc = float(np.mean(pred_cls == y_test))
    exact_hits = int(np.sum(np.all(pred_cls == y_test, axis=1)))
    # Rambolito (unordered multiset match)
    rambol_hits = int(
        sum(sorted(pred_cls[i].tolist()) == sorted(y_test[i].tolist()) for i in range(N_test))
    )
    # Last-2 exact match (pays consolation in 4D/6D!)
    last2_hits = int(np.sum(np.all(pred_cls[:, -2:] == y_test[:, -2:], axis=1)))

    return {
        "test_draws": N_test,
        "nll": nll,
        "uniform_nll": unif_nll,
        "ll_skill_pct": ll_skill_pct,
        "pos_accuracy_pct": float(100.0 * pos_acc),
        "expected_pos_acc_pct": float(100.0 / V),
        "exact_straight_hits": exact_hits,
        "rambolito_hits": rambol_hits,
        "last2_exact_hits": last2_hits,
    }


def _top_combos(prob_mat: np.ndarray, spec: DigitGameSpec, top_n: int = 3) -> List[Dict[str, Any]]:
    """Return top_n exact combinations ranked by joint probability."""
    K, V = prob_mat.shape
    # Keep top 4 candidates per position for fast exact cartesian product
    cand_k = min(V, 4 if K <= 4 else 3)
    top_idx = [np.argsort(prob_mat[k])[::-1][:cand_k] for k in range(K)]

    combos = []
    def _dfs(pos: int, cur: List[int], logp: float):
        if pos == K:
            combos.append((logp, cur.copy()))
            return
        for idx in top_idx[pos]:
            cur.append(int(idx + spec.min_val))
            _dfs(pos + 1, cur, logp + float(np.log(max(prob_mat[pos, idx], 1e-12))))
            cur.pop()

    _dfs(0, [], 0.0)
    combos.sort(key=lambda x: x[0], reverse=True)
    fmt = "%02d" if spec.max_val > 9 else "%d"
    return [
        {"combo": "-".join(fmt % x for x in c), "numbers": c, "joint_prob_pct": float(100.0 * np.exp(lp))}
        for lp, c in combos[:top_n]
    ]


def run_digit_experiment(
    code: str,
    df: pd.DataFrame,
    future_slots: List[Tuple[pd.Timestamp, int]],
    test_draws: int = 120,
    retrain_every: int = 40,
    max_train_draws: int = 1200,
) -> Dict[str, Any]:
    spec = DIGIT_GAMES[code]
    T = len(df)
    K = spec.n_pos
    V = spec.vocab_size
    M = len(future_slots)

    audit = audit_digit_game(df, spec)
    X_panel, y_cls, ewma_p, markov_p, fnames = build_digit_causal_features(df, spec, future_slots)
    F = X_panel.shape[-1]

    # Binary one-hot labels for panel ML
    y_oh = np.zeros((T, K, V), dtype=np.int32)
    t_idx = np.repeat(np.arange(T), K)
    k_idx = np.tile(np.arange(K), T)
    y_oh[t_idx, k_idx, y_cls.ravel()] = 1

    test_draws = min(test_draws, T - 120)
    test_start = T - test_draws

    model_names = [
        "Uniform_Baseline",
        "EWMA_TS",
        "Markov_TS",
        "ARIMA_TS",
        "LogReg_ML",
        "HistGBDT_ML",
        "MLP_NeuralNet",
        "Ensemble_ML_TS",
    ]
    preds = {m: np.zeros((test_draws, K, V), dtype=np.float64) for m in model_names}

    ml_models = None
    arima_model = None
    for step, t in enumerate(range(test_start, T)):
        if step % retrain_every == 0:
            tr_lo = max(60, t - max_train_draws)
            X_tr = X_panel[tr_lo:t].reshape(-1, F)
            y_tr = y_oh[tr_lo:t].reshape(-1)
            ml_models = {
                "LogReg_ML": Pipeline([
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=0.1, max_iter=200, random_state=42 + step)),
                ]),
                "HistGBDT_ML": HistGradientBoostingClassifier(
                    max_iter=70, max_depth=4, learning_rate=0.05,
                    min_samples_leaf=80, l2_regularization=5.0, random_state=42 + step,
                ),
                "MLP_NeuralNet": Pipeline([
                    ("scaler", StandardScaler()),
                    ("clf", MLPClassifier(
                        hidden_layer_sizes=(32, 16), alpha=1.0, batch_size=256,
                        max_iter=30, early_stopping=True, n_iter_no_change=4, random_state=42 + step,
                    )),
                ]),
            }
            for m_obj in ml_models.values():
                m_obj.fit(X_tr, y_tr)
            arima_model = ARIMADigitForecaster(spec).fit(y_cls[max(0, t - 600):t])

        preds["Uniform_Baseline"][step] = np.full((K, V), 1.0 / V)
        preds["EWMA_TS"][step] = ewma_p[t]
        preds["Markov_TS"][step] = markov_p[t]
        preds["ARIMA_TS"][step] = arima_model.predict_next(y_cls[max(0, t - 600):t])

        X_cur = X_panel[t].reshape(K * V, F)
        for m_name, m_obj in ml_models.items():
            raw = m_obj.predict_proba(X_cur)[:, 1].reshape(K, V)
            preds[m_name][step] = _normalize_dist(raw)

        ens = np.mean([preds[m][step] for m in ["EWMA_TS", "Markov_TS", "ARIMA_TS", "LogReg_ML", "HistGBDT_ML", "MLP_NeuralNet"]], axis=0)
        preds["Ensemble_ML_TS"][step] = _normalize_dist(ens)

    metrics = {m: eval_digit_predictions(y_cls[test_start:T], preds[m], spec) for m in model_names}

    # Final fit on latest history for future_slots
    tr_lo = max(60, T - max_train_draws)
    X_full = X_panel[tr_lo:T].reshape(-1, F)
    y_full = y_oh[tr_lo:T].reshape(-1)
    full_ml = {
        "LogReg_ML": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.1, max_iter=200, random_state=2026))]),
        "HistGBDT_ML": HistGradientBoostingClassifier(max_iter=70, max_depth=4, learning_rate=0.05, min_samples_leaf=80, l2_regularization=5.0, random_state=2026),
        "MLP_NeuralNet": Pipeline([("scaler", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1.0, batch_size=256, max_iter=30, early_stopping=True, n_iter_no_change=4, random_state=2026))]),
    }
    for m_obj in full_ml.values():
        m_obj.fit(X_full, y_full)
    full_arima = ARIMADigitForecaster(spec).fit(y_cls[max(0, T - 600):T])
    arima_next = full_arima.predict_next(y_cls[max(0, T - 600):T])

    slot_label = {0: "2:00 PM", 1: "5:00 PM", 2: "9:00 PM"}
    forecasts = []
    for idx_f, (dt, sl) in enumerate(future_slots):
        t_f = T + idx_f
        probs_f: Dict[str, np.ndarray] = {
            "EWMA_TS": ewma_p[t_f],
            "Markov_TS": markov_p[t_f],
            "ARIMA_TS": arima_next,
        }
        X_cur = X_panel[t_f].reshape(K * V, F)
        for m_name, m_obj in full_ml.items():
            probs_f[m_name] = _normalize_dist(m_obj.predict_proba(X_cur)[:, 1].reshape(K, V))
        probs_f["Ensemble_ML_TS"] = _normalize_dist(np.mean(list(probs_f.values()), axis=0))

        fmt = "%02d" if spec.max_val > 9 else "%d"
        model_top1 = {
            m: "-".join(fmt % (int(x) + spec.min_val) for x in np.argmax(pm, axis=-1))
            for m, pm in probs_f.items()
        }
        forecasts.append({
            "date": str(dt.date()),
            "slot": slot_label[sl],
            "model_top1": model_top1,
            "ensemble_top3": _top_combos(probs_f["Ensemble_ML_TS"], spec, top_n=3),
        })

    fmt = "%02d" if spec.max_val > 9 else "%d"
    last_row = df.iloc[-1]
    last_combo = "-".join(fmt % int(last_row[f"d{i}"]) for i in range(1, K + 1))

    return {
        "code": code,
        "name": spec.name,
        "date_range": [str(df["draw_date"].min().date()), str(df["draw_date"].max().date())],
        "last_draw": {"date": str(last_row["draw_date"].date()), "time": last_row["draw_time"], "combo": last_combo},
        "audit": audit,
        "metrics": metrics,
        "forecasts": forecasts,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    games = load_all_digit_games(root / "data")

    # Future draw schedules relative to Sun Dec 27, 2026
    future_map = {
        "6d": [(pd.Timestamp("2026-12-29"), 2)],  # Tue 9PM (6D draws Tue/Thu/Sat)
        "4d": [(pd.Timestamp("2026-12-28"), 2)],  # Mon 9PM (4D draws Mon/Wed/Fri)
        "3d": [
            (pd.Timestamp("2026-12-27"), 0),
            (pd.Timestamp("2026-12-27"), 1),
            (pd.Timestamp("2026-12-27"), 2),
            (pd.Timestamp("2026-12-28"), 0),
            (pd.Timestamp("2026-12-28"), 1),
            (pd.Timestamp("2026-12-28"), 2),
        ],
        "2d": [
            (pd.Timestamp("2026-12-27"), 0),
            (pd.Timestamp("2026-12-27"), 1),
            (pd.Timestamp("2026-12-27"), 2),
            (pd.Timestamp("2026-12-28"), 0),
            (pd.Timestamp("2026-12-28"), 1),
            (pd.Timestamp("2026-12-28"), 2),
        ],
    }

    all_digit_res: Dict[str, Any] = {}
    for code in ["6d", "4d", "3d", "2d"]:
        df = games[code]
        spec = DIGIT_GAMES[code]
        print(
            f"\n=== {spec.name} | {len(df)} draws ({df['draw_date'].min().date()} -> {df['draw_date'].max().date()}) "
            f"| overlap={df.attrs['overlap']} mismatches={df.attrs['mismatches']} ==="
        )
        res = run_digit_experiment(code, df, future_map[code], test_draws=120, retrain_every=40)
        all_digit_res[code] = res
        a = res["audit"]
        print(f"  Audit: Chi2 p={a['chi2_pvalue']:.3f} | LB(1) p={a['lb_sum_lag1_p']:.3f} | LB(10) p={a['lb_sum_lag10_p']:.3f}")
        print(f"  {'Model':16s} | {'PosAcc%':>7s} (Exp)  | {'LL Skill':>9s} | {'Exact':>5s} | {'Rambol':>6s} | {'Last2':>5s}")
        for m, mt in res["metrics"].items():
            print(
                f"  {m:16s} | {mt['pos_accuracy_pct']:6.2f}% ({mt['expected_pos_acc_pct']:.2f}%) | "
                f"{mt['ll_skill_pct']:+8.3f}% | {mt['exact_straight_hits']:5d} | {mt['rambolito_hits']:6d} | {mt['last2_exact_hits']:5d}"
            )
        print("  Upcoming Forecasts:")
        for fc in res["forecasts"]:
            top3 = ", ".join(f"{c['combo']}" for c in fc["ensemble_top3"])
            print(f"    {fc['date']} {fc['slot']:7s} -> Ensemble Top-3: [{top3}] | HistGBDT={fc['model_top1']['HistGBDT_ML']} | EWMA={fc['model_top1']['EWMA_TS']}")

    out_path = root / "outputs" / "digit_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(all_digit_res, f, indent=2)
    print(f"\nSaved digit results to {out_path}")


if __name__ == "__main__":
    main()
