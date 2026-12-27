"""Generate visual diagnostics and backtest comparison charts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.style.use("seaborn-v0_8-whitegrid")


def plot_backtest_comparison(results: dict, out_dir: Path) -> Path:
    games = ["6-58", "6-55", "6-49", "6-45", "6-42"]
    models = [
        "EWMA_TimeSeries",
        "ARIMA_OrderStats",
        "GapHazard_TS",
        "LogReg_ML",
        "HistGBDT_ML",
        "MLP_NeuralNet",
        "Ensemble_ML_TS",
    ]
    short_labels = ["EWMA", "ARIMA", "GapHaz", "LogReg", "GBDT", "MLP", "Ensemble"]
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2", "#2b2d42"]

    fig, axes = plt.subplots(2, 1, figsize=(13, 9), dpi=150)

    # Panel A: Walk-forward Mean Hits minus Theoretical Random Baseline
    ax = axes[0]
    x = np.arange(len(games))
    width = 0.11
    for i, m in enumerate(models):
        diffs = [
            results[g]["metrics"][m]["mean_hits"] - results[g]["metrics"][m]["expected_random_hits"]
            for g in games
        ]
        ax.bar(x + (i - 3) * width, diffs, width=width, label=short_labels[i], color=colors[i], alpha=0.9)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2, label="Random Baseline (0.0)")
    ax.set_xticks(x)
    ax.set_xticklabels([results[g]["name"] for g in games], fontsize=10, fontweight="bold")
    ax.set_ylabel("Mean Hits − Random Expectation\n(Last 100 Draws)")
    ax.set_title("PCSO Lotto Walk-Forward Backtest: Top-6 Hit Edge vs. Random Chance", fontsize=12, fontweight="bold")
    ax.legend(ncol=4, loc="upper right", fontsize=8.5)

    # Panel B: Log-Loss Skill Score (%) vs Uniform Baseline
    ax2 = axes[1]
    for i, m in enumerate(models):
        skills = [results[g]["metrics"][m]["log_loss_skill_pct"] for g in games]
        ax2.bar(x + (i - 3) * width, skills, width=width, label=short_labels[i], color=colors[i], alpha=0.9)
    ax2.axhline(0.0, color="black", linestyle="--", linewidth=1.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([results[g]["name"] for g in games], fontsize=10, fontweight="bold")
    ax2.set_ylabel("Log-Loss Skill Score (%)\n(>0 beats uniform; <0 overfits noise)")
    ax2.set_title("Out-of-Sample Probabilistic Calibration (Log-Loss Skill vs. Uniform)", fontsize=12, fontweight="bold")

    plt.tight_layout()
    out_path = out_dir / "backtest_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_randomness_and_frequencies(results: dict, out_dir: Path) -> Path:
    games = ["6-58", "6-55", "6-49", "6-45", "6-42"]
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), dpi=150)
    axes_flat = axes.ravel()

    for idx, g in enumerate(games):
        ax = axes_flat[idx]
        aud = results[g]["audit"]
        counts = np.asarray(aud["counts"])
        balls = np.arange(1, len(counts) + 1)
        exp = aud["expected_freq"]
        # Approximate +/- 2 sigma band
        p = 6.0 / len(counts)
        sd = np.sqrt(aud["n_draws"] * p * (1.0 - p))

        ax.bar(balls, counts, color="#4c78a8", alpha=0.8, width=0.8)
        ax.axhline(exp, color="#e45756", linestyle="-", linewidth=1.4, label=f"Expected ({exp:.1f})")
        ax.axhspan(exp - 2 * sd, exp + 2 * sd, color="#e45756", alpha=0.12, label="±2σ random band")
        ax.set_title(
            f"{results[g]['name']} (n={aud['n_draws']}) | χ² p={aud['chi2_pvalue']:.3f}, LB(10) p={aud['lb_sum_lag10_p']:.3f}",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.set_xlabel("Ball Number")
        ax.set_ylabel("Draws Hit")
        if idx == 0:
            ax.legend(fontsize=8, loc="upper right")

    # 6th subplot: Summary of statistical p-values across all 5 games
    ax_p = axes_flat[5]
    tests = ["χ² Uniformity", "Ljung-Box (Lag 10)", "Runs Test", "Top Pair (Bonf.)"]
    x = np.arange(len(games))
    w = 0.19
    p_cols = [
        [results[g]["audit"]["chi2_pvalue"] for g in games],
        [results[g]["audit"]["lb_sum_lag10_p"] for g in games],
        [results[g]["audit"]["runs_pvalue"] for g in games],
        [results[g]["audit"]["top_pair_bonf_p"] for g in games],
    ]
    t_colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"]
    for i, (tname, vals) in enumerate(zip(tests, p_cols)):
        ax_p.bar(x + (i - 1.5) * w, vals, width=w, label=tname, color=t_colors[i], alpha=0.9)
    ax_p.axhline(0.05, color="red", linestyle="--", linewidth=1.2, label="α = 0.05 threshold")
    ax_p.set_xticks(x)
    ax_p.set_xticklabels(games, fontweight="bold")
    ax_p.set_ylim(0, 1.08)
    ax_p.set_ylabel("p-value")
    ax_p.set_title("Randomness Hypothesis Tests (p > 0.05 = consistent with random)", fontsize=9.5, fontweight="bold")
    ax_p.legend(fontsize=7.5, ncol=2, loc="upper right")

    plt.tight_layout()
    out_path = out_dir / "randomness_and_frequencies.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_arima_sum_658(results: dict, data_dir: Path, out_dir: Path) -> Path:
    df = pd.read_csv(data_dir / "merged" / "6-58_merged.csv", parse_dates=["draw_date"])
    diag = results["6-58"]["arima_sum_diag"]
    tail = df.iloc[-80:].copy()
    fitted_tail = np.asarray(diag["fitted"])[-80:]
    fc_mean = np.asarray(diag["forecast_mean"])
    ci_low = np.asarray(diag["ci_low"])
    ci_high = np.asarray(diag["ci_high"])

    fig, ax = plt.subplots(figsize=(12, 4.8), dpi=150)
    idx_hist = np.arange(len(tail))
    idx_fc = np.arange(len(tail), len(tail) + len(fc_mean))

    ax.plot(idx_hist, tail["sum"].to_numpy(), color="#4c78a8", linewidth=1.3, alpha=0.85, label="Actual 6/58 Draw Sum")
    ax.plot(idx_hist, fitted_tail, color="#f58518", linewidth=1.6, label="ARIMA(1,0,1) In-Sample Fit")
    ax.axhline(6 * 59 / 2, color="gray", linestyle=":", linewidth=1.2, label="Theoretical Mean (177.0)")
    ax.plot(idx_fc, fc_mean, color="#e45756", marker="o", linewidth=2.0, label="5-Draw ARIMA Forecast")
    ax.fill_between(idx_fc, ci_low, ci_high, color="#e45756", alpha=0.18, label="95% Confidence Band")

    ax.set_title("Ultra Lotto 6/58 Draw Sum — ARIMA(1,0,1) Fit & Forecast (Reverts Immediately to Mean)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Recent Draws (Chronological Index)")
    ax.set_ylabel("Sum of 6 Winning Numbers")
    ax.legend(loc="upper left", fontsize=8.5, ncol=2)

    plt.tight_layout()
    out_path = out_dir / "arima_sum_658.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "outputs"
    with (out_dir / "experiment_results.json").open("r", encoding="utf-8") as f:
        results = json.load(f)

    p1 = plot_backtest_comparison(results, out_dir)
    p2 = plot_randomness_and_frequencies(results, out_dir)
    p3 = plot_arima_sum_658(results, root / "data", out_dir)
    print("Generated charts:")
    for p in (p1, p2, p3):
        print(" ", p)


if __name__ == "__main__":
    main()
