# PCSO Lotto ML & Time-Series Forecasting Experiment

End-to-end statistical randomness audit, walk-forward time-series + ML benchmarking, and next-draw number generation across all five major PCSO 6-ball jackpot games (**6/58, 6/55, 6/49, 6/45, 6/42**) using nearly 5 years of historical draws (Jan 2022 – Dec 25, 2026).

## Project Structure

- `data/` — Raw downloaded PCSO datasets (`verified-pcso-draw-results-snapshot.csv`, `6-*.json`) and validated merged histories in `data/merged/`.
- `src/data_loader.py` — Merges, cross-validates, and deduplicates historical draws across sources.
- `src/randomness_audit.py` — Chi-squared (FPC-adjusted), Ljung-Box autocorrelation, Wald-Wolfowitz runs, and Bonferroni-corrected pair co-occurrence tests.
- `src/models.py` — Strictly causal panel feature engineering (`19` lag/rolling/EWMA/gap/Markov/calendar features) plus Time-Series (`EWMA`, `ARIMA(1,0,1)`, `GapHazard`) and ML (`LogisticRegression`, `HistGradientBoostingClassifier`, `MLPClassifier`) models.
- `src/backtest.py` — Expanding-window walk-forward out-of-sample evaluation on the last 100 draws per game + full-history next-draw forecasts.
- `src/visualize.py` — Generates matplotlib diagnostics in `outputs/`.

## Re-running

```bash
.venv/bin/python src/data_loader.py
.venv/bin/python src/backtest.py
.venv/bin/python src/visualize.py
```
