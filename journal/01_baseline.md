# 01 — Baseline: XGBoost Demand Forecasting

## Question / hypothesis

Can an XGBoost regressor with lag, rolling, and temporal features beat a
naïve last-year same-month predictor on the Agency-SKU monthly beer volume
forecasting task?

## Motivation

This is the first experiment in the workspace — the baseline is forced by the
workspace defaults (no strategy dispatch). The dataset spans 5 years
(Jan 2013 – Dec 2017) across multiple agencies and SKUs with rich external
signals (weather, promotions, industry trends, events). XGBoost with
hand-crafted lag features is the standard strong baseline for tabular time
series with external regressors.

## Method

**Data (`src/stallion_forecasting/data.py`):**
- Load all 7 CSV files; merge on `agency`, `sku`, `date`.
- Add temporal features: `year`, `month`, `quarter`.
- Add lag features: `volume_lag_{1,2,3,6,12}` within each Agency-SKU group.
- Add rolling features: 3-month and 6-month rolling mean/std (shifted by 1 to
  avoid leakage).

**Pipeline (`src/stallion_forecasting/pipeline.py`):**
- `XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6,
  subsample=0.8, colsample_bytree=0.8, tree_method="hist")`.
- Wrapped in a skrub DataOps graph for clean train/test replay.

**Evaluation (`src/stallion_forecasting/evaluate.py`):**
- `TimeSeriesSplit(n_splits=5)` — each fold's test window is strictly after
  its train window, respecting temporal ordering.
- Primary metric: RMSE (skore default for regression).

## Risks / things that could invalidate the result

- **Leakage via lags:** lag features are computed across the full dataframe
  before splitting; `TimeSeriesSplit` will ensure test months never appear in
  training, but future-month lags must not be computed using test-set volume.
  The current implementation shifts by 1 within group before cross-validation
  which is safe for expanding-window CV.
- **Wide CSV format:** the raw files may be in wide (month-as-columns) format;
  the loader attempts to handle both wide and long formats, but may need
  adjustment for the actual files.
- **Missing data:** merging 7 data sources will introduce NaN for some
  combinations; XGBoost handles this natively but the extent of missingness
  should be inspected.
- **Sample imbalance across agency-SKU:** some combinations have fewer than
  12 months of data, making lag-12 unreliable for them.

## Status

- **State:** approved
- **Approved:** 2026-05-21
- **Headline result:** —
- **Implication for next iteration:** —