# Stallion & Co. — Beer Demand Forecasting

## Project Overview

Stallion & Co. operates in Beeristan, a high-potential market accounting for
~10% of global beer sales. Demand is currently estimated manually by sales
executives. This project builds a **data-driven demand forecasting model** that
predicts beer volume (in hectoliters) at the **Agency × SKU × Month** level.

The immediate goal is to forecast demand for **January 2018** across all
Agency-SKU combinations.

## Dataset Description

All data is provided at Agency-SKU-Month granularity unless otherwise noted.
Place raw files under `data/raw/`.

| File | Description |
|---|---|
| `historical_volume.csv` | Monthly sales volume (hectoliters) per Agency-SKU, Jan 2013 – Dec 2017 |
| `price_sales_promotion.csv` | Price, sales value and promotion spend ($/hectoliter) per Agency-SKU-Month |
| `weather.csv` | Average maximum temperature (°C) per Agency-Month |
| `industry_volume.csv` | Industry-level beer volume (hectoliters) per Month |
| `industry_soda_sales.csv` | Industry-level soda sales (hectoliters) per Month |
| `event_calendar.csv` | Sports, carnivals and other events per Month |
| `demographics.csv` | Yearly household income ($) per Agency |

**Target:** `volume` (hectoliters) — monthly beer sales per Agency-SKU.

**Prediction horizon:** January 2018.

## Success Criteria

Primary metric: **Root Mean Squared Error (RMSE)** on held-out months.

A valid baseline beats a naïve last-year same-month predictor.

## Project Structure

```
stallion-forecasting/
├── data/
│   └── raw/                    # drop CSV files here
├── src/stallion_forecasting/
│   ├── data.py                 # data loading & feature engineering
│   ├── pipeline.py             # skrub DataOps learner declaration
│   └── evaluate.py             # CV splitter config
├── experiments/
│   └── 01_baseline.py          # first baseline experiment
├── plan/
│   ├── PLAN.md
│   └── 01_baseline.md
├── reports/                    # skore Project store (auto-created)
├── pixi.toml
└── ruff.toml
```

## Getting Started

```bash
# 1. Install dependencies
pixi install

# 2. Place raw CSV files under data/raw/

# 3. Run the baseline experiment
pixi run python experiments/01_baseline.py

# 4. Open the skore UI to inspect results
pixi run skore launch reports/
```

## Modeling Approach

The baseline uses **XGBoost regression** wrapped via scikit-learn's
`HistGradientBoostingRegressor` as a sanity-check first, then swaps in
`XGBRegressor` from the `xgboost` package. Feature engineering includes:

- **Lag features** — volume at lags 1, 2, 3, 6, 12 months
- **Rolling statistics** — 3-month and 6-month rolling mean/std
- **Temporal features** — month, quarter, year extracted from date
- **External features** — temperature, promotions, industry volume, events

Cross-validation uses `TimeSeriesSplit` to respect temporal ordering.