# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Beer demand forecasting for Stallion & Co. — predicts monthly volume (hectoliters) at Agency × SKU × Month granularity. Target: forecast January 2018 demand, evaluated by RMSE against a naive last-year-same-month baseline.

## Environment & Commands

This project uses [pixi](https://pixi.sh) (conda-forge based) for environment management.

```bash
pixi install                  # Install all dependencies
pixi run baseline             # Run: python experiments/01_baseline.py
pixi run lint                 # ruff check src/ experiments/
pixi run format               # ruff format src/ experiments/
pixi run skore launch reports/ # Launch skore UI to inspect experiment results
```

There is no test suite — model quality is evaluated via cross-validation metrics tracked in skore.

## Data Setup

Place the 7 raw CSV files under `data/raw/` (gitignored):
- `historical_volume.csv`, `price_sales_promotion.csv`, `weather.csv`
- `industry_volume.csv`, `industry_soda_sales.csv`, `event_calendar.csv`, `demographics.csv`

## Architecture

**`src/stallion_forecasting/`** is the main package with three modules:

- **`data.py`** — one loader per CSV source, plus feature engineering helpers (`add_temporal_features`, `add_lag_features` at [1,2,3,6,12] months, `add_rolling_features` with shift-1 to prevent leakage). `build_features()` orchestrates all loading/merging; `get_train_test()` returns `(X_train, y_train, X_pred)`.

- **`pipeline.py`** — `build_learner(use_xgboost=True)` wraps XGBRegressor (or HistGradientBoostingRegressor) in a **skrub DataOps graph** using skrub variables (`X_var`, `y_var`) and `.skb.apply()` / `.skb.make_learner()`.

- **`evaluate.py`** — exports a `TimeSeriesSplit(n_splits=5)` instance for strictly-ordered temporal CV.

**`experiments/`** — standalone scripts (not importable modules). Each experiment uses `skore.Project` to persist results and `skore.evaluate()` for CV metrics. Results go to `reports/` (gitignored).

**`journal/`** — journal de bord du projet. `JOURNAL.md` est le log principal : table d'historique (stem, intent, status, headline result, lien design note) et backlog. Chaque expérience a aussi son propre `<stem>.md` (ex : `01_baseline.md`) documentant l'hypothèse, la méthode, les risques et le résultat final.

**Convention journal :** après chaque étape significative, mettre à jour ces fichiers sans attendre :
- `journal/JOURNAL.md` : statut et headline result dans la table History
- `journal/<stem>.md` : champs Status, Headline result, Implication for next iteration

Lors de l'ajout d'une nouvelle expérience, créer le fichier journal correspondant et mettre à jour la table dans `JOURNAL.md`.

## Known Risks (documented in plan/01_baseline.md)

- **Lag leakage:** lag features are computed before CV splitting; the shift-1 approach is safe for expanding-window CV but must be preserved.
- **CSV format:** raw files may be wide (month-as-columns) or long; `load_historical_volume()` handles both but may need adjustment for actual files.
- **Missing data after merging 7 sources:** XGBoost handles NaN natively, but missingness extent should be inspected.
- **Short agency-SKU series:** some combinations have fewer than 12 months, making `volume_lag_12` unreliable for them.

## Code Style

- Ruff enforces E/W/F/I/B/UP/D rules, line length 88, Python 3.11+
- Docstrings follow NumPy convention
- `experiments/**` files are exempt from module/function docstring rules (D100, D103, D104)
