# JOURNAL

<!--
This file is the durable index of every experiment in this workspace.
Three sections, in order: Status, History, Backlog. Don't add new
top-level sections; they break the contract that lets future sessions
read this file in two seconds.

Owner: `iterate-ml-experiment` skill. Pair each `journal/NN_short_name.md`
with `experiments/NN_short_name.py` (identical stems).
-->

## Status

- **Project / dataset:** Stallion & Co. Beeristan — Agency × SKU × Month beer volume (Jan 2013 – Dec 2017, 7 external feature files)
- **Goal:** Minimize RMSE on held-out months for monthly Agency-SKU volume forecasting; primary deliverable: January 2018 forecasts.
- **Last experiment:** `01_baseline` — approved
- **Last result:** n/a — not yet run

<!--
Workspace decisions: persistent picks for the config gates that fire in
bootstrap (see `iterate-ml-experiment` § 0). Each row is immutable
unless the user explicitly pivots.
-->

- **Workspace decisions** (immutable unless the user pivots):
  - tabular library: pandas — recorded: 2026-05-21
  - env manager: pixi — recorded: 2026-05-21
  - env scope (feature/group/env): default — recorded: 2026-05-21
  - package name (`src/<pkg>/`): stallion_forecasting — recorded: 2026-05-21
  - CV splitter family: TimeSeriesSplit — recorded: 2026-05-21

## History

<!--
One row per experiment, in chronological order. Newest at the bottom.
Status values: planned | approved | running | done | abandoned.
-->

| Stem | Intent (one line) | Status | Headline result | Design note |
|---|---|---|---|---|
| `01_baseline` | XGBoost with lag/rolling/temporal features, TimeSeriesSplit(5) | approved | n/a | [design note](01_baseline.md) |

## Backlog

<!--
Indexed table of ideas not yet committed to a `journal/NN_*.md` file.
-->

| # | Item | Source |
|---|---|---|
| B1 | Add agency-SKU encoding as embeddings or target-encoded features | user |
| B2 | Try LightGBM or CatBoost for comparison | user |
| B3 | Investigate SKU recommendation for Agency06 & Agency14 (second task) | user |
| B4 | Add Fourier seasonality features (sin/cos of month) | user |
| B5 | Tune XGBoost hyperparameters with Optuna | user |
