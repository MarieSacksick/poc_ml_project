# %% [markdown]
# # 01 — Baseline: XGBoost demand forecasting
#
# **Goal:** establish a first RMSE baseline for monthly Agency-SKU beer
# volume forecasting using XGBoost with lag/rolling/temporal features.
#
# **Model:** XGBRegressor (tree_method="hist")
# **CV:** TimeSeriesSplit(n_splits=5) — respects temporal ordering

# %%
from pathlib import Path

import pandas as pd
import skore

from stallion_forecasting.data import get_train_test
from stallion_forecasting.evaluate import splitter
from stallion_forecasting.pipeline import build_learner

# %%
# Open (or create) the skore Project — all experiments share the same store
project = skore.Project("stallion-forecasting", workspace="reports", mode="local")

# %% [markdown]
# ## Load data

# %%
print("Loading and engineering features …")
X_train, y_train, X_pred = get_train_test()
print(f"Training set: {X_train.shape[0]:,} rows × {X_train.shape[1]} features")
print(f"Target — volume stats:\n{y_train.describe()}")

# %% [markdown]
# ## Build the learner

# %%
learner = build_learner(use_xgboost=True)
print(learner)

# %% [markdown]
# ## Cross-validate with skore

# %%
print("Running cross-validation …")
report = skore.evaluate(
    learner,
    data={"X": X_train, "y": y_train},
    splitter=splitter,
)

# %% [markdown]
# ## Inspect the report

# %%
# Print a summary of the cross-validation metrics
print(report)

# %% [markdown]
# ## Persist the report

# %%
project.put("01_baseline", report)
print("Report saved to skore Project under key '01_baseline'.")

# %% [markdown]
# ## Generate January 2018 forecasts

# %%
print("Fitting final model on all training data …")

from xgboost import XGBRegressor
from sklearn.pipeline import make_pipeline

# Fit a fresh XGBRegressor on the full training set for submission
final_model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    tree_method="hist",
)
final_model.fit(X_train, y_train)

jan_2018_preds = final_model.predict(X_pred)
print(f"January 2018 forecasts — {len(jan_2018_preds)} Agency-SKU combinations")
print(f"Predicted volume range: {jan_2018_preds.min():.1f} – {jan_2018_preds.max():.1f} hl")

# %% [markdown]
# ## Save submission file

# %%
submission = X_pred.copy()
submission["volume_forecast"] = jan_2018_preds
submission_path = Path("data") / "volume_forecast.csv"
submission_path.parent.mkdir(parents=True, exist_ok=True)
submission.to_csv(submission_path, index=False)
print(f"Submission saved to {submission_path}")