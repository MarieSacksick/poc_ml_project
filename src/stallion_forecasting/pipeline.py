"""Pipeline declaration for the Stallion beer demand forecasting model."""

import skrub
from sklearn.ensemble import HistGradientBoostingRegressor

from stallion_forecasting.data import build_features, get_train_test


def build_learner(use_xgboost: bool = False):
    """Build and return the unfitted skrub learner.

    The learner wraps a regression estimator in a skrub DataOps graph.
    By default uses ``HistGradientBoostingRegressor`` (no extra install
    required). Set ``use_xgboost=True`` to swap in XGBRegressor.

    Parameters
    ----------
    use_xgboost : bool, default False
        If True, use ``xgboost.XGBRegressor``; otherwise use
        ``HistGradientBoostingRegressor``.

    Returns
    -------
    skrub.SkrubLearner
        Unfitted learner ready for ``skore.evaluate`` or ``.fit()``.
    """
    if use_xgboost:
        from xgboost import XGBRegressor

        estimator = XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        )
    else:
        estimator = HistGradientBoostingRegressor(
            max_iter=500,
            learning_rate=0.05,
            max_depth=6,
            random_state=42,
        )

    # --- DataOps graph ---
    X_var = skrub.var("X")
    y_var = skrub.var("y")

    X_marked = X_var.skb.mark_as_X()
    y_marked = y_var.skb.mark_as_y()

    predictions = X_marked.skb.apply(estimator, y=y_marked)
    learner = predictions.skb.make_learner()
    return learner