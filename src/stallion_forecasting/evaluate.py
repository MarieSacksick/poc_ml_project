"""Cross-validation strategy for the Stallion forecasting project."""

from sklearn.model_selection import TimeSeriesSplit

# TimeSeriesSplit respects temporal ordering: each fold's test window
# is strictly after its train window.  n_splits=5 gives us 5 expanding
# windows over the 2013-2017 data (~1 year per fold at 60 months total).
splitter = TimeSeriesSplit(n_splits=5)