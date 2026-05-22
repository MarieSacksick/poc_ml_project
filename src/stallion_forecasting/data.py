"""Data loading and feature engineering for the Stallion forecasting project."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw"


def load_historical_volume(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load and parse the historical volume CSV.

    Parameters
    ----------
    data_dir : Path, default DATA_DIR
        Directory containing the raw CSV files.

    Returns
    -------
    pd.DataFrame
        Long-format dataframe with columns:
        ``agency``, ``sku``, ``date`` (period start), ``volume``.
    """
    df = pd.read_csv(data_dir / "historical_volume.csv")
    # Melt wide monthly columns into long format if needed
    # Detect whether it is already long or wide
    if "volume" in df.columns:
        # Already long
        df["date"] = pd.to_datetime(df["date"])
        return df
    # Assume wide: first two columns are agency/sku identifiers,
    # remaining columns are month labels like "Jan-13"
    id_cols = df.columns[:2].tolist()
    month_cols = df.columns[2:].tolist()
    df = df.melt(id_vars=id_cols, value_vars=month_cols, var_name="month_str", value_name="volume")
    df.columns = ["agency", "sku", "month_str", "volume"]
    df["date"] = pd.to_datetime(df["month_str"], format="%b-%y")
    df = df.drop(columns=["month_str"])
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    return df.sort_values(["agency", "sku", "date"]).reset_index(drop=True)


def load_price_sales_promotion(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load price, sales and promotion data.

    Parameters
    ----------
    data_dir : Path, default DATA_DIR
        Directory containing the raw CSV files.

    Returns
    -------
    pd.DataFrame
        Columns: ``agency``, ``sku``, ``date``, ``price``,
        ``sales``, ``promotions``.
    """
    df = pd.read_csv(data_dir / "price_sales_promotion.csv")
    id_cols = [c for c in df.columns if c.lower() in ("agency", "sku")]
    # Try to detect date column
    date_col = next((c for c in df.columns if "date" in c.lower()), None)
    if date_col:
        df["date"] = pd.to_datetime(df[date_col])
        if date_col != "date":
            df = df.drop(columns=[date_col])
    else:
        # Wide format — melt like volume
        id_cols_psp = df.columns[:2].tolist()
        month_cols = df.columns[2:].tolist()
        # May have price / sales / promo stacked in blocks — best effort
        df_melted = df.melt(
            id_vars=id_cols_psp, value_vars=month_cols, var_name="month_str", value_name="value"
        )
        df_melted["date"] = pd.to_datetime(df_melted["month_str"].str.split("_").str[-1], format="%b-%y", errors="coerce")
        df = df_melted.dropna(subset=["date"])
    # Standardise column names to lower-case
    df.columns = [c.lower().strip() for c in df.columns]
    return df.reset_index(drop=True)


def load_weather(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load average maximum temperature per Agency-Month.

    Parameters
    ----------
    data_dir : Path, default DATA_DIR
        Directory containing the raw CSV files.

    Returns
    -------
    pd.DataFrame
        Columns: ``agency``, ``date``, ``avg_max_temp``.
    """
    df = pd.read_csv(data_dir / "weather.csv")
    df.columns = [c.lower().strip() for c in df.columns]
    if "date" not in df.columns:
        # Wide format
        id_cols = df.columns[:1].tolist()
        month_cols = df.columns[1:].tolist()
        df = df.melt(id_vars=id_cols, value_vars=month_cols, var_name="month_str", value_name="avg_max_temp")
        df["date"] = pd.to_datetime(df["month_str"], format="%b-%y", errors="coerce")
        df = df.drop(columns=["month_str"])
    else:
        df["date"] = pd.to_datetime(df["date"])
    return df.dropna(subset=["date"]).reset_index(drop=True)


def load_industry_volume(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load industry-level beer volume.

    Parameters
    ----------
    data_dir : Path, default DATA_DIR
        Directory containing the raw CSV files.

    Returns
    -------
    pd.DataFrame
        Columns: ``date``, ``industry_volume``.
    """
    df = pd.read_csv(data_dir / "industry_volume.csv")
    df.columns = [c.lower().strip() for c in df.columns]
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    else:
        # Transpose / wide — best effort
        month_cols = df.columns[1:]
        vals = df[month_cols].values.flatten()
        dates = pd.to_datetime(list(month_cols), format="%b-%y", errors="coerce")
        df = pd.DataFrame({"date": dates, "industry_volume": vals})
    return df.dropna(subset=["date"]).reset_index(drop=True)


def load_industry_soda_sales(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load industry-level soda sales.

    Parameters
    ----------
    data_dir : Path, default DATA_DIR
        Directory containing the raw CSV files.

    Returns
    -------
    pd.DataFrame
        Columns: ``date``, ``industry_soda_sales``.
    """
    df = pd.read_csv(data_dir / "industry_soda_sales.csv")
    df.columns = [c.lower().strip() for c in df.columns]
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    else:
        month_cols = df.columns[1:]
        vals = df[month_cols].values.flatten()
        dates = pd.to_datetime(list(month_cols), format="%b-%y", errors="coerce")
        df = pd.DataFrame({"date": dates, "industry_soda_sales": vals})
    return df.dropna(subset=["date"]).reset_index(drop=True)


def load_event_calendar(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load event calendar data.

    Parameters
    ----------
    data_dir : Path, default DATA_DIR
        Directory containing the raw CSV files.

    Returns
    -------
    pd.DataFrame
        Columns: ``date`` plus event indicator columns.
    """
    df = pd.read_csv(data_dir / "event_calendar.csv")
    df.columns = [c.lower().strip().replace(" ", "_") for c in df.columns]
    date_col = next((c for c in df.columns if "date" in c or "month" in c or "year" in c), df.columns[0])
    df["date"] = pd.to_datetime(df[date_col], errors="coerce")
    if date_col != "date":
        df = df.drop(columns=[date_col])
    return df.dropna(subset=["date"]).reset_index(drop=True)


def load_demographics(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load agency-level demographic data.

    Parameters
    ----------
    data_dir : Path, default DATA_DIR
        Directory containing the raw CSV files.

    Returns
    -------
    pd.DataFrame
        Columns: ``agency``, ``yearly_income``.
    """
    df = pd.read_csv(data_dir / "demographics.csv")
    df.columns = [c.lower().strip().replace(" ", "_") for c in df.columns]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Feature engineering helpers (stateless — safe to use with apply_func)
# ---------------------------------------------------------------------------


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add year, month, quarter columns derived from the date column.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing a ``date`` column.

    Returns
    -------
    pd.DataFrame
        Same dataframe with extra columns:
        ``year``, ``month``, ``quarter``.
    """
    df = df.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    return df


def add_lag_features(df: pd.DataFrame, lags: list[int] | None = None) -> pd.DataFrame:
    """Add lag features for volume within each Agency-SKU group.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe sorted by ``agency``, ``sku``, ``date``.
        Must contain a ``volume`` column.
    lags : list of int or None, default None
        Lag periods (in months) to compute.  Defaults to
        ``[1, 2, 3, 6, 12]``.

    Returns
    -------
    pd.DataFrame
        Input with extra ``volume_lag_{k}`` columns.
    """
    if lags is None:
        lags = [1, 2, 3, 6, 12]
    df = df.copy()
    for lag in lags:
        df[f"volume_lag_{lag}"] = df.groupby(["agency", "sku"])["volume"].shift(lag)
    return df


def add_rolling_features(
    df: pd.DataFrame,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """Add rolling mean and std features for volume.

    Computed within each Agency-SKU group; the window is shifted by 1 to
    avoid leaking the current month's value.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe sorted by ``agency``, ``sku``, ``date``.
        Must contain a ``volume`` column.
    windows : list of int or None, default None
        Rolling window sizes (months).  Defaults to ``[3, 6]``.

    Returns
    -------
    pd.DataFrame
        Input with extra ``volume_roll_mean_{w}`` and
        ``volume_roll_std_{w}`` columns.
    """
    if windows is None:
        windows = [3, 6]
    df = df.copy()
    for w in windows:
        rolled = df.groupby(["agency", "sku"])["volume"].transform(
            lambda s, _w=w: s.shift(1).rolling(_w, min_periods=1).mean()
        )
        df[f"volume_roll_mean_{w}"] = rolled
        rolled_std = df.groupby(["agency", "sku"])["volume"].transform(
            lambda s, _w=w: s.shift(1).rolling(_w, min_periods=1).std()
        )
        df[f"volume_roll_std_{w}"] = rolled_std
    return df


def build_features(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Build the full modelling dataframe by joining all data sources.

    Loads all raw files, merges them on ``agency``/``sku``/``date``,
    and adds temporal, lag, and rolling features.

    Parameters
    ----------
    data_dir : Path, default DATA_DIR
        Directory containing the raw CSV files.

    Returns
    -------
    pd.DataFrame
        Wide dataframe ready for modelling; includes a ``volume`` target
        column.  Rows with ``volume = NaN`` (e.g. due to lags) are
        retained so future months can be predicted.
    """
    vol = load_historical_volume(data_dir)
    psp = load_price_sales_promotion(data_dir)
    weather = load_weather(data_dir)
    ind_vol = load_industry_volume(data_dir)
    ind_soda = load_industry_soda_sales(data_dir)
    events = load_event_calendar(data_dir)
    demo = load_demographics(data_dir)

    df = vol.copy()

    # --- price / sales / promotion ---
    psp_cols = [c for c in psp.columns if c not in ("agency", "sku", "date")]
    merge_keys_psp = [k for k in ["agency", "sku", "date"] if k in psp.columns]
    if merge_keys_psp:
        df = df.merge(psp[merge_keys_psp + psp_cols], on=merge_keys_psp, how="left")

    # --- weather (agency × month) ---
    weather_cols = [c for c in weather.columns if c not in ("agency", "date")]
    merge_keys_w = [k for k in ["agency", "date"] if k in weather.columns]
    if merge_keys_w:
        df = df.merge(weather[merge_keys_w + weather_cols], on=merge_keys_w, how="left")

    # --- industry volume (month only) ---
    if "date" in ind_vol.columns:
        df = df.merge(ind_vol, on="date", how="left")

    # --- industry soda sales (month only) ---
    if "date" in ind_soda.columns:
        df = df.merge(ind_soda, on="date", how="left")

    # --- events (month level) ---
    event_cols = [c for c in events.columns if c != "date"]
    if event_cols:
        df = df.merge(events[["date"] + event_cols], on="date", how="left")

    # --- demographics (agency level) ---
    demo_cols = [c for c in demo.columns if c != "agency"]
    if "agency" in demo.columns and demo_cols:
        df = df.merge(demo[["agency"] + demo_cols], on="agency", how="left")

    # --- feature engineering ---
    df = df.sort_values(["agency", "sku", "date"]).reset_index(drop=True)
    df = add_temporal_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)

    return df


def get_train_test(
    data_dir: Path = DATA_DIR,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Build train X/y and a January-2018 prediction frame.

    Parameters
    ----------
    data_dir : Path, default DATA_DIR
        Directory containing the raw CSV files.

    Returns
    -------
    X_train : pd.DataFrame
        Feature matrix for training (rows where volume is known).
    y_train : pd.Series
        Target volume series aligned with X_train.
    X_pred : pd.DataFrame
        Feature matrix for January 2018 prediction rows (volume = NaN
        or rows explicitly added for Jan-2018).
    """
    df = build_features(data_dir)

    target_col = "volume"
    drop_cols = [target_col, "date", "agency", "sku"]

    # Rows with a known volume → training
    train_mask = df[target_col].notna()
    X_train = df.loc[train_mask].drop(columns=drop_cols, errors="ignore")
    y_train = df.loc[train_mask, target_col]

    # January 2018 rows (may be explicit or inferred from max date + 1)
    jan_2018 = pd.Timestamp("2018-01-01")
    pred_mask = df["date"] == jan_2018
    if pred_mask.sum() == 0:
        # Generate prediction rows for Jan 2018 based on all agency-sku pairs
        pairs = df[["agency", "sku"]].drop_duplicates()
        pred_rows = pairs.copy()
        pred_rows["date"] = jan_2018
        pred_rows[target_col] = np.nan
        df_pred = pd.concat([df, pred_rows], ignore_index=True)
        df_pred = df_pred.sort_values(["agency", "sku", "date"]).reset_index(drop=True)
        df_pred = add_temporal_features(df_pred)
        df_pred = add_lag_features(df_pred)
        df_pred = add_rolling_features(df_pred)
        X_pred = df_pred.loc[df_pred["date"] == jan_2018].drop(
            columns=drop_cols, errors="ignore"
        )
    else:
        X_pred = df.loc[pred_mask].drop(columns=drop_cols, errors="ignore")

    # Encode object/categorical columns as category codes
    for col in X_train.select_dtypes(include=["object", "category"]).columns:
        X_train[col] = X_train[col].astype("category").cat.codes
        if col in X_pred.columns:
            X_pred[col] = X_pred[col].astype("category").cat.codes

    return X_train, y_train, X_pred