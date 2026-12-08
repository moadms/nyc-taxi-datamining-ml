"""Leak-free Scikit-Learn Preprocessing Transformers & ColumnTransformer builders.

Follows Chapter 02 Slide 50 strictly:
1. All statistics (IQR bounds, medians, modes, frequencies, power/scaling params)
   are learned ONLY during fit(X_train) and applied during transform(X_test).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)


class IQROutlierCapper(BaseEstimator, TransformerMixin):
    """Winsorize/cap numeric outliers using IQR bounds learned strictly on X_train."""

    def __init__(self, factor: float = 1.5, skip_binary: bool = True):
        self.factor = factor
        self.skip_binary = skip_binary
        self.bounds_: Dict[int, Tuple[float, float]] = {}

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        arr = np.asarray(X, dtype=float)
        self.n_features_in_ = arr.shape[1]
        self.bounds_ = {}
        for j in range(arr.shape[1]):
            col = arr[:, j]
            valid = col[~np.isnan(col)]
            if valid.size == 0:
                continue
            unique_vals = np.unique(valid)
            if self.skip_binary and unique_vals.size <= 2:
                continue
            q1, q3 = np.percentile(valid, [25, 75])
            iqr = q3 - q1
            if iqr <= 0:
                continue
            self.bounds_[j] = (float(q1 - self.factor * iqr), float(q3 + self.factor * iqr))
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float).copy()
        for j, (low, high) in self.bounds_.items():
            col = arr[:, j]
            mask = ~np.isnan(col)
            col[mask] = np.clip(col[mask], low, high)
            arr[:, j] = col
        return arr

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class ZoneFrequencyEncoder(BaseEstimator, TransformerMixin):
    """Frequency-encode high-cardinality zone IDs strictly from training frequencies."""

    def __init__(self, smoothing: float = 1.0):
        self.smoothing = smoothing
        self.freq_maps_: Dict[int, Dict[Any, float]] = {}
        self.default_vals_: Dict[int, float] = {}
        self.n_features_in_: int = 0
        self.feature_names_in_: Optional[np.ndarray] = None

    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        self.n_features_in_ = df.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        else:
            self.feature_names_in_ = np.asarray([f"zone_{i}" for i in range(df.shape[1])], dtype=object)

        self.freq_maps_ = {}
        self.default_vals_ = {}
        n = max(len(df), 1)
        for j in range(df.shape[1]):
            counts = df.iloc[:, j].value_counts(dropna=True)
            self.freq_maps_[j] = {
                k: float((v + self.smoothing) / (n + self.smoothing * len(counts)))
                for k, v in counts.items()
            }
            self.default_vals_[j] = float(self.smoothing / (n + self.smoothing * max(len(counts), 1)))
        return self

    def transform(self, X):
        df = pd.DataFrame(X)
        out = np.zeros((len(df), df.shape[1]), dtype=float)
        for j in range(df.shape[1]):
            fmap = self.freq_maps_[j]
            default_v = self.default_vals_[j]
            out[:, j] = df.iloc[:, j].map(fmap).fillna(default_v).to_numpy(dtype=float)
        return out

    def get_feature_names_out(self, input_features=None):
        names = input_features if input_features is not None else self.feature_names_in_
        return np.asarray([f"{c}_freq" for c in names], dtype=object)


class StringCastTransformer(BaseEstimator, TransformerMixin):
    """Cast high-cardinality IDs cleanly to string for TargetEncoder without leakage."""

    def fit(self, X, y=None):
        self.n_features_in_ = pd.DataFrame(X).shape[1]
        self.feature_names_in_ = (
            np.asarray(X.columns, dtype=object)
            if hasattr(X, "columns")
            else np.asarray([f"col_{i}" for i in range(self.n_features_in_)], dtype=object)
        )
        return self

    def transform(self, X):
        df = pd.DataFrame(X).astype(str)
        return df.to_numpy(dtype=object)

    def get_feature_names_out(self, input_features=None):
        names = input_features if input_features is not None else self.feature_names_in_
        return np.asarray([f"{c}_te" for c in names], dtype=object)


def get_scaler(scaler_name: str):
    """Return a scikit-learn scaler instance by name."""
    mapping = {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
        "none": "passthrough",
    }
    if scaler_name not in mapping:
        raise ValueError(f"Scaler inconnu: {scaler_name}")
    return mapping[scaler_name]


def get_skew_transformer(transform_name: str):
    """Return a skewness/distribution transformer by name."""
    mapping = {
        "none": "passthrough",
        "yeo-johnson": PowerTransformer(method="yeo-johnson", standardize=False),
        "quantile-normal": QuantileTransformer(
            output_distribution="normal", random_state=42, n_quantiles=500
        ),
    }
    if transform_name not in mapping:
        raise ValueError(f"Transformation inconnue: {transform_name}")
    return mapping[transform_name]


def build_preprocessor(
    numeric_features: List[str],
    zone_features: List[str],
    categorical_features: List[str],
    zone_target_features: Optional[List[str]] = None,
    outlier_method: str = "iqr_cap",
    iqr_factor: float = 3.0,
    impute_strategy: str = "median",
    skew_method: str = "none",
    scaler_method: str = "standard",
) -> ColumnTransformer:
    """Build a complete leak-free ColumnTransformer for NYC Taxi tabular features."""
    num_steps = []
    if outlier_method == "iqr_cap":
        num_steps.append(("outlier_cap", IQROutlierCapper(factor=iqr_factor)))
    num_steps.append(("imputer", SimpleImputer(strategy=impute_strategy)))
    if skew_method != "none":
        num_steps.append(("skew", get_skew_transformer(skew_method)))
    if scaler_method != "none":
        num_steps.append(("scaler", get_scaler(scaler_method)))

    num_pipeline = Pipeline(num_steps)

    zone_steps = [("zone_freq", ZoneFrequencyEncoder())]
    if scaler_method != "none":
        zone_steps.append(("scaler", get_scaler(scaler_method)))
    zone_pipeline = Pipeline(zone_steps)

    cat_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers = []
    if numeric_features:
        transformers.append(("num", num_pipeline, numeric_features))
    if zone_features:
        transformers.append(("zone", zone_pipeline, zone_features))
    if zone_target_features:
        te_steps = [
            ("cast_str", StringCastTransformer()),
            ("te", TargetEncoder(target_type="continuous", smooth="auto", random_state=42)),
        ]
        if scaler_method != "none":
            te_steps.append(("scaler", get_scaler(scaler_method)))
        transformers.append(("zone_te", Pipeline(te_steps), zone_target_features))
    if categorical_features:
        transformers.append(("cat", cat_pipeline, categorical_features))

    return ColumnTransformer(
        transformers=transformers,
        verbose_feature_names_out=False,
    )


def compute_iqr_diagnostics(df: pd.DataFrame, columns: List[str], factor: float = 1.5) -> pd.DataFrame:
    """Compute IQR outlier bounds & counts for exploratory inspection (non-mutating)."""
    rows = []
    for col in columns:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty or s.nunique() <= 2:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        low = q1 - factor * iqr
        high = q3 + factor * iqr
        n_out = int(((s < low) | (s > high)).sum())
        rows.append(
            {
                "Variable": col,
                "Q1": round(q1, 3),
                "Médiane": round(float(s.median()), 3),
                "Q3": round(q3, 3),
                "IQR": round(iqr, 3),
                "Borne Basse": round(low, 3),
                "Borne Haute": round(high, 3),
                "Nb Atypiques": n_out,
                "% Atypiques": round(n_out / len(s) * 100, 2),
                "Skewness": round(float(s.skew()), 3),
            }
        )
    return pd.DataFrame(rows)
