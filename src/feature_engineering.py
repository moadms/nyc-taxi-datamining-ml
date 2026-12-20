"""Leak-free Feature Engineering & Target Construction for NYC Yellow Taxi 2025."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.config import AIRPORT_ZONE_IDS, FEATURE_SETS


def build_trip_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create purely deterministic, row-level domain features (zero cross-row leakage)."""
    out = df.copy()

    # Ensure duration_min & speed_mph exist even for single-row prediction inputs
    if "duration_min" not in out.columns and {
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
    }.issubset(out.columns):
        dt_pick = pd.to_datetime(out["tpep_pickup_datetime"])
        dt_drop = pd.to_datetime(out["tpep_dropoff_datetime"])
        out["duration_min"] = (dt_drop - dt_pick).dt.total_seconds() / 60.0

    if "speed_mph" not in out.columns and {"trip_distance", "duration_min"}.issubset(out.columns):
        safe_dur = out["duration_min"].replace(0, np.nan)
        out["speed_mph"] = out["trip_distance"] / (safe_dur / 60.0)

    # Temporal features
    if "tpep_pickup_datetime" in out.columns:
        dt_pick = pd.to_datetime(out["tpep_pickup_datetime"])
        out["pickup_hour"] = dt_pick.dt.hour.astype(int)
        out["pickup_dayofweek"] = dt_pick.dt.dayofweek.astype(int)
        out["pickup_day"] = dt_pick.dt.day.astype(int)
    else:
        out["pickup_hour"] = out.get("pickup_hour", 12)
        out["pickup_dayofweek"] = out.get("pickup_dayofweek", 2)
        out["pickup_day"] = out.get("pickup_day", 15)

    out["hour_sin"] = np.sin(2 * np.pi * out["pickup_hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["pickup_hour"] / 24.0)
    out["is_weekend"] = (out["pickup_dayofweek"] >= 5).astype(int)
    out["is_rush_hour"] = (
        ((out["pickup_hour"].between(7, 9)) | (out["pickup_hour"].between(16, 19)))
        & (out["is_weekend"] == 0)
    ).astype(int)
    out["is_night"] = (
        (out["pickup_hour"] >= 22) | (out["pickup_hour"] <= 5)
    ).astype(int)

    # Spatial & business indicator features
    if {"PULocationID", "DOLocationID"}.issubset(out.columns):
        out["same_zone"] = (out["PULocationID"] == out["DOLocationID"]).astype(int)
        out["pu_do_pair"] = (
            out["PULocationID"].astype(str) + "_" + out["DOLocationID"].astype(str)
        )
        out["is_airport_zone"] = (
            out["PULocationID"].isin(AIRPORT_ZONE_IDS)
            | out["DOLocationID"].isin(AIRPORT_ZONE_IDS)
        ).astype(int)
    else:
        out["same_zone"] = 0
        out["pu_do_pair"] = "0_0"
        out["is_airport_zone"] = 0

    if "tolls_amount" in out.columns:
        out["has_tolls"] = (out["tolls_amount"].fillna(0) > 0).astype(int)
    else:
        out["has_tolls"] = 0

    if "payment_type" in out.columns:
        out["is_flex_fare_missing"] = (out["payment_type"] == 0).astype(int)
    else:
        out["is_flex_fare_missing"] = 0

    # Normalize categorical column types cleanly for ColumnTransformer
    if "VendorID" in out.columns:
        out["VendorID"] = out["VendorID"].astype(str)
    if "RatecodeID" in out.columns:
        out["RatecodeID"] = out["RatecodeID"].apply(
            lambda v: np.nan if pd.isna(v) else str(int(float(v)))
        )
    if "store_and_fwd_flag" in out.columns:
        out["store_and_fwd_flag"] = out["store_and_fwd_flag"].apply(
            lambda v: np.nan if pd.isna(v) or str(v) in ("None", "nan") else str(v)
        )

    return out


def prepare_modeling_data(
    df: pd.DataFrame,
    task_key: str = "classification_high_tip",
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Build (X, y, metadata) for a configured task with strict anti-leakage column filtering."""
    if task_key not in FEATURE_SETS:
        raise ValueError(f"Tâche inconnue: {task_key}. Choix: {list(FEATURE_SETS.keys())}")

    cfg = FEATURE_SETS[task_key]
    work = df.copy()

    if cfg.get("filter_credit_card", False) and "payment_type" in work.columns:
        work = work[work["payment_type"] == 1].copy()

    featured = build_trip_features(work)

    if task_key == "classification_high_tip":
        y = (featured["tip_amount"] >= 10.0).astype(int)
    elif task_key == "classification_zero_tip":
        y = (featured["tip_amount"] == 0.0).astype(int)
    elif task_key == "regression_fare":
        y = featured["fare_amount"].astype(float)
    elif task_key in ("regression_duration_pretrip", "regression_duration_posttrip"):
        y = featured["duration_min"].astype(float)
    elif task_key == "classification_long_trip":
        y = (featured["duration_min"] >= 20.0).astype(int)
    else:
        raise ValueError(f"Target builder non implémenté pour {task_key}")

    zone_target_cols = cfg.get("zone_target_features", [])
    raw_cols = (
        [c for c in cfg["numeric_features"] if c in featured.columns]
        + [c for c in cfg["zone_features"] if c in featured.columns]
        + [c for c in zone_target_cols if c in featured.columns]
        + [c for c in cfg["categorical_features"] if c in featured.columns]
    )
    feature_cols = list(dict.fromkeys(raw_cols))
    X = featured[feature_cols].copy()
    y = y.reset_index(drop=True)
    X = X.reset_index(drop=True)

    return X, y, cfg
