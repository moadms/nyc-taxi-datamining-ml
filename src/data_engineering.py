"""Data Engineering module: schema contracts, full-volume Polars quality audit,
deterministic cleaning rules with lineage logging, and probabilistic sampling (Chapter 3).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import polars as pl

from src.config import EXPECTED_SCHEMA


def validate_data_contract(parquet_path: str | Path) -> Dict[str, Any]:
    """Validate file schema against EXPECTED_SCHEMA using lazy Parquet metadata."""
    lf = pl.scan_parquet(str(parquet_path))
    schema = lf.collect_schema()
    found_cols = {name: str(dtype) for name, dtype in schema.items()}

    missing_cols = [c for c in EXPECTED_SCHEMA if c not in found_cols]
    extra_cols = [c for c in found_cols if c not in EXPECTED_SCHEMA]

    type_checks: List[Dict[str, Any]] = []
    all_types_valid = True
    for col, expected_kind in EXPECTED_SCHEMA.items():
        actual = found_cols.get(col, "MISSING")
        actual_lower = actual.lower()
        if expected_kind == "integer":
            ok = "int" in actual_lower
        elif expected_kind == "numeric":
            ok = any(k in actual_lower for k in ("int", "float", "decimal"))
        elif expected_kind == "datetime":
            ok = "datetime" in actual_lower
        elif expected_kind == "string":
            ok = any(k in actual_lower for k in ("str", "utf8", "categorical"))
        else:
            ok = actual != "MISSING"
        if not ok:
            all_types_valid = False
        type_checks.append(
            {
                "colonne": col,
                "type_attendu": expected_kind,
                "type_detecte": actual,
                "conforme": ok,
            }
        )

    return {
        "contract_valid": (len(missing_cols) == 0 and all_types_valid),
        "n_expected": len(EXPECTED_SCHEMA),
        "n_found": len(found_cols),
        "missing_columns": missing_cols,
        "extra_columns": extra_cols,
        "type_checks": type_checks,
    }


def run_full_quality_audit(parquet_path: str | Path) -> Dict[str, Any]:
    """Scan all rows in the Parquet file via Polars to compute the 6 quality dimensions."""
    path_str = str(parquet_path)
    lf = pl.scan_parquet(path_str)
    schema = lf.collect_schema()
    col_names = list(schema.keys())

    # Duration expression in minutes
    dur_expr = (
        (pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime"))
        .dt.total_seconds()
        .cast(pl.Float64)
        / 60.0
    )

    stats_df = (
        lf.with_columns(dur_expr.alias("_dur_min"))
        .select(
            [
                pl.len().alias("n_rows"),
                pl.col("tpep_pickup_datetime").min().alias("pickup_min"),
                pl.col("tpep_pickup_datetime").max().alias("pickup_max"),
                pl.col("tpep_dropoff_datetime").min().alias("dropoff_min"),
                pl.col("tpep_dropoff_datetime").max().alias("dropoff_max"),
                # Exactitude & Validité (domain rules)
                (
                    (pl.col("tpep_pickup_datetime") < datetime(2025, 1, 1))
                    | (pl.col("tpep_pickup_datetime") >= datetime(2025, 2, 1))
                )
                .sum()
                .alias("out_of_month_pickup"),
                (pl.col("_dur_min") <= 0).sum().alias("non_positive_duration"),
                (pl.col("_dur_min") > 180).sum().alias("extreme_duration_gt180"),
                (pl.col("trip_distance") <= 0).sum().alias("non_positive_distance"),
                (pl.col("trip_distance") > 100).sum().alias("extreme_distance_gt100"),
                (pl.col("fare_amount") <= 0).sum().alias("non_positive_fare"),
                (pl.col("fare_amount") > 500).sum().alias("extreme_fare_gt500"),
                (pl.col("tip_amount") < 0).sum().alias("negative_tip"),
                (pl.col("total_amount") <= 0).sum().alias("non_positive_total"),
                (pl.col("passenger_count") == 0).sum().alias("zero_passengers"),
                (pl.col("RatecodeID") == 99).sum().alias("ratecode_99"),
                # Structural MNAR insight
                (
                    (pl.col("payment_type") == 0)
                    & pl.col("passenger_count").is_null()
                )
                .sum()
                .alias("flex_fare_mnar_rows"),
                # Coherent zero-distance positive-fare anomaly
                ((pl.col("trip_distance") == 0) & (pl.col("fare_amount") > 20))
                .sum()
                .alias("zero_dist_high_fare"),
                # Target candidates on Credit Card
                (pl.col("payment_type") == 1).sum().alias("cc_trips"),
                ((pl.col("payment_type") == 1) & (pl.col("tip_amount") >= 10.0))
                .sum()
                .alias("cc_high_tip_10"),
                ((pl.col("payment_type") == 1) & (pl.col("tip_amount") == 0.0))
                .sum()
                .alias("cc_zero_tip"),
                pl.col("payment_type").is_in([3, 4]).sum().alias("dispute_nocharge"),
            ]
        )
        .collect()
    )
    row = stats_df.to_dicts()[0]
    n_rows = int(row["n_rows"])

    # Missing counts per column
    missing_df = lf.select([pl.col(c).null_count().alias(c) for c in col_names]).collect()
    missing_dict = {c: int(missing_df[c][0]) for c in col_names}

    # Exact duplicate count on full dataset (fast hash-based unique count in Polars)
    n_unique_rows = int(lf.select(pl.len()).unique().collect().shape[0])  # fallback handled below
    # True row-level unique count via Polars unique()
    df_full = pl.read_parquet(path_str)
    n_unique_exact = df_full.unique().height
    n_duplicates = n_rows - n_unique_exact

    # 6 Quality Dimensions score summary (0 - 100%)
    total_cells = n_rows * len(col_names)
    total_missing = sum(missing_dict.values())
    completeness = 1.0 - (total_missing / total_cells)

    accuracy_issues = (
        row["non_positive_distance"]
        + row["extreme_distance_gt100"]
        + row["non_positive_fare"]
        + row["extreme_fare_gt500"]
        + row["negative_tip"]
    )
    accuracy = max(0.0, 1.0 - (accuracy_issues / (n_rows * 3)))

    validity_issues = (
        row["non_positive_duration"]
        + row["extreme_duration_gt180"]
        + row["ratecode_99"]
        + row["zero_passengers"]
    )
    validity = max(0.0, 1.0 - (validity_issues / (n_rows * 2)))

    consistency_issues = row["zero_dist_high_fare"] + row["flex_fare_mnar_rows"]
    consistency = max(0.0, 1.0 - (row["zero_dist_high_fare"] / n_rows))

    uniqueness = 1.0 - (n_duplicates / n_rows)
    timeliness = 1.0 - (row["out_of_month_pickup"] / n_rows)

    return {
        "n_rows": n_rows,
        "n_cols": len(col_names),
        "columns": col_names,
        "dtypes": {c: str(schema[c]) for c in col_names},
        "n_duplicates": int(n_duplicates),
        "missing_counts": missing_dict,
        "missing_pct": {c: round(v / n_rows * 100, 2) for c, v in missing_dict.items()},
        "pickup_min": str(row["pickup_min"]),
        "pickup_max": str(row["pickup_max"]),
        "dropoff_min": str(row["dropoff_min"]),
        "dropoff_max": str(row["dropoff_max"]),
        "anomalies": {
            "out_of_month_pickup": int(row["out_of_month_pickup"]),
            "non_positive_duration": int(row["non_positive_duration"]),
            "extreme_duration_gt180": int(row["extreme_duration_gt180"]),
            "non_positive_distance": int(row["non_positive_distance"]),
            "extreme_distance_gt100": int(row["extreme_distance_gt100"]),
            "non_positive_fare": int(row["non_positive_fare"]),
            "extreme_fare_gt500": int(row["extreme_fare_gt500"]),
            "negative_tip": int(row["negative_tip"]),
            "non_positive_total": int(row["non_positive_total"]),
            "zero_passengers": int(row["zero_passengers"]),
            "ratecode_99": int(row["ratecode_99"]),
            "flex_fare_mnar_rows": int(row["flex_fare_mnar_rows"]),
            "zero_dist_high_fare": int(row["zero_dist_high_fare"]),
        },
        "target_overview": {
            "cc_trips": int(row["cc_trips"]),
            "cc_high_tip_10": int(row["cc_high_tip_10"]),
            "cc_high_tip_pct": round(row["cc_high_tip_10"] / max(row["cc_trips"], 1) * 100, 2),
            "cc_zero_tip": int(row["cc_zero_tip"]),
            "cc_zero_tip_pct": round(row["cc_zero_tip"] / max(row["cc_trips"], 1) * 100, 2),
            "dispute_nocharge": int(row["dispute_nocharge"]),
        },
        "quality_dimensions": {
            "Complétude": round(completeness * 100, 2),
            "Exactitude": round(accuracy * 100, 2),
            "Validité": round(validity * 100, 2),
            "Cohérence": round(consistency * 100, 2),
            "Unicité": round(uniqueness * 100, 2),
            "Actualité": round(timeliness * 100, 2),
        },
        "contract": validate_data_contract(path_str),
    }


def load_clean_polars(
    parquet_path: str | Path,
    filter_credit_card: bool = False,
) -> Tuple[pl.DataFrame, List[Dict[str, Any]]]:
    """Load Parquet via Polars and apply deterministic business rules without Pandas conversion."""
    audit_log: List[Dict[str, Any]] = []
    df_pl = pl.read_parquet(str(parquet_path))
    n_start = df_pl.height
    audit_log.append({"etape": "0. Chargement brut Parquet", "lignes_restantes": n_start, "supprimees": 0})

    # 1. Exact duplicates
    df_pl = df_pl.unique(maintain_order=True)
    n_after_dup = df_pl.height
    audit_log.append(
        {
            "etape": "1. Suppression doublons exacts",
            "lignes_restantes": n_after_dup,
            "supprimees": n_start - n_after_dup,
        }
    )

    # 2. Compute duration_min deterministically
    df_pl = df_pl.with_columns(
        (
            (pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime"))
            .dt.total_seconds()
            .cast(pl.Float64)
            / 60.0
        ).alias("duration_min")
    )

    # 3. Temporal scope: January 2025 & plausible trip duration (1 min to 180 min)
    n_prev = df_pl.height
    df_pl = df_pl.filter(
        (pl.col("tpep_pickup_datetime") >= datetime(2025, 1, 1))
        & (pl.col("tpep_pickup_datetime") < datetime(2025, 2, 1))
        & (pl.col("duration_min") > 1.0)
        & (pl.col("duration_min") <= 180.0)
    )
    audit_log.append(
        {
            "etape": "2. Règle temporelle (Janvier 2025 & durée ∈ ]1, 180] min)",
            "lignes_restantes": df_pl.height,
            "supprimees": n_prev - df_pl.height,
        }
    )

    # 4. Physical & financial domain rules (non-negative valid trips)
    n_prev = df_pl.height
    df_pl = df_pl.filter(
        (pl.col("trip_distance") > 0.0)
        & (pl.col("trip_distance") <= 100.0)
        & (pl.col("fare_amount") > 0.0)
        & (pl.col("fare_amount") <= 500.0)
        & (pl.col("tip_amount") >= 0.0)
        & (pl.col("tip_amount") <= 200.0)
        & (pl.col("total_amount") > 0.0)
        & (pl.col("extra") >= 0.0)
        & (pl.col("tolls_amount") >= 0.0)
    )
    audit_log.append(
        {
            "etape": "3. Règles domaine physique/financier (distances/tarifs cohérents)",
            "lignes_restantes": df_pl.height,
            "supprimees": n_prev - df_pl.height,
        }
    )

    # 5. Speed sanity check (0 < speed <= 80 mph)
    df_pl = df_pl.with_columns(
        (pl.col("trip_distance") / (pl.col("duration_min") / 60.0)).alias("speed_mph")
    )
    n_prev = df_pl.height
    df_pl = df_pl.filter((pl.col("speed_mph") > 0.5) & (pl.col("speed_mph") <= 80.0))
    audit_log.append(
        {
            "etape": "4. Cohérence vitesse moyenne (0.5 < speed_mph ≤ 80 mph)",
            "lignes_restantes": df_pl.height,
            "supprimees": n_prev - df_pl.height,
        }
    )

    # 6. Normalize sentinel / invalid codes -> null (imputed later inside Pipeline on Train only!)
    df_pl = df_pl.with_columns(
        [
            pl.when(pl.col("RatecodeID") == 99)
            .then(None)
            .otherwise(pl.col("RatecodeID"))
            .alias("RatecodeID"),
            pl.when((pl.col("passenger_count") <= 0) | (pl.col("passenger_count") > 6))
            .then(None)
            .otherwise(pl.col("passenger_count"))
            .alias("passenger_count"),
            pl.when(pl.col("congestion_surcharge") < 0)
            .then(None)
            .otherwise(pl.col("congestion_surcharge"))
            .alias("congestion_surcharge"),
            pl.when(pl.col("Airport_fee") < 0)
            .then(None)
            .otherwise(pl.col("Airport_fee"))
            .alias("Airport_fee"),
            pl.when(pl.col("cbd_congestion_fee") < 0)
            .then(None)
            .otherwise(pl.col("cbd_congestion_fee"))
            .alias("cbd_congestion_fee"),
        ]
    )
    audit_log.append(
        {
            "etape": "5. Conversion codes sentinelles (Ratecode=99, passagers=0) → NaN",
            "lignes_restantes": df_pl.height,
            "supprimees": 0,
        }
    )

    # 7. Optional target scope filter (e.g., Credit Card trips for reliable tip telemetry)
    if filter_credit_card:
        n_prev = df_pl.height
        df_pl = df_pl.filter(pl.col("payment_type") == 1)
        audit_log.append(
            {
                "etape": "6. Sélection périmètre Carte Bancaire (payment_type == 1)",
                "lignes_restantes": df_pl.height,
                "supprimees": n_prev - df_pl.height,
            }
        )

    return df_pl, audit_log


def load_and_clean_deterministic(
    parquet_path: str | Path,
    filter_credit_card: bool = False,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Load Parquet via Polars, apply deterministic business rules, and return Pandas."""
    df_pl, audit_log = load_clean_polars(parquet_path, filter_credit_card=filter_credit_card)
    return df_pl.to_pandas(), audit_log


def _compute_stratified_indices(
    strata_vals: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return proportional stratified row positions using compact 1D NumPy operations."""
    n_total = len(strata_vals)
    if n_total == 0:
        return np.array([], dtype=np.int64)
    frac = n_samples / n_total
    codes, _ = pd.factorize(strata_vals, sort=False)
    order = np.argsort(codes, kind="mergesort")
    splits = np.flatnonzero(np.diff(codes[order])) + 1
    groups = np.split(order, splits)
    idx_parts = []
    for pos_idx in groups:
        if len(pos_idx) == 0:
            continue
        k = max(1, min(len(pos_idx), int(round(len(pos_idx) * frac))))
        idx_parts.append(rng.choice(pos_idx, size=k, replace=False))
    all_idx = np.concatenate(idx_parts) if idx_parts else np.arange(min(n_samples, n_total))
    if len(all_idx) > n_samples:
        all_idx = rng.choice(all_idx, size=n_samples, replace=False)
    return all_idx


def sample_clean_polars(
    df_pl: pl.DataFrame,
    n_samples: int,
    method: str = "stratified",
    strata_expr: pl.Expr | None = None,
    cluster_col: str = "PULocationID",
    random_state: int = 42,
) -> pd.DataFrame:
    """Apply Chapter 3 probabilistic sampling directly in Polars before Pandas conversion."""
    n_total = df_pl.height
    if n_samples >= n_total:
        return df_pl.to_pandas()

    rng = np.random.default_rng(random_state)

    if method == "simple_random":
        return df_pl.sample(n=n_samples, seed=random_state).to_pandas()

    if method == "systematic":
        k = max(1, n_total // n_samples)
        start = int(rng.integers(0, k))
        return df_pl.slice(start).gather_every(k).head(n_samples).to_pandas()

    if method == "stratified":
        if strata_expr is not None and n_total > 0:
            strata_vals = df_pl.select(strata_expr.alias("_s")).to_series().to_numpy()
            all_idx = _compute_stratified_indices(strata_vals, n_samples, rng)
            return df_pl[all_idx].to_pandas()
        return df_pl.sample(n=n_samples, seed=random_state).to_pandas()

    if method == "cluster":
        col = cluster_col if cluster_col in df_pl.columns else df_pl.columns[0]
        vc = df_pl.select(pl.col(col).drop_nulls()).group_by(col).len()
        keys = vc[col].to_list()
        counts = vc["len"].to_list()
        perm = rng.permutation(len(keys))
        selected = []
        acc = 0
        for p in perm:
            selected.append(keys[p])
            acc += counts[p]
            if acc >= n_samples:
                break
        return df_pl.filter(pl.col(col).is_in(selected)).head(n_samples).to_pandas()

    raise ValueError(f"Méthode d'échantillonnage inconnue: {method}")


def sample_dataset(
    df: pd.DataFrame,
    n_samples: int,
    method: str = "stratified",
    strata_col: str | None = None,
    cluster_col: str = "PULocationID",
    random_state: int = 42,
) -> pd.DataFrame:
    """Apply Chapter 3 probabilistic sampling on the cleaned population.

    Methods:
    - 'simple_random': Échantillonnage aléatoire simple
    - 'systematic': Échantillonnage systématique (pas k = N // n, départ aléatoire)
    - 'stratified': Échantillonnage stratifié proportionnel
    - 'cluster': Échantillonnage par grappes (e.g., par zone PULocationID)
    """
    n_total = len(df)
    if n_samples >= n_total:
        return df.copy().reset_index(drop=True)

    rng = np.random.default_rng(random_state)

    if method == "simple_random":
        return df.sample(n=n_samples, random_state=random_state).reset_index(drop=True)

    if method == "systematic":
        k = max(1, n_total // n_samples)
        start = int(rng.integers(0, k))
        sampled = df.iloc[start::k].head(n_samples)
        return sampled.reset_index(drop=True)

    if method == "stratified":
        if strata_col and strata_col in df.columns and n_total > 0:
            all_idx = _compute_stratified_indices(df[strata_col].to_numpy(), n_samples, rng)
            return df.iloc[all_idx].reset_index(drop=True)
        return df.sample(n=n_samples, random_state=random_state).reset_index(drop=True)

    if method == "cluster":
        if cluster_col not in df.columns:
            cluster_col = df.columns[0]
        clusters = df[cluster_col].dropna().unique()
        rng.shuffle(clusters)
        selected_frames = []
        total_collected = 0
        for cl in clusters:
            part = df[df[cluster_col] == cl]
            selected_frames.append(part)
            total_collected += len(part)
            if total_collected >= n_samples:
                break
        combined = pd.concat(selected_frames, ignore_index=True)
        return combined.head(n_samples).reset_index(drop=True)

    raise ValueError(f"Méthode d'échantillonnage inconnue: {method}")


def compare_sampling_methods(
    df: pd.DataFrame,
    target_series: pd.Series,
    n_samples: int = 20000,
    cluster_col: str = "PULocationID",
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare representativeness of all 4 Chapter 3 sampling techniques vs population."""
    work = df.copy()
    work["_target"] = target_series.values
    pop_rate = float(work["_target"].mean())
    pop_dist = float(work["trip_distance"].mean())
    pop_fare = float(work["fare_amount"].mean())

    rows = [
        {
            "Méthode": "Population Complète (Référence)",
            "Effectif": len(work),
            "Taux Cible / Moyenne": round(pop_rate, 4),
            "Écart Cible": 0.0,
            "Distance Moy. (mi)": round(pop_dist, 3),
            "Fare Moy. ($)": round(pop_fare, 2),
        }
    ]

    method_labels = {
        "simple_random": "Aléatoire Simple",
        "systematic": "Systématique (k = N/n)",
        "stratified": "Stratifié Proportionnel",
        "cluster": f"Par Grappes ({cluster_col})",
    }
    for key, label in method_labels.items():
        strata = "_target" if work["_target"].nunique() <= 10 else "VendorID"
        samp = sample_dataset(
            work,
            n_samples=min(n_samples, len(work)),
            method=key,
            strata_col=strata,
            cluster_col=cluster_col,
            random_state=random_state,
        )
        t_rate = float(samp["_target"].mean())
        rows.append(
            {
                "Méthode": label,
                "Effectif": len(samp),
                "Taux Cible / Moyenne": round(t_rate, 4),
                "Écart Cible": round(abs(t_rate - pop_rate), 5),
                "Distance Moy. (mi)": round(float(samp["trip_distance"].mean()), 3),
                "Fare Moy. ($)": round(float(samp["fare_amount"].mean()), 2),
            }
        )

    return pd.DataFrame(rows)
