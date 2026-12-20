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


def _scan_table(data_path: str | Path) -> pl.LazyFrame:
    """Create a lazy Polars frame from Parquet or CSV, normalizing datetime columns."""
    p = Path(data_path)
    if p.suffix.lower() == ".csv":
        lf = pl.scan_csv(str(p), try_parse_dates=True, ignore_errors=True)
    else:
        lf = pl.scan_parquet(str(p))

    schema = lf.collect_schema()
    casts = []
    for dt_col in ("tpep_pickup_datetime", "tpep_dropoff_datetime"):
        if dt_col in schema and "datetime" not in str(schema[dt_col]).lower():
            casts.append(pl.col(dt_col).str.to_datetime(strict=False).alias(dt_col))
    return lf.with_columns(casts) if casts else lf


def _read_table(data_path: str | Path) -> pl.DataFrame:
    """Eagerly load a Parquet or CSV dataset with consistent datetime parsing."""
    return _scan_table(data_path).collect()


def _detect_dominant_month(lf: pl.LazyFrame) -> Tuple[datetime, datetime, str]:
    """Detect the dominant calendar month in tpep_pickup_datetime (never hardcode Jan 2025)."""
    schema = lf.collect_schema()
    if "tpep_pickup_datetime" not in schema:
        return datetime(2025, 1, 1), datetime(2025, 2, 1), "N/A"
    ym_df = (
        lf.select(
            pl.col("tpep_pickup_datetime").dt.year().alias("y"),
            pl.col("tpep_pickup_datetime").dt.month().alias("m"),
        )
        .drop_nulls()
        .group_by(["y", "m"])
        .len()
        .sort("len", descending=True)
        .head(1)
        .collect()
    )
    if ym_df.height == 0:
        return datetime(2025, 1, 1), datetime(2025, 2, 1), "N/A"
    y = int(ym_df["y"][0])
    m = int(ym_df["m"][0])
    start = datetime(y, m, 1)
    end = datetime(y + (1 if m == 12 else 0), 1 if m == 12 else m + 1, 1)
    return start, end, f"{y:04d}-{m:02d}"


def validate_data_contract(parquet_path: str | Path) -> Dict[str, Any]:
    """Validate file schema against EXPECTED_SCHEMA using lazy Parquet/CSV metadata."""
    lf = _scan_table(parquet_path)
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
    """Scan all rows in the uploaded Parquet/CSV via Polars to compute problems & 6 dimensions."""
    p = Path(parquet_path)
    path_str = str(p)
    lf = _scan_table(path_str)
    schema = lf.collect_schema()
    col_names = list(schema.keys())
    col_set = set(col_names)

    m_start, m_end, dominant_ym = _detect_dominant_month(lf)

    has_dates = {"tpep_pickup_datetime", "tpep_dropoff_datetime"}.issubset(col_set)
    has_dist = "trip_distance" in col_set
    has_fare = "fare_amount" in col_set
    has_tip = "tip_amount" in col_set
    has_total = "total_amount" in col_set
    has_pass = "passenger_count" in col_set
    has_rate = "RatecodeID" in col_set
    has_pay = "payment_type" in col_set

    dur_expr = (
        (
            (pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime"))
            .dt.total_seconds()
            .cast(pl.Float64)
            / 60.0
        )
        if has_dates
        else pl.lit(None, dtype=pl.Float64)
    )
    spd_expr = (
        pl.when(pl.col("_dur_min") > 0)
        .then(pl.col("trip_distance") / (pl.col("_dur_min") / 60.0))
        .otherwise(None)
        if (has_dates and has_dist)
        else pl.lit(None, dtype=pl.Float64)
    )

    exprs = [pl.len().alias("n_rows")]
    if has_dates:
        exprs += [
            pl.col("tpep_pickup_datetime").min().alias("pickup_min"),
            pl.col("tpep_pickup_datetime").max().alias("pickup_max"),
            pl.col("tpep_dropoff_datetime").min().alias("dropoff_min"),
            pl.col("tpep_dropoff_datetime").max().alias("dropoff_max"),
            ((pl.col("tpep_pickup_datetime") < m_start) | (pl.col("tpep_pickup_datetime") >= m_end))
            .sum()
            .alias("out_of_month_pickup"),
            (pl.col("_dur_min") < 0).sum().alias("negative_duration"),
            (pl.col("_dur_min") == 0).sum().alias("zero_duration"),
            (pl.col("_dur_min") <= 0).sum().alias("non_positive_duration"),
            (pl.col("_dur_min") > 180).sum().alias("extreme_duration_gt180"),
        ]
    if "PULocationID" in col_set:
        exprs.append(pl.col("PULocationID").n_unique().alias("n_zones_pu"))
    if has_dist:
        exprs += [
            (pl.col("trip_distance") <= 0).sum().alias("non_positive_distance"),
            (pl.col("trip_distance") > 100).sum().alias("extreme_distance_gt100"),
        ]
    if has_dates and has_dist:
        exprs += [
            (pl.col("_spd_mph") > 80).sum().alias("extreme_speed_gt80"),
            (pl.col("_spd_mph") > 100).sum().alias("extreme_speed_gt100"),
        ]
    if has_fare:
        exprs += [
            (pl.col("fare_amount") <= 0).sum().alias("non_positive_fare"),
            (pl.col("fare_amount") > 500).sum().alias("extreme_fare_gt500"),
        ]
    if has_tip:
        exprs.append((pl.col("tip_amount") < 0).sum().alias("negative_tip"))
    if has_total:
        exprs.append((pl.col("total_amount") <= 0).sum().alias("non_positive_total"))
    if has_pass:
        exprs.append((pl.col("passenger_count") == 0).sum().alias("zero_passengers"))
    if has_rate:
        exprs.append((pl.col("RatecodeID") == 99).sum().alias("ratecode_99"))
    if has_pay and has_pass:
        exprs.append(((pl.col("payment_type") == 0) & pl.col("passenger_count").is_null()).sum().alias("flex_fare_mnar_rows"))
    if has_dist and has_fare:
        exprs.append(((pl.col("trip_distance") == 0) & (pl.col("fare_amount") > 20)).sum().alias("zero_dist_high_fare"))
    if has_pay and has_tip:
        exprs += [
            (pl.col("payment_type") == 1).sum().alias("cc_trips"),
            ((pl.col("payment_type") == 1) & (pl.col("tip_amount") >= 10.0)).sum().alias("cc_high_tip_10"),
            ((pl.col("payment_type") == 1) & (pl.col("tip_amount") == 0.0)).sum().alias("cc_zero_tip"),
            pl.col("payment_type").is_in([3, 4]).sum().alias("dispute_nocharge"),
        ]

    stats_df = (
        lf.with_columns(dur_expr.alias("_dur_min"))
        .with_columns(spd_expr.alias("_spd_mph"))
        .select(exprs)
        .collect()
    )
    row = stats_df.to_dicts()[0]
    n_rows = int(row["n_rows"])

    missing_df = lf.select([pl.col(c).null_count().alias(c) for c in col_names]).collect()
    missing_dict = {c: int(missing_df[c][0]) for c in col_names}

    # Exact duplicate count, rows-with-null count & 12-row preview
    df_full = _read_table(path_str)
    n_unique_exact = df_full.unique().height
    n_duplicates = n_rows - n_unique_exact
    n_rows_with_null = int(df_full.select(pl.any_horizontal(pl.all().is_null()).sum()).item()) if n_rows > 0 else 0
    preview_rows = df_full.head(12).to_pandas().astype(str).to_dict(orient="records")
    del df_full

    total_cells = max(n_rows * len(col_names), 1)
    total_missing = sum(missing_dict.values())
    completeness = 1.0 - (total_missing / total_cells)

    accuracy_issues = (
        row.get("non_positive_distance", 0)
        + row.get("extreme_distance_gt100", 0)
        + row.get("non_positive_fare", 0)
        + row.get("extreme_fare_gt500", 0)
        + row.get("negative_tip", 0)
    )
    accuracy = max(0.0, 1.0 - (accuracy_issues / max(n_rows * 3, 1)))

    validity_issues = (
        row.get("non_positive_duration", 0)
        + row.get("extreme_duration_gt180", 0)
        + row.get("ratecode_99", 0)
        + row.get("zero_passengers", 0)
    )
    validity = max(0.0, 1.0 - (validity_issues / max(n_rows * 2, 1)))

    consistency = max(0.0, 1.0 - (row.get("zero_dist_high_fare", 0) / max(n_rows, 1)))
    uniqueness = 1.0 - (n_duplicates / max(n_rows, 1))
    timeliness = 1.0 - (row.get("out_of_month_pickup", 0) / max(n_rows, 1))

    def _role_of(col: str) -> str:
        if col in ("tpep_pickup_datetime", "tpep_dropoff_datetime"):
            return "Horodatage → calcule duration_min"
        if col in ("PULocationID", "DOLocationID"):
            return "Zone / Cluster géo (Analyse)"
        if col in ("tip_amount", "total_amount", "fare_amount"):
            return "Tarif / Exclue en pré-trajet (Anti-fuite)"
        return "Variable d'analyse (X)"

    variable_roles = [
        {
            "Colonne": c,
            "Type Polars": str(schema[c]),
            "Manquants (%)": round(missing_dict[c] / max(n_rows, 1) * 100, 2),
            "Rôle KDD": _role_of(c),
        }
        for c in col_names
    ]

    cc_trips = int(row.get("cc_trips", 0))
    return {
        "file_name": p.name,
        "file_size_mb": round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else 0.0,
        "dominant_month": dominant_ym,
        "n_rows": n_rows,
        "n_cols": len(col_names),
        "n_zones_pu": int(row.get("n_zones_pu", 0)),
        "columns": col_names,
        "dtypes": {c: str(schema[c]) for c in col_names},
        "n_duplicates": int(n_duplicates),
        "n_rows_with_null": n_rows_with_null,
        "rows_with_null_pct": round(n_rows_with_null / max(n_rows, 1) * 100, 2),
        "missing_counts": missing_dict,
        "missing_pct": {c: round(v / max(n_rows, 1) * 100, 2) for c, v in missing_dict.items()},
        "pickup_min": str(row.get("pickup_min", "-")),
        "pickup_max": str(row.get("pickup_max", "-")),
        "dropoff_min": str(row.get("dropoff_min", "-")),
        "dropoff_max": str(row.get("dropoff_max", "-")),
        "anomalies": {
            "out_of_month_pickup": int(row.get("out_of_month_pickup", 0)),
            "negative_duration": int(row.get("negative_duration", 0)),
            "zero_duration": int(row.get("zero_duration", 0)),
            "non_positive_duration": int(row.get("non_positive_duration", 0)),
            "extreme_duration_gt180": int(row.get("extreme_duration_gt180", 0)),
            "non_positive_distance": int(row.get("non_positive_distance", 0)),
            "extreme_distance_gt100": int(row.get("extreme_distance_gt100", 0)),
            "extreme_speed_gt80": int(row.get("extreme_speed_gt80", 0)),
            "extreme_speed_gt100": int(row.get("extreme_speed_gt100", 0)),
            "non_positive_fare": int(row.get("non_positive_fare", 0)),
            "extreme_fare_gt500": int(row.get("extreme_fare_gt500", 0)),
            "negative_tip": int(row.get("negative_tip", 0)),
            "non_positive_total": int(row.get("non_positive_total", 0)),
            "zero_passengers": int(row.get("zero_passengers", 0)),
            "ratecode_99": int(row.get("ratecode_99", 0)),
            "flex_fare_mnar_rows": int(row.get("flex_fare_mnar_rows", 0)),
            "zero_dist_high_fare": int(row.get("zero_dist_high_fare", 0)),
        },
        "target_overview": {
            "cc_trips": cc_trips,
            "cc_high_tip_10": int(row.get("cc_high_tip_10", 0)),
            "cc_high_tip_pct": round(row.get("cc_high_tip_10", 0) / max(cc_trips, 1) * 100, 2),
            "cc_zero_tip": int(row.get("cc_zero_tip", 0)),
            "cc_zero_tip_pct": round(row.get("cc_zero_tip", 0) / max(cc_trips, 1) * 100, 2),
            "dispute_nocharge": int(row.get("dispute_nocharge", 0)),
        },
        "quality_dimensions": {
            "Complétude": round(completeness * 100, 2),
            "Exactitude": round(accuracy * 100, 2),
            "Validité": round(validity * 100, 2),
            "Cohérence": round(consistency * 100, 2),
            "Unicité": round(uniqueness * 100, 2),
            "Actualité": round(timeliness * 100, 2),
        },
        "variable_roles": variable_roles,
        "preview_rows": preview_rows,
        "contract": validate_data_contract(path_str),
    }


PROTECTED_CORE_COLUMNS = {
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "duration_min",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "fare_amount",
}


def load_clean_polars(
    parquet_path: str | Path,
    filter_credit_card: bool = False,
    drop_duplicates: bool = True,
    filter_dominant_month: bool = True,
    min_duration: float = 1.0,
    max_duration: float = 180.0,
    min_distance: float = 0.0,
    max_distance: float = 100.0,
    min_speed: float = 0.5,
    max_speed: float = 80.0,
    enforce_financial_rules: bool = True,
    convert_sentinels: bool = True,
    drop_col_missing_pct: float = 100.0,
    protect_core_cols: bool = True,
    row_missing_action: str = "keep",
    max_row_missing_pct: float = 50.0,
    drop_any_null_threshold_pct: float = 5.0,
) -> Tuple[pl.DataFrame, List[Dict[str, Any]]]:
    """Load Parquet/CSV via Polars and apply parameterized deterministic cleaning rules."""
    audit_log: List[Dict[str, Any]] = []
    lf = _scan_table(parquet_path)
    m_start, m_end, dominant_ym = _detect_dominant_month(lf)
    df_pl = lf.collect()
    col_set = set(df_pl.columns)

    n_start = df_pl.height
    audit_log.append({"etape": "0. Chargement brut", "lignes_restantes": n_start, "supprimees": 0})

    # 1. Exact duplicates
    if drop_duplicates:
        df_pl = df_pl.unique(maintain_order=True)
    n_after_dup = df_pl.height
    audit_log.append(
        {
            "etape": "1. Suppression doublons exacts" if drop_duplicates else "1. Doublons conservés (option utilisateur)",
            "lignes_restantes": n_after_dup,
            "supprimees": n_start - n_after_dup,
        }
    )

    # 2. Compute duration_min deterministically
    if {"tpep_pickup_datetime", "tpep_dropoff_datetime"}.issubset(col_set):
        df_pl = df_pl.with_columns(
            (
                (pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime"))
                .dt.total_seconds()
                .cast(pl.Float64)
                / 60.0
            ).alias("duration_min")
        )

    # 3. Temporal scope & plausible duration
    n_prev = df_pl.height
    temp_cond = pl.lit(True)
    if "tpep_pickup_datetime" in col_set and filter_dominant_month and dominant_ym != "N/A":
        temp_cond = temp_cond & (
            (pl.col("tpep_pickup_datetime") >= m_start)
            & (pl.col("tpep_pickup_datetime") < m_end)
        )
    if "duration_min" in df_pl.columns:
        temp_cond = temp_cond & (
            (pl.col("duration_min") > float(min_duration))
            & (pl.col("duration_min") <= float(max_duration))
        )
    df_pl = df_pl.filter(temp_cond)
    audit_log.append(
        {
            "etape": f"2. Règle temporelle ({dominant_ym} & durée ∈ ]{min_duration:g}, {max_duration:g}] min)",
            "lignes_restantes": df_pl.height,
            "supprimees": n_prev - df_pl.height,
        }
    )

    # 4. Physical & financial domain rules
    n_prev = df_pl.height
    dom_cond = pl.lit(True)
    if "trip_distance" in col_set:
        dom_cond = dom_cond & (
            (pl.col("trip_distance") > float(min_distance))
            & (pl.col("trip_distance") <= float(max_distance))
        )
    if enforce_financial_rules:
        if "fare_amount" in col_set:
            dom_cond = dom_cond & (pl.col("fare_amount") > 0.0) & (pl.col("fare_amount") <= 500.0)
        if "tip_amount" in col_set:
            dom_cond = dom_cond & (pl.col("tip_amount") >= 0.0) & (pl.col("tip_amount") <= 200.0)
        if "total_amount" in col_set:
            dom_cond = dom_cond & (pl.col("total_amount") > 0.0)
        if "extra" in col_set:
            dom_cond = dom_cond & (pl.col("extra") >= 0.0)
        if "tolls_amount" in col_set:
            dom_cond = dom_cond & (pl.col("tolls_amount") >= 0.0)
    df_pl = df_pl.filter(dom_cond)
    audit_log.append(
        {
            "etape": f"3. Règles domaine (distance ∈ ]{min_distance:g}, {max_distance:g}] mi"
            + (", tarifs > 0)" if enforce_financial_rules else ")"),
            "lignes_restantes": df_pl.height,
            "supprimees": n_prev - df_pl.height,
        }
    )

    # 5. Speed sanity check
    if {"trip_distance", "duration_min"}.issubset(set(df_pl.columns)):
        df_pl = df_pl.with_columns(
            (pl.col("trip_distance") / (pl.col("duration_min") / 60.0)).alias("speed_mph")
        )
        n_prev = df_pl.height
        df_pl = df_pl.filter(
            (pl.col("speed_mph") > float(min_speed)) & (pl.col("speed_mph") <= float(max_speed))
        )
        audit_log.append(
            {
                "etape": f"4. Cohérence vitesse ({min_speed:g} < speed_mph ≤ {max_speed:g} mph)",
                "lignes_restantes": df_pl.height,
                "supprimees": n_prev - df_pl.height,
            }
        )

    # 6. Normalize sentinel / invalid codes -> null (imputed later inside Pipeline on Train only!)
    if convert_sentinels:
        sent_exprs = []
        if "RatecodeID" in col_set:
            sent_exprs.append(
                pl.when(pl.col("RatecodeID") == 99).then(None).otherwise(pl.col("RatecodeID")).alias("RatecodeID")
            )
        if "passenger_count" in col_set:
            sent_exprs.append(
                pl.when((pl.col("passenger_count") <= 0) | (pl.col("passenger_count") > 6))
                .then(None)
                .otherwise(pl.col("passenger_count"))
                .alias("passenger_count")
            )
        for fee_col in ("congestion_surcharge", "Airport_fee", "cbd_congestion_fee"):
            if fee_col in col_set:
                sent_exprs.append(
                    pl.when(pl.col(fee_col) < 0).then(None).otherwise(pl.col(fee_col)).alias(fee_col)
                )
        if sent_exprs:
            df_pl = df_pl.with_columns(sent_exprs)
    audit_log.append(
        {
            "etape": "5. Conversion sentinelles (Ratecode=99, passagers=0) → NaN" if convert_sentinels else "5. Sentinelles non converties",
            "lignes_restantes": df_pl.height,
            "supprimees": 0,
        }
    )

    # 6. Suppression de colonnes dépassant le seuil de valeurs manquantes (%)
    dropped_cols: List[str] = []
    if float(drop_col_missing_pct) < 100.0 and df_pl.height > 0:
        n_curr = df_pl.height
        null_counts = df_pl.select([pl.col(c).null_count().alias(c) for c in df_pl.columns]).to_dicts()[0]
        candidates = [
            c
            for c, cnt in null_counts.items()
            if (cnt / n_curr * 100.0) >= float(drop_col_missing_pct)
            and (not protect_core_cols or c not in PROTECTED_CORE_COLUMNS)
        ]
        if candidates and (len(df_pl.columns) - len(candidates) >= 1):
            dropped_cols = candidates
            df_pl = df_pl.drop(dropped_cols)
    if float(drop_col_missing_pct) < 100.0:
        drop_label = ", ".join(dropped_cols) if dropped_cols else "aucune"
        audit_log.append(
            {
                "etape": f"6. Suppression colonnes (NaN ≥ {drop_col_missing_pct:g}%) : {drop_label}",
                "lignes_restantes": df_pl.height,
                "supprimees": 0,
                "colonnes_supprimees": dropped_cols,
            }
        )

    # 7. Gestion des lignes contenant des valeurs manquantes (selon stratégie / seuil %)
    n_prev = df_pl.height
    if row_missing_action == "drop_all_any_null" and n_prev > 0:
        df_pl = df_pl.drop_nulls()
        audit_log.append(
            {
                "etape": "7. Suppression lignes avec ≥ 1 NaN (dropna strict)",
                "lignes_restantes": df_pl.height,
                "supprimees": n_prev - df_pl.height,
            }
        )
    elif row_missing_action == "drop_above_pct" and n_prev > 0:
        n_cols_now = max(len(df_pl.columns), 1)
        row_miss_pct_expr = (
            pl.sum_horizontal(pl.all().is_null().cast(pl.Float64)) / float(n_cols_now) * 100.0
        )
        df_pl = df_pl.filter(row_miss_pct_expr < float(max_row_missing_pct))
        audit_log.append(
            {
                "etape": f"7. Suppression lignes si NaN ≥ {max_row_missing_pct:g}% des colonnes",
                "lignes_restantes": df_pl.height,
                "supprimees": n_prev - df_pl.height,
            }
        )
    elif row_missing_action == "drop_if_dataset_pct_below" and n_prev > 0:
        n_rows_null = int(df_pl.select(pl.any_horizontal(pl.all().is_null()).sum()).item())
        pct_rows_null = n_rows_null / n_prev * 100.0
        if pct_rows_null <= float(drop_any_null_threshold_pct):
            df_pl = df_pl.drop_nulls()
            msg = f"7. Suppression lignes NaN (taux {pct_rows_null:.1f}% ≤ {drop_any_null_threshold_pct:g}%)"
        else:
            msg = f"7. Lignes NaN conservées pour imputation ({pct_rows_null:.1f}% > seuil {drop_any_null_threshold_pct:g}%)"
        audit_log.append(
            {
                "etape": msg,
                "lignes_restantes": df_pl.height,
                "supprimees": n_prev - df_pl.height,
            }
        )
    else:
        audit_log.append(
            {
                "etape": "7. Lignes incomplètes conservées (imputation Médiane/Moyenne/Mode sur Train seul)",
                "lignes_restantes": df_pl.height,
                "supprimees": 0,
            }
        )

    # 8. Optional target scope filter (e.g., Credit Card trips for reliable tip telemetry)
    if filter_credit_card and "payment_type" in df_pl.columns:
        n_prev = df_pl.height
        df_pl = df_pl.filter(pl.col("payment_type") == 1)
        audit_log.append(
            {
                "etape": "8. Sélection périmètre Carte Bancaire (payment_type == 1)",
                "lignes_restantes": df_pl.height,
                "supprimees": n_prev - df_pl.height,
            }
        )

    return df_pl, audit_log


def compute_variable_analysis_table(
    source: str | Path | pl.DataFrame | pd.DataFrame,
    col_drop_pct: float = 50.0,
    row_drop_threshold_pct: float = 5.0,
    skew_threshold: float = 0.5,
    sample_for_stats: int = 80000,
) -> pd.DataFrame:
    """Compute Ch. 02 statistical analysis (mean vs median, skewness, mode, % missing) per column."""
    if isinstance(source, (str, Path)):
        df_pl = _read_table(source)
    elif isinstance(source, pd.DataFrame):
        df_pl = pl.from_pandas(source)
    else:
        df_pl = source

    n_total = max(df_pl.height, 1)
    samp_pd = (
        df_pl.sample(n=min(sample_for_stats, df_pl.height), seed=42).to_pandas()
        if df_pl.height > 0
        else pd.DataFrame(columns=df_pl.columns)
    )

    rows: List[Dict[str, Any]] = []
    for col in df_pl.columns:
        dtype_str = str(df_pl.schema[col]).lower()
        n_miss = int(df_pl[col].null_count())
        pct_miss = round(n_miss / n_total * 100.0, 2)
        is_dt = "datetime" in dtype_str or "date" in dtype_str
        is_num = any(k in dtype_str for k in ("int", "float", "decimal")) and not col.endswith("ID")

        if is_dt:
            nature = "Temporelle"
            mean_v = median_v = std_v = skew_v = None
            mode_v = "-"
        elif is_num:
            nature = "Quantitative"
            non_null = df_pl[col].drop_nulls().cast(pl.Float64)
            mean_v = round(float(non_null.mean()), 3) if non_null.len() > 0 else None
            median_v = round(float(non_null.median()), 3) if non_null.len() > 0 else None
            std_v = round(float(non_null.std()), 3) if non_null.len() > 1 else None
            s_pd = pd.to_numeric(samp_pd[col], errors="coerce").dropna() if col in samp_pd.columns else pd.Series(dtype=float)
            skew_v = round(float(s_pd.skew()), 3) if len(s_pd) >= 3 and s_pd.nunique() > 1 else 0.0
            mode_s = s_pd.mode()
            mode_v = f"{float(mode_s.iloc[0]):.2f}" if not mode_s.empty else "-"
        else:
            nature = "Qualitative / ID"
            mean_v = median_v = std_v = skew_v = None
            if col in samp_pd.columns and not samp_pd[col].dropna().empty:
                mode_v = str(samp_pd[col].dropna().mode().iloc[0])
            else:
                mode_v = "-"

        # Course recommendation (Chapter 02 Slide 34 & 37)
        if pct_miss >= float(col_drop_pct):
            rec = f"🗑️ Supprimer colonne (≥ {col_drop_pct:g}%)"
        elif pct_miss == 0.0:
            rec = "✅ Complète (0% NaN)"
        elif pct_miss <= float(row_drop_threshold_pct) and nature != "Temporelle":
            if nature == "Quantitative" and skew_v is not None and abs(skew_v) > float(skew_threshold):
                rec = f"✂️ Dropna acceptable (≤ {row_drop_threshold_pct:g}%) ou Médiane"
            else:
                rec = f"✂️ Dropna acceptable (≤ {row_drop_threshold_pct:g}%) ou Imputer"
        elif nature == "Qualitative / ID":
            rec = "🏷️ Imputer Mode ou Constante « Inconnue »"
        elif skew_v is not None and abs(skew_v) > float(skew_threshold):
            rec = "📊 Imputer par Médiane (asymétrique / moyenne ≠ médiane)"
        else:
            rec = "📏 Imputer par Moyenne (distribution symétrique)"

        rows.append(
            {
                "Variable": col,
                "Nature": nature,
                "Manquants": n_miss,
                "% Manquants": pct_miss,
                "Moyenne": mean_v,
                "Médiane": median_v,
                "Écart-type": std_v,
                "Asymétrie (Skew)": skew_v,
                "Mode": mode_v,
                "Recommandation Cours (Ch. 02)": rec,
            }
        )

    return pd.DataFrame(rows)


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


def compute_sampling_fidelity_mad(
    pop_df: pd.DataFrame,
    samp_df: pd.DataFrame,
    pu_col: str = "PULocationID",
) -> Dict[str, Any]:
    """Compute Mean Absolute Difference (MAD) on hours, weekdays, and zone coverage."""
    res: Dict[str, Any] = {}
    if "tpep_pickup_datetime" in pop_df.columns and "tpep_pickup_datetime" in samp_df.columns:
        dt_p = pd.to_datetime(pop_df["tpep_pickup_datetime"])
        dt_s = pd.to_datetime(samp_df["tpep_pickup_datetime"])
        hp = dt_p.dt.hour.value_counts(normalize=True).reindex(range(24), fill_value=0.0)
        hs = dt_s.dt.hour.value_counts(normalize=True).reindex(range(24), fill_value=0.0)
        dp = dt_p.dt.dayofweek.value_counts(normalize=True).reindex(range(7), fill_value=0.0)
        ds = dt_s.dt.dayofweek.value_counts(normalize=True).reindex(range(7), fill_value=0.0)
        res["mad_hours_pct"] = round(float((hp - hs).abs().mean() * 100), 4)
        res["mad_days_pct"] = round(float((dp - ds).abs().mean() * 100), 4)
    else:
        res["mad_hours_pct"] = 0.0
        res["mad_days_pct"] = 0.0

    if pu_col in pop_df.columns and pu_col in samp_df.columns:
        z_pop = int(pop_df[pu_col].nunique())
        z_samp = int(samp_df[pu_col].nunique())
        res["n_zones_pop"] = z_pop
        res["n_zones_sample"] = z_samp
        res["zones_coverage_pct"] = round(z_samp / max(z_pop, 1) * 100, 2)
    else:
        res["n_zones_pop"] = 0
        res["n_zones_sample"] = 0
        res["zones_coverage_pct"] = 100.0
    return res


def compare_sampling_methods(
    df: pd.DataFrame,
    target_series: pd.Series,
    n_samples: int = 20000,
    cluster_col: str = "PULocationID",
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare representativeness (including MAD Hours/Days) of all 4 Chapter 3 sampling techniques."""
    work = df.copy()
    work["_target"] = target_series.values
    if "tpep_pickup_datetime" in work.columns:
        dt_w = pd.to_datetime(work["tpep_pickup_datetime"])
        work["_temporal_stratum"] = (
            dt_w.dt.hour.to_numpy(dtype=np.int16) * np.int16(7)
            + dt_w.dt.dayofweek.to_numpy(dtype=np.int16)
        )
    else:
        work["_temporal_stratum"] = work["VendorID"] if "VendorID" in work.columns else 0

    pop_rate = float(work["_target"].mean())
    pop_dist = float(work["trip_distance"].mean()) if "trip_distance" in work.columns else 0.0
    pop_fare = float(work["fare_amount"].mean()) if "fare_amount" in work.columns else 0.0
    pop_dur = float(work["duration_min"].mean()) if "duration_min" in work.columns else 0.0
    n_pop_zones = int(work[cluster_col].nunique()) if cluster_col in work.columns else 0

    rows = [
        {
            "Méthode": "Population Complète (Référence)",
            "Effectif": len(work),
            "Taux Cible / Moyenne": round(pop_rate, 4),
            "Écart Cible": 0.0,
            "MAD Heures (pts %)": 0.0,
            "MAD Jours (pts %)": 0.0,
            "Zones Couvertes": f"{n_pop_zones}/{n_pop_zones}" if n_pop_zones else "N/A",
            "Durée Moy. (min)": round(pop_dur, 2),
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
        strata = "_target" if work["_target"].nunique() <= 10 else "_temporal_stratum"
        samp = sample_dataset(
            work,
            n_samples=min(n_samples, len(work)),
            method=key,
            strata_col=strata,
            cluster_col=cluster_col,
            random_state=random_state,
        )
        t_rate = float(samp["_target"].mean())
        mad = compute_sampling_fidelity_mad(work, samp, pu_col=cluster_col)
        rows.append(
            {
                "Méthode": label,
                "Effectif": len(samp),
                "Taux Cible / Moyenne": round(t_rate, 4),
                "Écart Cible": round(abs(t_rate - pop_rate), 5),
                "MAD Heures (pts %)": mad["mad_hours_pct"],
                "MAD Jours (pts %)": mad["mad_days_pct"],
                "Zones Couvertes": f"{mad['n_zones_sample']}/{mad['n_zones_pop']}" if mad["n_zones_pop"] else "N/A",
                "Durée Moy. (min)": round(float(samp["duration_min"].mean()), 2) if "duration_min" in samp.columns else 0.0,
                "Distance Moy. (mi)": round(float(samp["trip_distance"].mean()), 3) if "trip_distance" in samp.columns else 0.0,
                "Fare Moy. ($)": round(float(samp["fare_amount"].mean()), 2) if "fare_amount" in samp.columns else 0.0,
            }
        )

    return pd.DataFrame(rows)
