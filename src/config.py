"""Configuration, schema contracts, domain dictionaries, and target definitions."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Candidate paths where yellow_tripdata_2025-01 (1).parquet may live
DEFAULT_PARQUET_CANDIDATES: List[Path] = [
    PROJECT_ROOT / "data" / "yellow_tripdata_2025-01 (1).parquet",
    PROJECT_ROOT / "yellow_tripdata_2025-01 (1).parquet",
    PROJECT_ROOT.parent / "yellow_tripdata_2025-01 (1).parquet",
    Path(r"c:\Users\hp\Downloads\yellow_tripdata_2025-01 (1).parquet"),
]

NYC_TLC_PARQUET_URL = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet"
)

# Expected Data Contract for NYC Yellow Taxi 2025-01
EXPECTED_SCHEMA: Dict[str, str] = {
    "VendorID": "integer",
    "tpep_pickup_datetime": "datetime",
    "tpep_dropoff_datetime": "datetime",
    "passenger_count": "numeric",
    "trip_distance": "numeric",
    "RatecodeID": "numeric",
    "store_and_fwd_flag": "string",
    "PULocationID": "integer",
    "DOLocationID": "integer",
    "payment_type": "integer",
    "fare_amount": "numeric",
    "extra": "numeric",
    "mta_tax": "numeric",
    "tip_amount": "numeric",
    "tolls_amount": "numeric",
    "improvement_surcharge": "numeric",
    "total_amount": "numeric",
    "congestion_surcharge": "numeric",
    "Airport_fee": "numeric",
    "cbd_congestion_fee": "numeric",
}

VENDOR_LABELS: Dict[int, str] = {
    1: "Creative Mobile Technologies (CMT)",
    2: "Curb Mobility / VeriFone",
    6: "Myle Technologies",
    7: "Helix",
}

RATECODE_LABELS: Dict[int, str] = {
    1: "Tarif Standard",
    2: "JFK (Forfait)",
    3: "Newark (EWR)",
    4: "Nassau / Westchester",
    5: "Tarif Négocié",
    6: "Course Partagée",
    99: "Invalide / Null (99)",
}

PAYMENT_LABELS: Dict[int, str] = {
    0: "Flex Fare (E-Hail)",
    1: "Carte Bancaire",
    2: "Espèces (Cash)",
    3: "Gratuit (No Charge)",
    4: "Litige (Dispute)",
    5: "Inconnu",
    6: "Course Annulée",
}

# JFK (132), LaGuardia (138), Newark (1)
AIRPORT_ZONE_IDS: List[int] = [1, 132, 138]

# Feature sets explicitly separated to guarantee ZERO data leakage
FEATURE_SETS = {
    "classification_high_tip": {
        "task_type": "classification",
        "title": "Pourboire Élevé (tip_amount ≥ 10 $)",
        "description": (
            "Prédire les courses carte bancaire avec pourboire généreux (≥ 10 $) — "
            "classe minoritaire déséquilibrée (~7.4%). Exclusion stricte de tip_amount, "
            "total_amount et fare_amount pour prévenir toute fuite de cible."
        ),
        "filter_credit_card": True,
        "positive_label": "Pourboire ≥ 10 $",
        "negative_label": "Pourboire < 10 $",
        "numeric_features": [
            "passenger_count",
            "trip_distance",
            "duration_min",
            "speed_mph",
            "extra",
            "tolls_amount",
            "congestion_surcharge",
            "Airport_fee",
            "cbd_congestion_fee",
            "pickup_hour",
            "pickup_dayofweek",
            "pickup_day",
            "hour_sin",
            "hour_cos",
            "same_zone",
            "is_weekend",
            "is_rush_hour",
            "is_night",
            "is_airport_zone",
            "has_tolls",
        ],
        "zone_features": [
            "PULocationID",
            "DOLocationID",
        ],
        "categorical_features": [
            "VendorID",
            "RatecodeID",
            "store_and_fwd_flag",
        ],
    },
    "classification_zero_tip": {
        "task_type": "classification",
        "title": "Absence de Pourboire (tip_amount = 0 $)",
        "description": (
            "Prédire les courses carte bancaire sans pourboire (0 $) — classe rare "
            "très déséquilibrée (~5.6%) illustrant le piège de l'Accuracy (94.4%)."
        ),
        "filter_credit_card": True,
        "positive_label": "Aucun Pourboire (0 $)",
        "negative_label": "Avec Pourboire (> 0 $)",
        "numeric_features": [
            "passenger_count",
            "trip_distance",
            "duration_min",
            "speed_mph",
            "fare_amount",
            "extra",
            "tolls_amount",
            "congestion_surcharge",
            "Airport_fee",
            "cbd_congestion_fee",
            "pickup_hour",
            "pickup_dayofweek",
            "pickup_day",
            "hour_sin",
            "hour_cos",
            "same_zone",
            "is_weekend",
            "is_rush_hour",
            "is_night",
            "is_airport_zone",
            "has_tolls",
        ],
        "zone_features": [
            "PULocationID",
            "DOLocationID",
        ],
        "categorical_features": [
            "VendorID",
            "RatecodeID",
            "store_and_fwd_flag",
        ],
    },
    "regression_fare": {
        "task_type": "regression",
        "title": "Prédiction du Tarif de Course (fare_amount en $)",
        "description": (
            "Estimer le montant de base du compteur (fare_amount) à partir des "
            "caractéristiques géométriques, temporelles et géographiques du trajet "
            "(Chapitre 5 du cours). Exclusion stricte de total_amount et tip_amount."
        ),
        "filter_credit_card": False,
        "target_col": "fare_amount",
        "target_unit": "$",
        "numeric_features": [
            "passenger_count",
            "trip_distance",
            "duration_min",
            "speed_mph",
            "pickup_hour",
            "pickup_dayofweek",
            "pickup_day",
            "hour_sin",
            "hour_cos",
            "same_zone",
            "is_weekend",
            "is_rush_hour",
            "is_night",
            "is_airport_zone",
            "is_flex_fare_missing",
        ],
        "zone_features": [
            "PULocationID",
            "DOLocationID",
        ],
        "zone_target_features": [],
        "categorical_features": [
            "VendorID",
            "RatecodeID",
            "store_and_fwd_flag",
        ],
    },
    "regression_duration_pretrip": {
        "task_type": "regression",
        "title": "Durée de Trajet au Départ (duration_min — Sans distance)",
        "description": (
            "Sujet issu de NYC_Taxi_Data_Mining_Platform : prédire la durée (minutes) "
            "strictement au départ à partir de l'origine, la destination, l'heure et le jour "
            "(zéro fuite : exclusion totale de trip_distance, speed_mph et fare_amount)."
        ),
        "filter_credit_card": False,
        "target_col": "duration_min",
        "target_unit": "min",
        "numeric_features": [
            "passenger_count",
            "pickup_hour",
            "pickup_dayofweek",
            "pickup_day",
            "hour_sin",
            "hour_cos",
            "same_zone",
            "is_weekend",
            "is_rush_hour",
            "is_night",
            "is_airport_zone",
        ],
        "zone_features": [
            "PULocationID",
            "DOLocationID",
        ],
        "zone_target_features": [
            "PULocationID",
            "DOLocationID",
            "pu_do_pair",
        ],
        "categorical_features": [
            "VendorID",
            "RatecodeID",
        ],
    },
    "regression_duration_posttrip": {
        "task_type": "regression",
        "title": "Durée de Trajet A Posteriori (duration_min — Avec distance)",
        "description": (
            "Analyse a posteriori (avec trip_distance connue, sans speed_mph ni tarifs) "
            "pour quantifier l'apport explicatif de la distance réelle sur la durée du trajet."
        ),
        "filter_credit_card": False,
        "target_col": "duration_min",
        "target_unit": "min",
        "numeric_features": [
            "trip_distance",
            "passenger_count",
            "pickup_hour",
            "pickup_dayofweek",
            "pickup_day",
            "hour_sin",
            "hour_cos",
            "same_zone",
            "is_weekend",
            "is_rush_hour",
            "is_night",
            "is_airport_zone",
        ],
        "zone_features": [
            "PULocationID",
            "DOLocationID",
        ],
        "zone_target_features": [
            "PULocationID",
            "DOLocationID",
            "pu_do_pair",
        ],
        "categorical_features": [
            "VendorID",
            "RatecodeID",
        ],
    },
}


def resolve_parquet_path(custom_path: str | Path | None = None) -> Path | None:
    """Locate the NYC Taxi 2025-01 parquet file across known locations."""
    if custom_path is not None:
        p = Path(custom_path)
        if p.exists():
            return p
    for candidate in DEFAULT_PARQUET_CANDIDATES:
        if candidate.exists():
            return candidate
    return None
