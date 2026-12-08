"""Unit tests and strict anti-data-leakage verification for the Data Mining pipeline."""

from __future__ import annotations

import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import FEATURE_SETS
from src.data_engineering import sample_dataset
from src.evaluation import compute_classification_metrics, compute_regression_metrics
from src.feature_engineering import build_trip_features, prepare_modeling_data
from src.modeling import build_full_pipeline
from src.preprocessing import IQROutlierCapper, ZoneFrequencyEncoder, build_preprocessor


def _make_synthetic_taxi_df(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    base_dt = datetime(2025, 1, 10, 8, 0)
    pickups = [base_dt + timedelta(minutes=int(i * 7)) for i in range(n)]
    durations = rng.uniform(4.0, 45.0, size=n)
    dropoffs = [p + timedelta(minutes=float(d)) for p, d in zip(pickups, durations)]
    dist = rng.uniform(0.8, 18.0, size=n)
    fare = 3.0 + 2.8 * dist + 0.3 * durations
    # Make ~15% high tip
    tip = np.where(dist > 13.5, rng.uniform(10.0, 18.0, size=n), rng.uniform(1.0, 5.0, size=n))
    return pd.DataFrame(
        {
            "VendorID": rng.choice([1, 2], size=n),
            "tpep_pickup_datetime": pickups,
            "tpep_dropoff_datetime": dropoffs,
            "passenger_count": rng.choice([1.0, 2.0, np.nan], size=n, p=[0.7, 0.2, 0.1]),
            "trip_distance": dist,
            "duration_min": durations,
            "speed_mph": dist / (durations / 60.0),
            "RatecodeID": rng.choice([1.0, 2.0, np.nan], size=n, p=[0.8, 0.1, 0.1]),
            "store_and_fwd_flag": rng.choice(["N", "Y", None], size=n, p=[0.8, 0.1, 0.1]),
            "PULocationID": rng.integers(100, 150, size=n),
            "DOLocationID": rng.integers(100, 150, size=n),
            "payment_type": np.ones(n, dtype=int),
            "fare_amount": fare,
            "extra": rng.choice([0.0, 2.5], size=n),
            "mta_tax": np.full(n, 0.5),
            "tip_amount": tip,
            "tolls_amount": np.where(dist > 14.0, 6.94, 0.0),
            "improvement_surcharge": np.full(n, 1.0),
            "total_amount": fare + tip + 1.5,
            "congestion_surcharge": np.full(n, 2.5),
            "Airport_fee": np.where(dist > 15.0, 1.75, 0.0),
            "cbd_congestion_fee": np.full(n, 0.75),
        }
    )


class TestDataMiningPipeline(unittest.TestCase):
    def test_no_target_leakage_in_feature_columns(self):
        df = _make_synthetic_taxi_df(200)
        for task_key in FEATURE_SETS:
            X, y, _ = prepare_modeling_data(df, task_key=task_key)
            self.assertNotIn("tip_amount", X.columns)
            self.assertNotIn("total_amount", X.columns)
            if task_key in ("classification_high_tip", "regression_fare"):
                self.assertNotIn("fare_amount", X.columns)
            if task_key == "regression_duration_pretrip":
                for forbidden in ("duration_min", "trip_distance", "speed_mph", "fare_amount"):
                    self.assertNotIn(forbidden, X.columns)
                self.assertIn("pu_do_pair", X.columns)
            if task_key == "regression_duration_posttrip":
                for forbidden in ("duration_min", "speed_mph", "fare_amount"):
                    self.assertNotIn(forbidden, X.columns)
                self.assertIn("trip_distance", X.columns)
                self.assertIn("pu_do_pair", X.columns)
            self.assertEqual(len(X), len(y))

    def test_iqr_capper_learns_only_from_train(self):
        X_train = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
        X_test = np.array([[1000.0]])  # Extreme outlier in test should NOT move train bounds
        capper = IQROutlierCapper(factor=1.5, skip_binary=False)
        capper.fit(X_train)
        # Q1=2, Q3=4, IQR=2 -> upper = 4 + 1.5*2 = 7.0
        self.assertAlmostEqual(capper.bounds_[0][1], 7.0)
        transformed = capper.transform(X_test)
        self.assertAlmostEqual(float(transformed[0, 0]), 7.0)

    def test_zone_frequency_encoder_handles_unseen_test_zones(self):
        X_tr = pd.DataFrame({"PULocationID": [10, 10, 20], "DOLocationID": [30, 30, 40]})
        X_te = pd.DataFrame({"PULocationID": [999], "DOLocationID": [888]})
        enc = ZoneFrequencyEncoder().fit(X_tr)
        out = enc.transform(X_te)
        self.assertEqual(out.shape, (1, 2))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertTrue(np.all(out > 0))

    def test_end_to_end_imbalanced_pipeline_never_resamples_test(self):
        df = _make_synthetic_taxi_df(300)
        cfg = FEATURE_SETS["classification_high_tip"]
        X, y, _ = prepare_modeling_data(df, task_key="classification_high_tip")
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

        prep = build_preprocessor(
            cfg["numeric_features"], cfg["zone_features"], cfg["categorical_features"]
        )
        pipe = build_full_pipeline(
            preprocessor=prep,
            estimator=LogisticRegression(max_iter=500, random_state=42),
            task_type="classification",
            balancing_method="smote",
        )
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_te)
        probs = pipe.predict_proba(X_te)[:, 1]
        self.assertEqual(len(preds), len(y_te))
        m = compute_classification_metrics(y_te.to_numpy(), preds, probs)
        self.assertIn("pr_auc", m)
        self.assertIn("specificity", m)
        self.assertIn("mcc", m)

    def test_probabilistic_samplers(self):
        df = _make_synthetic_taxi_df(200)
        df["strat"] = (df["tip_amount"] >= 10).astype(int)
        for m in ["simple_random", "systematic", "stratified", "cluster"]:
            samp = sample_dataset(df, n_samples=60, method=m, strata_col="strat", cluster_col="PULocationID")
            self.assertGreater(len(samp), 0)
            self.assertLessEqual(len(samp), 60)

    def test_regression_metrics(self):
        m = compute_regression_metrics(np.array([10.0, 20.0, 30.0]), np.array([11.0, 19.0, 30.0]))
        self.assertAlmostEqual(m["mae"], 2.0 / 3.0, places=4)
        self.assertGreater(m["r2"], 0.95)

    def test_duration_target_encoder_handles_unseen_pairs(self):
        df = _make_synthetic_taxi_df(250)
        cfg = FEATURE_SETS["regression_duration_pretrip"]
        X, y, _ = prepare_modeling_data(df, task_key="regression_duration_pretrip")
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
        X_te = X_te.copy()
        # Inject unseen OD pair & unseen zone in Test set
        X_te.iloc[0, X_te.columns.get_loc("PULocationID")] = 999
        X_te.iloc[0, X_te.columns.get_loc("pu_do_pair")] = "999_888"

        prep = build_preprocessor(
            numeric_features=cfg["numeric_features"],
            zone_features=cfg["zone_features"],
            categorical_features=cfg["categorical_features"],
            zone_target_features=cfg["zone_target_features"],
        )
        Xt_tr = prep.fit_transform(X_tr, y_tr)
        Xt_te = prep.transform(X_te)
        self.assertEqual(Xt_tr.shape[1], Xt_te.shape[1])
        self.assertTrue(np.all(np.isfinite(Xt_te)))


if __name__ == "__main__":
    unittest.main()
