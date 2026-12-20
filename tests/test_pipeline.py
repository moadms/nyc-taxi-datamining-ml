"""Unit tests and strict anti-data-leakage verification for the Data Mining pipeline."""

from __future__ import annotations

import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.clustering import build_hourly_zone_profiles, compute_cluster_stability_ari, run_zone_clustering
from src.config import FEATURE_SETS
from src.data_engineering import (
    compute_sampling_fidelity_mad,
    compute_variable_analysis_table,
    load_clean_polars,
    run_full_quality_audit,
    sample_dataset,
)
from src.evaluation import compute_classification_metrics, compute_regression_metrics
from src.feature_engineering import build_trip_features, prepare_modeling_data
from src.modeling import build_full_pipeline, get_classification_models, get_regression_models
from src.preprocessing import (
    IQROutlierCapper,
    SkewAdaptiveImputer,
    ZoneFrequencyEncoder,
    ZScoreOutlierCapper,
    build_preprocessor,
    compute_train_imputation_diagnostics,
)
from src.reporting import build_html_diaporama_deck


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
            if task_key in ("regression_duration_pretrip", "classification_long_trip"):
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

    def test_zone_clustering_all_course_algorithms(self):
        rng = np.random.default_rng(7)
        rows = []
        base = datetime(2025, 1, 10, 0, 0)
        # Morning-heavy zones (1..6) vs Evening-heavy zones (7..12)
        for zid in range(1, 13):
            is_morning = zid <= 6
            probs = np.array([0.08 if (is_morning and 6 <= h <= 10) or ((not is_morning) and 17 <= h <= 22) else 0.025 for h in range(24)])
            probs = probs / probs.sum()
            hours = rng.choice(24, size=80, p=probs)
            for h in hours:
                dt_p = base + timedelta(hours=int(h), minutes=int(rng.integers(0, 59)))
                rows.append(
                    {
                        "PULocationID": zid,
                        "tpep_pickup_datetime": dt_p,
                        "duration_min": float(rng.uniform(5.0, 35.0)),
                        "trip_distance": float(rng.uniform(1.0, 10.0)),
                    }
                )
        df_syn = pd.DataFrame(rows)
        profiles_df, meta = build_hourly_zone_profiles(df_syn, min_trips=30, norm_mode="l1_pct")
        self.assertEqual(meta["n_zones_kept"], 12)

        for algo in ["kmeans", "cah", "gmm", "dbscan"]:
            res = run_zone_clustering(
                profiles_df,
                algorithm=algo,
                n_clusters=2,
                linkage_method="ward",
                eps=5.0,
                min_samples=3,
                scale_method="standard",
            )
            self.assertEqual(len(res["profiles_labeled"]), 12)
            self.assertFalse(res["hourly_curves"].empty)
            if algo == "cah":
                self.assertIsNotNone(res["dendro_data"])
            if algo == "gmm":
                self.assertIsNotNone(res["bic"])

        ari_rows = compute_cluster_stability_ari(df_syn, ref_threshold=30, alt_thresholds=(50,), n_clusters=2)
        self.assertGreaterEqual(len(ari_rows), 1)

    def test_dynamic_csv_audit_and_parameterized_cleaning(self):
        df = _make_synthetic_taxi_df(120)
        # Inject invalid duration & distance outliers to inspect
        df.loc[0, "trip_distance"] = -5.0
        df.loc[1, "tpep_dropoff_datetime"] = df.loc[1, "tpep_pickup_datetime"] - timedelta(minutes=10)
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "test_taxi.csv"
            df.drop(columns=["duration_min", "speed_mph"]).to_csv(csv_path, index=False)
            audit = run_full_quality_audit(csv_path)
            self.assertEqual(audit["n_rows"], 120)
            self.assertGreaterEqual(audit["anomalies"]["non_positive_distance"], 1)
            self.assertGreaterEqual(audit["anomalies"]["non_positive_duration"], 1)

            df_clean, log = load_clean_polars(csv_path, min_duration=1.0, max_duration=60.0)
            self.assertLess(df_clean.height, 120)
            self.assertGreater(len(log), 4)

    def test_parameterized_models_mad_and_diaporama(self):
        df = _make_synthetic_taxi_df(150)
        samp = sample_dataset(df, n_samples=50, method="stratified", strata_col="VendorID")
        mad = compute_sampling_fidelity_mad(df, samp)
        self.assertIn("mad_hours_pct", mad)
        self.assertIn("zones_coverage_pct", mad)

        reg_m = get_regression_models(custom_params={"ridge_alpha": 5.0, "svr_kernel": "rbf", "dt_max_depth": 4})
        self.assertAlmostEqual(reg_m["Ridge (L2)"].alpha, 5.0)
        self.assertEqual(reg_m["Arbre de Régression"].max_depth, 4)

        clf_m = get_classification_models(custom_params={"lr_c": 2.5, "knn_neighbors": 9})
        self.assertAlmostEqual(clf_m["Logistic Regression"].C, 2.5)
        self.assertEqual(clf_m["k-NN"].n_neighbors, 9)

        html_deck = build_html_diaporama_deck(
            [{"badge": "SLIDE 1", "title": "Taxis de New York", "subtitle": "Problématique", "bullets": ["Obj 1"], "kpis": []}]
        )
        self.assertIn("Taxis de New York", html_deck)

    def test_percentage_based_missing_column_and_row_suppression(self):
        df = _make_synthetic_taxi_df(100)
        # Set ~50% NaNs in passenger_count & RatecodeID
        df.loc[:49, "passenger_count"] = np.nan
        df.loc[:49, "RatecodeID"] = np.nan
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "missing_thresh.csv"
            df.drop(columns=["duration_min", "speed_mph"]).to_csv(csv_path, index=False)

            diag = compute_variable_analysis_table(csv_path, col_drop_pct=40.0, row_drop_threshold_pct=5.0)
            self.assertIn("Recommandation Cours (Ch. 02)", diag.columns)
            pc_rec = diag.loc[diag["Variable"] == "passenger_count", "Recommandation Cours (Ch. 02)"].iloc[0]
            self.assertIn("Supprimer colonne", pc_rec)

            # 1) Column deletion when % missing >= 40%
            df_col_drop, _ = load_clean_polars(csv_path, drop_col_missing_pct=40.0, protect_core_cols=True)
            self.assertNotIn("passenger_count", df_col_drop.columns)
            self.assertNotIn("RatecodeID", df_col_drop.columns)
            self.assertIn("duration_min", df_col_drop.columns)

            # Ensure downstream prepare_modeling_data still succeeds without dropped optional cols
            X_pre, y_pre, _ = prepare_modeling_data(df_col_drop.to_pandas(), task_key="regression_duration_pretrip")
            self.assertNotIn("passenger_count", X_pre.columns)
            self.assertEqual(len(X_pre), len(y_pre))

            # 2) Conditional drop_if_dataset_pct_below: >= 50% > 5% => keeps all domain-valid rows!
            df_base, _ = load_clean_polars(
                csv_path, max_speed=500.0, drop_col_missing_pct=100.0, row_missing_action="keep"
            )
            self.assertEqual(df_base.height, 100)

            df_kept, _ = load_clean_polars(
                csv_path, max_speed=500.0, drop_col_missing_pct=100.0, row_missing_action="drop_if_dataset_pct_below", drop_any_null_threshold_pct=5.0
            )
            self.assertEqual(df_kept.height, 100)

            # Conditional drop_if_dataset_pct_below: <= 80% => drops all rows with >= 1 NaN!
            df_dropped_cond, _ = load_clean_polars(
                csv_path, max_speed=500.0, drop_col_missing_pct=100.0, row_missing_action="drop_if_dataset_pct_below", drop_any_null_threshold_pct=80.0
            )
            self.assertLess(df_dropped_cond.height, 60)

            # 3) Row missing above % threshold (2+ nulls out of 22 cols = 9.09% -> threshold 8.0% removes rows 0..49)
            df_row_pct, _ = load_clean_polars(
                csv_path, max_speed=500.0, drop_col_missing_pct=100.0, row_missing_action="drop_above_pct", max_row_missing_pct=8.0
            )
            self.assertLessEqual(df_row_pct.height, 50)

    def test_skew_adaptive_knn_and_zscore_imputation_leak_free(self):
        # Symmetric col A (values ~10..20) vs heavily right-skewed col B (mostly 1, extreme 1000)
        X_tr = pd.DataFrame(
            {
                "sym": [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, np.nan, 15.0],
                "skewed": [1.0, 1.0, 2.0, 1.0, 2.0, 1.0, np.nan, 500.0],
            }
        )
        X_te = pd.DataFrame({"sym": [np.nan, 1e6], "skewed": [np.nan, 1e6]})

        imp = SkewAdaptiveImputer(skew_threshold=0.5, add_indicator=True).fit(X_tr)
        # Symmetric col selects mean (15.0), skewed col selects median (1.0)
        self.assertAlmostEqual(imp.fill_values_[0], float(X_tr["sym"].dropna().mean()), places=5)
        self.assertAlmostEqual(imp.fill_values_[1], float(X_tr["skewed"].dropna().median()), places=5)
        tr_out = imp.transform(X_tr)
        te_out = imp.transform(X_te)
        # Test extreme 1e6 must NOT alter imputed train fill values for Test NaNs
        self.assertAlmostEqual(te_out[0, 0], imp.fill_values_[0], places=5)
        self.assertAlmostEqual(te_out[0, 1], imp.fill_values_[1], places=5)
        self.assertEqual(tr_out.shape[1], 4)  # 2 cols + 2 missing indicators

        zcap = ZScoreOutlierCapper(factor=1.5).fit(pd.DataFrame({"v": [10.0, 11.0, 12.0, 9.0, 8.0]}))
        capped_te = zcap.transform(pd.DataFrame({"v": [1000.0]}))
        self.assertLess(capped_te[0, 0], 20.0)

        df_full = _make_synthetic_taxi_df(120)
        df_full.loc[:10, "passenger_count"] = np.nan
        df_full.loc[:10, "RatecodeID"] = np.nan
        X_mod, y_mod, cfg = prepare_modeling_data(df_full, task_key="regression_duration_pretrip")
        X_m_tr, X_m_te, y_m_tr, _ = train_test_split(X_mod, y_mod, test_size=0.2, random_state=42)

        diag_tr = compute_train_imputation_diagnostics(X_m_tr, cfg["numeric_features"], cfg["categorical_features"])
        self.assertFalse(diag_tr.empty)

        for strat in ("auto_skew", "knn", "constant"):
            prep = build_preprocessor(
                numeric_features=cfg["numeric_features"],
                zone_features=cfg["zone_features"],
                categorical_features=cfg["categorical_features"],
                zone_target_features=[],
                outlier_method="zscore_cap",
                impute_strategy=strat,
                cat_impute_strategy="constant",
                cat_fill_value="Inconnue",
                add_missing_indicator=(strat != "knn"),
            )
            tr_arr = prep.fit_transform(X_m_tr, y_m_tr)
            te_arr = prep.transform(X_m_te)
            self.assertEqual(int(np.isnan(tr_arr).sum()), 0)
            self.assertEqual(int(np.isnan(te_arr).sum()), 0)
            names = list(prep.get_feature_names_out())
            self.assertTrue(any("Inconnue" in str(n) for n in names))


if __name__ == "__main__":
    unittest.main()
