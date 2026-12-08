"""End-to-end KDD / Data Mining Training Pipeline (local & Google Colab compatible).

Executes:
1. Full 3.47M-row Data Engineering Schema & Quality Audit
2. Deterministic cleaning with audit log
3. Probabilistic stratified sampling + strict Train/Test split before any statistics
4. Feature selection & 12-technique imbalanced-data benchmark on Train
5. Multi-model Classification & Regression training + 5-Fold CV + Hyperparameter Tuning
6. Artifact export (.joblib pipelines + summary.json + colab_artifacts.zip)
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.balancing import BALANCING_CATALOG, benchmark_balancing_methods
from src.config import ARTIFACTS_DIR, FEATURE_SETS, resolve_parquet_path
from src.data_engineering import (
    compare_sampling_methods,
    load_and_clean_deterministic,
    run_full_quality_audit,
    sample_dataset,
)
from src.evaluation import compute_regression_metrics
from src.feature_engineering import prepare_modeling_data
from src.feature_selection import compute_all_selection_rankings
from src.modeling import get_regression_models, train_and_evaluate_suite, tune_model_hyperparameters
from src.preprocessing import build_preprocessor
from src.reporting import save_task_artifacts


def _zip_artifacts(artifacts_root: Path) -> Path:
    zip_path = artifacts_root / "colab_artifacts.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in artifacts_root.rglob("*"):
            if file_path.is_file() and file_path.name != "colab_artifacts.zip":
                zf.write(file_path, arcname=file_path.relative_to(artifacts_root))
    return zip_path


def run_training(
    parquet_path: Path,
    sample_size: int = 50000,
    cv_folds: int = 5,
    random_state: int = 42,
    tasks: Optional[Sequence[str]] = None,
) -> None:
    selected_tasks = list(tasks) if tasks else list(FEATURE_SETS.keys())
    unknown = [t for t in selected_tasks if t not in FEATURE_SETS]
    if unknown:
        raise ValueError(f"Tâches inconnues: {unknown}. Valides: {list(FEATURE_SETS.keys())}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[1/6] Auditing full dataset: {parquet_path}")
    audit = run_full_quality_audit(parquet_path)
    with open(ARTIFACTS_DIR / "data_quality_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print(
        f"  -> {audit['n_rows']:,} rows, {audit['n_duplicates']:,} exact duplicates, "
        f"MNAR flex-fare rows={audit['anomalies']['flex_fare_mnar_rows']:,}"
    )

    print("[2/6] Loading & applying deterministic cleaning rules...", flush=True)
    df_clean_all, audit_log_all = load_and_clean_deterministic(
        parquet_path, filter_credit_card=False
    )
    print(f"  -> Cleaned full trips: {len(df_clean_all):,} rows", flush=True)

    # Save audit_log into quality audit json
    audit["cleaning_audit_log"] = audit_log_all
    with open(ARTIFACTS_DIR / "data_quality_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    reg_tasks = [t for t in selected_tasks if FEATURE_SETS[t]["task_type"] == "regression"]
    df_reg_sample: Optional[pd.DataFrame] = None
    if reg_tasks:
        # Compact int16 stratum (hour * 7 + dayofweek) to keep 3.2M-row footprint minimal
        df_clean_all["_strata_reg"] = (
            df_clean_all["tpep_pickup_datetime"].dt.hour.to_numpy(dtype=np.int16) * np.int16(7)
            + df_clean_all["tpep_pickup_datetime"].dt.dayofweek.to_numpy(dtype=np.int16)
        )
        df_reg_sample = sample_dataset(
            df_clean_all,
            n_samples=min(sample_size, len(df_clean_all)),
            method="stratified",
            strata_col="_strata_reg",
            random_state=random_state,
        ).drop(columns=["_strata_reg"], errors="ignore")
        df_clean_all.drop(columns=["_strata_reg"], inplace=True, errors="ignore")

    # ------------------------------------------------------------------
    # TASK 1 & TASK 2: IMBALANCED CLASSIFICATION (Credit Card Scope)
    # ------------------------------------------------------------------
    clf_tasks = [t for t in selected_tasks if FEATURE_SETS[t]["task_type"] == "classification"]
    df_cc = df_clean_all[df_clean_all["payment_type"] == 1].copy() if clf_tasks else None
    del df_clean_all
    if df_cc is not None:
        print(f"[3/6] Credit-Card scope: {len(df_cc):,} rows", flush=True)

    for task_key in clf_tasks:
        cfg = FEATURE_SETS[task_key]
        print(f"\n=== Training {task_key}: {cfg['title']} ===", flush=True)
        # Build binary stratum on full CC scope for representative stratified sampling
        stratum = (
            (df_cc["tip_amount"] >= 10.0).astype(int)
            if task_key == "classification_high_tip"
            else (df_cc["tip_amount"] == 0.0).astype(int)
        )
        df_cc["_stratum"] = stratum
        df_sample = sample_dataset(
            df_cc,
            n_samples=min(sample_size, len(df_cc)),
            method="stratified",
            strata_col="_stratum",
            random_state=random_state,
        ).drop(columns=["_stratum"])

        X, y, _ = prepare_modeling_data(df_sample, task_key=task_key)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=random_state
        )
        print(
            f"  Train={len(X_train):,} (pos={y_train.mean()*100:.2f}%), "
            f"Test={len(X_test):,} (pos={y_test.mean()*100:.2f}%)",
            flush=True,
        )

        # Sampling representativeness comparison (for reporting)
        cc_sub = df_cc.sample(n=min(80000, len(df_cc)), random_state=random_state)
        sub_target = (
            (cc_sub["tip_amount"] >= 10.0).astype(int)
            if task_key == "classification_high_tip"
            else (cc_sub["tip_amount"] == 0.0).astype(int)
        )
        sampling_comp = compare_sampling_methods(
            cc_sub.drop(columns=["_stratum"], errors="ignore"),
            target_series=sub_target,
            n_samples=15000,
        )
        df_cc.drop(columns=["_stratum"], errors="ignore", inplace=True)

        preprocessor = build_preprocessor(
            numeric_features=cfg["numeric_features"],
            zone_features=cfg["zone_features"],
            categorical_features=cfg["categorical_features"],
            outlier_method="iqr_cap",
            iqr_factor=3.0,
            impute_strategy="median",
            skew_method="none",
            scaler_method="standard",
        )

        # Feature selection rankings strictly on X_train
        prep_fit = build_preprocessor(
            numeric_features=cfg["numeric_features"],
            zone_features=cfg["zone_features"],
            categorical_features=cfg["categorical_features"],
        )
        X_tr_proc = prep_fit.fit_transform(X_train, y_train)
        feat_names = list(prep_fit.get_feature_names_out())
        sel_info = compute_all_selection_rankings(
            X_tr_proc,
            np.asarray(y_train),
            feat_names,
            task_type="classification",
            k_select=12,
            random_state=random_state,
        )

        # Balancing benchmark (only full 11 methods on primary task, core 7 on secondary)
        bench_methods = (
            [
                "none",
                "smote",
                "adasyn",
                "borderline",
                "random_over",
                "random_under",
                "tomek",
                "enn",
                "nearmiss",
                "smote_tomek",
                "smote_enn",
            ]
            if task_key == "classification_high_tip"
            else ["none", "smote", "adasyn", "borderline", "random_under", "smote_tomek", "smote_enn"]
        )
        print("  Running Train-only balancing benchmark...", flush=True)
        bal_df = benchmark_balancing_methods(
            preprocessor=preprocessor,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            methods=bench_methods,
            max_train_rows=10000,
            random_state=random_state,
        )
        print(bal_df[["Méthode", "F1-Score", "Recall", "Precision", "PR-AUC (AP)", "Temps (s)"]].head(6).to_string(index=False))

        # Pick best active oversampling/hybrid balancing technique (excluding 'none')
        bal_valid = bal_df[(bal_df["Statut"] == "OK") & (bal_df["Clé"] != "none")]
        best_bal_key = str(bal_valid.iloc[0]["Clé"]) if not bal_valid.empty else "smote"
        print(f"  Best balancing technique selected for {task_key}: {best_bal_key}", flush=True)

        # Train ALL course models WITH best balancing method
        models_to_train = [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "k-NN",
            "Naive Bayes",
            "SVM (LinearSVC)",
            "HistGradientBoosting",
            "Gradient Boosting",
        ]
        print("  Training 8 classification models...", flush=True)
        suite = train_and_evaluate_suite(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            preprocessor=preprocessor,
            task_type="classification",
            model_names=models_to_train,
            balancing_method=best_bal_key,
            use_class_weight=False,
            selection_method="none",
            run_cv=False,
            random_state=random_state,
            verbose=True,
        )

        print("  Training raw baseline (without balancing) for comparison...", flush=True)
        raw_suite = train_and_evaluate_suite(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            preprocessor=preprocessor,
            task_type="classification",
            model_names=["Logistic Regression", "Random Forest"],
            balancing_method="none",
            use_class_weight=False,
            run_cv=False,
            random_state=random_state,
            verbose=True,
        )

        print("  Running 5-Fold StratifiedKFold CV...", flush=True)
        cv_suite = train_and_evaluate_suite(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            preprocessor=preprocessor,
            task_type="classification",
            model_names=["Logistic Regression", "Random Forest", "HistGradientBoosting"],
            balancing_method=best_bal_key,
            run_cv=True,
            cv_folds=cv_folds,
            random_state=random_state,
        )
        suite["cv_results"] = cv_suite["cv_results"]

        print("  Tuning HistGradientBoosting hyperparameters...", flush=True)
        tune_res = tune_model_hyperparameters(
            X_train=X_train,
            y_train=y_train,
            preprocessor=preprocessor,
            model_name="HistGradientBoosting",
            task_type="classification",
            balancing_method=best_bal_key,
            n_iter=4,
            cv_folds=3,
            random_state=random_state,
        )

        extra_meta = {
            "sample_size": len(df_sample),
            "train_size": len(X_train),
            "test_size": len(X_test),
            "positive_rate_train": round(float(y_train.mean()), 5),
            "positive_rate_test": round(float(y_test.mean()), 5),
            "best_balancing_method": best_bal_key,
            "best_balancing_label": BALANCING_CATALOG[best_bal_key]["label"],
            "balancing_benchmark": bal_df.to_dict(orient="records"),
            "raw_baseline_metrics": raw_suite["metrics"],
            "sampling_comparison": sampling_comp.to_dict(orient="records"),
            "feature_selection_summary": sel_info["summary_df"].to_dict(orient="records"),
            "tuning_best_params": tune_res["best_params"],
            "tuning_best_cv_f1": round(tune_res["best_cv_score"], 4),
        }

        out_dir = save_task_artifacts(task_key, suite, extra_meta=extra_meta)
        print(f"  Saved {task_key} artifacts -> {out_dir}")
        for mname, m in suite["metrics"].items():
            print(
                f"    {mname:22s} | Acc={m['accuracy']:.3f} Prec={m['precision']:.3f} "
                f"Rec={m['recall']:.3f} Spec={m['specificity']:.3f} F1={m['f1_score']:.3f} "
                f"AUC={m['roc_auc']:.3f} AP={m['pr_auc']:.3f}"
            )

    # ------------------------------------------------------------------
    # TASKS 3-5: REGRESSION (fare_amount & NYC_Taxi_Data_Mining_Platform duration_min)
    # ------------------------------------------------------------------
    if df_cc is not None:
        del df_cc

    reg_models = [
        "Régression Linéaire",
        "Ridge (L2)",
        "Lasso (L1)",
        "Arbre de Régression",
        "Random Forest Regressor",
        "k-NN Regressor",
        "SVR (LinearSVR)",
        "HistGradientBoosting",
    ]
    hgb_base_est = get_regression_models(random_state=random_state)["HistGradientBoosting"]

    for reg_key in reg_tasks:
        assert df_reg_sample is not None
        reg_cfg = FEATURE_SETS[reg_key]
        unit = reg_cfg.get("target_unit", "$")
        zone_target_feats = reg_cfg.get("zone_target_features", [])
        print(f"\n=== Training {reg_key}: {reg_cfg['title']} ===", flush=True)

        Xr, yr, _ = prepare_modeling_data(df_reg_sample, task_key=reg_key)
        Xr_train, Xr_test, yr_train, yr_test = train_test_split(
            Xr, yr, test_size=0.20, random_state=random_state
        )

        # Median Baseline (Section 06 - NYC_Taxi_Data_Mining_Platform)
        dummy = DummyRegressor(strategy="median")
        dummy.fit(Xr_train, yr_train)
        baseline_median = compute_regression_metrics(yr_test, dummy.predict(Xr_test))

        reg_prep = build_preprocessor(
            numeric_features=reg_cfg["numeric_features"],
            zone_features=reg_cfg["zone_features"],
            categorical_features=reg_cfg["categorical_features"],
            zone_target_features=zone_target_feats,
            outlier_method="iqr_cap",
            iqr_factor=3.5,
            impute_strategy="median",
            scaler_method="standard",
        )
        reg_suite = train_and_evaluate_suite(
            X_train=Xr_train,
            y_train=yr_train,
            X_test=Xr_test,
            y_test=yr_test,
            preprocessor=reg_prep,
            task_type="regression",
            model_names=reg_models,
            run_cv=False,
            random_state=random_state,
        )
        reg_cv = train_and_evaluate_suite(
            X_train=Xr_train,
            y_train=yr_train,
            X_test=Xr_test,
            y_test=yr_test,
            preprocessor=reg_prep,
            task_type="regression",
            model_names=["Ridge (L2)", "Random Forest Regressor", "HistGradientBoosting"],
            run_cv=True,
            cv_folds=cv_folds,
            random_state=random_state,
        )
        reg_suite["cv_results"] = reg_cv["cv_results"]

        # Chronological Validation (Days 1-24 Train vs Days 25-31 Test)
        chrono_meta = None
        if "pickup_day" in Xr.columns:
            mask_tr = Xr["pickup_day"] <= 24
            mask_te = Xr["pickup_day"] > 24
            if mask_tr.sum() > 200 and mask_te.sum() > 100:
                prep_ch = build_preprocessor(
                    numeric_features=reg_cfg["numeric_features"],
                    zone_features=reg_cfg["zone_features"],
                    categorical_features=reg_cfg["categorical_features"],
                    zone_target_features=zone_target_feats,
                    outlier_method="iqr_cap",
                    iqr_factor=3.5,
                    impute_strategy="median",
                    scaler_method="standard",
                )
                ch_pipe = Pipeline(
                    steps=[("preprocessor", prep_ch), ("model", clone(hgb_base_est))]
                )
                ch_pipe.fit(Xr.loc[mask_tr], np.asarray(yr.loc[mask_tr]))
                ch_metrics = compute_regression_metrics(
                    yr.loc[mask_te], ch_pipe.predict(Xr.loc[mask_te])
                )
                chrono_meta = {
                    "model": "HistGradientBoosting",
                    "train_size": int(mask_tr.sum()),
                    "test_size": int(mask_te.sum()),
                    "mae": ch_metrics["mae"],
                    "rmse": ch_metrics["rmse"],
                    "r2": ch_metrics["r2"],
                }

        # Permutation Importance on Test subset (Section 06 - NYC_Taxi_Data_Mining_Platform)
        perm_records = []
        hgb_pipe = reg_suite["fitted_pipelines"].get("HistGradientBoosting")
        if hgb_pipe is not None:
            n_perm = min(3000, len(Xr_test))
            perm = permutation_importance(
                hgb_pipe,
                Xr_test.iloc[:n_perm],
                np.asarray(yr_test)[:n_perm],
                n_repeats=5,
                random_state=random_state,
                n_jobs=1,
            )
            order = np.argsort(perm.importances_mean)[::-1]
            for idx in order:
                perm_records.append(
                    {
                        "feature": str(Xr_test.columns[idx]),
                        "importance_mean": float(perm.importances_mean[idx]),
                        "importance_std": float(perm.importances_std[idx]),
                    }
                )

        # Sample 1,500 test rows for interactive residual scatter plotting in UI
        n_scatter = min(1500, len(yr_test))
        rng = np.random.default_rng(random_state)
        sc_idx = rng.choice(len(yr_test), size=n_scatter, replace=False)
        y_test_sample = {
            "y_true": np.asarray(yr_test)[sc_idx].tolist(),
            "preds": {
                mname: np.asarray(preds["y_pred"])[sc_idx].tolist()
                for mname, preds in reg_suite["predictions"].items()
            },
        }
        reg_meta = {
            "sample_size": len(df_reg_sample),
            "train_size": len(Xr_train),
            "test_size": len(Xr_test),
            "target_unit": unit,
            "baseline_median": {
                "mae": baseline_median["mae"],
                "rmse": baseline_median["rmse"],
                "r2": baseline_median["r2"],
            },
            "y_test_sample": y_test_sample,
        }
        if chrono_meta is not None:
            reg_meta["chronological_validation"] = chrono_meta
        if perm_records:
            reg_meta["permutation_importance"] = perm_records

        save_task_artifacts(reg_key, reg_suite, extra_meta=reg_meta)
        print(
            f"    [Baseline Médiane] MAE={baseline_median['mae']:.3f}{unit} "
            f"RMSE={baseline_median['rmse']:.3f}{unit} R2={baseline_median['r2']:.4f}"
        )
        for mname, m in reg_suite["metrics"].items():
            print(
                f"    {mname:24s} | R2={m['r2']:.4f} MAE={m['mae']:.3f}{unit} "
                f"RMSE={m['rmse']:.3f}{unit} Time={m['train_time_s']:.2f}s"
            )
        if chrono_meta is not None:
            print(
                f"    [Chrono J1-24 vs J25-31 HGB] MAE={chrono_meta['mae']:.3f}{unit} "
                f"RMSE={chrono_meta['rmse']:.3f}{unit} R2={chrono_meta['r2']:.4f}"
            )

    zip_path = _zip_artifacts(ARTIFACTS_DIR)
    print(f"\n[DONE] All artifacts exported and packaged at: {zip_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NYC Taxi 2025 KDD & ML training pipeline.")
    parser.add_argument("--parquet", type=str, default=None, help="Path to yellow_tripdata_2025-01 (1).parquet")
    parser.add_argument("--sample-size", type=int, default=45000, help="Stratified sample size per task")
    parser.add_argument("--cv-folds", type=int, default=5, help="Cross-validation folds")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help="Optional subset of task keys to train (default: all 5 tasks)",
    )
    args = parser.parse_args()

    resolved = resolve_parquet_path(args.parquet)
    if resolved is None:
        raise FileNotFoundError("Impossible de trouver yellow_tripdata_2025-01 (1).parquet")
    run_training(resolved, sample_size=args.sample_size, cv_folds=args.cv_folds, tasks=args.tasks)
