"""ML Modeling & Leak-Free Pipeline Builder for Classification & Regression (Chapters 04 & 05)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.svm import LinearSVC, LinearSVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.balancing import get_sampler
from src.evaluation import compute_classification_metrics, compute_regression_metrics
from src.feature_selection import build_pipeline_selector

try:
    import xgboost as xgb

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


def get_classification_models(
    use_class_weight: bool = False,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Return all Chapter 04 classification models + ensemble/boosting."""
    cw = "balanced" if use_class_weight else None
    models: Dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight=cw, random_state=random_state
        ),
        "Decision Tree": DecisionTreeClassifier(
            criterion="gini",
            max_depth=10,
            min_samples_leaf=20,
            class_weight=cw,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=14,
            min_samples_leaf=5,
            class_weight=cw,
            n_jobs=-1,
            random_state=random_state,
        ),
        "k-NN": KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1),
        "Naive Bayes": GaussianNB(var_smoothing=1e-9),
        "SVM (LinearSVC)": CalibratedClassifierCV(
            LinearSVC(C=1.0, class_weight=cw, max_iter=3000, random_state=random_state),
            cv=3,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=8,
            learning_rate=0.08,
            class_weight=cw,
            random_state=random_state,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            random_state=random_state,
        ),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = xgb.XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.08,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )
    return models


def get_regression_models(random_state: int = 42) -> Dict[str, Any]:
    """Return all Chapter 05 regression models + boosting."""
    models: Dict[str, Any] = {
        "Régression Linéaire": LinearRegression(),
        "Ridge (L2)": Ridge(alpha=1.0, random_state=random_state),
        "Lasso (L1)": Lasso(alpha=0.01, max_iter=5000, random_state=random_state),
        "Arbre de Régression": DecisionTreeRegressor(
            max_depth=10, min_samples_leaf=20, random_state=random_state
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=random_state,
        ),
        "k-NN Regressor": KNeighborsRegressor(n_neighbors=7, weights="distance", n_jobs=-1),
        "SVR (LinearSVR)": LinearSVR(epsilon=0.1, max_iter=3000, random_state=random_state),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=150, max_depth=8, learning_rate=0.08, random_state=random_state
        ),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost Regressor"] = xgb.XGBRegressor(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.08,
            random_state=random_state,
            n_jobs=-1,
        )
    return models


def build_full_pipeline(
    preprocessor,
    estimator,
    task_type: str = "classification",
    balancing_method: str = "none",
    selection_method: str = "none",
    k_select: int = 15,
    random_state: int = 42,
):
    """Assemble an end-to-end leak-free Pipeline (Prep -> Select -> Balance -> Model)."""
    steps: List[Tuple[str, Any]] = [("prep", clone(preprocessor))]

    selector = build_pipeline_selector(
        method=selection_method,
        task_type=task_type,
        k=k_select,
        random_state=random_state,
    )
    if selector != "passthrough":
        steps.append(("select", selector))

    if task_type == "classification" and balancing_method != "none":
        sampler = get_sampler(balancing_method, random_state=random_state)
        if sampler is not None:
            steps.append(("sampler", sampler))
            steps.append(("model", clone(estimator)))
            return ImbPipeline(steps)

    steps.append(("model", clone(estimator)))
    return SkPipeline(steps)


def extract_feature_importance(
    pipeline,
    input_feature_names: Optional[List[str]] = None,
) -> Optional[pd.DataFrame]:
    """Extract normalized feature importances or absolute coefficients from a fitted pipeline."""
    try:
        prep = pipeline.named_steps["prep"]
        feat_names = list(prep.get_feature_names_out())
    except Exception:
        feat_names = list(input_feature_names) if input_feature_names else []

    if "select" in pipeline.named_steps:
        sel = pipeline.named_steps["select"]
        if hasattr(sel, "get_support") and feat_names:
            mask = sel.get_support()
            feat_names = [f for f, keep in zip(feat_names, mask) if keep]

    model = pipeline.named_steps["model"]
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
    elif hasattr(model, "calibrated_classifiers_"):
        coefs = [
            np.abs(c.estimator.coef_).ravel()
            for c in model.calibrated_classifiers_
            if hasattr(c.estimator, "coef_")
        ]
        if coefs:
            importances = np.mean(coefs, axis=0)

    if importances is None or len(importances) != len(feat_names):
        return None

    total = importances.sum()
    norm_imp = importances / total if total > 0 else importances
    return (
        pd.DataFrame({"Variable": feat_names, "Importance": norm_imp})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )


def train_and_evaluate_suite(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    preprocessor,
    task_type: str = "classification",
    model_names: Optional[List[str]] = None,
    balancing_method: str = "none",
    use_class_weight: bool = False,
    selection_method: str = "none",
    k_select: int = 15,
    run_cv: bool = False,
    cv_folds: int = 5,
    random_state: int = 42,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Train selected models inside leak-free pipelines and return rich metrics & fitted pipelines."""
    catalog = (
        get_classification_models(use_class_weight=use_class_weight, random_state=random_state)
        if task_type == "classification"
        else get_regression_models(random_state=random_state)
    )
    chosen = model_names if model_names else list(catalog.keys())

    fitted_pipelines: Dict[str, Any] = {}
    metrics_by_model: Dict[str, Dict[str, Any]] = {}
    predictions_by_model: Dict[str, Dict[str, np.ndarray]] = {}
    importances_by_model: Dict[str, pd.DataFrame] = {}
    cv_results_by_model: Dict[str, Dict[str, Any]] = {}

    y_tr_arr = np.asarray(y_train)
    y_te_arr = np.asarray(y_test)

    for name in chosen:
        if name not in catalog:
            continue
        est = catalog[name]
        pipe = build_full_pipeline(
            preprocessor=preprocessor,
            estimator=est,
            task_type=task_type,
            balancing_method=balancing_method,
            selection_method=selection_method,
            k_select=k_select,
            random_state=random_state,
        )
        t0 = time.perf_counter()
        pipe.fit(X_train, y_tr_arr)
        train_time = time.perf_counter() - t0
        if verbose:
            print(f"    -> fitted {name} in {train_time:.2f}s", flush=True)

        y_pred_te = pipe.predict(X_test)
        # Subsample X_train for train-score check so k-NN doesn't run O(N^2) predict
        if len(X_train) > 5000:
            rng_tr = np.random.default_rng(random_state)
            tr_idx = rng_tr.choice(len(X_train), size=5000, replace=False)
            X_tr_eval = X_train.iloc[tr_idx]
            y_tr_eval = y_tr_arr[tr_idx]
        else:
            X_tr_eval = X_train
            y_tr_eval = y_tr_arr
        y_pred_tr = pipe.predict(X_tr_eval)

        if task_type == "classification":
            y_proba_te = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None
            m = compute_classification_metrics(
                y_true=y_te_arr,
                y_pred=y_pred_te,
                y_proba=y_proba_te,
                y_train_true=y_tr_eval,
                y_train_pred=y_pred_tr,
            )
            predictions_by_model[name] = {
                "y_pred": y_pred_te,
                "y_proba": y_proba_te if y_proba_te is not None else np.zeros(len(y_te_arr)),
            }
        else:
            m = compute_regression_metrics(
                y_true=y_te_arr,
                y_pred=y_pred_te,
                y_train_true=y_tr_eval,
                y_train_pred=y_pred_tr,
            )
            predictions_by_model[name] = {"y_pred": y_pred_te}

        m["train_time_s"] = round(train_time, 3)
        metrics_by_model[name] = m
        fitted_pipelines[name] = pipe

        imp_df = extract_feature_importance(pipe, list(X_train.columns))
        if imp_df is not None:
            importances_by_model[name] = imp_df

        if run_cv:
            cv_obj = (
                StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
                if task_type == "classification"
                else KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
            )
            scoring = (
                {"f1": "f1", "recall": "recall", "precision": "precision", "roc_auc": "roc_auc"}
                if task_type == "classification"
                else {"r2": "r2", "neg_mae": "neg_mean_absolute_error", "neg_rmse": "neg_root_mean_squared_error"}
            )
            cv_scores = cross_validate(pipe, X_train, y_tr_arr, cv=cv_obj, scoring=scoring, n_jobs=1)
            cv_results_by_model[name] = {
                k.replace("test_", ""): {
                    "mean": float(np.mean(v)),
                    "std": float(np.std(v)),
                    "scores": [float(x) for x in v],
                }
                for k, v in cv_scores.items()
                if k.startswith("test_")
            }

    return {
        "task_type": task_type,
        "fitted_pipelines": fitted_pipelines,
        "metrics": metrics_by_model,
        "predictions": predictions_by_model,
        "importances": importances_by_model,
        "cv_results": cv_results_by_model,
    }


def tune_model_hyperparameters(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor,
    model_name: str = "Random Forest",
    task_type: str = "classification",
    balancing_method: str = "none",
    n_iter: int = 8,
    cv_folds: int = 3,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run RandomizedSearchCV strictly on X_train inside the full pipeline."""
    if task_type == "classification":
        if model_name == "Random Forest":
            est = RandomForestClassifier(n_jobs=-1, random_state=random_state)
            param_dist = {
                "model__n_estimators": [100, 150, 250],
                "model__max_depth": [8, 12, 16, None],
                "model__min_samples_leaf": [2, 5, 15],
                "model__class_weight": [None, "balanced"],
            }
        elif model_name == "HistGradientBoosting":
            est = HistGradientBoostingClassifier(random_state=random_state)
            param_dist = {
                "model__max_iter": [100, 150, 250],
                "model__max_depth": [5, 8, 12],
                "model__learning_rate": [0.05, 0.08, 0.12],
            }
        else:
            est = LogisticRegression(max_iter=1000, random_state=random_state)
            param_dist = {
                "model__C": [0.05, 0.2, 1.0, 5.0],
                "model__class_weight": [None, "balanced"],
            }
        scoring = "f1"
        cv_obj = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    else:
        if model_name == "Random Forest Regressor":
            est = RandomForestRegressor(n_jobs=-1, random_state=random_state)
            param_dist = {
                "model__n_estimators": [80, 150, 220],
                "model__max_depth": [10, 14, 18],
                "model__min_samples_leaf": [2, 5, 10],
            }
        else:
            est = HistGradientBoostingRegressor(random_state=random_state)
            param_dist = {
                "model__max_iter": [100, 150, 250],
                "model__max_depth": [6, 8, 12],
                "model__learning_rate": [0.05, 0.08, 0.12],
            }
        scoring = "r2"
        cv_obj = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    pipe = build_full_pipeline(
        preprocessor=preprocessor,
        estimator=est,
        task_type=task_type,
        balancing_method=balancing_method,
        random_state=random_state,
    )
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv_obj,
        n_jobs=1,
        random_state=random_state,
    )
    search.fit(X_train, np.asarray(y_train))
    return {
        "best_params": search.best_params_,
        "best_cv_score": float(search.best_score_),
        "best_estimator": search.best_estimator_,
    }
