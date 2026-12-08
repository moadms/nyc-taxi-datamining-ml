"""Feature Selection module covering all 3 course families (Chapter 02 Slides 46-49):
1. Filters (VarianceThreshold, Correlation redundancy, Mutual Information, F-score)
2. Wrappers (RFE - Recursive Feature Elimination)
3. Embedded (Lasso L1, Random Forest Feature Importance)
"""

from __future__ import annotations

from functools import partial
from typing import Any, Dict, List, Tuple

import inspect

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import (
    RFE,
    SelectFromModel,
    SelectKBest,
    VarianceThreshold,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.linear_model import Lasso, LogisticRegression, Ridge


def _make_l1_logistic_regression(C: float = 0.5, random_state: int = 42) -> LogisticRegression:
    """Create L1-penalized LogisticRegression compatible with both sklearn <1.8 and >=1.8."""
    sig = inspect.signature(LogisticRegression)
    if sig.parameters.get("penalty") and sig.parameters["penalty"].default == "deprecated":
        return LogisticRegression(
            solver="liblinear", l1_ratio=1.0, C=C, max_iter=1000, random_state=random_state
        )
    return LogisticRegression(
        penalty="l1", solver="liblinear", C=C, max_iter=1000, random_state=random_state
    )


def find_high_correlation_pairs(
    df_numeric: pd.DataFrame,
    threshold: float = 0.80,
) -> pd.DataFrame:
    """Identify redundant numeric feature pairs with |r| >= threshold on X_train."""
    corr = df_numeric.corr(numeric_only=True)
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
    pairs = upper[upper.abs() >= threshold].sort_values(key=abs, ascending=False)
    if pairs.empty:
        return pd.DataFrame(columns=["Variable A", "Variable B", "Corrélation (r)"])
    rows = [
        {"Variable A": a, "Variable B": b, "Corrélation (r)": round(float(val), 4)}
        for (a, b), val in pairs.items()
    ]
    return pd.DataFrame(rows)


def compute_all_selection_rankings(
    X_train_proc: np.ndarray,
    y_train: np.ndarray,
    feature_names: List[str],
    task_type: str = "classification",
    k_select: int = 12,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run Filter, Wrapper (RFE), and Embedded (L1 + Tree) selection strictly on X_train."""
    n_features = X_train_proc.shape[1]
    k_eff = min(max(1, k_select), n_features)

    # 1. Variance Threshold check
    vt = VarianceThreshold(threshold=1e-4)
    vt.fit(X_train_proc)
    low_var_features = [f for f, keep in zip(feature_names, vt.get_support()) if not keep]

    # 2. Filter: Mutual Information & F-test (subsampled for MI speed if huge)
    if len(X_train_proc) > 15000:
        rng = np.random.default_rng(random_state)
        sub_idx = rng.choice(len(X_train_proc), size=15000, replace=False)
        X_sub, y_sub = X_train_proc[sub_idx], y_train[sub_idx]
    else:
        X_sub, y_sub = X_train_proc, y_train

    if task_type == "classification":
        mi_scores = mutual_info_classif(X_sub, y_sub, random_state=random_state)
        f_scores, _ = f_classif(X_train_proc, y_train)
        base_rfe = LogisticRegression(max_iter=1000, random_state=random_state)
        emb_model = _make_l1_logistic_regression(C=0.5, random_state=random_state)
        rf_model = RandomForestClassifier(
            n_estimators=80, max_depth=10, n_jobs=-1, random_state=random_state
        )
    else:
        mi_scores = mutual_info_regression(X_sub, y_sub, random_state=random_state)
        f_scores, _ = f_regression(X_train_proc, y_train)
        base_rfe = Ridge(alpha=1.0, random_state=random_state)
        emb_model = Lasso(alpha=0.05, max_iter=3000, random_state=random_state)
        rf_model = RandomForestRegressor(
            n_estimators=80, max_depth=10, n_jobs=-1, random_state=random_state
        )

    f_scores = np.nan_to_num(f_scores, nan=0.0)

    # 3. Wrapper: RFE
    rfe = RFE(estimator=base_rfe, n_features_to_select=k_eff, step=1)
    rfe.fit(X_sub, y_sub)
    rfe_support = rfe.get_support()
    rfe_ranking = rfe.ranking_

    # 4. Embedded L1 (Lasso / LogReg L1)
    emb_model.fit(X_sub, y_sub)
    l1_coefs = np.abs(emb_model.coef_).ravel()
    l1_sel = SelectFromModel(emb_model, prefit=True, threshold=1e-4)
    l1_support = l1_sel.get_support()

    # 5. Embedded Tree Importance
    rf_model.fit(X_sub, y_sub)
    rf_imp = rf_model.feature_importances_
    rf_top_idx = set(np.argsort(rf_imp)[-k_eff:])
    rf_support = np.array([i in rf_top_idx for i in range(n_features)])

    mi_top_idx = set(np.argsort(mi_scores)[-k_eff:])
    mi_support = np.array([i in mi_top_idx for i in range(n_features)])

    summary_df = pd.DataFrame(
        {
            "Variable": feature_names,
            "Info Mutuelle (Filter)": np.round(mi_scores, 4),
            "F-Score (Filter)": np.round(f_scores, 2),
            "Coef |L1| (Embedded)": np.round(l1_coefs, 4),
            "Importance RF (Embedded)": np.round(rf_imp, 4),
            "Rang RFE (Wrapper)": rfe_ranking,
            "Filter (MI)": mi_support,
            "Wrapper (RFE)": rfe_support,
            "Embedded (L1)": l1_support,
            "Embedded (RF)": rf_support,
        }
    )
    summary_df["Votes Consensus (/4)"] = (
        summary_df["Filter (MI)"].astype(int)
        + summary_df["Wrapper (RFE)"].astype(int)
        + summary_df["Embedded (L1)"].astype(int)
        + summary_df["Embedded (RF)"].astype(int)
    )
    summary_df = summary_df.sort_values(
        ["Votes Consensus (/4)", "Info Mutuelle (Filter)"], ascending=False
    ).reset_index(drop=True)

    return {
        "summary_df": summary_df,
        "low_variance_features": low_var_features,
        "filter_selected": summary_df[summary_df["Filter (MI)"]]["Variable"].tolist(),
        "wrapper_selected": summary_df[summary_df["Wrapper (RFE)"]]["Variable"].tolist(),
        "l1_selected": summary_df[summary_df["Embedded (L1)"]]["Variable"].tolist(),
        "rf_selected": summary_df[summary_df["Embedded (RF)"]]["Variable"].tolist(),
    }


def build_pipeline_selector(
    method: str = "none",
    task_type: str = "classification",
    k: int = 15,
    random_state: int = 42,
):
    """Build a scikit-learn feature selector transformer for inside a Pipeline."""
    if method == "none":
        return "passthrough"
    if method == "mutual_info":
        fn = (
            partial(mutual_info_classif, random_state=random_state)
            if task_type == "classification"
            else partial(mutual_info_regression, random_state=random_state)
        )
        return SelectKBest(score_func=fn, k=k)
    if method == "f_test":
        fn = f_classif if task_type == "classification" else f_regression
        return SelectKBest(score_func=fn, k=k)
    if method == "rfe":
        est = (
            LogisticRegression(max_iter=1000, random_state=random_state)
            if task_type == "classification"
            else Ridge(alpha=1.0, random_state=random_state)
        )
        return RFE(estimator=est, n_features_to_select=k)
    if method == "embedded_l1":
        est = (
            _make_l1_logistic_regression(C=0.5, random_state=random_state)
            if task_type == "classification"
            else Lasso(alpha=0.05, max_iter=3000, random_state=random_state)
        )
        return SelectFromModel(est, threshold=1e-4)
    if method == "embedded_rf":
        est = (
            RandomForestClassifier(n_estimators=80, max_depth=10, n_jobs=-1, random_state=random_state)
            if task_type == "classification"
            else RandomForestRegressor(n_estimators=80, max_depth=10, n_jobs=-1, random_state=random_state)
        )
        return SelectFromModel(est, max_features=k, threshold=-np.inf)
    raise ValueError(f"Méthode de sélection inconnue: {method}")
