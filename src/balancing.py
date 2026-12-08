"""Imbalanced class handling & Train-only benchmarking (Chapter 03 Slide 62)."""

from __future__ import annotations

import time
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import (
    ADASYN,
    SMOTE,
    SVMSMOTE,
    BorderlineSMOTE,
    KMeansSMOTE,
    RandomOverSampler,
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import (
    EditedNearestNeighbours,
    NearMiss,
    RandomUnderSampler,
    TomekLinks,
)
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

BALANCING_CATALOG: Dict[str, Dict[str, str]] = {
    "none": {
        "label": "Sans Rééquilibrage (Baseline Brut)",
        "family": "Baseline",
        "description": "Données d'entraînement originales sans modification.",
    },
    "smote": {
        "label": "SMOTE",
        "family": "Over-sampling",
        "description": "Génère des exemples synthétiques par interpolation k-NN (Chawla et al., 2002).",
    },
    "adasyn": {
        "label": "ADASYN",
        "family": "Over-sampling",
        "description": "Sur-échantillonnage adaptatif concentré sur les zones de frontière difficiles.",
    },
    "borderline": {
        "label": "Borderline-SMOTE",
        "family": "Over-sampling",
        "description": "Génère des exemples synthétiques uniquement près de la frontière de décision.",
    },
    "svm_smote": {
        "label": "SVM-SMOTE",
        "family": "Over-sampling",
        "description": "Utilise les vecteurs de support SVM pour synthétiser autour de la marge.",
    },
    "kmeans_smote": {
        "label": "KMeans-SMOTE",
        "family": "Over-sampling",
        "description": "Regroupe les données par K-Means avant d'appliquer SMOTE dans chaque cluster.",
    },
    "random_over": {
        "label": "Random Over-sampling",
        "family": "Over-sampling",
        "description": "Duplication aléatoire d'exemples de la classe minoritaire.",
    },
    "random_under": {
        "label": "Random Under-sampling",
        "family": "Under-sampling",
        "description": "Sous-échantillonnage aléatoire de la classe majoritaire (rapide sur gros volumes).",
    },
    "tomek": {
        "label": "Tomek Links",
        "family": "Under-sampling",
        "description": "Supprime les paires majoritaires/minoritaires ambiguës aux frontières.",
    },
    "enn": {
        "label": "ENN (Edited Nearest Neighbours)",
        "family": "Under-sampling",
        "description": "Supprime les observations majoritaires mal classées par leurs voisins.",
    },
    "nearmiss": {
        "label": "NearMiss-1",
        "family": "Under-sampling",
        "description": "Conserve les exemples majoritaires les plus proches de la classe minoritaire.",
    },
    "smote_tomek": {
        "label": "SMOTE + Tomek Links",
        "family": "Hybride",
        "description": "Sur-échantillonnage SMOTE suivi d'un nettoyage des frontières par Tomek Links.",
    },
    "smote_enn": {
        "label": "SMOTE + ENN",
        "family": "Hybride",
        "description": "Sur-échantillonnage SMOTE suivi d'un nettoyage robuste par ENN.",
    },
}


def get_sampler(method: str, random_state: int = 42):
    """Instantiate an imbalanced-learn sampler (or None for baseline)."""
    if method == "none":
        return None
    if method == "smote":
        return SMOTE(k_neighbors=5, random_state=random_state)
    if method == "adasyn":
        return ADASYN(n_neighbors=5, random_state=random_state)
    if method == "borderline":
        return BorderlineSMOTE(k_neighbors=5, random_state=random_state)
    if method == "svm_smote":
        return SVMSMOTE(k_neighbors=5, random_state=random_state)
    if method == "kmeans_smote":
        return KMeansSMOTE(
            k_neighbors=5,
            cluster_balance_threshold=0.01,
            random_state=random_state,
        )
    if method == "random_over":
        return RandomOverSampler(random_state=random_state)
    if method == "random_under":
        return RandomUnderSampler(random_state=random_state)
    if method == "tomek":
        return TomekLinks()
    if method == "enn":
        return EditedNearestNeighbours(n_neighbors=3)
    if method == "nearmiss":
        return NearMiss(version=1)
    if method == "smote_tomek":
        return SMOTETomek(random_state=random_state)
    if method == "smote_enn":
        return SMOTEENN(random_state=random_state)
    raise ValueError(f"Méthode d'équilibrage inconnue: {method}")


def inspect_resampling_effect(
    preprocessor,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    method: str,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Fit preprocessor + sampler strictly on X_train to inspect class balance before/after."""
    prep = clone(preprocessor)
    X_tr_proc = prep.fit_transform(X_train, y_train)
    feature_names = list(prep.get_feature_names_out())

    orig_dist = {int(k): int(v) for k, v in Counter(y_train).items()}
    sampler = get_sampler(method, random_state=random_state)
    if sampler is None:
        X_res, y_res = X_tr_proc, np.asarray(y_train)
    else:
        X_res, y_res = sampler.fit_resample(X_tr_proc, np.asarray(y_train))

    new_dist = {int(k): int(v) for k, v in Counter(y_res).items()}
    return {
        "method": method,
        "label": BALANCING_CATALOG[method]["label"],
        "original_distribution": orig_dist,
        "balanced_distribution": new_dist,
        "n_before": int(len(y_train)),
        "n_after": int(len(y_res)),
        "X_before": X_tr_proc,
        "y_before": np.asarray(y_train),
        "X_after": X_res,
        "y_after": y_res,
        "feature_names": feature_names,
    }


def benchmark_balancing_methods(
    preprocessor,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    methods: Optional[List[str]] = None,
    max_train_rows: int = 10000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Benchmark balancing techniques strictly inside train-only ImbPipeline.

    Evaluates on untouched X_test using a consistent Random Forest baseline so the
    comparison isolates the impact of class balancing without data leakage.
    """
    if methods is None:
        methods = [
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

    # Subsample train strictly in a stratified way if very large so interactive benchmark stays fast
    if len(X_train) > max_train_rows:
        idx_pos = y_train[y_train == 1].index
        idx_neg = y_train[y_train == 0].index
        frac = max_train_rows / len(X_train)
        rng = np.random.default_rng(random_state)
        take_pos = rng.choice(idx_pos, size=max(50, int(len(idx_pos) * frac)), replace=False)
        take_neg = rng.choice(idx_neg, size=max(200, int(len(idx_neg) * frac)), replace=False)
        keep_idx = np.concatenate([take_pos, take_neg])
        X_tr_use = X_train.loc[keep_idx]
        y_tr_use = y_train.loc[keep_idx]
    else:
        X_tr_use = X_train
        y_tr_use = y_train

    # Pre-transform train & test once (fit on X_tr_use ONLY!) for fair, fast sampler comparison
    prep = clone(preprocessor)
    X_tr_proc = prep.fit_transform(X_tr_use, y_tr_use)
    X_te_proc = prep.transform(X_test)
    y_tr_arr = np.asarray(y_tr_use)
    y_te_arr = np.asarray(y_test)

    records: List[Dict[str, Any]] = []
    for method in methods:
        meta = BALANCING_CATALOG.get(method, {"label": method, "family": "Autre"})
        t0 = time.perf_counter()
        try:
            sampler = get_sampler(method, random_state=random_state)
            if sampler is not None:
                X_res, y_res = sampler.fit_resample(X_tr_proc, y_tr_arr)
            else:
                X_res, y_res = X_tr_proc, y_tr_arr

            clf = RandomForestClassifier(
                n_estimators=100,
                max_depth=12,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=random_state,
            )
            clf.fit(X_res, y_res)
            elapsed = time.perf_counter() - t0

            y_pred = clf.predict(X_te_proc)
            y_proba = clf.predict_proba(X_te_proc)[:, 1]
            n_neg_after = int((y_res == 0).sum())
            n_pos_after = int((y_res == 1).sum())

            records.append(
                {
                    "Méthode": meta["label"],
                    "Clé": method,
                    "Famille": meta["family"],
                    "F1-Score": round(float(f1_score(y_te_arr, y_pred, zero_division=0)), 4),
                    "Recall": round(float(recall_score(y_te_arr, y_pred, zero_division=0)), 4),
                    "Precision": round(float(precision_score(y_te_arr, y_pred, zero_division=0)), 4),
                    "Balanced Accuracy": round(float(balanced_accuracy_score(y_te_arr, y_pred)), 4),
                    "Accuracy": round(float(accuracy_score(y_te_arr, y_pred)), 4),
                    "MCC": round(float(matthews_corrcoef(y_te_arr, y_pred)), 4),
                    "ROC-AUC": round(float(roc_auc_score(y_te_arr, y_proba)), 4),
                    "PR-AUC (AP)": round(float(average_precision_score(y_te_arr, y_proba)), 4),
                    "Train Avant": len(y_tr_arr),
                    "Train Après": len(y_res),
                    "Classe 0 Après": n_neg_after,
                    "Classe 1 Après": n_pos_after,
                    "Temps (s)": round(elapsed, 3),
                    "Statut": "OK",
                }
            )
        except Exception as exc:
            records.append(
                {
                    "Méthode": meta["label"],
                    "Clé": method,
                    "Famille": meta["family"],
                    "F1-Score": 0.0,
                    "Recall": 0.0,
                    "Precision": 0.0,
                    "Balanced Accuracy": 0.0,
                    "Accuracy": 0.0,
                    "MCC": 0.0,
                    "ROC-AUC": 0.0,
                    "PR-AUC (AP)": 0.0,
                    "Train Avant": len(y_tr_arr),
                    "Train Après": 0,
                    "Classe 0 Après": 0,
                    "Classe 1 Après": 0,
                    "Temps (s)": round(time.perf_counter() - t0, 3),
                    "Statut": f"Erreur: {str(exc)[:60]}",
                }
            )

    df_res = pd.DataFrame(records).sort_values("F1-Score", ascending=False).reset_index(drop=True)
    return df_res
