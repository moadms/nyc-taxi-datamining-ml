"""Comprehensive Evaluation Metrics for Classification & Regression (Chapters 03, 04, 05)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    y_train_true: Optional[np.ndarray] = None,
    y_train_pred: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute all Chapter 03 classification metrics, curves, and threshold sweep."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    res: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "confusion_matrix": cm.tolist(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }

    if y_train_true is not None and y_train_pred is not None:
        res["train_f1"] = float(f1_score(y_train_true, y_train_pred, zero_division=0))
        res["train_accuracy"] = float(accuracy_score(y_train_true, y_train_pred))
        res["overfit_gap_f1"] = res["train_f1"] - res["f1_score"]

    if y_proba is not None:
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        prec_curve, rec_curve, pr_thresh = precision_recall_curve(y_true, y_proba)
        res["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        res["pr_auc"] = float(average_precision_score(y_true, y_proba))
        res["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        res["pr_curve"] = {"precision": prec_curve.tolist(), "recall": rec_curve.tolist()}

        # Threshold optimization sweep (0.10 -> 0.90)
        thresholds = np.round(np.linspace(0.10, 0.90, 17), 2)
        sweep = []
        best_f1, best_th = -1.0, 0.50
        for th in thresholds:
            yp_th = (y_proba >= th).astype(int)
            f1_th = float(f1_score(y_true, yp_th, zero_division=0))
            rec_th = float(recall_score(y_true, yp_th, zero_division=0))
            prec_th = float(precision_score(y_true, yp_th, zero_division=0))
            cm_th = confusion_matrix(y_true, yp_th, labels=[0, 1])
            tn_th, fp_th, _, _ = [int(v) for v in cm_th.ravel()]
            spec_th = tn_th / (tn_th + fp_th) if (tn_th + fp_th) > 0 else 0.0
            if f1_th > best_f1:
                best_f1 = f1_th
                best_th = float(th)
            sweep.append(
                {
                    "threshold": float(th),
                    "precision": prec_th,
                    "recall": rec_th,
                    "specificity": spec_th,
                    "f1_score": f1_th,
                }
            )
        res["threshold_sweep"] = sweep
        res["optimal_threshold"] = best_th
        res["optimal_f1"] = best_f1
    else:
        res["roc_auc"] = None
        res["pr_auc"] = None
        res["threshold_sweep"] = []
        res["optimal_threshold"] = 0.5
        res["optimal_f1"] = res["f1_score"]

    return res


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train_true: Optional[np.ndarray] = None,
    y_train_pred: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute all Chapter 05 regression metrics and residual diagnostics."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    residuals = y_t - y_p

    mae = float(mean_absolute_error(y_t, y_p))
    mse = float(mean_squared_error(y_t, y_p))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_t, y_p))
    med_ae = float(median_absolute_error(y_t, y_p))
    mape = float(mean_absolute_percentage_error(np.maximum(np.abs(y_t), 1e-6), y_p))

    res: Dict[str, Any] = {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "median_ae": med_ae,
        "mape": mape,
        "residual_mean": float(np.mean(residuals)),
        "residual_std": float(np.std(residuals)),
        "residual_q05": float(np.percentile(residuals, 5)),
        "residual_q95": float(np.percentile(residuals, 95)),
    }

    if y_train_true is not None and y_train_pred is not None:
        res["train_r2"] = float(r2_score(y_train_true, y_train_pred))
        res["train_rmse"] = float(np.sqrt(mean_squared_error(y_train_true, y_train_pred)))
        res["overfit_gap_r2"] = res["train_r2"] - res["r2"]

    return res
