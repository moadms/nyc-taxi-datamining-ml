"""Reporting, Excel/Markdown/HTML exports, and Colab artifact serialization/loading."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    return obj


def save_task_artifacts(
    task_key: str,
    suite_results: Dict[str, Any],
    extra_meta: Optional[Dict[str, Any]] = None,
    artifacts_root: Path = ARTIFACTS_DIR,
) -> Path:
    """Persist trained pipelines (.joblib) and evaluation summary (.json) for Streamlit."""
    task_dir = artifacts_root / task_key
    task_dir.mkdir(parents=True, exist_ok=True)

    model_files: Dict[str, str] = {}
    for model_name, pipe in suite_results.get("fitted_pipelines", {}).items():
        safe_name = (
            model_name.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("-", "_")
            .replace("é", "e")
            .replace("è", "e")
        )
        fname = f"{safe_name}.joblib"
        joblib.dump(pipe, task_dir / fname, compress=3)
        model_files[model_name] = fname

    # Save top predictions sample for light UI curve/residual rendering without re-scoring
    importances_json = {
        k: v.head(20).to_dict(orient="records")
        for k, v in suite_results.get("importances", {}).items()
    }

    summary = {
        "task_key": task_key,
        "task_type": suite_results.get("task_type"),
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "model_files": model_files,
        "metrics": _json_safe(suite_results.get("metrics", {})),
        "cv_results": _json_safe(suite_results.get("cv_results", {})),
        "importances": _json_safe(importances_json),
        "meta": _json_safe(extra_meta or {}),
    }

    # Include regression test scatter sample if present
    if suite_results.get("task_type") == "regression" and extra_meta and "y_test_sample" in extra_meta:
        summary["y_test_sample"] = _json_safe(extra_meta["y_test_sample"])

    with open(task_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return task_dir


def load_task_artifacts(
    task_key: str,
    artifacts_root: Path = ARTIFACTS_DIR,
) -> Optional[Dict[str, Any]]:
    """Load pre-trained Colab/local artifacts for a given task if available."""
    task_dir = artifacts_root / task_key
    summary_path = task_dir / "summary.json"
    if not summary_path.exists():
        return None

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    pipelines: Dict[str, Any] = {}
    for model_name, fname in summary.get("model_files", {}).items():
        fpath = task_dir / fname
        if fpath.exists():
            pipelines[model_name] = joblib.load(fpath)

    summary["pipelines"] = pipelines
    return summary


def import_colab_zip_bundle(zip_bytes: bytes, target_root: Path = ARTIFACTS_DIR) -> list[str]:
    """Extract a Colab-exported zip archive safely into artifacts/."""
    extracted_tasks: set[str] = set()
    target_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BytesIO(zip_bytes), "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            rel = Path(member.filename)
            # Prevent path traversal
            if rel.is_absolute() or ".." in rel.parts:
                continue
            parts = rel.parts
            if parts[0] == "artifacts" and len(parts) > 1:
                rel = Path(*parts[1:])
            dest = target_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(dest, "wb") as dst:
                dst.write(src.read())
            if len(rel.parts) >= 2:
                extracted_tasks.add(rel.parts[0])
    return sorted(extracted_tasks)


def generate_markdown_report(
    quality_audit: Optional[Dict[str, Any]],
    task_title: str,
    metrics_dict: Dict[str, Dict[str, Any]],
    task_type: str,
    balancing_df: Optional[pd.DataFrame] = None,
    balancing_method: str = "smote",
) -> str:
    """Generate a structured KDD analytical report in Markdown."""
    lines = [
        f"# 🚕 Rapport Professionnel de Data Mining — NYC Yellow Taxi (Janvier 2025)",
        "",
        f"- **Date de génération** : {datetime.now().strftime('%d/%m/%Y %H:%M')}",
        f"- **Tâche analysée** : {task_title}",
        f"- **Méthodologie** : Processus KDD (EMSI — Chapitres 01 à 05) + Bonnes Pratiques Data Engineering & Data Science",
        "",
        "---",
        "",
    ]

    if quality_audit:
        lines += [
            "## 1. Audit Qualité & Data Engineering (Jeu Complet)",
            f"- **Volume analysé** : {quality_audit['n_rows']:,} courses × {quality_audit['n_cols']} colonnes",
            f"- **Doublons exacts** : {quality_audit['n_duplicates']:,}",
            f"- **Valeurs manquantes structurelles (MNAR Flex Fare `payment_type == 0`)** : {quality_audit['anomalies']['flex_fare_mnar_rows']:,} lignes",
            f"- **Période brute** : `{quality_audit['pickup_min']}` → `{quality_audit['pickup_max']}`",
            "",
            "| Dimension Qualité | Score |",
            "|---|---:|",
        ]
        for dim, sc in quality_audit["quality_dimensions"].items():
            lines.append(f"| {dim} | {sc:.2f}% |")
        lines.append("")

    if balancing_df is not None and not balancing_df.empty:
        lines += [
            "## 2. Benchmark Équilibrage des Classes (Train uniquement — Zéro Data Leakage)",
            f"- **Technique retenue dans le pipeline** : `{balancing_method}`",
            "",
            "| Technique | Famille | F1-Score | Recall | Precision | PR-AUC (AP) | ROC-AUC |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for _, r in balancing_df.head(8).iterrows():
            lines.append(
                f"| {r['Méthode']} | {r['Famille']} | {r['F1-Score']:.4f} | {r['Recall']:.4f} | {r['Precision']:.4f} | {r['PR-AUC (AP)']:.4f} | {r['ROC-AUC']:.4f} |"
            )
        lines.append("")

    if metrics_dict:
        lines += ["## 3. Comparaison des Modèles de Machine Learning", ""]
        if task_type == "classification":
            lines.append("| Modèle | Accuracy | Bal. Acc | Precision | Recall | Specificity | F1-Score | MCC | ROC-AUC | PR-AUC |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for mname, m in metrics_dict.items():
                roc_s = f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "N/A"
                pr_s = f"{m['pr_auc']:.4f}" if m.get("pr_auc") is not None else "N/A"
                lines.append(
                    f"| {mname} | {m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | "
                    f"{m['precision']:.4f} | {m['recall']:.4f} | {m['specificity']:.4f} | "
                    f"{m['f1_score']:.4f} | {m['mcc']:.4f} | {roc_s} | {pr_s} |"
                )
        else:
            lines.append("| Modèle | MAE ($) | MSE | RMSE ($) | R² | MAPE |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for mname, m in metrics_dict.items():
                lines.append(
                    f"| {mname} | {m['mae']:.4f} | {m['mse']:.4f} | {m['rmse']:.4f} | {m['r2']:.4f} | {m['mape']:.4f} |"
                )
        lines.append("")

    lines += [
        "## 4. Garanties Méthodologiques Anti-Fuite de Données",
        "1. Séparation Train/Test stratifiée (`80% / 20%`) effectuée **avant** tout calcul statistique.",
        "2. Bornes IQR, imputation médiane/mode, encodage fréquentiel des zones, encodage One-Hot et standardisation ajustés **uniquement sur X_train**.",
        "3. Rééquilibrage (`SMOTE`, `ADASYN`, etc.) encapsulé dans `imblearn.pipeline.Pipeline` et appliqué **uniquement au Train**.",
    ]
    return "\n".join(lines)


def markdown_to_html_document(md_text: str, title: str = "Rapport Data Mining NYC Taxi 2025") -> str:
    """Wrap generated markdown report into a styled HTML document."""
    escaped = md_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>{title}</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; max-width: 960px; margin: 40px auto; padding: 24px; background: #f8f7f3; color: #1a1f1c; line-height: 1.6; }}
  .card {{ background: #ffffff; border: 1px solid #d7d2c4; border-radius: 10px; padding: 28px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); }}
  h1 {{ color: #1b5e20; border-bottom: 3px solid #1b5e20; padding-bottom: 8px; }}
  pre {{ white-space: pre-wrap; font-family: inherit; }}
</style>
</head>
<body>
<div class="card">
<pre>{escaped}</pre>
</div>
</body>
</html>"""


def export_excel_workbook(
    metrics_df: pd.DataFrame,
    balancing_df: Optional[pd.DataFrame] = None,
    quality_df: Optional[pd.DataFrame] = None,
    sample_df: Optional[pd.DataFrame] = None,
) -> bytes:
    """Export metrics, balancing benchmark, quality audit, and sample rows to an Excel workbook."""
    buf = BytesIO()
    try:
        import xlsxwriter  # noqa: F401

        engine = "xlsxwriter"
    except ImportError:
        engine = "openpyxl"

    with pd.ExcelWriter(buf, engine=engine) as writer:
        metrics_df.to_excel(writer, sheet_name="Metriques_ML", index=False)
        if balancing_df is not None and not balancing_df.empty:
            balancing_df.to_excel(writer, sheet_name="Equilibrage_Benchmark", index=False)
        if quality_df is not None and not quality_df.empty:
            quality_df.to_excel(writer, sheet_name="Audit_Qualite", index=False)
        if sample_df is not None and not sample_df.empty:
            sample_df.head(500).to_excel(writer, sheet_name="Echantillon_500", index=False)
    return buf.getvalue()
