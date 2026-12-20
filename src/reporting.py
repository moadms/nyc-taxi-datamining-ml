"""Reporting, Excel/Markdown/HTML exports, and Colab artifact serialization/loading."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, PROJECT_META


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
    target_unit: str = "min",
    sampling_comp: Optional[pd.DataFrame] = None,
    cluster_results: Optional[Dict[str, Any]] = None,
) -> str:
    """Generate a structured KDD analytical report in Markdown for Équipe 10."""
    lines = [
        f"# 🚕 Rapport Professionnel de Data Mining — {PROJECT_META['sujet']}",
        "",
        f"- **Équipe** : {PROJECT_META['equipe']} ({' & '.join(PROJECT_META['membres'])})",
        f"- **Encadrant** : {PROJECT_META['encadrant']} — {PROJECT_META['filiere']}",
        f"- **Problématique** : {PROJECT_META['problematique']}",
        f"- **Tâche analysée** : {task_title}",
        f"- **Date de génération** : {datetime.now().strftime('%d/%m/%Y %H:%M')}",
        "",
        "---",
        "",
    ]

    if quality_audit:
        lines += [
            "## 1. Collecte, Audit Qualité & Data Engineering (Jeu Complet)",
            f"- **Fichier** : `{quality_audit.get('file_name', 'Parquet')}` ({quality_audit['n_rows']:,} courses × {quality_audit['n_cols']} colonnes)",
            f"- **Doublons exacts** : {quality_audit['n_duplicates']:,}",
            f"- **Valeurs manquantes structurelles (MNAR `payment_type == 0`)** : {quality_audit.get('anomalies', {}).get('flex_fare_mnar_rows', 0):,} lignes",
            f"- **Période brute** : `{quality_audit.get('pickup_min', '-')}` → `{quality_audit.get('pickup_max', '-')}`",
            "",
            "| Dimension Qualité | Score |",
            "|---|---:|",
        ]
        for dim, sc in quality_audit["quality_dimensions"].items():
            lines.append(f"| {dim} | {sc:.2f}% |")
        lines.append("")

    if sampling_comp is not None and not sampling_comp.empty:
        lines += [
            "## 2. Échantillonnage Justifié (Chapitre 03 — Comparatif MAD)",
            "",
        ]
        cols_s = [c for c in ["Méthode", "Effectif", "MAD Heures (pts %)", "MAD Jours (pts %)", "Zones Couvertes", "Durée Moy. (min)"] if c in sampling_comp.columns]
        lines.append("| " + " | ".join(cols_s) + " |")
        lines.append("|" + "|".join(["---"] * len(cols_s)) + "|")
        for _, r in sampling_comp.iterrows():
            lines.append("| " + " | ".join(str(r[c]) for c in cols_s) + " |")
        lines.append("")

    if cluster_results:
        lines += [
            "## 3. Regroupement des Zones par Profil Horaire (Clustering — Chapitre 06)",
            f"- **Algorithme** : {cluster_results.get('algorithm_label', cluster_results.get('algorithm'))}",
            f"- **Clusters découverts** : {cluster_results.get('n_clusters_found')} (Bruit : {cluster_results.get('n_noise_zones', 0)})",
            f"- **Silhouette** : `{cluster_results.get('silhouette')}` | **Davies-Bouldin** : `{cluster_results.get('davies_bouldin')}`",
            "",
        ]
        if cluster_results.get("cluster_summary"):
            lines.append("| Cluster | Interprétation | Nb Zones | Total Courses | Top 3 Heures Pics |")
            lines.append("|---|---|---:|---:|---|")
            for r in cluster_results["cluster_summary"]:
                lines.append(
                    f"| {r['Cluster']} | {r['Interprétation Métier']} | {r['Nb Zones']} | {r['Total Courses']:,} | {r['Top 3 Heures Pics']} |"
                )
            lines.append("")

    if balancing_df is not None and not balancing_df.empty:
        lines += [
            "## 4. Benchmark Équilibrage des Classes (Train uniquement — Zéro Data Leakage)",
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
        lines += ["## 5. Comparaison des Modèles de Machine Learning", ""]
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
            lines.append(f"| Modèle | MAE ({target_unit}) | MSE | RMSE ({target_unit}) | R² | MAPE |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for mname, m in metrics_dict.items():
                lines.append(
                    f"| {mname} | {m['mae']:.4f} | {m['mse']:.4f} | {m['rmse']:.4f} | {m['r2']:.4f} | {m['mape']:.4f} |"
                )
        lines.append("")

    lines += [
        "## 6. Garanties Méthodologiques Anti-Fuite de Données & Limites",
        "1. Séparation Train/Test (`80% / 20%` aléatoire ou chronologique J1–24/J25–31) effectuée **avant** tout calcul statistique.",
        "2. Bornes IQR, imputation, encodage fréquentiel/cible et mise à l'échelle ajustés **uniquement sur X_train**.",
        "3. Limites explicites : données d'un seul mois (sans météo ni trafic en temps réel) ; corrélation ≠ causalité.",
    ]
    return "\n".join(lines)


def build_html_diaporama_deck(slides_data: List[Dict[str, Any]]) -> str:
    """Export an interactive keyboard-driven HTML presentation deck starting with Animated Intro + Subject."""
    import html as _html
    from src.ui.animations import build_intro_problem_solution_svg

    intro_anim_html = build_intro_problem_solution_svg()
    slides_html = []
    for idx, sl in enumerate(slides_data):
        bullets_html = "".join(f"<li>{_html.escape(b)}</li>" for b in sl.get("bullets", []))
        kpis_html = "".join(
            f'<div class="kpi"><span class="kval">{_html.escape(str(k["value"]))}</span><span class="klab">{_html.escape(str(k["label"]))}</span></div>'
            for k in sl.get("kpis", [])
        )
        anim_block = intro_anim_html if idx == 0 else ""
        slides_html.append(
            f"""
            <section class="slide {'active' if idx == 0 else ''}" data-index="{idx}">
                <div class="badge">{_html.escape(sl.get('badge', f'Slide {idx+1}'))}</div>
                <h1>{_html.escape(sl['title'])}</h1>
                <p class="subtitle">{_html.escape(sl.get('subtitle', ''))}</p>
                {anim_block}
                {f'<div class="kpis">{kpis_html}</div>' if kpis_html else ''}
                <ul class="bullets">{bullets_html}</ul>
                <div class="footer">{_html.escape(PROJECT_META['equipe'])} — {' & '.join(PROJECT_META['membres'])} | {idx+1} / {len(slides_data)}</div>
            </section>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>Soutenance Data Mining — {PROJECT_META['equipe']} — {PROJECT_META['sujet']}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: 'Segoe UI', Arial, sans-serif; background: #122115; color: #1A1F1C; overflow: hidden; }}
  .deck {{ width: 100vw; height: 100vh; display: flex; align-items: center; justify-content: center; padding: 24px; }}
  .slide {{ display: none; width: min(1120px, 95vw); min-height: min(650px, 88vh); background: #F8F7F3; border-radius: 18px; border-left: 10px solid #1B5E20; border-top: 4px solid #C59B27; padding: 48px 56px; position: relative; box-shadow: 0 24px 70px rgba(0,0,0,0.45); flex-direction: column; justify-content: space-between; }}
  .slide.active {{ display: flex; }}
  .badge {{ display: inline-block; background: #1B5E20; color: #fff; padding: 6px 14px; border-radius: 999px; font-size: 13px; font-weight: 700; letter-spacing: 0.06em; align-self: flex-start; }}
  h1 {{ margin: 16px 0 8px 0; font-size: 36px; color: #1B5E20; line-height: 1.2; }}
  .subtitle {{ font-size: 18px; color: #4A5550; margin: 0 0 20px 0; line-height: 1.5; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin: 12px 0 20px 0; }}
  .kpi {{ background: #fff; border: 1px solid #DFD9C8; border-left: 4px solid #C59B27; border-radius: 10px; padding: 14px 18px; }}
  .kval {{ display: block; font-size: 26px; font-weight: 800; color: #1B5E20; }}
  .klab {{ font-size: 13px; color: #55615B; }}
  .bullets {{ font-size: 19px; line-height: 1.65; margin: 0; padding-left: 24px; color: #1E2722; }}
  .bullets li {{ margin-bottom: 10px; }}
  .footer {{ margin-top: 24px; padding-top: 12px; border-top: 1px solid #DFD9C8; font-size: 13px; color: #5C6B62; display: flex; justify-content: space-between; }}
  .controls {{ position: fixed; bottom: 16px; right: 24px; display: flex; gap: 10px; z-index: 20; }}
  .controls button {{ background: #1B5E20; color: #fff; border: 1px solid #C59B27; border-radius: 8px; padding: 8px 16px; font-weight: 700; cursor: pointer; }}
  @media print {{ body {{ overflow: visible; background: #fff; }} .controls {{ display: none; }} .slide {{ display: flex !important; page-break-after: always; width: 100%; height: auto; box-shadow: none; margin-bottom: 24px; }} }}
</style>
</head>
<body>
<div class="deck">{''.join(slides_html)}</div>
<div class="controls">
  <button onclick="move(-1)">⬅ Précédent</button>
  <button onclick="move(1)">Suivant ➡</button>
  <button onclick="window.print()">⎙ Imprimer / PDF</button>
</div>
<script>
  let cur = 0;
  const slides = document.querySelectorAll('.slide');
  function show(i) {{
    slides[cur].classList.remove('active');
    cur = Math.max(0, Math.min(slides.length - 1, i));
    slides[cur].classList.add('active');
  }}
  function move(d) {{ show(cur + d); }}
  document.addEventListener('keydown', (e) => {{
    if (e.key === 'ArrowRight' || e.key === ' ') move(1);
    if (e.key === 'ArrowLeft') move(-1);
  }});
</script>
</body>
</html>"""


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
