"""Step 8: Executive Reports (Markdown, HTML, Multi-sheet Excel) & Google Colab Export Guide."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import ARTIFACTS_DIR, FEATURE_SETS, NOTEBOOKS_DIR
from src.reporting import (
    export_excel_workbook,
    generate_markdown_report,
    load_task_artifacts,
    markdown_to_html_document,
)
from src.ui.styles import render_section


def render_reports_page(quality_audit: dict | None) -> None:
    render_section("📄 Étape 8 : Rapports Exécutifs, Exports Excel & Notebook Google Colab")

    task_key = st.session_state.get("task_key", "classification_high_tip")
    cfg = FEATURE_SETS[task_key]
    art = load_task_artifacts(task_key)

    metrics_dict = (
        st.session_state["live_suite"]["metrics"]
        if "live_suite" in st.session_state and st.session_state.get("task_key") == task_key
        else (art.get("metrics", {}) if art else {})
    )
    bal_df = st.session_state.get("balancing_benchmark")
    if bal_df is None and art and art.get("meta", {}).get("balancing_benchmark"):
        bal_df = pd.DataFrame(art["meta"]["balancing_benchmark"])

    bal_method = st.session_state.get(
        "balancing_method",
        art.get("meta", {}).get("best_balancing_method", "smote") if art else "smote",
    )

    tab1, tab2, tab3 = st.tabs(["📝 Rapport Markdown / HTML", "📊 Export Excel & CSV", "☁️ Notebook Google Colab"])

    with tab1:
        md_report = generate_markdown_report(
            quality_audit=quality_audit,
            task_title=cfg["title"],
            metrics_dict=metrics_dict,
            task_type=cfg["task_type"],
            balancing_df=bal_df,
            balancing_method=bal_method,
        )
        st.markdown(md_report)
        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "📝 Télécharger Rapport Markdown (.md)",
                data=md_report,
                file_name=f"rapport_datamining_{task_key}_{datetime.now().strftime('%Y%m%d')}.md",
                mime="text/markdown",
                width="stretch",
            )
        with c2:
            st.download_button(
                "🌐 Télécharger Rapport HTML (.html)",
                data=markdown_to_html_document(md_report),
                file_name=f"rapport_datamining_{task_key}_{datetime.now().strftime('%Y%m%d')}.html",
                mime="text/html",
                width="stretch",
            )

    with tab2:
        if metrics_dict:
            metrics_df = pd.DataFrame(metrics_dict).T.reset_index().rename(columns={"index": "Modèle"})
            # Remove nested curve arrays for clean Excel export
            drop_nested = [c for c in ["roc_curve", "pr_curve", "threshold_sweep", "confusion_matrix"] if c in metrics_df.columns]
            metrics_clean_df = metrics_df.drop(columns=drop_nested)
            quality_df = pd.DataFrame(quality_audit.get("cleaning_audit_log", [])) if quality_audit else None
            sample_df = st.session_state.get("df_sample")

            xlsx_bytes = export_excel_workbook(
                metrics_df=metrics_clean_df,
                balancing_df=bal_df,
                quality_df=quality_df,
                sample_df=sample_df,
            )
            st.download_button(
                "📊 Télécharger Classeur Excel Complet (.xlsx)",
                data=xlsx_bytes,
                file_name=f"nyc_taxi_datamining_{task_key}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
                type="primary",
            )
            st.dataframe(metrics_clean_df, width="stretch", hide_index=True)
        else:
            st.info("Entraînez ou chargez des modèles pour exporter leurs métriques Excel.")

    with tab3:
        nb_path = NOTEBOOKS_DIR / "NYC_Taxi_2025_Colab_Training.ipynb"
        st.markdown(
            """
            ### ☁️ Entraînement sur Google Colab → Déploiement dans Streamlit
            1. Ouvrez **Google Colab** (`colab.research.google.com`) et importez le notebook `NYC_Taxi_2025_Colab_Training.ipynb`.
            2. Exécutez toutes les cellules (le notebook lit votre Parquet depuis Drive/Upload ou le télécharge depuis NYC TLC).
            3. Récupérez l'archive `colab_artifacts.zip` générée à la fin du notebook.
            4. Importez `colab_artifacts.zip` dans **Étape 6 : Modèles ML & Colab** pour mettre à jour l'application Streamlit !
            """
        )
        if nb_path.exists():
            st.download_button(
                "📓 Télécharger le Notebook Google Colab (.ipynb)",
                data=nb_path.read_bytes(),
                file_name="NYC_Taxi_2025_Colab_Training.ipynb",
                mime="application/json",
                width="stretch",
            )
        zip_path = ARTIFACTS_DIR / "colab_artifacts.zip"
        if zip_path.exists():
            st.download_button(
                "📦 Télécharger les Artefacts Entraînés Actuels (colab_artifacts.zip)",
                data=zip_path.read_bytes(),
                file_name="colab_artifacts.zip",
                mime="application/zip",
                width="stretch",
            )
