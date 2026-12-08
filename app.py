"""Main Streamlit Entrypoint for NYC Yellow Taxi 2025 Data Mining & ML Studio."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import ARTIFACTS_DIR, FEATURE_SETS, resolve_parquet_path
from src.ui.page_balancing import render_balancing_page
from src.ui.page_feature_selection import render_feature_selection_page
from src.ui.page_home import render_home_page
from src.ui.page_modeling import render_modeling_page
from src.ui.page_prediction import render_prediction_page
from src.ui.page_preprocessing import render_preprocessing_page
from src.ui.page_quality_audit import render_quality_audit_page
from src.ui.page_reports import render_reports_page
from src.ui.page_sampling_eda import render_sampling_eda_page
from src.ui.styles import inject_custom_css

st.set_page_config(
    page_title="NYC Taxi 2025 — Studio Data Mining & ML",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def _load_saved_audit() -> dict | None:
    audit_path = ARTIFACTS_DIR / "data_quality_audit.json"
    if audit_path.exists():
        with open(audit_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def main() -> None:
    inject_custom_css()
    parquet_path = resolve_parquet_path()
    quality_audit = st.session_state.get("quality_audit") or _load_saved_audit()

    with st.sidebar:
        st.markdown("## 🚕 Navigation KDD")
        samp_done = "✅" if "X_train" in st.session_state else "⏳"
        prep_done = "✅" if "X_train_proc" in st.session_state else "⏳"
        sel_done = "✅" if "selection_summary" in st.session_state else "⏳"
        bal_done = "✅" if "balancing_method" in st.session_state else "⏳"
        ml_done = "✅" if (ARTIFACTS_DIR / "classification_high_tip" / "summary.json").exists() else "⏳"

        page = st.radio(
            "Étapes du Pipeline :",
            [
                "🏠 Accueil & Architecture KDD",
                "📥 Étape 1 : Audit Qualité (3.47M)",
                "🎲 Étape 2 : Échantillonnage & EDA",
                "🧹 Étape 3 : Prétraitement & IQR",
                "🎯 Étape 4 : Sélection de Variables",
                "⚖️ Étape 5 : Équilibrage Classes",
                "🤖 Étape 6 : Modèles ML & Colab",
                "🔮 Étape 7 : Prédiction Temps Réel",
                "📄 Étape 8 : Rapports & Export Colab",
            ],
        )

        st.markdown("---")
        st.markdown("### 🚦 Progression Pipeline")
        st.caption(
            f"Échantillon & Split : {samp_done}  \n"
            f"Prétraitement IQR : {prep_done}  \n"
            f"Sélection Variables : {sel_done}  \n"
            f"Équilibrage Train : {bal_done}  \n"
            f"Modèles Pré-entraînés : {ml_done}"
        )

        st.markdown("---")
        active_task = st.session_state.get("task_key", "classification_high_tip")
        st.markdown("### 📌 Contexte Actif")
        st.caption(f"**Tâche** : {FEATURE_SETS[active_task]['title']}")
        if quality_audit:
            st.metric("Courses Parquet", f"{quality_audit['n_rows']:,}")
        if "X_train" in st.session_state:
            st.metric("Train / Test", f"{len(st.session_state['X_train']):,} / {len(st.session_state['X_test']):,}")

    if page.startswith("🏠"):
        render_home_page(parquet_path, quality_audit)
    elif page.startswith("📥"):
        render_quality_audit_page(parquet_path, quality_audit)
    elif page.startswith("🎲"):
        render_sampling_eda_page(parquet_path)
    elif page.startswith("🧹"):
        render_preprocessing_page()
    elif page.startswith("🎯"):
        render_feature_selection_page()
    elif page.startswith("⚖️"):
        render_balancing_page()
    elif page.startswith("🤖"):
        render_modeling_page()
    elif page.startswith("🔮"):
        render_prediction_page()
    elif page.startswith("📄"):
        render_reports_page(quality_audit)


if __name__ == "__main__":
    main()
