"""Main Streamlit Entrypoint for Équipe 10 — NYC Yellow Taxi Data Mining & ML Platform."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import ARTIFACTS_DIR, FEATURE_SETS, PROJECT_META, resolve_parquet_path
from src.ui.page_cleaning import render_cleaning_page
from src.ui.page_clustering import render_clustering_page
from src.ui.page_diaporama import render_diaporama_page
from src.ui.page_home import render_home_page
from src.ui.page_modeling import render_modeling_page
from src.ui.page_preprocessing import render_preprocessing_page
from src.ui.page_quality_audit import render_quality_audit_page
from src.ui.page_sampling_eda import render_sampling_eda_page
from src.ui.page_validation_reports import render_validation_reports_page
from src.ui.styles import (
    PAGE_OPTIONS,
    inject_custom_css,
    render_kdd_stepper,
    step_is_validated,
)

st.set_page_config(
    page_title=f"{PROJECT_META['equipe']} · NYC Taxi Data Mining",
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
    # Safe navigation state update BEFORE radio instantiation
    if "_pending_nav" in st.session_state:
        st.session_state["nav_radio"] = st.session_state.pop("_pending_nav")
    if "nav_radio" not in st.session_state:
        st.session_state["nav_radio"] = PAGE_OPTIONS[0]

    datashow_mode = st.session_state.get("datashow_mode", True)
    in_diaporama = st.session_state.get("nav_radio") == PAGE_OPTIONS[1]
    pres_fullscreen = bool(in_diaporama and st.session_state.get("presentation_fullscreen", False))
    inject_custom_css(datashow_mode=datashow_mode, presentation_fullscreen=pres_fullscreen)

    default_parquet = resolve_parquet_path()
    saved_audit = _load_saved_audit()
    active_audit = st.session_state.get("quality_audit") or saved_audit

    with st.sidebar:
        st.markdown(f"## 🚕 {PROJECT_META['equipe']}")
        st.caption(f"{' & '.join(PROJECT_META['membres'])}  \n{PROJECT_META['filiere']}")

        st.toggle("📽️ Affichage Datashow (Lisible)", value=True, key="datashow_mode")

        page = st.radio("Navigation KDD :", PAGE_OPTIONS, key="nav_radio")

        st.markdown("---")
        st.markdown("### 🔒 Validation Séquentielle")
        step_names = [
            (1, "1. Collecte & Audit"),
            (2, "2. Nettoyage %"),
            (3, "3. Échantillonnage"),
            (4, "4. Prép. Anti-Fuite"),
            (5, "5. Clustering Zones"),
            (6, "6. Modèles ML Durée"),
            (7, "7. Validation & Export"),
        ]
        lines = []
        for s_num, s_lbl in step_names:
            done = step_is_validated(s_num)
            unlocked = s_num == 1 or step_is_validated(s_num - 1)
            icon = "✅" if done else ("🟢" if unlocked else "🔒")
            lines.append(f"{icon} {s_lbl}")
        st.caption("  \n".join(lines))

        st.markdown("---")
        active_task = st.session_state.get("task_key", "regression_duration_pretrip")
        st.markdown("### 📌 Contexte Actif")
        st.caption(f"**Sujet** : {PROJECT_META['sujet']}  \n**Tâche** : {FEATURE_SETS[active_task]['title']}")
        if st.session_state.get("quality_audit"):
            st.metric("Courses Dataset", f"{st.session_state['quality_audit']['n_rows']:,}")
        if "X_train" in st.session_state:
            st.metric("Train / Test", f"{len(st.session_state['X_train']):,} / {len(st.session_state['X_test']):,}")

    # Visual KDD horizontal roadmap stepper automatically shown above Steps 1..7
    if page in PAGE_OPTIONS[2:]:
        active_step = PAGE_OPTIONS.index(page) - 1
        render_kdd_stepper(active_step)

    if page == PAGE_OPTIONS[0]:
        render_home_page(default_parquet, active_audit)
    elif page == PAGE_OPTIONS[1]:
        render_diaporama_page(active_audit)
    elif page == PAGE_OPTIONS[2]:
        render_quality_audit_page(default_parquet, saved_audit)
    elif page == PAGE_OPTIONS[3]:
        render_cleaning_page()
    elif page == PAGE_OPTIONS[4]:
        render_sampling_eda_page(default_parquet)
    elif page == PAGE_OPTIONS[5]:
        render_preprocessing_page()
    elif page == PAGE_OPTIONS[6]:
        render_clustering_page()
    elif page == PAGE_OPTIONS[7]:
        render_modeling_page()
    elif page == PAGE_OPTIONS[8]:
        render_validation_reports_page(active_audit)


if __name__ == "__main__":
    main()
