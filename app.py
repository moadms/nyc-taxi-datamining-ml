"""Main Streamlit Entrypoint for Équipe 10 — NYC Yellow Taxi Data Mining & ML Platform."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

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
    app_fullscreen = bool(st.session_state.get("app_fullscreen", False))
    in_diaporama = bool(st.session_state.get("show_diaporama", False))
    pres_fullscreen = bool(in_diaporama and st.session_state.get("presentation_fullscreen", False))
    inject_custom_css(
        datashow_mode=datashow_mode,
        presentation_fullscreen=pres_fullscreen,
        app_fullscreen=app_fullscreen,
    )

    default_parquet = resolve_parquet_path()
    saved_audit = _load_saved_audit()
    active_audit = st.session_state.get("quality_audit") or saved_audit

    with st.sidebar:
        st.markdown(f"## 🚕 {PROJECT_META['equipe']}")
        st.caption(f"{' & '.join(PROJECT_META['membres'])}  \n{PROJECT_META['filiere']}")

        st.toggle("📽️ Affichage Datashow (Lisible)", value=True, key="datashow_mode")
        st.toggle("🖥️ Plein Écran (Sans barre haut)", value=False, key="app_fullscreen")
        if st.button("⛶ Basculer Plein Écran Navigateur", width="stretch", key="native_fs_btn"):
            components.html(
                """
                <script>
                const doc = window.parent.document;
                if (!doc.fullscreenElement) {
                    doc.documentElement.requestFullscreen().catch(() => {});
                } else {
                    doc.exitFullscreen().catch(() => {});
                }
                </script>
                """,
                height=0,
            )

        page = st.radio(
            "Navigation :",
            PAGE_OPTIONS,
            key="nav_radio",
            on_change=lambda: st.session_state.__setitem__("show_diaporama", False),
        )

        st.markdown("---")
        done_count = sum(1 for s in range(1, 8) if step_is_validated(s))
        st.markdown(f"### 📊 Avancement : {done_count} / 7 étapes")
        st.progress(done_count / 7.0)

        st.markdown("---")
        active_task = st.session_state.get("task_key", "regression_duration_pretrip")
        st.markdown("### 📌 Contexte Actif")
        st.caption(f"**Sujet** : {PROJECT_META['sujet']}  \n**Tâche** : {FEATURE_SETS[active_task]['title']}")
        if st.session_state.get("quality_audit"):
            st.metric("Courses Dataset", f"{st.session_state['quality_audit']['n_rows']:,}")
        if "X_train" in st.session_state:
            st.metric("Train / Test", f"{len(st.session_state['X_train']):,} / {len(st.session_state['X_test']):,}")

    if st.session_state.get("show_diaporama", False):
        if st.button("⬅️ Retour au Pipeline", key="exit_diaporama_btn"):
            st.session_state["show_diaporama"] = False
            st.rerun()
        render_diaporama_page(active_audit)
        return

    # Visual KDD horizontal roadmap stepper automatically shown above Steps 1..7
    if page in PAGE_OPTIONS[1:]:
        active_step = PAGE_OPTIONS.index(page)
        render_kdd_stepper(active_step)

    if page == PAGE_OPTIONS[0]:
        render_home_page(default_parquet, active_audit)
    elif page == PAGE_OPTIONS[1]:
        render_quality_audit_page(default_parquet, saved_audit)
    elif page == PAGE_OPTIONS[2]:
        render_cleaning_page()
    elif page == PAGE_OPTIONS[3]:
        render_sampling_eda_page(default_parquet)
    elif page == PAGE_OPTIONS[4]:
        render_preprocessing_page()
    elif page == PAGE_OPTIONS[5]:
        render_clustering_page()
    elif page == PAGE_OPTIONS[6]:
        render_modeling_page()
    elif page == PAGE_OPTIONS[7]:
        render_validation_reports_page(active_audit)


if __name__ == "__main__":
    main()
