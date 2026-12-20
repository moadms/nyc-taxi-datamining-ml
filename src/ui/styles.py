"""Custom CSS, step validation gates, concise course cards, and Colab installer helpers."""

from __future__ import annotations

from typing import Dict

import pandas as pd
import streamlit as st

from src.config import ARTIFACTS_DIR, NOTEBOOKS_DIR
from src.course_catalog import COURSE_SECTIONS

PAGE_OPTIONS = [
    "🏠 Accueil · Sujet, Problématique & Objectifs",
    "🎬 Mode Diaporama (Soutenance)",
    "📥 Étape 1 · Collecte, Upload & Audit",
    "🧼 Étape 2 · Problèmes & Nettoyage",
    "🎲 Étape 3 · Échantillonnage Justifié",
    "⚙️ Étape 4 · Prétraitement, Split & Sélection",
    "🗺️ Étape 5 · Clustering Zones (Ch. 6)",
    "🤖 Étape 6 · Modèles ML Durée (Ch. 5 & 4)",
    "🔮 Étape 7 · Validation, Prédiction & Rapports",
]

STEP_TITLES: Dict[int, str] = {
    1: "Étape 1 · Collecte, Upload & Audit",
    2: "Étape 2 · Problèmes & Nettoyage",
    3: "Étape 3 · Échantillonnage Justifié",
    4: "Étape 4 · Prétraitement, Split & Sélection",
    5: "Étape 5 · Clustering Zones (Ch. 6)",
    6: "Étape 6 · Modèles ML Durée (Ch. 5 & 4)",
    7: "Étape 7 · Validation, Prédiction & Rapports",
}


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
            .hero-banner {
                background: linear-gradient(135deg, #1B5E20 0%, #2E7D32 60%, #163D1A 100%);
                padding: 1.6rem 2rem;
                border-radius: 14px;
                color: #FFFFFF;
                margin-bottom: 1.25rem;
                border-left: 6px solid #C59B27;
                box-shadow: 0 6px 20px rgba(27, 94, 32, 0.16);
            }
            .hero-banner h1 { margin: 0; font-size: 1.95rem; font-weight: 800; color: #FFFFFF; }
            .hero-banner p { margin: 0.4rem 0 0 0; color: #E8F5E9; font-size: 0.98rem; }
            .section-title {
                font-size: 1.45rem;
                font-weight: 700;
                color: #1B5E20;
                border-bottom: 2px solid #C59B27;
                padding-bottom: 0.35rem;
                margin: 1rem 0 0.85rem 0;
            }
            .info-card {
                background: #FFFFFF;
                border: 1px solid #DFD9C8;
                border-left: 4px solid #1B5E20;
                border-radius: 10px;
                padding: 0.95rem 1.15rem;
                margin-bottom: 0.75rem;
            }
            .problem-box {
                background: #FFFBEB;
                border: 1px solid #FDE68A;
                border-left: 5px solid #D97706;
                border-radius: 10px;
                padding: 0.8rem 1.1rem;
                margin-bottom: 0.85rem;
            }
            .leakage-guard {
                background: #ECFDF5;
                border: 1px solid #A7F3D0;
                border-left: 5px solid #1B5E20;
                border-radius: 10px;
                padding: 0.8rem 1.1rem;
                margin: 0.75rem 0;
            }
            .slide-card {
                background: #FFFFFF;
                border: 1px solid #D7D2C4;
                border-top: 5px solid #C59B27;
                border-left: 8px solid #1B5E20;
                border-radius: 14px;
                padding: 1.7rem 2.1rem;
                box-shadow: 0 8px 26px rgba(27, 94, 32, 0.10);
                margin-bottom: 1rem;
            }
            .slide-kicker {
                display: inline-block;
                background: #1B5E20;
                color: #FFFFFF;
                padding: 3px 12px;
                border-radius: 999px;
                font-size: 0.78rem;
                font-weight: 700;
                margin-bottom: 0.6rem;
            }
            .slide-card h2 {
                color: #1B5E20;
                margin: 0.25rem 0 0.6rem 0;
                font-size: 1.7rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section(title: str) -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def navigate_to(page_label: str) -> None:
    """Safely switch active page across reruns via staging session key."""
    st.session_state["_pending_nav"] = page_label
    st.rerun()


def set_nav_callback(page_label: str) -> None:
    """Callback-safe navigation executed BEFORE widgets instantiate (zero double-rerun)."""
    st.session_state["_pending_nav"] = page_label


def validate_and_go_callback(step_num: int, next_page_label: str) -> None:
    """Callback-safe step validation & navigation executed cleanly prior to render."""
    validated = dict(st.session_state.get("validated_steps", {}))
    validated[step_num] = True
    st.session_state["validated_steps"] = validated
    st.session_state["_pending_nav"] = next_page_label


def step_is_validated(step_num: int) -> bool:
    validated = st.session_state.get("validated_steps", {})
    return bool(validated.get(step_num, False))


def mark_step_validated(step_num: int) -> None:
    validated = dict(st.session_state.get("validated_steps", {}))
    validated[step_num] = True
    st.session_state["validated_steps"] = validated


def invalidate_from_step(step_num: int) -> None:
    """Reset validations & downstream state from `step_num` onward when parameters change."""
    validated = dict(st.session_state.get("validated_steps", {}))
    for s in range(step_num, 8):
        validated.pop(s, None)
    st.session_state["validated_steps"] = validated

    downstream_keys = {
        1: ["cleaning_audit_log", "clean_params", "clean_stats", "df_sample", "sampling_comparison", "sampling_config", "X_train", "X_test", "y_train", "y_test", "X_train_proc", "X_test_proc", "preprocessor", "feature_names_proc", "selection_summary", "cluster_results", "live_suite", "ml_validation"],
        2: ["df_sample", "sampling_comparison", "sampling_config", "X_train", "X_test", "y_train", "y_test", "X_train_proc", "X_test_proc", "preprocessor", "feature_names_proc", "selection_summary", "cluster_results", "live_suite", "ml_validation"],
        3: ["X_train", "X_test", "y_train", "y_test", "X_train_proc", "X_test_proc", "preprocessor", "feature_names_proc", "selection_summary", "live_suite", "ml_validation"],
        4: ["live_suite", "ml_validation"],
        5: [],
        6: ["ml_validation"],
    }
    for k in downstream_keys.get(step_num, []):
        st.session_state.pop(k, None)


def require_step_gate(required_step: int, current_title: str) -> bool:
    """Enforce sequential step validation; render clear lock prompt if prerequisite incomplete."""
    if required_step <= 0 or step_is_validated(required_step):
        return True

    target_page = PAGE_OPTIONS[required_step + 1]  # index 0=Home, 1=Diapo, 2=Step1 -> required_step + 1
    st.warning(
        f"🔒 **{current_title} est verrouillée.**\n\n"
        f"Selon le protocole strict KDD demandé, vous devez d'abord exécuter et **valider l'Étape {required_step}** "
        f"(*{STEP_TITLES.get(required_step, '')}*) avant de passer à cette étape."
    )
    st.button(
        f"⬅️ Revenir à l'Étape {required_step} pour la valider",
        type="primary",
        on_click=set_nav_callback,
        args=(target_page,),
    )
    return False


def render_step_problem_and_defs(problem_text: str, section_key: str, expanded_defs: bool = False) -> None:
    """Show concise problem statement + 1-line course technique definitions."""
    st.markdown(
        f'<div class="problem-box"><b>🔎 Problème traité à cette étape :</b> {problem_text}</div>',
        unsafe_allow_html=True,
    )
    sec = COURSE_SECTIONS.get(section_key)
    if sec:
        with st.expander(f"📘 Fiches Techniques du Cours — {sec['title']} (Définitions simples)", expanded=expanded_defs):
            st.dataframe(pd.DataFrame(sec["items"]), width="stretch", hide_index=True)


def render_validation_gate(
    step_num: int,
    next_page_label: str,
    ready: bool,
    missing_msg: str,
    summary_text: str = "",
) -> None:
    """Render bottom validation gate allowing user to lock/unlock next step."""
    st.markdown("---")
    already = step_is_validated(step_num)
    c1, c2 = st.columns([2, 1])
    with c1:
        if already:
            st.success(f"✅ **Étape {step_num} validée.** {summary_text}")
        elif ready:
            st.info(f"🟢 **Prêt à valider l'Étape {step_num}.** {summary_text}")
        else:
            st.warning(f"⏳ **En attente :** {missing_msg}")
    with c2:
        btn_label = (
            f"✅ Étape {step_num} Validée — Aller à la suite →"
            if already
            else f"✅ Valider Étape {step_num} & Débloquer Étape {step_num + 1} →"
        )
        st.button(
            btn_label,
            type="primary",
            disabled=not ready,
            width="stretch",
            key=f"gate_btn_{step_num}",
            on_click=validate_and_go_callback,
            args=(step_num, next_page_label),
        )


def render_colab_install_box(expanded: bool = False) -> None:
    """Show concise Google Colab notebook installation guide & download button."""
    nb_path = NOTEBOOKS_DIR / "NYC_Taxi_2025_Colab_Training.ipynb"
    zip_path = ARTIFACTS_DIR / "colab_artifacts.zip"
    with st.expander("📓 Installer & Exécuter le Notebook Google Colab depuis le site", expanded=expanded):
        st.markdown(
            "1. **Téléchargez** le notebook `NYC_Taxi_2025_Colab_Training.ipynb` ci-dessous.\n"
            "2. **Ouvrez** [Google Colab](https://colab.research.google.com/) → *Importer le notebook* → chargez votre fichier Parquet.\n"
            "3. **Exécutez** pour générer `colab_artifacts.zip`, puis réimportez l'archive à l'**Étape 6** si besoin."
        )
        c1, c2 = st.columns(2)
        with c1:
            if nb_path.exists():
                st.download_button(
                    "📓 Télécharger Notebook Colab (.ipynb)",
                    data=nb_path.read_bytes(),
                    file_name="NYC_Taxi_2025_Colab_Training.ipynb",
                    mime="application/json",
                    width="stretch",
                    key=f"dl_nb_{expanded}_{st.session_state.get('nav_radio', 'home')}",
                )
        with c2:
            if zip_path.exists():
                st.download_button(
                    "📦 Télécharger Artefacts Pré-entraînés (.zip)",
                    data=zip_path.read_bytes(),
                    file_name="colab_artifacts.zip",
                    mime="application/zip",
                    width="stretch",
                    key=f"dl_zip_{expanded}_{st.session_state.get('nav_radio', 'home')}",
                )
