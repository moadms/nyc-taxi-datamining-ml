"""Modern Datashow-ready design system, animated Problem->Solution step cards, sequential KDD gates & Colab helpers."""

from __future__ import annotations

from typing import Dict

import streamlit as st

from src.config import ARTIFACTS_DIR, NOTEBOOKS_DIR
from src.course_catalog import COURSE_SECTIONS
from src.ui.animations import render_step_motion_video

PAGE_OPTIONS = [
    "🏠 Accueil · Vidéo & Sujet",
    "1. Collecte & Qualité",
    "2. Nettoyage & Seuils %",
    "3. Échantillonnage MAD",
    "4. Split & Prétraitement",
    "5. Clustering Zones 24h",
    "6. Modèles ML Durée",
    "7. Validation & Rapports",
]

STEP_TITLES: Dict[int, str] = {
    1: "1. Collecte & Audit Qualité",
    2: "2. Nettoyage & Seuils %",
    3: "3. Échantillonnage MAD",
    4: "4. Split & Prétraitement",
    5: "5. Clustering Zones 24h",
    6: "6. Modèles ML Durée",
    7: "7. Validation & Rapports",
}

_STEP_STEPPER_META = [
    (1, "📥", "Collecte"),
    (2, "🧼", "Nettoyage"),
    (3, "🎲", "Échantillon"),
    (4, "⚙️", "Préparation"),
    (5, "🗺️", "Clustering"),
    (6, "🤖", "Modèles ML"),
    (7, "🔮", "Validation"),
]

_DEFAULT_SOLUTIONS = {
    "quality": ("1", "Analyser les 6 dimensions qualité via Polars (MNAR, doublons, contrat schéma) avant d'altérer la donnée."),
    "cleaning": ("2", "Appliquer des règles fixes reproductibles (durée, distance, vitesse, seuils % manquants) sans calcul statistique global."),
    "sampling": ("3", "Tirer un échantillon stratifié (Heure × Jour) justifié mathématiquement par un écart MAD minimal."),
    "preprocessing": ("4", "Séparer 80/20 d'abord, puis ajuster Médiane/Moyenne/IQR/Z-Score/Encodage uniquement sur X_train."),
    "clustering": ("5", "Extraire les vecteurs horaires h00–h23 normalisés par zone et comparer K-Means, CAH, DBSCAN, GMM + ARI."),
    "regression_models": ("6", "Comparer tous les algorithmes du cours (Linéaire, Ridge, Lasso, Arbre, RF, k-NN, SVR, HGB) face à la Baseline Médiane."),
    "classification_models": ("6", "Tester Logistique, Arbre, RF, k-NN, Naive Bayes, SVM avec rééquilibrage SMOTE/ADASYN sur Train seul."),
}


def _pick_tech_icon(name: str) -> str:
    low = name.lower()
    if "colonne" in low:
        return "🗂️"
    if "ligne" in low or "suppression" in low:
        return "✂️"
    if "médiane" in low or "moyenne" in low or "skew" in low:
        return "📊"
    if "mode" in low or "constante" in low or "knn" in low:
        return "🏷️"
    if "sentinelle" in low or "mnar" in low or "indicateur" in low:
        return "🕳️"
    if "fuite" in low:
        return "🛡️"
    if "iqr" in low or "z-score" in low or "outlier" in low:
        return "📏"
    if "stratifié" in low or "aléatoire" in low or "systématique" in low or "grappe" in low:
        return "🎲"
    if "k-means" in low or "cah" in low or "dbscan" in low or "gmm" in low:
        return "🗺️"
    if "coude" in low or "silhouette" in low or "ari" in low:
        return "📐"
    if "ridge" in low or "lasso" in low or "linéaire" in low or "logistique" in low:
        return "📈"
    if "arbre" in low or "forest" in low or "boosting" in low:
        return "🌳"
    if "svr" in low or "svm" in low:
        return "🧭"
    if "standard" in low or "encodage" in low or "sélection" in low:
        return "⚙️"
    return "🔹"


def inject_custom_css(
    datashow_mode: bool = True,
    presentation_fullscreen: bool = False,
    app_fullscreen: bool = False,
) -> None:
    body_size = "18px" if (datashow_mode or app_fullscreen) else "15px"
    h_scale = "1.45" if (datashow_mode or app_fullscreen) else "1.0"
    metric_val_size = "2.25rem" if (datashow_mode or app_fullscreen) else "1.65rem"
    tab_font = "1.05rem" if (datashow_mode or app_fullscreen) else "0.92rem"
    pad_top = "1.0rem" if app_fullscreen else ("3.75rem" if datashow_mode else "3.35rem")
    max_w = "100%" if app_fullscreen else "1420px"
    header_hide_css = (
        'header[data-testid="stHeader"] { display: none !important; }'
        if app_fullscreen
        else ""
    )
    sidebar_hide_css = (
        '[data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }'
        if presentation_fullscreen
        else ""
    )

    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700;800&display=swap');

            html, body, [class*="css"] {{
                font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif !important;
                font-size: {body_size};
            }}
            .block-container {{
                padding-top: {pad_top} !important;
                max-width: {max_w} !important;
                padding-left: {"2.4rem" if app_fullscreen else "1.5rem"} !important;
                padding-right: {"2.4rem" if app_fullscreen else "1.5rem"} !important;
            }}
            {header_hide_css}
            {sidebar_hide_css}

            @keyframes fadeInUp {{
                from {{ opacity: 0; transform: translateY(10px); }}
                to {{ opacity: 1; transform: translateY(0); }}
            }}
            @keyframes pulseGlow {{
                0%, 100% {{ box-shadow: 0 0 0 0 rgba(197, 155, 39, 0.35); }}
                50% {{ box-shadow: 0 0 0 6px rgba(197, 155, 39, 0.0); }}
            }}

            .hero-banner {{
                background: linear-gradient(125deg, #072614 0%, #0E4A28 55%, #156237 100%);
                padding: 1.75rem 2.2rem;
                border-radius: 18px;
                color: #FFFFFF;
                margin-bottom: 1.25rem;
                border-left: 8px solid #EAB308;
                box-shadow: 0 12px 32px rgba(7, 38, 20, 0.20);
                animation: fadeInUp .45s ease-out;
            }}
            .hero-kicker {{
                display: inline-block;
                background: rgba(234, 179, 8, 0.18);
                color: #FDE047;
                border: 1px solid rgba(253, 224, 71, 0.45);
                padding: 3px 12px;
                border-radius: 999px;
                font-size: 0.78rem;
                font-weight: 800;
                letter-spacing: 0.5px;
                margin-bottom: 0.55rem;
            }}
            .hero-banner h1 {{
                font-family: 'Space Grotesk', sans-serif !important;
                margin: 0;
                font-size: calc(1.5rem * {h_scale});
                font-weight: 800;
                color: #FFFFFF;
                letter-spacing: -0.02em;
            }}
            .hero-banner p {{ margin: 0.45rem 0 0 0; color: #DCFCE7; font-size: 1.04rem; line-height: 1.45; }}

            .section-title {{
                font-family: 'Space Grotesk', sans-serif !important;
                font-size: calc(1.28rem * {h_scale});
                font-weight: 800;
                color: #0D5C34;
                border-bottom: 3px solid #EAB308;
                padding-bottom: 0.4rem;
                margin: 0.85rem 0 1rem 0;
                animation: fadeInUp .35s ease-out;
            }}

            .stepper-wrap {{
                display: grid;
                grid-template-columns: repeat(7, minmax(0, 1fr));
                gap: 8px;
                margin-bottom: 1rem;
                animation: fadeInUp .35s ease-out;
            }}
            .step-pill {{
                border-radius: 11px;
                padding: 8px 8px;
                text-align: center;
                font-size: 0.82rem;
                font-weight: 700;
                line-height: 1.25;
                transition: transform .2s ease;
            }}
            .step-done {{ background: #ECFDF5; border: 1.5px solid #10B981; color: #065F46; }}
            .step-active {{
                background: linear-gradient(135deg, #0D5C34, #15803D);
                border: 2px solid #EAB308;
                color: #FFFFFF;
                animation: pulseGlow 2.4s infinite;
            }}
            .step-open {{ background: #FFFFFF; border: 1.5px solid #86EFAC; color: #14532D; }}
            .step-locked {{ background: #F1F5F9; border: 1.5px dashed #CBD5E1; color: #64748B; }}

            .ps-grid {{
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 14px;
                margin-bottom: 0.85rem;
                animation: fadeInUp .4s ease-out;
            }}
            .problem-box {{
                background: linear-gradient(180deg, #FFFBEB 0%, #FEF3C7 100%);
                border: 1.5px solid #F59E0B;
                border-left: 6px solid #D97706;
                border-radius: 12px;
                padding: 0.95rem 1.2rem;
                color: #78350F;
                font-size: 0.98rem;
                line-height: 1.5;
            }}
            .solution-box {{
                background: linear-gradient(180deg, #ECFDF5 0%, #D1FAE5 100%);
                border: 1.5px solid #10B981;
                border-left: 6px solid #0D5C34;
                border-radius: 12px;
                padding: 0.95rem 1.2rem;
                color: #064E3B;
                font-size: 0.98rem;
                line-height: 1.5;
            }}
            .tech-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                gap: 10px;
                margin-top: 6px;
            }}
            .tech-card {{
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-left: 4px solid #0D5C34;
                border-radius: 10px;
                padding: 10px 13px;
                box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
            }}
            .tech-card .t-head {{ font-weight: 800; color: #0D5C34; font-size: 0.95rem; margin-bottom: 4px; }}
            .tech-card .t-body {{ color: #334155; font-size: 0.88rem; line-height: 1.4; }}

            .info-card {{
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-left: 5px solid #0D5C34;
                border-radius: 14px;
                padding: 1.1rem 1.3rem;
                margin-bottom: 0.85rem;
                box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
                animation: fadeInUp .45s ease-out;
            }}
            .leakage-guard {{
                background: #ECFDF5;
                border: 1px solid #A7F3D0;
                border-left: 5px solid #0D5C34;
                border-radius: 10px;
                padding: 0.9rem 1.15rem;
                margin: 0.75rem 0;
            }}
            .slide-card {{
                background: linear-gradient(180deg, #FFFFFF 0%, #FAFDFB 100%);
                border: 1.5px solid #D1FAE5;
                border-top: 6px solid #EAB308;
                border-left: 9px solid #0D5C34;
                border-radius: 18px;
                padding: 2rem 2.4rem;
                box-shadow: 0 14px 36px rgba(13, 92, 52, 0.12);
                margin-bottom: 1.1rem;
                animation: fadeInUp .4s ease-out;
            }}
            .slide-kicker {{
                display: inline-block;
                background: #0D5C34;
                color: #FDE047;
                padding: 4px 14px;
                border-radius: 999px;
                font-size: 0.85rem;
                font-weight: 800;
                letter-spacing: 0.4px;
                margin-bottom: 0.7rem;
            }}
            .slide-card h2 {{
                font-family: 'Space Grotesk', sans-serif !important;
                color: #0D5C34;
                margin: 0.2rem 0 0.65rem 0;
                font-size: calc(1.55rem * {h_scale});
                font-weight: 800;
            }}
            .slide-card li {{
                font-size: 1.12rem;
                line-height: 1.6;
                margin-bottom: 0.55rem;
                color: #1E293B;
            }}

            /* High-contrast Datashow KPI cards & interactive Tabs */
            [data-testid="stMetric"] {{
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-top: 4px solid #0D5C34;
                border-radius: 12px;
                padding: 12px 14px !important;
                box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
            }}
            [data-testid="stMetricValue"] {{
                font-family: 'Space Grotesk', sans-serif !important;
                font-size: {metric_val_size} !important;
                font-weight: 800 !important;
                color: #0D5C34 !important;
            }}
            [data-testid="stTabs"] button[role="tab"] {{
                font-size: {tab_font} !important;
                font-weight: 700 !important;
                padding: 8px 16px !important;
            }}
            .stButton > button {{
                border-radius: 10px !important;
                font-weight: 700 !important;
                transition: transform .15s ease, box-shadow .15s ease !important;
            }}
            .stButton > button:hover {{
                transform: translateY(-1px);
                box-shadow: 0 6px 16px rgba(13, 92, 52, 0.16);
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, kicker: str = "EMSI 5IIRK-DDSI G3 · PRÉSENTATION SOUTENANCE") -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <span class="hero-kicker">{kicker}</span>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section(title: str) -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def render_kdd_stepper(active_step: int | None = None) -> None:
    """Render visual 7-stage KDD roadmap header above sequential step pages."""
    pills = []
    for s_num, icon, short_lbl in _STEP_STEPPER_META:
        done = step_is_validated(s_num)
        unlocked = s_num == 1 or step_is_validated(s_num - 1)
        if active_step == s_num:
            cls = "step-pill step-active"
            badge = "▶"
        elif done:
            cls = "step-pill step-done"
            badge = "✅"
        elif unlocked:
            cls = "step-pill step-open"
            badge = "🟢"
        else:
            cls = "step-pill step-locked"
            badge = "🔒"
        pills.append(f'<div class="{cls}">{badge} {icon}<br/>{short_lbl}</div>')
    st.markdown(f'<div class="stepper-wrap">{"".join(pills)}</div>', unsafe_allow_html=True)


def navigate_to(page_label: str) -> None:
    """Safely switch active page across reruns via staging session key."""
    st.session_state["_pending_nav"] = page_label
    st.rerun()


def set_nav_callback(page_label: str) -> None:
    """Callback-safe navigation executed BEFORE widgets instantiate (zero double-rerun)."""
    st.session_state["show_diaporama"] = False
    st.session_state["_pending_nav"] = page_label


def open_diaporama_callback() -> None:
    """Open Diaporama presentation view without cluttering the sidebar navigation."""
    st.session_state["show_diaporama"] = True


def validate_and_go_callback(step_num: int, next_page_label: str | None) -> None:
    """Callback-safe step validation & navigation executed cleanly prior to render."""
    validated = dict(st.session_state.get("validated_steps", {}))
    validated[step_num] = True
    st.session_state["validated_steps"] = validated
    if next_page_label is None:
        st.session_state["show_diaporama"] = True
    else:
        st.session_state["show_diaporama"] = False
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
        1: ["cleaning_audit_log", "cleaning_var_analysis", "clean_params", "clean_stats", "df_sample", "sampling_comparison", "sampling_config", "X_train", "X_test", "y_train", "y_test", "X_train_proc", "X_test_proc", "preprocessor", "feature_names_proc", "selection_summary", "cluster_results", "live_suite", "ml_validation"],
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

    target_page = PAGE_OPTIONS[required_step]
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


def render_step_problem_and_defs(
    problem_text: str,
    section_key: str,
    expanded_defs: bool = False,
    solution_text: str = "",
    step_num: int | None = None,
    show_motion: bool = True,
) -> None:
    """Render visual Problem vs Solution cards, animated step strip, and icon-tagged course definitions."""
    inferred_step, default_sol = _DEFAULT_SOLUTIONS.get(section_key, ("", ""))
    sol_txt = solution_text or default_sol
    s_id = step_num if step_num is not None else (int(inferred_step) if inferred_step.isdigit() else None)

    st.markdown(
        f"""
        <div class="ps-grid">
            <div class="problem-box">
                <b>⚠️ Problème traité à cette étape :</b><br/>{problem_text}
            </div>
            <div class="solution-box">
                <b>💡 Solution KDD &amp; Méthode du Cours :</b><br/>{sol_txt}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if show_motion and s_id is not None:
        render_step_motion_video(s_id)

    sec = COURSE_SECTIONS.get(section_key)
    if sec:
        with st.expander(f"📘 Explications Simples & Exemples — {sec['title']}", expanded=expanded_defs):
            cards_html = []
            for item in sec["items"]:
                t_name = item["Technique"]
                t_def = item["Définition Simple"]
                t_ex = item.get("Exemple", "")
                ico = _pick_tech_icon(t_name)
                ex_html = (
                    f'<div style="margin-top:7px;padding:6px 9px;background:#FFFBEB;border-left:3px solid #D97706;border-radius:6px;font-size:0.84rem;color:#78350F;line-height:1.38;"><b>💡 Exemple :</b> {t_ex}</div>'
                    if t_ex
                    else ""
                )
                cards_html.append(
                    f'<div class="tech-card"><div class="t-head">{ico} {t_name}</div><div class="t-body">{t_def}{ex_html}</div></div>'
                )
            st.markdown(f'<div class="tech-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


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
