"""Home page: Équipe 10 framing, Animated Problem->Solution Intro & Visual KDD Roadmap."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import FEATURE_SETS, PROJECT_META
from src.reporting import load_task_artifacts
from src.ui.animations import render_intro_problem_solution_video
from src.ui.styles import (
    PAGE_OPTIONS,
    STEP_TITLES,
    render_colab_install_box,
    render_hero,
    render_section,
    set_nav_callback,
    step_is_validated,
)

_STEP_ROADMAP_DETAILS = [
    (1, "📥", "Collecte & Audit 6D", "Upload .parquet/.csv + scan Polars : doublons, MNAR & anomalies."),
    (2, "🧼", "Nettoyage & Seuils %", "Règles physiques fixes + suppression colonnes/lignes si NaN ≥ X%."),
    (3, "🎲", "Échantillonnage MAD", "Comparaison Stratifié / Aléatoire / Systématique / Grappes."),
    (4, "⚙️", "Split & Prép. Anti-Fuite", "Train/Test 80/20 PUIS Médiane, Moyenne, Auto-Skew, IQR, Encodage."),
    (5, "🗺️", "Clustering Zones 24h", "K-Means, CAH, DBSCAN & GMM + Coude, Silhouette & Stabilité ARI."),
    (6, "🤖", "Modèles ML Durée & Class.", "Tous les algorithmes Ch. 5 & Ch. 4 + SMOTE/ADASYN sur Train seul."),
    (7, "🔮", "Validation & Soutenance", "Test Jours 25–31, Permutation Imp., Simulateur, Limites & Exports."),
]


def render_home_page(parquet_path, quality_audit: dict | None) -> None:
    render_hero(
        f"🚕 {PROJECT_META['sujet']} — {PROJECT_META['equipe']}",
        f"Membres : {' & '.join(PROJECT_META['membres'])} • {PROJECT_META['filiere']} • Encadrant : {PROJECT_META['encadrant']}",
    )

    # Interactive Problem -> Solution explainer video BEFORE starting steps
    render_section("🎬 Avant de Commencer : Animation Problème & Solution")
    render_intro_problem_solution_video(height=410)

    c_prob, c_obj = st.columns([1.05, 1])
    with c_prob:
        st.markdown(
            f"""
            <div class="info-card">
            <h4>🎯 Problématique Officielle</h4>
            <p style="font-size:1.05rem;"><b>{PROJECT_META['problematique']}</b></p>
            <hr style="margin:0.7rem 0;border-color:#E2E8F0;"/>
            <p><b>🧭 Descriptif :</b> {PROJECT_META['descriptif']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_obj:
        icons_obj = ["📐", "🎲", "🗺️", "⏱️"]
        objs_html = "".join(
            f"<li style='margin-bottom:6px;'>{icons_obj[i % len(icons_obj)]} {o}</li>"
            for i, o in enumerate(PROJECT_META["objectifs"])
        )
        st.markdown(
            f"""
            <div class="info-card">
            <h4>📌 Objectifs Clés du Projet</h4>
            <ul style="margin:0;padding-left:0.4rem;list-style:none;">{objs_html}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    b1, b2 = st.columns(2)
    with b1:
        st.button(
            "🎬 Ouvrir le Mode Diaporama (Présentation Datashow)",
            type="primary",
            width="stretch",
            on_click=set_nav_callback,
            args=(PAGE_OPTIONS[1],),
        )
    with b2:
        st.button(
            "📥 Commencer le Pipeline Interactif (Étape 1 : Collecte & Upload)",
            width="stretch",
            on_click=set_nav_callback,
            args=(PAGE_OPTIONS[2],),
        )

    render_colab_install_box(expanded=False)

    render_section("🔒 Parcours KDD Séquentiel Organisé (7 Étapes Validées)")
    st.caption(
        "Chaque étape explique le **problème concret**, la **méthode simple du cours**, puis vous permet de paramétrer et **valider** avant de passer à la suivante."
    )

    cols_row1 = st.columns(4)
    cols_row2 = st.columns(3)
    target_cols = cols_row1 + cols_row2
    for idx, (s_num, s_ico, s_title, s_desc) in enumerate(_STEP_ROADMAP_DETAILS):
        prev_ok = True if s_num == 1 else step_is_validated(s_num - 1)
        done = step_is_validated(s_num)
        badge_html = (
            '<span style="color:#065F46;background:#D1FAE5;padding:2px 8px;border-radius:999px;font-weight:800;font-size:0.78rem;">✅ Validée</span>'
            if done
            else (
                '<span style="color:#14532D;background:#FEF9C3;padding:2px 8px;border-radius:999px;font-weight:800;font-size:0.78rem;">🟢 Débloquée</span>'
                if prev_ok
                else '<span style="color:#64748B;background:#F1F5F9;padding:2px 8px;border-radius:999px;font-weight:700;font-size:0.78rem;">🔒 Verrouillée</span>'
            )
        )
        with target_cols[idx]:
            st.markdown(
                f"""
                <div class="info-card" style="min-height:142px;">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                        <span style="font-weight:800;color:#0D5C34;font-size:1rem;">{s_ico} Étape {s_num}</span>
                        {badge_html}
                    </div>
                    <div style="font-weight:800;color:#0F172A;margin-bottom:4px;">{s_title}</div>
                    <div style="font-size:0.87rem;color:#475569;line-height:1.35;">{s_desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    render_section("📦 Références Pré-entraînées (Comparaison Rapide Soutenance)")
    artifact_rows = []
    for tkey in ["regression_duration_pretrip", "regression_duration_posttrip", "classification_long_trip", "regression_fare"]:
        if tkey not in FEATURE_SETS:
            continue
        cfg = FEATURE_SETS[tkey]
        art = load_task_artifacts(tkey)
        if art:
            metrics = art.get("metrics", {})
            if cfg["task_type"] == "classification" and metrics:
                best_m = max(metrics.items(), key=lambda kv: kv[1].get("f1_score", 0))
                perf = f"{best_m[0]} (F1={best_m[1]['f1_score']:.3f})"
            elif metrics:
                best_m = max(metrics.items(), key=lambda kv: kv[1].get("r2", -999))
                unit = cfg.get("target_unit", "min")
                perf = f"{best_m[0]} (R²={best_m[1]['r2']:.4f}, MAE={best_m[1]['mae']:.2f} {unit})"
            else:
                perf = "N/A"
            artifact_rows.append(
                {
                    "Tâche": cfg["title"],
                    "Statut": "✅ Disponible",
                    "Modèles": len(art.get("pipelines", {})),
                    "Meilleur Modèle": perf,
                }
            )
    if artifact_rows:
        st.dataframe(pd.DataFrame(artifact_rows), width="stretch", hide_index=True)
