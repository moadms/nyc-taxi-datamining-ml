"""Home page: NanoBanana+AI-Voice Intro Video (Problem -> Solution) BEFORE starting + Visual KDD Roadmap."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import FEATURE_SETS, PROJECT_META, PROJECT_ROOT
from src.reporting import load_task_artifacts
from src.ui.animations import render_intro_problem_solution_video
from src.ui.styles import (
    PAGE_OPTIONS,
    open_diaporama_callback,
    render_colab_install_box,
    render_hero,
    render_section,
    set_nav_callback,
    step_is_validated,
)

INTRO_VIDEO_PATH = PROJECT_ROOT / "assets" / "intro_nyc_taxi_kdd.mp4"

_STEP_ROADMAP_DETAILS = [
    (1, "📥", "Collecte & Audit 6D", "Upload .parquet/.csv + exemple concret des défauts détectés (doublons, MNAR)."),
    (2, "🧼", "Nettoyage & Seuils %", "Règles physiques simples + suppression si % vides dépasse votre seuil."),
    (3, "🎲", "Échantillonnage MAD", "Réduire 3,23M à 30k lignes tout en prouvant la fidélité horaire (MAD)."),
    (4, "⚙️", "Split & Prép. Anti-Fuite", "Séparer 80/20 PUIS apprendre Médiane, Moyenne, IQR et encodage sur Train seul."),
    (5, "🗺️", "Clustering Zones 24h", "K-Means, CAH, DBSCAN & GMM + explication et exemple de profils matin/soir."),
    (6, "🤖", "Modèles ML & Exemples", "8 modèles du cours expliqués concrètement avec exemples chiffrés NYC Taxi."),
    (7, "🔮", "Validation & Soutenance", "Test J25–31, facteurs clés, simulateur de course, limites & exports."),
]


def render_home_page(parquet_path, quality_audit: dict | None) -> None:
    render_hero(
        f"🚕 {PROJECT_META['sujet']} — {PROJECT_META['equipe']}",
        f"Membres : {' & '.join(PROJECT_META['membres'])} • {PROJECT_META['filiere']} • Encadrant : {PROJECT_META['encadrant']}",
    )

    # Real NanoBanana + AI Voice Explainer Video placed at entrance BEFORE starting Stage 1, large & auto-launched
    render_section("1. Vidéo d'Introduction : Problème & Solution (Lancement Automatique)")
    if INTRO_VIDEO_PATH.exists():
        st.video(str(INTRO_VIDEO_PATH), autoplay=True, muted=True, width="stretch")
        st.caption(
            "🔊 **Lecture automatique en grand format** — Cliquez sur l'icône son (🔇 → 🔊) du lecteur pour écouter la narration IA française (59s : contexte NYC, défauts des données brutes, pipeline KDD anti-fuite et résultats)."
        )
    else:
        st.warning("Vidéo d'introduction non encore générée : exécutez `scripts/build_intro_video.py`.")
        render_intro_problem_solution_video(height=440)

    c_cta1, c_cta2 = st.columns([1.2, 1])
    with c_cta1:
        st.button(
            "📥 Commencer par l'Étape 1 : Collecte des Données →",
            type="primary",
            width="stretch",
            key="home_cta_after_video",
            on_click=set_nav_callback,
            args=(PAGE_OPTIONS[1],),
        )
    with c_cta2:
        st.button(
            "🎬 Ouvrir le Mode Diaporama (Présentation Jury)",
            width="stretch",
            key="home_cta_diapo_top",
            on_click=open_diaporama_callback,
        )

    with st.expander("🎞️ Voir aussi l'animation interactive étape par étape (Problème → Solution)", expanded=False):
        render_intro_problem_solution_video(height=400)

    render_section("2. Comprendre le Problème en Détail (Pourquoi ce Pipeline ?)")
    st.markdown(
        """
        <div class="tech-grid" style="margin-bottom:0.9rem;">
            <div class="tech-card" style="border-left-color:#D97706;">
                <div class="t-head" style="color:#B45309;">📦 1. Volume Massif (3,47M courses/mois)</div>
                <div class="t-body">
                    Chaque mois, les taxis jaunes de New York génèrent plus de <b>3,47 millions de trajets</b>.
                    Traiter tout le fichier brut d'un coup sature la mémoire et rend les algorithmes lents.
                    <b>Solution :</b> un échantillonnage stratifié (Heure × Jour) justifié par un écart horaire <b>MAD</b> minimal.
                </div>
            </div>
            <div class="tech-card" style="border-left-color:#DC2626;">
                <div class="t-head" style="color:#B91C1C;">🚨 2. Erreurs Capteurs & Valeurs Manquantes</div>
                <div class="t-body">
                    Les données brutes contiennent des <b>durées ≤ 0 min</b>, des <b>distances nulles</b>, des vitesses impossibles (&gt; 80 mph),
                    des codes sentinelles (<code>RatecodeID=99</code>) et des champs manquants groupés (<b>MNAR</b>).
                    <b>Solution :</b> audit 6D, filtrage physique, suppression selon votre <b>seuil %</b> et imputation robuste (Médiane/IQR).
                </div>
            </div>
            <div class="tech-card" style="border-left-color:#7C3AED;">
                <div class="t-head" style="color:#6D28D9;">🛡️ 3. Piège de la Fuite de Données (Leakage)</div>
                <div class="t-body">
                    Calculer la moyenne/médiane sur tout le dataset avant la séparation Train/Test, ou utiliser la distance/le montant
                    (connus seulement <i>à l'arrivée</i>) pour prédire la durée <i>au départ</i>, fausse les scores.
                    <b>Solution :</b> séparation <b>80/20</b> stricte avant toute statistique et variables strictement connues au départ.
                </div>
            </div>
            <div class="tech-card" style="border-left-color:#0D5C34;">
                <div class="t-head" style="color:#0D5C34;">🎯 4. Double Question d'Équipe 10</div>
                <div class="t-body">
                    <b>(A) Clustering :</b> Quelles zones de NYC ont des rythmes horaires similaires sur 24h ? (K-Means, CAH, DBSCAN, GMM).<br/>
                    <b>(B) Régression :</b> De quoi dépend la durée d'un trajet au départ et quel modèle ML prédit le mieux ?
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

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

    render_colab_install_box(expanded=False)

    render_section("3. Parcours Organisé en 7 Étapes")
    st.caption(
        "Suivez l'ordre naturel ci-dessous : chaque étape commence par le **problème + exemple concret**, explique **chaque modèle utilisé**, et se **valide** pour passer à la suite."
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
                <div class="info-card" style="min-height:148px;">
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
