"""Home page: Équipe 10 framing (Sujet, Problématique, Objectifs) + Interactive Pipeline Launch."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import FEATURE_SETS, PROJECT_META
from src.reporting import load_task_artifacts
from src.ui.styles import (
    PAGE_OPTIONS,
    STEP_TITLES,
    render_colab_install_box,
    render_hero,
    render_section,
    set_nav_callback,
    step_is_validated,
)


def render_home_page(parquet_path, quality_audit: dict | None) -> None:
    render_hero(
        f"🚕 {PROJECT_META['sujet']} — {PROJECT_META['equipe']}",
        f"Membres : {' & '.join(PROJECT_META['membres'])} • {PROJECT_META['filiere']} • Encadrant : {PROJECT_META['encadrant']}",
    )

    c_prob, c_obj = st.columns([1.1, 1])
    with c_prob:
        st.markdown(
            f"""
            <div class="info-card">
            <h4>🎯 Problématique</h4>
            <p><b>{PROJECT_META['problematique']}</b></p>
            <hr style="margin:0.6rem 0;"/>
            <p><b>Descriptif :</b> {PROJECT_META['descriptif']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_obj:
        objs_li = "".join(f"<li>{o}</li>" for o in PROJECT_META["objectifs"])
        st.markdown(
            f"""
            <div class="info-card">
            <h4>📌 Objectifs du Projet</h4>
            <ul style="margin:0;padding-left:1.2rem;">{objs_li}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    b1, b2 = st.columns(2)
    with b1:
        st.button(
            "🎬 Ouvrir le Mode Diaporama (Présentation Soutenance)",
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

    render_section("🔒 Parcours KDD Séquentiel Paramétrable (Validation Obligatoire par Étape)")
    st.caption(
        "À chaque étape : vous inspectez les données, consultez une définition simple de chaque technique du cours, "
        "paramétrez vos outils et **validez l'étape** pour débloquer la suivante."
    )
    seq_rows = []
    for s in range(1, 8):
        prev_ok = True if s == 1 else step_is_validated(s - 1)
        done = step_is_validated(s)
        status = "✅ Validée" if done else ("🟢 Débloquée" if prev_ok else "🔒 Verrouillée")
        seq_rows.append(
            {
                "Étape": f"Étape {s}",
                "Intitulé": STEP_TITLES[s].split("·", 1)[-1].strip(),
                "Statut": status,
            }
        )
    st.dataframe(pd.DataFrame(seq_rows), width="stretch", hide_index=True)

    render_section("📦 Modèles & Références Pré-entraînés (Optionnel pour Comparaison Rapide)")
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
