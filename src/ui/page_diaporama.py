"""Interactive Oral Defense Diaporama Mode: Always starts with Sujet -> Problématique -> Objectifs -> Steps."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import PROJECT_META, PROJECT_ROOT
from src.reporting import build_html_diaporama_deck, load_task_artifacts
from src.ui.animations import render_intro_problem_solution_video, render_step_motion_video
from src.ui.styles import (
    PAGE_OPTIONS,
    render_colab_install_box,
    render_hero,
    set_nav_callback,
    step_is_validated,
)
from src.visualizations import (
    plot_audit_funnel,
    plot_cluster_hourly_profiles,
    plot_sampling_mad_bars,
)


def _collect_slides_payload(quality_audit: dict | None) -> list[dict]:
    """Assemble live-session-aware presentation slides starting from Subject -> Steps."""
    qa = st.session_state.get("quality_audit") or quality_audit
    clean_log = st.session_state.get("cleaning_audit_log") or (qa.get("cleaning_audit_log") if qa else None)
    samp_comp = st.session_state.get("sampling_comparison")
    clust_res = st.session_state.get("cluster_results")

    # Supervised duration results (prefer user's validated session, fallback to pre-trained pre-trip)
    live_ml = st.session_state.get("live_suite")
    art_pre = load_task_artifacts("regression_duration_pretrip")
    ml_metrics = (
        live_ml["metrics"]
        if (live_ml and st.session_state.get("task_key", "").startswith("regression_duration"))
        else (art_pre.get("metrics", {}) if art_pre else {})
    )

    n_raw = qa["n_rows"] if qa else 3_475_226
    n_dups = qa["n_duplicates"] if qa else 0
    mnar_n = qa.get("anomalies", {}).get("flex_fare_mnar_rows", 540_149) if qa else 540_149
    n_clean = clean_log[-1]["lignes_restantes"] if clean_log else 3_232_342

    best_ml_name, best_mae, best_r2 = "HistGradientBoosting", 3.93, 0.699
    if ml_metrics:
        best_pair = max(ml_metrics.items(), key=lambda kv: kv[1].get("r2", -999))
        best_ml_name = best_pair[0]
        best_mae = float(best_pair[1].get("mae", 0))
        best_r2 = float(best_pair[1].get("r2", 0))

    c_algo = clust_res["algorithm_label"] if clust_res else "K-Means / CAH / DBSCAN / GMM"
    c_k = clust_res["n_clusters_found"] if clust_res else 2
    c_sil = f"{clust_res['silhouette']:.4f}" if (clust_res and clust_res.get("silhouette") is not None) else "Calculé à l'Étape 5"

    slides = [
        {
            "badge": f"SLIDE 1 / 8 · {PROJECT_META['equipe']}",
            "title": f"🚕 {PROJECT_META['sujet']} — Cadrage & Problématique",
            "subtitle": f"Binôme : {' & '.join(PROJECT_META['membres'])} | {PROJECT_META['filiere']} | Encadrant : {PROJECT_META['encadrant']}",
            "kpis": [
                {"label": "Volume brut analysé", "value": f"{n_raw:,} courses"},
                {"label": "Objectif 1 (Non supervisé)", "value": "Profils 24h Zones"},
                {"label": "Objectif 2 (Supervisé)", "value": "Durée de Trajet (min)"},
            ],
            "bullets": [
                f"Problématique : {PROJECT_META['problematique']}",
                f"Descriptif : {PROJECT_META['descriptif']}",
                "Approche rigoureuse KDD : Collecte → Nettoyage → Échantillonnage Justifié → Prétraitement Anti-Fuite → Clustering → Modèles Durée → Validation.",
            ],
        },
        {
            "badge": "SLIDE 2 / 8 · OBJECTIFS MÉTHODOLOGIQUES",
            "title": "Objectifs & Architecture KDD Sans Fuite",
            "subtitle": "Chaque étape exige une inspection des données et une validation explicite avant de débloquer la suivante.",
            "kpis": [
                {"label": "Étape 1–2", "value": "Audit & Nettoyage"},
                {"label": "Étape 3–4", "value": "Échantillonnage & Prep"},
                {"label": "Étape 5–7", "value": "Clustering, ML & Valid."},
            ],
            "bullets": PROJECT_META["objectifs"],
        },
        {
            "badge": "SLIDE 3 / 8 · ÉTAPES 1 & 2 (COLLECTE & NETTOYAGE)",
            "title": "Diagnostic Qualité & Nettoyage Déterministe",
            "subtitle": "Pourquoi nettoyer avant tout calcul statistique ? Garbage in, garbage out.",
            "kpis": [
                {"label": "Courses brutes", "value": f"{n_raw:,}"},
                {"label": "Doublons exacts", "value": f"{n_dups:,}"},
                {"label": "MNAR Flex Fare (pay=0)", "value": f"{mnar_n:,}"},
                {"label": "Base nettoyée", "value": f"{n_clean:,}"},
            ],
            "bullets": [
                "Problèmes détectés : durées ≤ 0 ou > 180 min, distances nulles, vitesses aberrantes, RatecodeID=99 et passagers=0.",
                "Décision MNAR : ne pas supprimer les 540k courses payment_type=0 ; isoler par indicateur et imputer sur Train.",
                "Tous les seuils de nettoyage sont paramétrables en direct à l'Étape 2 via Polars.",
            ],
        },
        {
            "badge": "SLIDE 4 / 8 · ÉTAPE 3 (ÉCHANTILLONNAGE JUSTIFIÉ)",
            "title": "Échantillonnage Probabiliste Justifié (Chapitre 03)",
            "subtitle": "Traiter 3,2M+ lignes directement pénalise les modèles itératifs ; quel tirage préserve les rythmes ?",
            "kpis": [
                {"label": "Méthodes comparées", "value": "4 probabilistes"},
                {"label": "Critère temporel", "value": "MAD Heures & Jours"},
                {"label": "Choix optimal", "value": "Stratifié (h × jour)"},
            ],
            "bullets": [
                "Aléatoire simple vs Systématique (k=N/n) vs Stratifié proportionnel vs Par grappes (PULocationID).",
                "Le tirage stratifié par (heure × jour de semaine) minimise l'écart MAD des profils horaires par rapport à la population.",
                "Limite identifiée : l'échantillon peut omettre des zones très rares → le Clustering utilise donc la base nettoyée complète (ou seuil configurable).",
            ],
        },
        {
            "badge": "SLIDE 5 / 8 · ÉTAPE 5 (CLUSTERING ZONES 24H)",
            "title": "Regrouper les Zones par Profil Horaire (Chapitre 06)",
            "subtitle": "Chaque zone est décrite par sa distribution relative sur 24 heures (h00 à h23), puis normalisée.",
            "kpis": [
                {"label": "Algorithme actif", "value": str(c_algo).split("—")[0][:24]},
                {"label": "Clusters détectés", "value": f"{c_k} groupes"},
                {"label": "Score Silhouette", "value": c_sil},
            ],
            "bullets": [
                "4 algorithmes du cours disponibles : K-Means (centroïdes), CAH (dendrogramme), DBSCAN (densité + bruit -1), GMM (probabiliste + BIC).",
                "Évaluation multi-critères : Méthode du Coude (Inertie), Silhouette, Davies-Bouldin et Stabilité ARI (30 vs 50 vs 100 courses).",
                "Interprétation urbaine : distinction nette entre zones à pic matinal pendulaire et zones à dominante soirée / vie nocturne / aéroports.",
            ],
        },
        {
            "badge": "SLIDE 6 / 8 · ÉTAPE 6 (MODÉLISATION DURÉE DE TRAJET)",
            "title": "Modéliser la Durée de Trajet (Chapitre 05 & Cours ML)",
            "subtitle": "Comparaison stricte Mode Au Départ (zéro fuite) vs Mode A Posteriori (avec distance réelle).",
            "kpis": [
                {"label": "Meilleur Modèle", "value": best_ml_name},
                {"label": "MAE Test (Pre-Trip)", "value": f"{best_mae:.2f} min"},
                {"label": "R² Test", "value": f"{best_r2:.4f}"},
            ],
            "bullets": [
                "Tous les modèles du cours comparés : Régression Linéaire, Ridge (L2), Lasso (L1), Arbre, Random Forest, k-NN, SVR (+ HistGradientBoosting).",
                "Garantie Anti-Fuite : Split AVANT IQR capping, imputation, TargetEncoder (origine-destination) et StandardScaler.",
                "Gain majeur par rapport à la Baseline Médiane (~7.46 min d'erreur) grâce aux couples origine-destination et à l'heure.",
            ],
        },
        {
            "badge": "SLIDE 7 / 8 · ÉTAPE 7 (VALIDATION & LIMITES)",
            "title": "Validation Critique, Explicabilité & Limites",
            "subtitle": "Interpréter avec rigueur scientifique : ce que les données prouvent vs limites explicites.",
            "kpis": [
                {"label": "Facteurs #1", "value": "Origine / Dest. (OD)"},
                {"label": "Facteur #2", "value": "Heure de départ"},
                {"label": "Validation Temp.", "value": "Jours 1–24 vs 25–31"},
            ],
            "bullets": [
                "Validation Chronologique (J1–24 Train / J25–31 Test) confirmant l'absence de dérive intra-mensuelle.",
                "Importance par permutation : la paire Origine-Destination et les zones dominent devant l'heure et le jour.",
                "Limites : un seul mois d'étude, pas de météo ni trafic temps réel, corrélations non causales.",
            ],
        },
        {
            "badge": "SLIDE 8 / 8 · DÉMO, NOTEBOOK COLAB & OUTILS",
            "title": "Reproduction Cloud (Colab) & Démonstration Live",
            "subtitle": "Exécutez le workflow complet pas à pas dans l'application ou sur Google Colab.",
            "kpis": [
                {"label": "Étapes validées", "value": f"{sum(1 for s in range(1,8) if step_is_validated(s))} / 7"},
                {"label": "Notebook Colab", "value": "Téléchargeable ici"},
                {"label": "Diaporama HTML", "value": "Export 1 clic"},
            ],
            "bullets": [
                "Téléchargez directement le Notebook Google Colab depuis cette plateforme pour ré-entraîner sur GPU/RAM cloud.",
                "Parcourez les Étapes 1 à 7 pour importer vos propres données et tester chaque algorithme du cours en direct.",
            ],
        },
    ]
    return slides


def render_diaporama_page(quality_audit: dict | None) -> None:
    render_hero(
        f"🎬 Diaporama de Soutenance — {PROJECT_META['equipe']}",
        f"{PROJECT_META['sujet']} • {' & '.join(PROJECT_META['membres'])} • Toujours structuré : Sujet → Problématique → Objectifs → Étapes KDD",
    )

    slides = _collect_slides_payload(quality_audit)
    if "diapo_idx" not in st.session_state:
        st.session_state["diapo_idx"] = 0

    col_prev, col_sel, col_next, col_fs, col_dl = st.columns([0.9, 2.2, 0.9, 1.2, 1.3])
    with col_prev:
        if st.button("⬅️ Précédent", width="stretch", disabled=st.session_state["diapo_idx"] == 0):
            st.session_state["diapo_idx"] -= 1
            st.rerun()
    with col_sel:
        titles = [f"{i+1}. {s['title'].replace('🚕 ', '')}" for i, s in enumerate(slides)]
        picked = st.selectbox(
            "Aller à la diapositive :",
            options=list(range(len(slides))),
            index=st.session_state["diapo_idx"],
            format_func=lambda i: titles[i],
            label_visibility="collapsed",
        )
        if picked != st.session_state["diapo_idx"]:
            st.session_state["diapo_idx"] = picked
            st.rerun()
    with col_next:
        if st.button("Suivant ➡️", width="stretch", disabled=st.session_state["diapo_idx"] >= len(slides) - 1):
            st.session_state["diapo_idx"] += 1
            st.rerun()
    with col_fs:
        is_fs = st.session_state.get("presentation_fullscreen", False)
        if st.button("↙️ Menu Latéral" if is_fs else "🖥️ Plein Écran", width="stretch"):
            st.session_state["presentation_fullscreen"] = not is_fs
            st.rerun()
    with col_dl:
        st.download_button(
            "⬇️ Diaporama HTML",
            data=build_html_diaporama_deck(slides),
            file_name="diaporama_equipe10_nyc_taxi.html",
            mime="text/html",
            width="stretch",
        )

    idx = st.session_state["diapo_idx"]
    sl = slides[idx]

    # Vidéo réelle NanoBanana + Voix IA directement sur la Slide 1 avant de démarrer les étapes!
    if idx == 0:
        intro_mp4 = PROJECT_ROOT / "assets" / "intro_nyc_taxi_kdd.mp4"
        if intro_mp4.exists():
            c_v, c_s = st.columns([1.3, 1])
            with c_v:
                st.video(str(intro_mp4))
            with c_s:
                st.info(
                    "🎙️ **Vidéo de Cadrage (NanoBanana + Voix IA)** : présente en 60s la problématique réelle sur les 3,47M courses NYC, "
                    "les anomalies bloquantes et la solution KDD avant de passer à la collecte."
                )
        else:
            render_intro_problem_solution_video(height=410)

    bullet_icons = ["📌", "⚙️", "✅", "📊"]
    bullets_li = "".join(f"<li>{bullet_icons[i % len(bullet_icons)]} {b}</li>" for i, b in enumerate(sl["bullets"]))
    st.markdown(
        f"""
        <div class="slide-card">
            <span class="slide-kicker">{sl['badge']}</span>
            <h2>{sl['title']}</h2>
            <p style="color:#475569;font-size:1.12rem;font-weight:500;">{sl['subtitle']}</p>
            <ul style="list-style:none;padding-left:0.2rem;margin-top:0.8rem;">{bullets_li}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if sl.get("kpis"):
        cols = st.columns(len(sl["kpis"]))
        for c, k in zip(cols, sl["kpis"]):
            c.metric(k["label"], k["value"])

    # Live animated flow + interactive charts on matching slides
    if idx == 2:
        render_step_motion_video(2, height=160)
        qa = st.session_state.get("quality_audit") or quality_audit
        clean_log = st.session_state.get("cleaning_audit_log") or (qa.get("cleaning_audit_log") if qa else None)
        if clean_log:
            st.plotly_chart(plot_audit_funnel(clean_log), width="stretch")
    elif idx == 3:
        render_step_motion_video(3, height=160)
        if st.session_state.get("sampling_comparison") is not None:
            st.plotly_chart(plot_sampling_mad_bars(st.session_state["sampling_comparison"]), width="stretch")
    elif idx == 4:
        render_step_motion_video(5, height=160)
        if st.session_state.get("cluster_results") is not None:
            st.plotly_chart(
                plot_cluster_hourly_profiles(st.session_state["cluster_results"]["hourly_curves"]),
                width="stretch",
            )
    elif idx == 5:
        render_step_motion_video(6, height=160)
        art = load_task_artifacts("regression_duration_pretrip")
        live_ml = st.session_state.get("live_suite")
        m_dict = (
            live_ml["metrics"]
            if (live_ml and st.session_state.get("task_key", "").startswith("regression_duration"))
            else (art.get("metrics", {}) if art else {})
        )
        if m_dict:
            df_m = pd.DataFrame(
                [{"Modèle": k, "R²": round(v["r2"], 4), "MAE (min)": round(v["mae"], 3), "RMSE (min)": round(v["rmse"], 3)} for k, v in m_dict.items()]
            ).sort_values("R²", ascending=False)
            st.dataframe(df_m, width="stretch", hide_index=True)
    elif idx == 6:
        render_step_motion_video(7, height=160)
    elif idx == 7:
        render_colab_install_box(expanded=True)
        st.button(
            "📥 Aller à l'Étape 1 · Collecte & Upload",
            type="primary",
            on_click=set_nav_callback,
            args=(PAGE_OPTIONS[1],),
        )
