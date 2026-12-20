"""Step 5: Hourly Profile Zone Clustering (Chapter 06 — K-Means, CAH, DBSCAN, GMM)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.clustering import (
    CLUSTERING_ALGORITHMS,
    HOUR_COLS,
    build_hourly_zone_profiles,
    compute_cluster_stability_ari,
    run_zone_clustering,
)
from src.data_engineering import load_clean_polars
from src.ui.styles import (
    PAGE_OPTIONS,
    render_section,
    render_step_problem_and_defs,
    render_validation_gate,
    require_step_gate,
)
from src.visualizations import (
    plot_cah_dendrogram,
    plot_cluster_hourly_profiles,
    plot_cluster_scatter_profiles,
    plot_clustering_k_selection,
    plot_zone_profiles_heatmap,
)


def render_clustering_page() -> None:
    render_section("🗺️ Étape 5 : Regroupement des Zones par Profil Horaire (Clustering — Ch. 06)")

    if not require_step_gate(4, "Étape 5 · Clustering Zones (Ch. 6)"):
        return

    render_step_problem_and_defs(
        "Question 1 du sujet : « Quelles zones de NYC ont des profils horaires similaires ? » "
        "Nous construisons la distribution relative des départs sur 24h (h00–h23) par zone, puis appliquons les algorithmes du Chapitre 06.",
        section_key="clustering",
        expanded_defs=True,
    )

    clean_params = st.session_state["clean_params"]
    data_path = st.session_state["active_data_path"]
    df_sample = st.session_state["df_sample"]
    lookup_map = st.session_state.get("zone_lookup_map")

    with st.container(border=True):
        st.markdown("#### 🎛️ Paramètres des Profils Horaires & Algorithme de Clustering")
        c1, c2, c3 = st.columns(3)
        with c1:
            source_mode = st.selectbox(
                "Source des trajets pour agréger les zones :",
                options=["full_clean", "sample"],
                format_func=lambda s: (
                    "Base nettoyée complète Polars (Recommandé : inclut zones rares)"
                    if s == "full_clean"
                    else "Échantillon de l'Étape 3 (Rapide)"
                ),
            )
            min_trips = st.slider(
                "Seuil min. de courses par zone (stabilité) :",
                min_value=5,
                max_value=200,
                value=50,
                step=5,
                help="Exclut les zones à trop faible effectif dont le profil horaire 24h est bruité.",
            )
        with c2:
            norm_mode = st.selectbox(
                "Profil horaire (24 colonnes h00..h23) :",
                options=["l1_pct", "minmax", "raw_counts"],
                format_func=lambda s: {
                    "l1_pct": "Part relative (%) par heure (Somme = 100% — Recommandé)",
                    "minmax": "Min-Max par zone [0..100]",
                    "raw_counts": "Effectifs bruts (sensible à la taille)",
                }[s],
            )
            scale_method = st.selectbox(
                "Normalisation inter-variables (Slide 122) :",
                options=["standard", "minmax", "robust", "none"],
                format_func=lambda s: {
                    "standard": "StandardScaler (Moyenne 0, Écart-type 1 — Recommandé)",
                    "minmax": "MinMaxScaler [0, 1]",
                    "robust": "RobustScaler",
                    "none": "Aucune",
                }[s],
            )
        with c3:
            algo = st.selectbox(
                "Algorithme de Clustering (Chapitre 06) :",
                options=list(CLUSTERING_ALGORITHMS.keys()),
                format_func=lambda k: CLUSTERING_ALGORITHMS[k],
                key="cluster_algo_sel",
            )
            if algo == "kmeans":
                k_val = st.slider("Nombre de clusters (K) :", 2, 8, 2, 1)
                n_init = st.slider("Essais initialisation (n_init) :", 5, 20, 10, 5)
                linkage_m, eps_v, min_samp, cov_t = "ward", 2.5, 5, "full"
            elif algo == "cah":
                k_val = st.slider("Coupe du dendrogramme (n_clusters) :", 2, 8, 2, 1)
                linkage_m = st.selectbox("Méthode de liaison (linkage) :", ["ward", "complete", "average"])
                n_init, eps_v, min_samp, cov_t = 10, 2.5, 5, "full"
            elif algo == "dbscan":
                eps_v = st.slider("Rayon de voisinage (eps) :", 0.5, 8.0, 3.0, 0.25)
                min_samp = st.slider("Voisins minimum (min_samples) :", 2, 15, 4, 1)
                k_val, n_init, linkage_m, cov_t = 2, 10, "ward", "full"
            else:
                k_val = st.slider("Nombre de gaussiennes (n_components) :", 2, 8, 2, 1)
                cov_t = st.selectbox("Type de covariance :", ["full", "diag", "spherical"])
                n_init, linkage_m, eps_v, min_samp = 10, "ward", 2.5, 5

        compute_ari = st.checkbox("Tester la stabilité des clusters (ARI sur seuils 30 vs 50 vs 100)", value=True)

    if st.button("🗺️ Lancer le Clustering & Évaluer les Groupes", type="primary", width="stretch"):
        with st.spinner("Construction des profils 24h et exécution du clustering..."):
            if source_mode == "full_clean":
                df_src, _ = load_clean_polars(data_path, filter_credit_card=False, **clean_params)
            else:
                df_src = df_sample

            profiles_df, prof_meta = build_hourly_zone_profiles(
                df_src,
                min_trips=min_trips,
                norm_mode=norm_mode,
                lookup_map=lookup_map,
            )
            cres = run_zone_clustering(
                profiles_df=profiles_df,
                algorithm=algo,
                n_clusters=k_val,
                linkage_method=linkage_m,
                eps=eps_v,
                min_samples=min_samp,
                covariance_type=cov_t,
                scale_method=scale_method,
                n_init=n_init,
                random_state=42,
            )
            ari_rows = (
                compute_cluster_stability_ari(
                    df_src,
                    ref_threshold=min_trips,
                    alt_thresholds=(30, 100),
                    n_clusters=k_val,
                    norm_mode=norm_mode,
                    scale_method=scale_method,
                    algorithm=algo,
                    linkage_method=linkage_m,
                )
                if compute_ari and algo != "dbscan"
                else []
            )
            cres["profile_meta"] = prof_meta
            cres["ari_stability"] = ari_rows
            st.session_state["cluster_results"] = cres
            st.success(
                f"✅ Clustering terminé ({cres['algorithm_label']}) : {prof_meta['n_zones_kept']} zones regroupées en "
                f"**{cres['n_clusters_found']} clusters**"
                + (f" ({cres['n_noise_zones']} zones bruit -1)" if cres["n_noise_zones"] else "")
            )

    cres = st.session_state.get("cluster_results")
    if cres:
        pmeta = cres["profile_meta"]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Zones Clusterisées", f"{pmeta['n_zones_kept']}", f"{pmeta['n_zones_excluded']} < seuil {pmeta['min_trips']}")
        m2.metric("Clusters Obtenus", f"{cres['n_clusters_found']}", f"Bruit={cres['n_noise_zones']}" if cres["n_noise_zones"] else cres["algorithm"].upper())
        m3.metric("Silhouette [-1, 1]", f"{cres['silhouette']:.4f}" if cres.get("silhouette") is not None else "N/A")
        m4.metric("Davies-Bouldin", f"{cres['davies_bouldin']:.4f}" if cres.get("davies_bouldin") is not None else "N/A")
        if cres.get("bic") is not None:
            m5.metric("BIC (GMM)", f"{cres['bic']:,.0f}")
        elif cres.get("inertia") is not None:
            m5.metric("Inertie (Coude)", f"{cres['inertia']:,.1f}")
        else:
            m5.metric("Courses Totales", f"{pmeta['total_trips_kept']:,}")

        t_prof, t_zones, t_heat, t_stab = st.tabs(
            ["📈 Signatures 24h & Choix K", "🏙️ Quartiers & Carte Matin/Soir", "🌡️ Heatmap & Structure", "🔁 Stabilité ARI & Diagnostic"]
        )
        with t_prof:
            st.plotly_chart(plot_cluster_hourly_profiles(cres["hourly_curves"]), width="stretch")
            st.plotly_chart(plot_clustering_k_selection(cres["k_range_df"], algorithm=cres["algorithm"]), width="stretch")
            st.dataframe(cres["k_range_df"], width="stretch", hide_index=True)

        with t_zones:
            st.dataframe(pd.DataFrame(cres["cluster_summary"]), width="stretch", hide_index=True)
            st.plotly_chart(plot_cluster_scatter_profiles(cres["profiles_labeled"]), width="stretch")
            labeled = cres["profiles_labeled"]
            disp_cols = [c for c in ["PULocationID", "Zone", "Cluster", "total_trips", "mean_duration_min", "part_matin_6_10_%", "part_soir_17_23_%", "Proba Max (GMM)"] if c in labeled.columns]
            st.dataframe(labeled[disp_cols], width="stretch", hide_index=True)

        with t_heat:
            if cres.get("dendro_data") is not None:
                st.plotly_chart(plot_cah_dendrogram(cres["dendro_data"]), width="stretch")
            st.plotly_chart(plot_zone_profiles_heatmap(cres["profiles_labeled"], HOUR_COLS, top_n=70), width="stretch")

        with t_stab:
            if cres.get("ari_stability"):
                st.markdown("#### Sensibilité au seuil de volume minimum par zone (Adjusted Rand Index)")
                st.dataframe(pd.DataFrame(cres["ari_stability"]), width="stretch", hide_index=True)
            sil_v = cres.get("silhouette")
            if sil_v is not None and sil_v < 0.45:
                st.info(
                    f"💡 **Lecture critique (Silhouette = {sil_v:.4f}) :** Une silhouette modérée montre que les profils horaires forment "
                    "un continuum urbain (groupes réels mais imparfaitement séparés), interprétable grâce aux courbes Matin vs Soir."
                )

    render_validation_gate(
        step_num=5,
        next_page_label=PAGE_OPTIONS[7],
        ready=cres is not None,
        missing_msg="Cliquez sur « Lancer le Clustering & Évaluer les Groupes » pour découvrir les profils horaires des zones.",
        summary_text=(
            f"{cres['n_clusters_found']} clusters identifiés sur {cres['profile_meta']['n_zones_kept']} zones "
            f"(Silhouette={cres['silhouette']:.3f})." if (cres and cres.get("silhouette") is not None) else (
                f"{cres['n_clusters_found']} clusters identifiés sur {cres['profile_meta']['n_zones_kept']} zones." if cres else ""
            )
        ),
    )
