"""Step 3: Parameterized Probabilistic Sampling (Ch. 03) + Justification Metrics (MAD) & EDA."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import polars as pl
import streamlit as st
from scipy import stats

from src.data_engineering import (
    compare_sampling_methods,
    compute_sampling_fidelity_mad,
    load_clean_polars,
    sample_clean_polars,
)
from src.feature_engineering import build_trip_features
from src.ui.styles import (
    PAGE_OPTIONS,
    invalidate_from_step,
    render_section,
    render_step_problem_and_defs,
    render_validation_gate,
    require_step_gate,
)
from src.visualizations import (
    plot_correlation_heatmap,
    plot_distribution_with_box,
    plot_qq_normality,
    plot_sampling_mad_bars,
)


def render_sampling_eda_page(parquet_path=None) -> None:
    render_section("3️⃣ Étape 3 : Échantillonnage Justifié (MAD) & Exploration")

    if not require_step_gate(2, "Étape 3 · Échantillonnage Justifié"):
        return

    render_step_problem_and_defs(
        "Avec plusieurs millions de trajets, certains algorithmes (k-NN, SVR, Random Forest) deviennent lents ou saturent la RAM. "
        "Il faut réduire la taille tout en prouvant statistiquement (MAD) que les rythmes horaires et journaliers sont préservés.",
        section_key="sampling",
    )

    clean_stats = st.session_state["clean_stats"]
    clean_params = st.session_state["clean_params"]
    data_path = st.session_state["active_data_path"]
    n_clean = max(100, int(clean_stats["n_clean"]))

    saved_samp = st.session_state.get("sampling_config", {})
    samp_opts = ["stratified", "simple_random", "systematic", "cluster"]
    saved_method = saved_samp.get("method", "stratified")
    saved_method_idx = samp_opts.index(saved_method) if saved_method in samp_opts else 0

    c1, c2, c3 = st.columns(3)
    with c1:
        samp_method = st.selectbox(
            "Méthode d'échantillonnage (Chapitre 03) :",
            options=samp_opts,
            index=saved_method_idx,
            format_func=lambda m: {
                "stratified": "Stratifié Proportionnel (Heure × Jour — Recommandé)",
                "simple_random": "Aléatoire Simple",
                "systematic": "Systématique (k = N / n)",
                "cluster": "Par Grappes (PULocationID)",
            }[m],
        )
    with c2:
        max_n = min(150000, n_clean)
        min_n = min(2000, max_n)
        default_n = min(30000, max_n)
        saved_n = min(max(int(saved_samp.get("sample_size", default_n)), min_n), max_n)
        step_n = 5000 if max_n > 10000 else 500
        sample_size = st.slider(
            "Taille de l'échantillon (n) :",
            min_value=min_n,
            max_value=max_n,
            value=saved_n,
            step=max(100, step_n),
        )
    with c3:
        random_seed = int(st.number_input("Graine aléatoire (random_state)", min_value=0, max_value=9999, value=int(saved_samp.get("random_state", 42)), step=1))

    curr_cfg = {"method": samp_method, "sample_size": int(sample_size), "random_state": random_seed}
    if st.session_state.get("sampling_config") and st.session_state["sampling_config"] != curr_cfg:
        invalidate_from_step(3)
        st.info("ℹ️ Configuration modifiée : cliquez sur « Extraire & Justifier » pour mettre à jour.")

    if st.button("🎲 Extraire l'Échantillon & Comparer les 4 Méthodes (MAD)", type="primary", width="stretch"):
        with st.spinner("Extraction Polars & calcul des écarts MAD par rapport à la population..."):
            df_pl, _ = load_clean_polars(data_path, filter_credit_card=False, **clean_params)

            if "tpep_pickup_datetime" in df_pl.columns:
                strata_expr = (
                    pl.col("tpep_pickup_datetime").dt.hour().cast(pl.Int16) * 7
                    + pl.col("tpep_pickup_datetime").dt.weekday().cast(pl.Int16)
                )
            elif "VendorID" in df_pl.columns:
                strata_expr = pl.col("VendorID")
            else:
                strata_expr = None

            df_sample = sample_clean_polars(
                df_pl,
                n_samples=int(sample_size),
                method=samp_method,
                strata_expr=strata_expr,
                cluster_col="PULocationID",
                random_state=random_seed,
            )
            pop_ref = df_pl.sample(n=min(100000, df_pl.height), seed=random_seed).to_pandas()
            del df_pl

            target_col = "duration_min" if "duration_min" in pop_ref.columns else pop_ref.columns[0]
            comp_df = compare_sampling_methods(
                pop_ref,
                pop_ref[target_col],
                n_samples=min(15000, int(sample_size)),
                random_state=random_seed,
            )
            mad_selected = compute_sampling_fidelity_mad(pop_ref, df_sample, pu_col="PULocationID")

            invalidate_from_step(3)
            st.session_state["df_sample"] = build_trip_features(df_sample)
            st.session_state["sampling_comparison"] = comp_df
            st.session_state["sampling_mad"] = mad_selected
            st.session_state["sampling_config"] = curr_cfg
            st.success(
                f"✅ Échantillon de **{len(df_sample):,}** trajets extrait ({len(df_sample)/n_clean*100:.2f}% de la base nettoyée)."
            )

    df_sample = st.session_state.get("df_sample")
    comp_df = st.session_state.get("sampling_comparison")
    mad_sel = st.session_state.get("sampling_mad")

    if df_sample is not None and comp_df is not None:
        if mad_sel:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Échantillon Extrait", f"{len(df_sample):,}", f"{len(df_sample)/n_clean*100:.2f}% population")
            k2.metric("MAD Heures (pts %)", f"{mad_sel['mad_hours_pct']:.4f}")
            k3.metric("MAD Jours (pts %)", f"{mad_sel['mad_days_pct']:.4f}")
            k4.metric("Zones Couvertes", f"{mad_sel['n_zones_sample']} / {mad_sel['n_zones_pop']}", f"{mad_sel['zones_coverage_pct']}%")

        t_just, t_eda, t_corr = st.tabs(
            ["📏 Justification Statistique (Ch. 3)", "📊 Distribution Durée & Cycles Horaires", "🔗 Corrélations & Normalité"]
        )
        with t_just:
            st.plotly_chart(plot_sampling_mad_bars(comp_df), width="stretch")
            st.dataframe(comp_df, width="stretch", hide_index=True)
            st.warning(
                "💡 **Limite méthodologique importante :** L'échantillon peut omettre certaines zones très rares (< 10 courses). "
                "C'est pourquoi notre **Clustering des zones (Étape 5)** permettra d'analyser la **base nettoyée complète** !"
            )

        with t_eda:
            num_choices = [c for c in ["duration_min", "trip_distance", "speed_mph", "fare_amount", "pickup_hour"] if c in df_sample.columns]
            col_pick = st.selectbox("Variable à explorer :", num_choices, index=0)
            st.plotly_chart(plot_distribution_with_box(df_sample, col_pick), width="stretch")
            if {"pickup_hour", "duration_min"}.issubset(df_sample.columns):
                by_h = df_sample.groupby("pickup_hour", as_index=False)["duration_min"].agg(["count", "mean", "median"]).reset_index(drop=True) if False else df_sample.groupby("pickup_hour", as_index=False).agg(Nb_Courses=("duration_min", "count"), Duree_Moy=("duration_min", "mean"))
                st.plotly_chart(
                    px.line(by_h, x="pickup_hour", y="Duree_Moy", markers=True, title="Durée Moyenne des Trajets selon l'Heure (Échantillon)"),
                    width="stretch",
                )

        with t_corr:
            num_cols = [c for c in ["duration_min", "trip_distance", "speed_mph", "fare_amount", "pickup_hour", "pickup_dayofweek", "is_weekend", "is_rush_hour", "is_airport_zone"] if c in df_sample.columns]
            method = st.radio("Corrélation :", ["pearson", "spearman"], horizontal=True, key="eda_corr_method")
            st.plotly_chart(plot_correlation_heatmap(df_sample[num_cols], method=method), width="stretch")
            col_qq = st.selectbox("Q-Q Plot & Skewness pour :", num_cols, index=0)
            st.plotly_chart(plot_qq_normality(df_sample[col_qq], col_qq), width="stretch")
            sk = float(pd.to_numeric(df_sample[col_qq], errors="coerce").skew())
            st.caption(f"Skewness = `{sk:.2f}` | Asymétrie positive fréquente sur durées et distances → transformation ou arbres utiles.")

    render_validation_gate(
        step_num=3,
        next_page_label=PAGE_OPTIONS[4],
        ready=df_sample is not None,
        missing_msg="Cliquez sur « Extraire l'Échantillon & Comparer les 4 Méthodes (MAD) ».",
        summary_text=f"Échantillon de {len(df_sample):,} trajets justifié par MAD." if df_sample is not None else "",
    )
