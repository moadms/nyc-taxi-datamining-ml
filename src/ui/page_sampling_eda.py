"""Step 2: Chapter 3 Probabilistic Sampling & Univariate / Bivariate EDA + Statistical Tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import polars as pl
import streamlit as st
from scipy import stats
from sklearn.model_selection import train_test_split

from src.config import FEATURE_SETS, PAYMENT_LABELS, RATECODE_LABELS, VENDOR_LABELS
from src.data_engineering import compare_sampling_methods, load_clean_polars, sample_clean_polars
from src.feature_engineering import build_trip_features, prepare_modeling_data
from src.ui.styles import render_section
from src.visualizations import (
    plot_correlation_heatmap,
    plot_distribution_with_box,
    plot_qq_normality,
    plot_sampling_comparison,
)


def _clear_downstream_state() -> None:
    for key in [
        "X_train_proc",
        "X_test_proc",
        "preprocessor",
        "feature_names_proc",
        "balancing_method",
        "balancing_benchmark",
        "selection_method",
        "selection_summary",
        "suite_results",
    ]:
        st.session_state.pop(key, None)


def render_sampling_eda_page(parquet_path: Path | None) -> None:
    render_section("🎲 Étape 2 : Échantillonnage Probabiliste (Ch. 3) & EDA Statistique")

    if parquet_path is None:
        st.error("❌ Dataset Parquet introuvable. Placez `yellow_tripdata_2025-01 (1).parquet` dans `data/` ou `Downloads/`.")
        return

    task_key = st.selectbox(
        "🎯 Choisir la tâche Data Mining (Chapitres 4 & 5) :",
        options=list(FEATURE_SETS.keys()),
        index=list(FEATURE_SETS.keys()).index(st.session_state.get("task_key", "classification_high_tip")),
        format_func=lambda k: f"{FEATURE_SETS[k]['title']} [{FEATURE_SETS[k]['task_type'].upper()}]",
    )
    cfg = FEATURE_SETS[task_key]
    st.info(f"**{cfg['title']}** — {cfg['description']}")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        samp_method = st.selectbox(
            "Échantillonnage (Ch. 3)",
            options=["stratified", "simple_random", "systematic", "cluster"],
            format_func=lambda m: {
                "stratified": "Stratifié Proportionnel",
                "simple_random": "Aléatoire Simple",
                "systematic": "Systématique (k = N/n)",
                "cluster": "Par Grappes (PULocationID)",
            }[m],
        )
    with c2:
        sample_size = st.slider("Taille échantillon", min_value=5000, max_value=80000, value=30000, step=5000)
    with c3:
        split_mode = st.selectbox(
            "Protocole Split Train/Test",
            options=["random", "chronological"],
            format_func=lambda s: "Aléatoire (Stratifié)" if s == "random" else "Chronologique (J1–24 / J25–31)",
        )
    with c4:
        test_ratio = st.slider("Part Test", min_value=0.15, max_value=0.30, value=0.20, step=0.05)

    if st.button("🚀 Extraire l'échantillon & Séparer Train / Test (Anti-Fuite)", type="primary", width="stretch"):
        with st.spinner("Chargement déterministe, échantillonnage probabiliste et séparation Train/Test..."):
            df_pl, audit_log = load_clean_polars(
                parquet_path, filter_credit_card=cfg.get("filter_credit_card", False)
            )
            if task_key == "classification_high_tip":
                strata_expr = (pl.col("tip_amount") >= 10.0).cast(pl.Int8)
            elif task_key == "classification_zero_tip":
                strata_expr = (pl.col("tip_amount") == 0.0).cast(pl.Int8)
            elif task_key in ("regression_duration_pretrip", "regression_duration_posttrip"):
                strata_expr = (
                    pl.col("tpep_pickup_datetime").dt.hour().cast(pl.Int16) * 7
                    + pl.col("tpep_pickup_datetime").dt.weekday().cast(pl.Int16)
                )
            else:
                strata_expr = pl.col("VendorID")

            df_sample = sample_clean_polars(
                df_pl,
                n_samples=sample_size,
                method=samp_method,
                strata_expr=strata_expr,
                cluster_col="PULocationID",
                random_state=42,
            )
            comp_pop_sub = df_pl.sample(n=min(100000, df_pl.height), seed=42).to_pandas()
            del df_pl

            if task_key == "classification_high_tip":
                pop_target = (comp_pop_sub["tip_amount"] >= 10.0).astype(np.int8)
            elif task_key == "classification_zero_tip":
                pop_target = (comp_pop_sub["tip_amount"] == 0.0).astype(np.int8)
            else:
                pop_target = comp_pop_sub[cfg["target_col"]]
            comp_df = compare_sampling_methods(comp_pop_sub, pop_target, n_samples=min(15000, sample_size))

            X, y, _ = prepare_modeling_data(df_sample, task_key=task_key)

            if split_mode == "chronological" and "pickup_day" in X.columns:
                train_mask = X["pickup_day"] <= 24
                X_train, X_test = X[train_mask].copy(), X[~train_mask].copy()
                y_train, y_test = y[train_mask].copy(), y[~train_mask].copy()
            else:
                stratify_arg = y if cfg["task_type"] == "classification" else None
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_ratio, stratify=stratify_arg, random_state=42
                )

            _clear_downstream_state()
            st.session_state["task_key"] = task_key
            st.session_state["df_sample"] = build_trip_features(df_sample)
            st.session_state["X"] = X
            st.session_state["y"] = y
            st.session_state["X_train"] = X_train
            st.session_state["X_test"] = X_test
            st.session_state["y_train"] = y_train
            st.session_state["y_test"] = y_test
            st.session_state["sampling_comparison"] = comp_df
            st.session_state["cleaning_audit_log"] = audit_log
            st.success(
                f"✅ Échantillon prêt ({len(df_sample):,} trajets) | "
                f"X_train: {X_train.shape[0]:,} | X_test: {X_test.shape[0]:,} (isolé jusqu'à l'évaluation finale !)"
            )

    if "df_sample" not in st.session_state:
        st.info("👆 Cliquez sur le bouton ci-dessus pour générer l'échantillon de travail et activer l'EDA interactive.")
        return

    df_s = st.session_state["df_sample"]
    X_tr = st.session_state["X_train"]
    y_tr = st.session_state["y_train"]
    y_te = st.session_state["y_test"]
    active_cfg = FEATURE_SETS[st.session_state["task_key"]]

    tab1, tab2, tab3 = st.tabs(["⚖️ Représentativité Échantillonnage", "📊 Analyse Univariée", "🔗 Analyse Bivariée & Tests Stats"])

    with tab1:
        k1, k2, k3 = st.columns(3)
        k1.metric("Échantillon Total", f"{len(df_s):,}")
        k2.metric("Train (80%)", f"{len(X_tr):,}", f"Pos: {y_tr.mean()*100:.2f}%" if active_cfg["task_type"] == "classification" else f"Moy: ${y_tr.mean():.2f}")
        k3.metric("Test (20%)", f"{len(y_te):,}", f"Pos: {y_te.mean()*100:.2f}%" if active_cfg["task_type"] == "classification" else f"Moy: ${y_te.mean():.2f}")

        if "sampling_comparison" in st.session_state:
            comp_df = st.session_state["sampling_comparison"]
            st.plotly_chart(plot_sampling_comparison(comp_df), width="stretch")
            st.dataframe(comp_df, width="stretch", hide_index=True)

    with tab2:
        num_cols = [c for c in ["trip_distance", "duration_min", "speed_mph", "fare_amount", "tip_amount", "total_amount", "passenger_count", "extra", "tolls_amount"] if c in df_s.columns]
        sel_col = st.selectbox("Variable numérique à explorer :", num_cols)

        df_plot = df_s.copy()
        if active_cfg["task_type"] == "classification":
            df_plot["_target_label"] = np.where(st.session_state["y"].values == 1, active_cfg["positive_label"], active_cfg["negative_label"])
            color_c = "_target_label"
        else:
            color_c = None

        c_left, c_right = st.columns(2)
        with c_left:
            st.plotly_chart(plot_distribution_with_box(df_plot, sel_col, color_col=color_c), width="stretch")
        with c_right:
            st.plotly_chart(plot_qq_normality(df_s[sel_col], sel_col), width="stretch")

        desc = df_s[num_cols].describe().T
        desc["skewness"] = df_s[num_cols].skew()
        desc["kurtosis"] = df_s[num_cols].kurtosis()
        st.dataframe(desc.round(3), width="stretch")

        st.markdown("#### Répartition des Variables Catégorielles")
        cat_pick = st.selectbox("Variable catégorielle :", ["VendorID", "RatecodeID", "payment_type", "pickup_hour"])
        vc = df_s[cat_pick].value_counts(dropna=False).reset_index()
        vc.columns = [cat_pick, "Effectif"]
        if cat_pick == "VendorID":
            vc["Libellé"] = vc[cat_pick].astype(str).map(lambda x: VENDOR_LABELS.get(int(float(x)), x) if x != "nan" else "NaN")
        elif cat_pick == "RatecodeID":
            vc["Libellé"] = vc[cat_pick].astype(str).map(lambda x: RATECODE_LABELS.get(int(float(x)), x) if x not in ("nan", "<NA>", "None") else "NaN (Flex Fare)")
        elif cat_pick == "payment_type":
            vc["Libellé"] = vc[cat_pick].astype(str).map(lambda x: PAYMENT_LABELS.get(int(float(x)), x))
        else:
            vc["Libellé"] = vc[cat_pick].astype(str)
        st.plotly_chart(px.bar(vc, x="Libellé", y="Effectif", text="Effectif", color_discrete_sequence=["#1B5E20"]), width="stretch")

    with tab3:
        st.markdown("#### Matrice de Corrélation (Variables Numériques)")
        corr_method = st.radio("Méthode :", ["pearson", "spearman"], horizontal=True)
        corr_cols = [c for c in ["trip_distance", "duration_min", "speed_mph", "fare_amount", "tip_amount", "total_amount", "tolls_amount", "Airport_fee", "cbd_congestion_fee", "pickup_hour"] if c in df_s.columns]
        st.plotly_chart(plot_correlation_heatmap(df_s[corr_cols], method=corr_method), width="stretch")

        st.markdown("#### Tests d'Hypothèses Statistiques vs Variable Cible")
        y_series = st.session_state["y"]
        if active_cfg["task_type"] == "classification":
            test_rows = []
            for col in ["trip_distance", "duration_min", "speed_mph", "tolls_amount", "Airport_fee", "cbd_congestion_fee"]:
                if col not in df_s.columns:
                    continue
                g0 = df_s.loc[y_series == 0, col].dropna()
                g1 = df_s.loc[y_series == 1, col].dropna()
                if len(g0) > 5 and len(g1) > 5:
                    stat, pval = stats.mannwhitneyu(g0, g1, alternative="two-sided")
                    test_rows.append(
                        {
                            "Variable": col,
                            "Test": "Mann-Whitney U",
                            "Médiane Classe 0": f"{float(g0.median()):.3f}",
                            "Médiane Classe 1": f"{float(g1.median()):.3f}",
                            "Statistique": f"{float(stat):.1f}",
                            "p-value": f"{pval:.2e}",
                            "Significatif (α=0.05)": "✅ Oui" if pval < 0.05 else "❌ Non",
                        }
                    )
            for ccol in ["VendorID", "is_weekend", "is_airport_zone", "has_tolls"]:
                if ccol in df_s.columns:
                    ct = pd.crosstab(df_s[ccol].fillna("NaN"), y_series)
                    if ct.shape[0] > 1 and ct.shape[1] > 1:
                        chi2, pval, _, _ = stats.chi2_contingency(ct)
                        test_rows.append(
                            {
                                "Variable": ccol,
                                "Test": "Chi² d'indépendance",
                                "Médiane Classe 0": "-",
                                "Médiane Classe 1": "-",
                                "Statistique": f"{float(chi2):.2f}",
                                "p-value": f"{pval:.2e}",
                                "Significatif (α=0.05)": "✅ Oui" if pval < 0.05 else "❌ Non",
                            }
                        )
            st.dataframe(pd.DataFrame(test_rows), width="stretch", hide_index=True)

            hourly = df_s.assign(_y=y_series.values).groupby("pickup_hour")["_y"].mean().reset_index()
            hourly["Taux (%)"] = hourly["_y"] * 100
            st.plotly_chart(
                px.line(hourly, x="pickup_hour", y="Taux (%)", markers=True, title=f"Évolution Horaire : {active_cfg['positive_label']} (%)"),
                width="stretch",
            )
        else:
            target_col_reg = active_cfg.get("target_col", "fare_amount")
            unit_reg = active_cfg.get("target_unit", "$")
            fig_sc = px.scatter(
                df_s.sample(min(3000, len(df_s)), random_state=42),
                x="trip_distance",
                y=target_col_reg,
                color="is_airport_zone",
                title=f"Relation trip_distance vs {target_col_reg} ({unit_reg})",
            )
            st.plotly_chart(fig_sc, width="stretch")
            hourly_reg = df_s.groupby("pickup_hour")[target_col_reg].mean().reset_index()
            st.plotly_chart(
                px.line(hourly_reg, x="pickup_hour", y=target_col_reg, markers=True, title=f"Profil Horaire Moyen : {target_col_reg} ({unit_reg})"),
                width="stretch",
            )
