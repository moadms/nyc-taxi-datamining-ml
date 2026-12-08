"""Step 4: Feature Selection (Filter, Wrapper RFE, Embedded L1 & Tree Importance)."""

from __future__ import annotations

import numpy as np
import plotly.express as px
import streamlit as st

from src.config import FEATURE_SETS
from src.feature_selection import compute_all_selection_rankings, find_high_correlation_pairs
from src.ui.styles import render_section


def render_feature_selection_page() -> None:
    render_section("🎯 Étape 4 : Sélection de Variables — Filtres, Wrappers & Embarquées (Ch. 2)")

    if "X_train_proc" not in st.session_state:
        st.warning("⏳ Veuillez d'abord ajuster le pipeline de prétraitement à l'**Étape 3**.")
        return

    task_key = st.session_state["task_key"]
    cfg = FEATURE_SETS[task_key]
    X_tr_proc = st.session_state["X_train_proc"]
    y_train = np.asarray(st.session_state["y_train"])
    feat_names = st.session_state["feature_names_proc"]
    X_train_raw = st.session_state["X_train"]

    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        k_select = st.slider(
            "Nombre de variables cibles (k) pour Filter / RFE / RF :",
            min_value=5,
            max_value=len(feat_names),
            value=min(15, len(feat_names)),
        )
    with col_b:
        sel_method = st.selectbox(
            "Stratégie de sélection intégrée au Pipeline ML :",
            options=["none", "mutual_info", "f_test", "rfe", "embedded_l1", "embedded_rf"],
            format_func=lambda m: {
                "none": "Conserver toutes les variables (Recommandé)",
                "mutual_info": "Filter — Information Mutuelle (SelectKBest)",
                "f_test": "Filter — F-Score ANOVA",
                "rfe": "Wrapper — RFE (Élimination Récursive)",
                "embedded_l1": "Embedded — Régularisation L1 (Lasso)",
                "embedded_rf": "Embedded — Importance Random Forest",
            }[m],
        )

    st.session_state["selection_method"] = sel_method
    st.session_state["k_select"] = k_select

    if st.button("🔍 Analyser & Classer les Variables (Sur X_train uniquement)", type="primary", width="stretch"):
        with st.spinner("Calcul Filter (MI, F-score), Wrapper (RFE) et Embedded (L1, RF) sur X_train..."):
            res = compute_all_selection_rankings(
                X_tr_proc,
                y_train,
                feat_names,
                task_type=cfg["task_type"],
                k_select=k_select,
            )
            st.session_state["selection_summary"] = res
            st.success("✅ Analyse multi-familles terminée sans fuite de données !")

    tab1, tab2 = st.tabs(["📊 Scores Multi-Méthodes & Consensus", "🔗 Redondance (Corrélation |r| > 0.8)"])
    with tab1:
        if "selection_summary" in st.session_state:
            res = st.session_state["selection_summary"]
            df_sum = res["summary_df"]
            if res["low_variance_features"]:
                st.warning(f"Variables quasi-constantes détectées : {res['low_variance_features']}")
            st.plotly_chart(
                px.bar(
                    df_sum.head(15).sort_values("Info Mutuelle (Filter)"),
                    x="Info Mutuelle (Filter)",
                    y="Variable",
                    orientation="h",
                    color="Votes Consensus (/4)",
                    color_continuous_scale="Greens",
                    title="Top 15 Variables — Information Mutuelle & Votes Consensus (/4)",
                ),
                width="stretch",
            )
            st.dataframe(df_sum, width="stretch", hide_index=True)
        else:
            st.info("Cliquez sur **Analyser & Classer les Variables** pour calculer le classement complet.")

    with tab2:
        pairs_df = find_high_correlation_pairs(X_train_raw.select_dtypes(include=np.number), threshold=0.80)
        if pairs_df.empty:
            st.success("✅ Aucune paire numérique ne présente une redondance extrême (|r| ≥ 0.80).")
        else:
            st.warning("⚠️ Paires fortement corrélées détectées sur X_train :")
            st.dataframe(pairs_df, width="stretch", hide_index=True)
