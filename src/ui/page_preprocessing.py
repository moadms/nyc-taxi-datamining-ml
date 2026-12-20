"""Step 4: Train/Test Split (Anti-Leakage), IQR Outliers, Encoding, Scaling & Feature Selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.model_selection import train_test_split

from src.balancing import inspect_resampling_effect
from src.config import FEATURE_SETS
from src.feature_engineering import prepare_modeling_data
from src.feature_selection import compute_all_selection_rankings, find_high_correlation_pairs
from src.preprocessing import build_preprocessor, compute_iqr_diagnostics
from src.ui.styles import (
    PAGE_OPTIONS,
    invalidate_from_step,
    render_section,
    render_step_problem_and_defs,
    render_validation_gate,
    require_step_gate,
)
from src.visualizations import plot_class_balance_comparison, plot_skewness_before_after


def render_preprocessing_page() -> None:
    render_section("⚙️ Étape 4 : Séparation Anti-Fuite, Prétraitement & Sélection (Ch. 02)")

    if not require_step_gate(3, "Étape 4 · Prétraitement, Split & Sélection"):
        return

    render_step_problem_and_defs(
        "Si l'on calcule des statistiques (médiane, bornes IQR, écart-type, encodage) avant de séparer Train et Test, "
        "le modèle « triche » (Data Leakage). Il faut séparer d'abord, puis ajuster tout le pipeline uniquement sur X_train.",
        section_key="preprocessing",
    )

    df_sample = st.session_state["df_sample"]

    # Expose subject-focused tasks first, keep legacy tasks if tip columns exist
    avail_tasks = ["regression_duration_pretrip", "regression_duration_posttrip", "classification_long_trip"]
    if "fare_amount" in df_sample.columns:
        avail_tasks.append("regression_fare")
    if "tip_amount" in df_sample.columns:
        avail_tasks.extend(["classification_high_tip", "classification_zero_tip"])

    default_t = st.session_state.get("task_key", "regression_duration_pretrip")
    if default_t not in avail_tasks:
        default_t = avail_tasks[0]

    with st.container(border=True):
        st.markdown("#### 🎛️ Paramètres du Split Train/Test & Pipeline de Prétraitement")
        c1, c2, c3 = st.columns(3)
        with c1:
            task_key = st.selectbox(
                "🎯 Tâche de Modélisation :",
                options=avail_tasks,
                index=avail_tasks.index(default_t),
                format_func=lambda k: FEATURE_SETS[k]["title"],
                key="prep_task_sel",
            )
            split_mode = st.selectbox(
                "Protocole Split Train / Test :",
                options=["random", "chronological"],
                format_func=lambda m: "Aléatoire (Stratifié si classification)" if m == "random" else "Chronologique (Jours 1–24 / Jours 25–31)",
            )
            test_ratio = st.slider("Part du jeu Test :", 0.15, 0.30, 0.20, 0.05)

        with c2:
            outlier_mode = st.selectbox(
                "Traitement Outliers (IQR sur Train seul) :",
                options=["iqr_cap", "iqr_trim_train", "none"],
                format_func=lambda m: {
                    "iqr_cap": "Plafonnement IQR [Q1−k·IQR ; Q3+k·IQR] (Recommandé)",
                    "iqr_trim_train": "Suppression lignes extrêmes sur X_train uniquement",
                    "none": "Conserver tel quel",
                }[m],
            )
            iqr_k = st.slider("Facteur IQR (k) :", 1.5, 4.0, 3.0, 0.5)
            impute_strategy = st.selectbox(
                "Imputation valeurs manquantes :",
                options=["median", "mean"],
                format_func=lambda s: "Médiane (Recommandé si asymétrique)" if s == "median" else "Moyenne",
            )

        with c3:
            use_te = st.checkbox(
                "Activer TargetEncoder out-of-fold (Zones & Paire OD)",
                value=bool(FEATURE_SETS[task_key].get("zone_target_features")),
                help="Apprend la durée/cible moyenne par couple PULocationID_DOLocationID sur Train uniquement.",
            )
            scaler_method = st.selectbox(
                "Mise à l'échelle :",
                options=["standard", "minmax", "robust", "none"],
                format_func=lambda s: {
                    "standard": "Standardisation (StandardScaler z=(x−μ)/σ)",
                    "minmax": "Normalisation Min-Max [0, 1]",
                    "robust": "RobustScaler (médiane / IQR)",
                    "none": "Aucune (passthrough)",
                }[s],
            )
            skew_method = st.selectbox(
                "Correction Asymétrie (Skewness) :",
                options=["none", "yeo-johnson", "quantile-normal"],
                format_func=lambda s: {"none": "Aucune", "yeo-johnson": "Yeo-Johnson", "quantile-normal": "Quantile → Gaussienne"}[s],
            )

        c4, c5 = st.columns(2)
        with c4:
            sel_method = st.selectbox(
                "Sélection de Variables (Ch. 02 — dans le Pipeline) :",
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
        with c5:
            k_select = st.slider("Nombre k de variables si sélection activée :", 4, 25, 14, 1)

    cfg = FEATURE_SETS[task_key]
    zone_target_feats = cfg.get("zone_target_features", []) if use_te else []

    if st.button("⚙️ Construire Split Train/Test & Ajuster Pipeline sur X_train", type="primary", width="stretch"):
        with st.spinner("Séparation stricte + ajustement sans fuite du ColumnTransformer sur X_train..."):
            X, y, _ = prepare_modeling_data(df_sample, task_key=task_key)
            if split_mode == "chronological" and "pickup_day" in X.columns and (X["pickup_day"] > 24).any():
                tr_mask = X["pickup_day"] <= 24
                X_train, X_test = X[tr_mask].copy().reset_index(drop=True), X[~tr_mask].copy().reset_index(drop=True)
                y_train, y_test = y[tr_mask].copy().reset_index(drop=True), y[~tr_mask].copy().reset_index(drop=True)
            else:
                strat_arg = y if cfg["task_type"] == "classification" else None
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=float(test_ratio), stratify=strat_arg, random_state=42
                )
                X_train = X_train.reset_index(drop=True)
                X_test = X_test.reset_index(drop=True)
                y_train = y_train.reset_index(drop=True)
                y_test = y_test.reset_index(drop=True)

            trimmed_n = 0
            if outlier_mode == "iqr_trim_train":
                keep_mask = np.ones(len(X_train), dtype=bool)
                for col in cfg["numeric_features"]:
                    if col in X_train.columns and X_train[col].nunique() > 2:
                        s = pd.to_numeric(X_train[col], errors="coerce")
                        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
                        iqr = q3 - q1
                        if iqr > 0:
                            lo, hi = q1 - iqr_k * iqr, q3 + iqr_k * iqr
                            keep_mask &= s.isna() | ((s >= lo) & (s <= hi))
                if keep_mask.sum() >= 500:
                    trimmed_n = int((~keep_mask).sum())
                    X_train = X_train.loc[keep_mask].reset_index(drop=True)
                    y_train = y_train.loc[keep_mask].reset_index(drop=True)

            prep = build_preprocessor(
                numeric_features=cfg["numeric_features"],
                zone_features=cfg["zone_features"],
                categorical_features=cfg["categorical_features"],
                zone_target_features=zone_target_feats,
                outlier_method="iqr_cap" if outlier_mode == "iqr_cap" else "none",
                iqr_factor=iqr_k,
                impute_strategy=impute_strategy,
                skew_method=skew_method,
                scaler_method=scaler_method,
            )
            X_tr_proc = prep.fit_transform(X_train, y_train)
            X_te_proc = prep.transform(X_test)
            feat_names = list(prep.get_feature_names_out())

            invalidate_from_step(4)
            st.session_state["task_key"] = task_key
            st.session_state["split_mode"] = split_mode
            st.session_state["X_train"] = X_train
            st.session_state["X_test"] = X_test
            st.session_state["y_train"] = y_train
            st.session_state["y_test"] = y_test
            st.session_state["preprocessor"] = prep
            st.session_state["X_train_proc"] = X_tr_proc
            st.session_state["X_test_proc"] = X_te_proc
            st.session_state["feature_names_proc"] = feat_names
            st.session_state["selection_method"] = sel_method
            st.session_state["k_select"] = min(k_select, len(feat_names))
            st.session_state["prep_config"] = {
                "outlier_mode": outlier_mode,
                "iqr_factor": iqr_k,
                "impute_strategy": impute_strategy,
                "scaler_method": scaler_method,
                "skew_method": skew_method,
                "use_te": use_te,
                "trimmed_train_rows": trimmed_n,
            }
            st.success(
                f"✅ Pipeline ajusté sur X_train ({len(X_train):,} lignes) → {X_tr_proc.shape[1]} features encodées | "
                f"NaN Train : {int(np.isnan(X_tr_proc).sum())} | NaN Test : {int(np.isnan(X_te_proc).sum())}"
                + (f" | Outliers supprimés (Train seul) : {trimmed_n:,}" if trimmed_n else "")
            )

    if "X_train_proc" in st.session_state:
        X_train = st.session_state["X_train"]
        X_test = st.session_state["X_test"]
        y_train = st.session_state["y_train"]
        X_tr_proc = st.session_state["X_train_proc"]
        feat_names = st.session_state["feature_names_proc"]
        active_task = st.session_state["task_key"]
        active_cfg = FEATURE_SETS[active_task]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("X_train (Fit seul)", f"{len(X_train):,}")
        m2.metric("X_test (Intact)", f"{len(X_test):,}")
        m3.metric("Features Encodées", f"{X_tr_proc.shape[1]}")
        m4.metric("NaN après Pipeline", f"{int(np.isnan(X_tr_proc).sum())}")

        t_iqr, t_sel, t_prev = st.tabs(
            ["📦 Outliers IQR & Skewness (Train)", "🎯 Sélection Variables (Ch. 02)", "📄 Aperçu Matrice Transformée"]
        )
        with t_iqr:
            iqr_df = compute_iqr_diagnostics(X_train, active_cfg["numeric_features"], factor=iqr_k)
            st.dataframe(iqr_df, width="stretch", hide_index=True)
            num_for_skew = [c for c in ["trip_distance", "speed_mph", "passenger_count"] if c in X_train.columns]
            if num_for_skew:
                col_sk = st.selectbox("Comparer distribution avant/après :", num_for_skew)
                raw_s = pd.to_numeric(X_train[col_sk], errors="coerce").dropna()
                fig_sk = plot_skewness_before_after(raw_s, np.log1p(np.maximum(raw_s, 0)), col_sk, "Log1p")
                st.plotly_chart(fig_sk, width="stretch")

        with t_sel:
            if st.button("🔍 Classer les Variables (Filtres MI/F + Wrapper RFE + Embarquée L1/RF)", width="stretch"):
                with st.spinner("Calcul du consensus sur X_train uniquement..."):
                    sel_res = compute_all_selection_rankings(
                        X_tr_proc,
                        np.asarray(y_train),
                        feat_names,
                        task_type=active_cfg["task_type"],
                        k_select=st.session_state["k_select"],
                    )
                    st.session_state["selection_summary"] = sel_res
            if "selection_summary" in st.session_state:
                df_sum = st.session_state["selection_summary"]["summary_df"]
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
            pairs_df = find_high_correlation_pairs(X_train.select_dtypes(include=np.number), threshold=0.80)
            if not pairs_df.empty:
                st.warning("⚠️ Variables fortement corrélées (|r| ≥ 0.80) sur X_train :")
                st.dataframe(pairs_df, width="stretch", hide_index=True)

            if active_cfg["task_type"] == "classification":
                pos_pct = float(np.mean(y_train) * 100)
                st.info(f"Taux de classe positive sur Train : `{pos_pct:.2f}%`. Vous pourrez activer SMOTE/ADASYN sur Train à l'Étape 6.")

        with t_prev:
            st.dataframe(pd.DataFrame(X_tr_proc[:10], columns=feat_names).round(3), width="stretch")

    render_validation_gate(
        step_num=4,
        next_page_label=PAGE_OPTIONS[6],
        ready="X_train_proc" in st.session_state,
        missing_msg="Cliquez sur « Construire Split Train/Test & Ajuster Pipeline sur X_train ».",
        summary_text=f"Pipeline ajusté ({st.session_state['X_train_proc'].shape[1]} variables, 0 fuite) pour {FEATURE_SETS[st.session_state['task_key']]['title']}." if "X_train_proc" in st.session_state else "",
    )
