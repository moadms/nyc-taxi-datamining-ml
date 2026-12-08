"""Step 3: Leak-free Preprocessing, IQR Outliers, Skewness Transforms & ColumnTransformer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import PowerTransformer, QuantileTransformer

from src.config import FEATURE_SETS
from src.preprocessing import build_preprocessor, compute_iqr_diagnostics
from src.ui.styles import render_section
from src.visualizations import plot_skewness_before_after


def render_preprocessing_page() -> None:
    render_section("🧹 Étape 3 : Prétraitement Anti-Fuite, Outliers IQR & Transformations (Ch. 2)")

    if "X_train" not in st.session_state:
        st.warning("⏳ Veuillez d'abord extraire un échantillon et séparer Train/Test à l'**Étape 2**.")
        return

    task_key = st.session_state["task_key"]
    cfg = FEATURE_SETS[task_key]
    X_train = st.session_state["X_train"]
    X_test = st.session_state["X_test"]
    y_train = st.session_state["y_train"]

    st.markdown(
        f"""
        <div class="leakage-guard">
        <b>✅ Garantie Anti-Data Leakage (Slide 50) :</b> La séparation est déjà effectuée :
        <b>X_train ({X_train.shape[0]:,} lignes)</b> vs <b>X_test ({X_test.shape[0]:,} lignes)</b>.<br/>
        Toutes les statistiques (bornes IQR, médianes, fréquences des zones, paramètres de scaling) seront apprises <b>exclusivement sur X_train</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        ["📦 Outliers IQR (Sur X_train)", "📈 Transformations Skewness", "⚙️ Configurer & Ajuster Pipeline"]
    )

    with tab1:
        iqr_k = st.slider("Facteur IQR (k dans [Q1 - k·IQR, Q3 + k·IQR])", 1.5, 4.0, 3.0, 0.5)
        cont_cols = [c for c in cfg["numeric_features"] if X_train[c].nunique() > 2]
        iqr_df = compute_iqr_diagnostics(X_train, cont_cols, factor=iqr_k)
        st.dataframe(iqr_df, width="stretch", hide_index=True)
        st.caption("💡 Avec k=3.0 (winsorisation douce), on préserve les trajets longs légitimes (ex: JFK/Newark) tout en neutralisant les dérives extrêmes avant la mise à l'échelle.")

    with tab2:
        skew_col = st.selectbox("Variable continue à inspecter :", [c for c in cont_cols if c in X_train.columns])
        trans_choice = st.radio(
            "Transformation non linéaire :",
            ["log1p", "sqrt", "yeo-johnson", "quantile-normal"],
            horizontal=True,
        )
        raw_s = X_train[skew_col].dropna()
        if trans_choice == "log1p":
            tr_s = np.log1p(np.clip(raw_s, 0, None))
        elif trans_choice == "sqrt":
            tr_s = np.sqrt(np.clip(raw_s, 0, None))
        elif trans_choice == "yeo-johnson":
            pt = PowerTransformer(method="yeo-johnson")
            tr_s = pd.Series(pt.fit_transform(raw_s.to_frame()).ravel(), index=raw_s.index)
        else:
            qt = QuantileTransformer(output_distribution="normal", random_state=42, n_quantiles=400)
            tr_s = pd.Series(qt.fit_transform(raw_s.to_frame()).ravel(), index=raw_s.index)

        st.plotly_chart(plot_skewness_before_after(raw_s, tr_s, skew_col, trans_choice), width="stretch")

    with tab3:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            outlier_method = st.selectbox("Outliers (fit sur Train)", ["iqr_cap", "none"], format_func=lambda x: "Winsorisation IQR" if x == "iqr_cap" else "Conserver bruts")
        with c2:
            impute_strategy = st.selectbox("Imputation Numérique", ["median", "mean"], format_func=lambda x: "Médiane (recommandé)" if x == "median" else "Moyenne")
        with c3:
            skew_method = st.selectbox("Correction Skewness", ["none", "yeo-johnson", "quantile-normal"])
        with c4:
            scaler_method = st.selectbox("Mise à l'échelle", ["standard", "robust", "minmax", "none"])

        if st.button("🔧 Ajuster Pipeline sur X_train & Transformer X_test", type="primary", width="stretch"):
            prep = build_preprocessor(
                numeric_features=cfg["numeric_features"],
                zone_features=cfg["zone_features"],
                categorical_features=cfg["categorical_features"],
                zone_target_features=cfg.get("zone_target_features", []),
                outlier_method=outlier_method,
                iqr_factor=iqr_k,
                impute_strategy=impute_strategy,
                skew_method=skew_method,
                scaler_method=scaler_method,
            )
            X_tr_proc = prep.fit_transform(X_train, y_train)
            X_te_proc = prep.transform(X_test)
            feat_names = list(prep.get_feature_names_out())

            st.session_state["preprocessor"] = prep
            st.session_state["X_train_proc"] = X_tr_proc
            st.session_state["X_test_proc"] = X_te_proc
            st.session_state["feature_names_proc"] = feat_names
            st.session_state["prep_config"] = {
                "outlier_method": outlier_method,
                "iqr_factor": iqr_k,
                "impute_strategy": impute_strategy,
                "skew_method": skew_method,
                "scaler_method": scaler_method,
            }
            st.success(
                f"✅ Pipeline `ColumnTransformer` ajusté sur X_train uniquement ! "
                f"Matrice prête : {X_tr_proc.shape[1]} features encodées | "
                f"NaN Train: {int(np.isnan(X_tr_proc).sum())} | NaN Test: {int(np.isnan(X_te_proc).sum())}"
            )

        if "X_train_proc" in st.session_state:
            st.markdown("#### Aperçu des Features après `ColumnTransformer` (X_train)")
            df_preview = pd.DataFrame(
                st.session_state["X_train_proc"][:10],
                columns=st.session_state["feature_names_proc"],
            )
            st.dataframe(df_preview.round(3), width="stretch")
