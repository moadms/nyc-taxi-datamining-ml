"""Step 5: Class Balancing for Imbalanced Data (Strictly on Train, 12 Techniques + Benchmark)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.balancing import BALANCING_CATALOG, benchmark_balancing_methods, inspect_resampling_effect
from src.config import FEATURE_SETS
from src.reporting import load_task_artifacts
from src.ui.styles import render_section
from src.visualizations import (
    plot_balancing_bars_and_speed,
    plot_balancing_radar,
    plot_class_balance_comparison,
)


def render_balancing_page() -> None:
    render_section("⚖️ Étape 5 : Équilibrage des Données Déséquilibrées (Train Uniquement — Ch. 3)")

    task_key = st.session_state.get("task_key", "classification_high_tip")
    cfg = FEATURE_SETS[task_key]

    if cfg["task_type"] != "classification":
        st.info(
            "ℹ️ La tâche actuellement sélectionnée est une **Régression (`fare_amount`)**. "
            "Le rééquilibrage des classes s'applique uniquement aux tâches de **Classification** déséquilibrées (`high_tip` ou `zero_tip`)."
        )
        return

    st.markdown(
        """
        <div class="leakage-guard">
        <b>🛡️ Règle Strictement Appliquée (Chapitre 03, Slide 62) :</b><br/>
        <i>« Rééquilibrage des classes : sur le train seulement · jamais sur le test ! »</i><br/>
        Toutes les techniques ci-dessous sont encapsulées dans <code>imblearn.pipeline.Pipeline</code> pour n'affecter que <code>X_train</code>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2 = st.tabs(["🏆 Benchmark Comparatif (11+ Techniques)", "🎛️ Appliquer & Visualiser l'Impact sur Train"])

    with tab1:
        st.markdown("#### Comparaison Empirique : Baseline Brut vs Over-sampling vs Under-sampling vs Hybrides")
        bench_df = st.session_state.get("balancing_benchmark")

        # Fall back to pre-trained Colab/local artifact benchmark if interactive one not yet run
        if bench_df is None:
            art = load_task_artifacts(task_key)
            if art and art.get("meta", {}).get("balancing_benchmark"):
                bench_df = pd.DataFrame(art["meta"]["balancing_benchmark"])
                st.info("📦 Affichage du benchmark pré-calculé sur l'échantillon d'entraînement officiel.")

        if "X_train" in st.session_state and "preprocessor" in st.session_state:
            if st.button("🚀 Exécuter le Benchmark Complet sur Votre Split Actuel (~30s)", type="primary"):
                with st.spinner("Évaluation sans fuite de 11 techniques d'équilibrage sur X_train → X_test..."):
                    bench_df = benchmark_balancing_methods(
                        preprocessor=st.session_state["preprocessor"],
                        X_train=st.session_state["X_train"],
                        y_train=st.session_state["y_train"],
                        X_test=st.session_state["X_test"],
                        y_test=st.session_state["y_test"],
                    )
                    st.session_state["balancing_benchmark"] = bench_df
                    st.success("✅ Benchmark terminé !")
        else:
            st.caption("💡 Pour exécuter le benchmark sur un split personnalisé, complétez d'abord les Étapes 2 et 3.")

        if bench_df is not None and not bench_df.empty:
            st.plotly_chart(plot_balancing_radar(bench_df, top_n=5), width="stretch")
            fig_bar, fig_spd = plot_balancing_bars_and_speed(bench_df)
            st.plotly_chart(fig_bar, width="stretch")
            st.plotly_chart(fig_spd, width="stretch")
            st.dataframe(bench_df, width="stretch", hide_index=True)

            valid_only = bench_df[(bench_df["Statut"] == "OK") & (bench_df["Clé"] != "none")]
            if not valid_only.empty:
                best = valid_only.iloc[0]
                st.success(
                    f"🥇 **Meilleure technique recommandée** : **{best['Méthode']}** ({best['Famille']}) — "
                    f"F1={best['F1-Score']:.4f}, Recall={best['Recall']:.4f}, PR-AUC={best['PR-AUC (AP)']:.4f}"
                )

    with tab2:
        if "preprocessor" not in st.session_state or "X_train" not in st.session_state:
            st.warning("⏳ Complétez d'abord l'**Étape 2** (Split) et l'**Étape 3** (Pipeline Prétraitement) pour tester interactivement sur `X_train`.")
            return

        method_keys = list(BALANCING_CATALOG.keys())
        default_idx = method_keys.index(st.session_state.get("balancing_method", "smote"))
        selected_method = st.selectbox(
            "Technique d'équilibrage pour le Pipeline ML :",
            options=method_keys,
            index=default_idx,
            format_func=lambda k: f"[{BALANCING_CATALOG[k]['family']}] {BALANCING_CATALOG[k]['label']}",
        )
        st.caption(BALANCING_CATALOG[selected_method]["description"])

        if st.button("⚖️ Simuler & Retenir cette Technique pour l'Étape ML", type="primary", width="stretch"):
            with st.spinner(f"Application de {BALANCING_CATALOG[selected_method]['label']} sur X_train uniquement..."):
                info = inspect_resampling_effect(
                    preprocessor=st.session_state["preprocessor"],
                    X_train=st.session_state["X_train"],
                    y_train=st.session_state["y_train"],
                    method=selected_method,
                )
                st.session_state["balancing_method"] = selected_method
                st.session_state["last_balancing_info"] = info

        if "last_balancing_info" in st.session_state:
            info = st.session_state["last_balancing_info"]
            st.plotly_chart(
                plot_class_balance_comparison(
                    info["original_distribution"],
                    info["balanced_distribution"],
                    info["label"],
                    pos_label=cfg["positive_label"],
                    neg_label=cfg["negative_label"],
                ),
                width="stretch",
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("Train Avant", f"{info['n_before']:,}")
            c2.metric("Train Après", f"{info['n_after']:,}", f"{info['n_after'] - info['n_before']:+,}")
            c3.metric("Test Intact", f"{len(st.session_state['y_test']):,}", "0 ligne synthétique")
