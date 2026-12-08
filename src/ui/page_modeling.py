"""Step 6: ML Models, All Classification & Regression Metrics, Graphs & Colab Artifact Loader."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import FEATURE_SETS
from src.modeling import (
    get_classification_models,
    get_regression_models,
    train_and_evaluate_suite,
    tune_model_hyperparameters,
)
from src.reporting import import_colab_zip_bundle, load_task_artifacts, save_task_artifacts
from src.ui.styles import render_section
from src.visualizations import (
    plot_confusion_matrix,
    plot_cv_boxplot,
    plot_feature_importance,
    plot_multi_pr_curves,
    plot_multi_roc_curves,
    plot_regression_diagnostics,
    plot_threshold_optimization,
    plot_train_vs_test_gap,
)


def _render_classification_dashboard(metrics: dict, cv_results: dict, importances: dict, pos_rate: float, cfg: dict) -> None:
    rows = []
    for mname, m in metrics.items():
        rows.append(
            {
                "Modèle": mname,
                "Accuracy": m["accuracy"],
                "Balanced Acc": m["balanced_accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "Specificity": m["specificity"],
                "F1-Score": m["f1_score"],
                "MCC": m["mcc"],
                "ROC-AUC": m.get("roc_auc"),
                "PR-AUC (AP)": m.get("pr_auc"),
                "Train F1": m.get("train_f1"),
                "Temps (s)": m.get("train_time_s"),
            }
        )
    df_res = pd.DataFrame(rows).sort_values("F1-Score", ascending=False).reset_index(drop=True)
    st.markdown("#### 📋 Tableau Comparatif Complet (Toutes Métriques Chapitre 03 & 04)")
    st.dataframe(df_res.round(4), width="stretch", hide_index=True)

    best_name = df_res.iloc[0]["Modèle"]
    best_m = metrics[best_name]
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("🏆 Meilleur Modèle", best_name)
    k2.metric("F1-Score", f"{best_m['f1_score']:.3f}")
    k3.metric("Recall", f"{best_m['recall']:.3f}")
    k4.metric("Precision", f"{best_m['precision']:.3f}")
    k5.metric("ROC-AUC", f"{best_m['roc_auc']:.3f}" if best_m.get("roc_auc") else "-")
    k6.metric("PR-AUC (AP)", f"{best_m['pr_auc']:.3f}" if best_m.get("pr_auc") else "-")

    t1, t2, t3, t4 = st.tabs(
        ["📈 ROC & Precision-Recall", "🟦 Matrice de Confusion & Seuil", "🔍 Importance & Surapprentissage", "🔄 Validation Croisée (5-Fold)"]
    )

    with t1:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_multi_roc_curves(metrics), width="stretch")
        with c2:
            st.plotly_chart(plot_multi_pr_curves(metrics, positive_rate=pos_rate), width="stretch")

    with t2:
        sel_m = st.selectbox("Inspecter le modèle :", list(metrics.keys()), index=list(metrics.keys()).index(best_name))
        m_sel = metrics[sel_m]
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                plot_confusion_matrix(
                    m_sel["confusion_matrix"],
                    labels=[cfg["negative_label"], cfg["positive_label"]],
                    title=f"Matrice de Confusion — {sel_m}",
                ),
                width="stretch",
            )
            st.caption(
                f"TP={m_sel['tp']:,} | FP={m_sel['fp']:,} | FN={m_sel['fn']:,} | TN={m_sel['tn']:,} | "
                f"Specificity={m_sel['specificity']:.3f} | MCC={m_sel['mcc']:.3f}"
            )
        with c2:
            if m_sel.get("threshold_sweep"):
                st.plotly_chart(plot_threshold_optimization(m_sel["threshold_sweep"], sel_m), width="stretch")
                st.info(
                    f"🎯 **Seuil optimal F1** : `θ = {m_sel['optimal_threshold']:.2f}` → F1 = **{m_sel['optimal_f1']:.3f}**"
                )

    with t3:
        st.plotly_chart(plot_train_vs_test_gap(metrics, task_type="classification"), width="stretch")
        imp_models = [k for k, v in importances.items() if v is not None and len(v) > 0]
        if imp_models:
            imp_pick = st.selectbox("Importance des variables pour :", imp_models)
            imp_obj = importances[imp_pick]
            imp_df = pd.DataFrame(imp_obj) if isinstance(imp_obj, list) else imp_obj
            st.plotly_chart(plot_feature_importance(imp_df, imp_pick), width="stretch")

    with t4:
        if cv_results:
            metric_cv = st.radio("Métrique CV :", ["f1", "recall", "precision", "roc_auc"], horizontal=True)
            st.plotly_chart(plot_cv_boxplot(cv_results, metric_key=metric_cv), width="stretch")
            cv_rows = []
            for mname, d in cv_results.items():
                row = {"Modèle": mname}
                for mk, vals in d.items():
                    row[f"{mk} (moy ± std)"] = f"{vals['mean']:.4f} ± {vals['std']:.4f}"
                cv_rows.append(row)
            st.dataframe(pd.DataFrame(cv_rows), width="stretch", hide_index=True)
        else:
            st.info("Activez la validation croisée 5-Fold lors d'un entraînement interactif ou consultez les résultats Colab pré-entraînés.")


def _render_regression_dashboard(
    metrics: dict,
    cv_results: dict,
    importances: dict,
    y_sample: dict | None,
    unit: str = "$",
    meta: dict | None = None,
) -> None:
    rows = []
    for mname, m in metrics.items():
        rows.append(
            {
                "Modèle": mname,
                "R²": m["r2"],
                "Train R²": m.get("train_r2"),
                f"MAE ({unit})": m["mae"],
                f"RMSE ({unit})": m["rmse"],
                "MSE": m["mse"],
                f"Median AE ({unit})": m.get("median_ae"),
                "MAPE": m.get("mape"),
                "Temps (s)": m.get("train_time_s"),
            }
        )
    df_res = pd.DataFrame(rows).sort_values("R²", ascending=False).reset_index(drop=True)
    st.markdown(f"#### 📋 Tableau Comparatif Régression (Chapitre 05 : MAE, MSE, RMSE, R², MAPE — Unité : {unit})")
    st.dataframe(df_res.round(4), width="stretch", hide_index=True)

    best_name = df_res.iloc[0]["Modèle"]
    best_m = metrics[best_name]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("🏆 Meilleur Modèle", best_name)
    k2.metric("R² Test", f"{best_m['r2']:.4f}")
    k3.metric("MAE", f"{best_m['mae']:.2f} {unit}")
    k4.metric("RMSE", f"{best_m['rmse']:.2f} {unit}")
    k5.metric("Median AE", f"{best_m.get('median_ae', 0):.2f} {unit}")

    if meta and ("baseline_median" in meta or "chronological_validation" in meta):
        with st.expander("🧭 Référence Baseline Médiane & Validation Chronologique (NYC_Taxi_Data_Mining_Platform)", expanded=True):
            c_b1, c_b2 = st.columns(2)
            with c_b1:
                if "baseline_median" in meta:
                    bm = meta["baseline_median"]
                    st.info(
                        f"**Baseline Médiane (`DummyRegressor`)** : MAE = **{bm['mae']:.3f} {unit}**, "
                        f"RMSE = **{bm['rmse']:.3f} {unit}**, R² = **{bm['r2']:.4f}**\n\n"
                        f"→ Gain du meilleur modèle vs Baseline : **{bm['mae'] - best_m['mae']:.2f} {unit}** d'erreur en moins !"
                    )
            with c_b2:
                if "chronological_validation" in meta:
                    cv_ch = meta["chronological_validation"]
                    st.info(
                        f"**Protocole Chronologique (Jours 1–24 Train / Jours 25–31 Test)** :\n"
                        f"- Modèle : `{cv_ch['model']}`\n"
                        f"- MAE Chronologique : **{cv_ch['mae']:.3f} {unit}** | RMSE : **{cv_ch['rmse']:.3f} {unit}** | R² : **{cv_ch['r2']:.4f}**"
                    )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(px.bar(df_res, x="Modèle", y="R²", text="R²", color="R²", color_continuous_scale="Greens", title="Comparaison R² (Test)"), width="stretch")
    with c2:
        rmse_col = f"RMSE ({unit})"
        st.plotly_chart(px.bar(df_res, x="Modèle", y=rmse_col, text=rmse_col, color=rmse_col, color_continuous_scale="YlOrRd", title=f"Comparaison {rmse_col}"), width="stretch")

    st.plotly_chart(plot_train_vs_test_gap(metrics, task_type="regression"), width="stretch")

    if y_sample and y_sample.get("preds"):
        sel_m = st.selectbox("Diagnostic Prédictions & Résidus pour :", list(y_sample["preds"].keys()))
        fig_pva, fig_res, fig_hist = plot_regression_diagnostics(
            np.asarray(y_sample["y_true"]),
            np.asarray(y_sample["preds"][sel_m]),
            sel_m,
            unit=unit,
        )
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(fig_pva, width="stretch")
        with col_b:
            st.plotly_chart(fig_res, width="stretch")
        st.plotly_chart(fig_hist, width="stretch")

    if cv_results:
        st.plotly_chart(plot_cv_boxplot(cv_results, metric_key="r2"), width="stretch")

    if meta and meta.get("permutation_importance"):
        st.markdown("#### 🎯 Importance par Permutation (Modèle Principal — NYC_Taxi_Data_Mining_Platform)")
        perm_df = pd.DataFrame(meta["permutation_importance"]).rename(
            columns={"feature": "Variable", "importance_mean": "Importance"}
        )
        st.plotly_chart(plot_feature_importance(perm_df, "Permutation Importance (Test)"), width="stretch")

    imp_models = [k for k, v in importances.items() if v is not None and len(v) > 0]
    if imp_models:
        imp_pick = st.selectbox("Importance des variables (Régression) :", imp_models)
        imp_obj = importances[imp_pick]
        imp_df = pd.DataFrame(imp_obj) if isinstance(imp_obj, list) else imp_obj
        st.plotly_chart(plot_feature_importance(imp_df, imp_pick), width="stretch")


def render_modeling_page() -> None:
    render_section("🤖 Étape 6 : Modèles Machine Learning, Évaluation Complète & Google Colab")

    task_key = st.selectbox(
        "🎯 Tâche à inspecter ou entraîner :",
        options=list(FEATURE_SETS.keys()),
        index=list(FEATURE_SETS.keys()).index(st.session_state.get("task_key", "classification_high_tip")),
        format_func=lambda k: FEATURE_SETS[k]["title"],
        key="ml_task_selector",
    )
    st.session_state["task_key"] = task_key
    cfg = FEATURE_SETS[task_key]

    tab_colab, tab_live = st.tabs(["☁️ Modèles Pré-entraînés & Import Google Colab", "🧪 Entraînement & Tuning Interactif (Streamlit)"])

    with tab_colab:
        with st.expander("📤 Importer un bundle `colab_artifacts.zip` entraîné sur Google Colab", expanded=False):
            st.markdown(
                "Exécutez `notebooks/NYC_Taxi_2025_Colab_Training.ipynb` sur Google Colab, téléchargez `colab_artifacts.zip` "
                "et importez-le ci-dessous pour charger instantanément vos pipelines `.joblib` dans Streamlit :"
            )
            up_zip = st.file_uploader("Charger colab_artifacts.zip", type=["zip"])
            if up_zip is not None:
                tasks_extracted = import_colab_zip_bundle(up_zip.read())
                st.success(f"✅ Artefacts Colab importés avec succès : {tasks_extracted}")

        art = load_task_artifacts(task_key)
        if not art:
            st.warning("Aucun artefact pré-entraîné trouvé pour cette tâche. Exécutez `scripts/run_colab_training.py` ou Colab.")
        else:
            meta = art.get("meta", {})
            st.success(
                f"✅ Artefacts chargés (`{art.get('saved_at')}`) — {len(art.get('pipelines', {}))} pipelines `.joblib` disponibles"
                + (f" | Équilibrage: **{meta.get('best_balancing_label', meta.get('best_balancing_method', 'N/A'))}**" if cfg["task_type"] == "classification" else "")
            )
            if cfg["task_type"] == "classification":
                raw_base = meta.get("raw_baseline_metrics")
                if raw_base:
                    with st.expander("⚖️ Comparaison Avant Équilibrage (Raw) vs Après Équilibrage", expanded=False):
                        comp_rows = []
                        for mname in raw_base:
                            if mname in art["metrics"]:
                                r0 = raw_base[mname]
                                r1 = art["metrics"][mname]
                                comp_rows.append(
                                    {
                                        "Modèle": mname,
                                        "Recall Avant (Brut)": r0["recall"],
                                        "Recall Après Équilibrage": r1["recall"],
                                        "F1 Avant (Brut)": r0["f1_score"],
                                        "F1 Après Équilibrage": r1["f1_score"],
                                        "PR-AUC Avant": r0.get("pr_auc"),
                                        "PR-AUC Après": r1.get("pr_auc"),
                                    }
                                )
                        if comp_rows:
                            st.dataframe(pd.DataFrame(comp_rows).round(4), width="stretch", hide_index=True)

                _render_classification_dashboard(
                    metrics=art["metrics"],
                    cv_results=art.get("cv_results", {}),
                    importances=art.get("importances", {}),
                    pos_rate=float(meta.get("positive_rate_test", 0.074)),
                    cfg=cfg,
                )
            else:
                _render_regression_dashboard(
                    metrics=art["metrics"],
                    cv_results=art.get("cv_results", {}),
                    importances=art.get("importances", {}),
                    y_sample=art.get("y_test_sample"),
                    unit=cfg.get("target_unit", "$"),
                    meta=meta,
                )

    with tab_live:
        if "X_train" not in st.session_state or "preprocessor" not in st.session_state:
            st.warning("⏳ Pour lancer un entraînement interactif personnalisé, complétez d'abord l'**Étape 2** (Échantillon) et l'**Étape 3** (Pipeline Prétraitement).")
            return

        X_train = st.session_state["X_train"]
        y_train = st.session_state["y_train"]
        X_test = st.session_state["X_test"]
        y_test = st.session_state["y_test"]
        prep = st.session_state["preprocessor"]

        avail_models = (
            list(get_classification_models().keys())
            if cfg["task_type"] == "classification"
            else list(get_regression_models().keys())
        )
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            selected_models = st.multiselect("Algorithmes ML à entraîner :", avail_models, default=avail_models[:5])
        with c2:
            bal_method = st.session_state.get("balancing_method", "smote") if cfg["task_type"] == "classification" else "none"
            st.text_input("Équilibrage Train :", value=bal_method, disabled=True)
        with c3:
            run_cv = st.checkbox("Validation Croisée 5-Fold", value=False)

        use_cw = st.checkbox("Activer class_weight='balanced' (modèles linéaires/arbres)", value=False) if cfg["task_type"] == "classification" else False

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("🚀 Entraîner & Évaluer les Modèles Sélectionnés", type="primary", width="stretch"):
                with st.spinner("Entraînement des pipelines sans fuite en cours..."):
                    suite = train_and_evaluate_suite(
                        X_train=X_train,
                        y_train=y_train,
                        X_test=X_test,
                        y_test=y_test,
                        preprocessor=prep,
                        task_type=cfg["task_type"],
                        model_names=selected_models,
                        balancing_method=bal_method,
                        use_class_weight=use_cw,
                        selection_method=st.session_state.get("selection_method", "none"),
                        k_select=st.session_state.get("k_select", 15),
                        run_cv=run_cv,
                        cv_folds=5,
                    )
                    if cfg["task_type"] == "regression":
                        y_sample_live = {
                            "y_true": np.asarray(y_test)[:1500].tolist(),
                            "preds": {k: v["y_pred"][:1500].tolist() for k, v in suite["predictions"].items()},
                        }
                        suite["y_test_sample"] = y_sample_live
                    st.session_state["live_suite"] = suite
                    save_task_artifacts(
                        task_key,
                        suite,
                        extra_meta={
                            "sample_size": len(X_train) + len(X_test),
                            "best_balancing_method": bal_method,
                            "positive_rate_test": float(np.mean(y_test)),
                            "y_test_sample": suite.get("y_test_sample"),
                        },
                    )
                    st.success("✅ Modèles entraînés, évalués et sauvegardés dans `artifacts/` !")

        with col_btn2:
            if st.button("🎛️ Optimiser Hyperparamètres (RandomizedSearchCV)", width="stretch"):
                target_tune = "Random Forest" if cfg["task_type"] == "classification" else "Random Forest Regressor"
                with st.spinner(f"Tuning {target_tune} sur X_train via validation croisée..."):
                    tune_out = tune_model_hyperparameters(
                        X_train=X_train,
                        y_train=y_train,
                        preprocessor=prep,
                        model_name=target_tune,
                        task_type=cfg["task_type"],
                        balancing_method=bal_method,
                        n_iter=5,
                        cv_folds=3,
                    )
                    st.success(f"Best CV Score ({'F1' if cfg['task_type']=='classification' else 'R²'}) : **{tune_out['best_cv_score']:.4f}**")
                    st.json(tune_out["best_params"])

        if "live_suite" in st.session_state:
            suite = st.session_state["live_suite"]
            if suite["task_type"] == "classification":
                _render_classification_dashboard(
                    metrics=suite["metrics"],
                    cv_results=suite["cv_results"],
                    importances=suite["importances"],
                    pos_rate=float(np.mean(y_test)),
                    cfg=cfg,
                )
            else:
                _render_regression_dashboard(
                    metrics=suite["metrics"],
                    cv_results=suite["cv_results"],
                    importances=suite["importances"],
                    y_sample=suite.get("y_test_sample"),
                    unit=cfg.get("target_unit", "$"),
                )
