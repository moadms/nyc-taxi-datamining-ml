"""Step 6: Parameterized Course ML Models (Regression Ch. 05 & Classification Ch. 04) + Colab Sync."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.dummy import DummyRegressor
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from src.balancing import BALANCING_CATALOG
from src.config import FEATURE_SETS
from src.evaluation import compute_regression_metrics
from src.feature_engineering import prepare_modeling_data
from src.modeling import (
    get_classification_models,
    get_regression_models,
    train_and_evaluate_suite,
)
from src.preprocessing import build_preprocessor
from src.reporting import import_colab_zip_bundle, load_task_artifacts, save_task_artifacts
from src.ui.styles import (
    PAGE_OPTIONS,
    invalidate_from_step,
    render_colab_install_box,
    render_section,
    render_step_problem_and_defs,
    render_validation_gate,
    require_step_gate,
)
from src.visualizations import (
    plot_confusion_matrix,
    plot_cv_boxplot,
    plot_multi_pr_curves,
    plot_multi_roc_curves,
    plot_train_vs_test_gap,
)


def _render_hyperparam_controls(task_type: str) -> dict:
    """Expose course hyperparameters cleanly without wall-of-text clutter."""
    custom: dict = {}
    with st.expander("🎛️ Paramétrer les Hyperparamètres des Modèles du Cours", expanded=True):
        if task_type == "regression":
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                custom["ridge_alpha"] = st.number_input("Ridge α (L2)", 0.01, 100.0, 1.0, 0.5)
                custom["lasso_alpha"] = st.number_input("Lasso α (L1)", 0.001, 10.0, 0.01, 0.01, format="%.3f")
            with c2:
                custom["dt_criterion"] = st.selectbox("Arbre Critère", ["squared_error", "absolute_error"])
                custom["dt_max_depth"] = st.slider("Arbre max_depth", 3, 20, 10, 1)
                custom["dt_min_samples_leaf"] = st.slider("Arbre min_samples_leaf", 2, 50, 20, 2)
            with c3:
                custom["rf_n_estimators"] = st.slider("Random Forest n_estimators", 30, 300, 120, 30)
                custom["rf_max_depth"] = st.slider("Random Forest max_depth", 5, 25, 14, 1)
                custom["knn_neighbors"] = st.slider("k-NN n_neighbors (k)", 3, 21, 7, 2)
            with c4:
                custom["knn_weights"] = st.selectbox("k-NN weights", ["distance", "uniform"])
                custom["svr_kernel"] = st.selectbox("SVR noyau", ["linear", "rbf"])
                custom["svr_c"] = st.number_input("SVR C", 0.1, 100.0, 1.0, 0.5)
                custom["svr_epsilon"] = st.number_input("SVR ε (tube)", 0.01, 2.0, 0.1, 0.05)
                custom["hgb_max_iter"] = st.slider("HGB itérations", 50, 300, 150, 25)
                custom["hgb_max_depth"] = st.slider("HGB max_depth", 4, 15, 8, 1)
                custom["hgb_lr"] = st.slider("HGB learning_rate", 0.02, 0.25, 0.08, 0.02)
        else:
            c1, c2, c3 = st.columns(3)
            with c1:
                custom["lr_c"] = st.number_input("LogReg C", 0.01, 100.0, 1.0, 0.5)
                custom["lr_penalty"] = st.selectbox("LogReg pénalité", ["l2", "l1"])
                custom["svm_kernel"] = st.selectbox("SVM noyau", ["linear", "rbf"])
                custom["svm_c"] = st.number_input("SVM C", 0.1, 100.0, 1.0, 0.5)
            with c2:
                custom["dt_criterion"] = st.selectbox("Arbre Critère", ["gini", "entropy"])
                custom["dt_max_depth"] = st.slider("Arbre max_depth", 3, 20, 10, 1)
                custom["rf_n_estimators"] = st.slider("RF n_estimators", 50, 300, 150, 50)
            with c3:
                custom["knn_neighbors"] = st.slider("k-NN k", 3, 21, 7, 2)
                custom["knn_weights"] = st.selectbox("k-NN weights", ["distance", "uniform"])
                custom["hgb_max_iter"] = st.slider("HGB itérations", 50, 300, 150, 25)
    return custom


def render_modeling_page() -> None:
    render_section("6️⃣ Étape 6 : Modèles de Machine Learning (Durée de Trajet)")

    if not require_step_gate(5, "Étape 6 · Modèles ML Durée (Ch. 5 & 4)"):
        return

    task_key = st.session_state.get("task_key", "regression_duration_pretrip")
    cfg = FEATURE_SETS[task_key]
    task_type = cfg["task_type"]
    unit = cfg.get("target_unit", "min")

    render_step_problem_and_defs(
        "Question 2 du sujet : « De quoi dépend la durée d'un trajet ? » "
        "Sélectionnez et paramétrez l'ensemble des modèles du cours pour comparer précision (MAE, RMSE, R²) et temps de calcul sans fuite de données.",
        section_key="regression_models" if task_type == "regression" else "classification_models",
        expanded_defs=True,
    )

    tab_train, tab_colab = st.tabs(
        ["🧪 Entraînement & Paramétrage sur Votre Split", "☁️ Artefacts Pré-entraînés & Google Colab"]
    )

    with tab_train:
        X_train = st.session_state["X_train"]
        y_train = st.session_state["y_train"]
        X_test = st.session_state["X_test"]
        y_test = st.session_state["y_test"]
        prep = st.session_state["preprocessor"]

        avail_models = (
            list(get_regression_models().keys())
            if task_type == "regression"
            else list(get_classification_models().keys())
        )
        default_pick = [m for m in avail_models if "XGBoost" not in m]

        c_m1, c_m2, c_m3 = st.columns([2, 1, 1])
        with c_m1:
            selected_models = st.multiselect(
                "Algorithmes ML du Cours à comparer :",
                options=avail_models,
                default=default_pick,
            )
        with c_m2:
            if task_type == "classification":
                bal_method = st.selectbox(
                    "Équilibrage Train (Ch. 03) :",
                    options=list(BALANCING_CATALOG.keys()),
                    format_func=lambda k: BALANCING_CATALOG[k]["label"],
                )
            else:
                bal_method = "none"
                st.text_input("Tâche active :", value=cfg["title"][:34], disabled=True)
        with c_m3:
            run_cv = st.checkbox("Validation Croisée K-Fold", value=False)
            can_posttrip_comp = (
                task_key == "regression_duration_pretrip"
                and "df_sample" in st.session_state
                and "trip_distance" in st.session_state["df_sample"].columns
            )
            also_posttrip = (
                st.checkbox("Comparer aussi A Posteriori (+ trip_distance)", value=False)
                if can_posttrip_comp
                else False
            )
            use_cw = st.checkbox("class_weight='balanced'", value=False) if task_type == "classification" else False

        custom_params = _render_hyperparam_controls(task_type)

        run_btn = st.button("🚀 Entraîner & Comparer les Modèles", type="primary", width="stretch")
        comp_btn = bool(run_btn and also_posttrip)

        if run_btn:
            if not selected_models:
                st.error("Sélectionnez au moins un algorithme ML.")
            else:
                with st.spinner("Entraînement des pipelines sans fuite sur X_train et évaluation sur X_test..."):
                    suite = train_and_evaluate_suite(
                        X_train=X_train,
                        y_train=y_train,
                        X_test=X_test,
                        y_test=y_test,
                        preprocessor=prep,
                        task_type=task_type,
                        model_names=selected_models,
                        balancing_method=bal_method,
                        use_class_weight=use_cw,
                        selection_method=st.session_state.get("selection_method", "none"),
                        k_select=st.session_state.get("k_select", 14),
                        run_cv=run_cv,
                        cv_folds=3,
                        custom_params=custom_params,
                    )
                    if task_type == "regression":
                        dummy = DummyRegressor(strategy="median").fit(X_train, y_train)
                        base_m = compute_regression_metrics(y_test, dummy.predict(X_test))
                        suite["baseline_median"] = base_m
                        suite["y_test_sample"] = {
                            "y_true": np.asarray(y_test).tolist(),
                            "hours": X_test["pickup_hour"].to_numpy().tolist() if "pickup_hour" in X_test.columns else None,
                            "preds": {k: np.asarray(v["y_pred"]).tolist() for k, v in suite["predictions"].items()},
                        }
                    invalidate_from_step(6)
                    st.session_state["live_suite"] = suite
                    st.session_state["balancing_method"] = bal_method
                    st.session_state["ml_custom_params"] = custom_params
                    save_task_artifacts(
                        task_key,
                        suite,
                        extra_meta={
                            "target_unit": unit,
                            "baseline_median": suite.get("baseline_median"),
                            "y_test_sample": suite.get("y_test_sample"),
                        },
                    )
                    st.success(f"✅ {len(suite['metrics'])} modèles du cours entraînés & sauvegardés sans fuite !")

        if comp_btn:
            with st.spinner("Comparaison directe Pre-Trip vs Post-Trip (+ trip_distance)..."):
                df_s = st.session_state["df_sample"]
                Xp, yp, post_cfg = prepare_modeling_data(df_s, task_key="regression_duration_posttrip")
                Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(Xp, yp, test_size=0.20, random_state=42)
                prep_post = build_preprocessor(
                    post_cfg["numeric_features"],
                    post_cfg["zone_features"],
                    post_cfg["categorical_features"],
                    zone_target_features=post_cfg["zone_target_features"],
                )
                post_suite = train_and_evaluate_suite(
                    Xp_tr, yp_tr, Xp_te, yp_te, prep_post,
                    task_type="regression",
                    model_names=["Ridge (L2)", "HistGradientBoosting"],
                    custom_params=custom_params,
                )
                st.session_state["posttrip_comp_metrics"] = post_suite["metrics"]

        if st.session_state.get("posttrip_comp_metrics"):
            pm = st.session_state["posttrip_comp_metrics"]
            st.info(
                "🔬 **Apport explicatif de la distance réelle (Post-Trip) :** "
                + " | ".join(f"{k}: R²={v['r2']:.4f}, MAE={v['mae']:.2f} min" for k, v in pm.items())
            )

        suite = st.session_state.get("live_suite")
        if suite:
            metrics = suite["metrics"]
            if task_type == "regression":
                rows = [
                    {
                        "Modèle": k,
                        "R² Test": v["r2"],
                        "Train R²": v.get("train_r2"),
                        f"MAE ({unit})": v["mae"],
                        f"RMSE ({unit})": v["rmse"],
                        "Median AE": v.get("median_ae"),
                        "MAPE": v.get("mape"),
                        "Temps (s)": v.get("train_time_s"),
                    }
                    for k, v in metrics.items()
                ]
                df_res = pd.DataFrame(rows).sort_values("R² Test", ascending=False).reset_index(drop=True)
                best_name = df_res.iloc[0]["Modèle"]
                best_m = metrics[best_name]

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("🏆 Meilleur Modèle", best_name)
                k2.metric("R² Test", f"{best_m['r2']:.4f}")
                k3.metric("MAE Test", f"{best_m['mae']:.3f} {unit}")
                k4.metric("RMSE Test", f"{best_m['rmse']:.3f} {unit}")

                if suite.get("baseline_median"):
                    bm = suite["baseline_median"]
                    st.info(
                        f"📏 **Baseline Médiane (`DummyRegressor`)** : MAE = **{bm['mae']:.3f} {unit}**, "
                        f"RMSE = **{bm['rmse']:.3f} {unit}**, R² = **{bm['r2']:.4f}** → "
                        f"Gain du meilleur modèle : **−{bm['mae'] - best_m['mae']:.2f} {unit}** !"
                    )

                st.dataframe(df_res.round(4), width="stretch", hide_index=True)
                c_p1, c_p2 = st.columns(2)
                with c_p1:
                    st.plotly_chart(px.bar(df_res, x="Modèle", y="R² Test", text="R² Test", color="R² Test", color_continuous_scale="Greens", title="Comparaison R² (Test)"), width="stretch")
                with c_p2:
                    st.plotly_chart(px.bar(df_res, x="Modèle", y=f"RMSE ({unit})", text=f"RMSE ({unit})", color=f"RMSE ({unit})", color_continuous_scale="YlOrRd", title=f"Comparaison RMSE ({unit})"), width="stretch")
                st.plotly_chart(plot_train_vs_test_gap(metrics, task_type="regression"), width="stretch")

                if suite.get("predictions"):
                    st.markdown("#### 🎯 Accuracy & Matrice de Confusion (Trajets Courts < 20 min vs Longs ≥ 20 min)")
                    sel_cm_reg = st.selectbox(
                        "Modèle à inspecter (Accuracy & Matrice de Confusion) :",
                        options=df_res["Modèle"].tolist(),
                        index=0,
                        key="reg_cm_model_pick",
                    )
                    y_true_arr = np.asarray(y_test, dtype=float)
                    y_pred_arr = np.asarray(suite["predictions"][sel_cm_reg]["y_pred"], dtype=float)
                    acc_tol5 = float(np.mean(np.abs(y_true_arr - y_pred_arr) <= 5.0))
                    y_true_bin = (y_true_arr >= 20.0).astype(int)
                    y_pred_bin = (y_pred_arr >= 20.0).astype(int)
                    acc_bin = float(accuracy_score(y_true_bin, y_pred_bin))
                    cm_reg = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).tolist()
                    ac1, ac2 = st.columns(2)
                    ac1.metric("🎯 Accuracy (±5 min)", f"{acc_tol5 * 100:.1f}%")
                    ac2.metric("🎯 Accuracy (Court < 20m vs Long ≥ 20m)", f"{acc_bin * 100:.1f}%")
                    st.plotly_chart(
                        plot_confusion_matrix(
                            cm_reg,
                            labels=["Court (< 20 min)", "Long (≥ 20 min)"],
                            title=f"Matrice de Confusion — {sel_cm_reg} (Seuil 20 min)",
                        ),
                        width="stretch",
                    )
            else:
                rows = [
                    {
                        "Modèle": k,
                        "Accuracy": v["accuracy"],
                        "Balanced Accuracy": v["balanced_accuracy"],
                        "F1-Score": v["f1_score"],
                        "Recall": v["recall"],
                        "Precision": v["precision"],
                        "Specificity": v["specificity"],
                        "ROC-AUC": v.get("roc_auc"),
                        "PR-AUC (AP)": v.get("pr_auc"),
                        "Temps (s)": v.get("train_time_s"),
                    }
                    for k, v in metrics.items()
                ]
                df_res = pd.DataFrame(rows).sort_values("F1-Score", ascending=False).reset_index(drop=True)
                best_clf = df_res.iloc[0]["Modèle"]
                best_cm_data = metrics[best_clf]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("🏆 Meilleur Modèle", best_clf)
                c2.metric("🎯 Accuracy", f"{best_cm_data['accuracy'] * 100:.2f}%")
                c3.metric("⚖️ Balanced Accuracy", f"{best_cm_data['balanced_accuracy'] * 100:.2f}%")
                c4.metric("F1-Score", f"{best_cm_data['f1_score']:.4f}")

                st.dataframe(df_res.round(4), width="stretch", hide_index=True)
                c_p1, c_p2 = st.columns(2)
                with c_p1:
                    st.plotly_chart(plot_multi_roc_curves(metrics), width="stretch")
                with c_p2:
                    st.plotly_chart(plot_multi_pr_curves(metrics, positive_rate=float(np.mean(y_test))), width="stretch")

                sel_cm_clf = st.selectbox(
                    "Modèle pour la Matrice de Confusion :",
                    options=df_res["Modèle"].tolist(),
                    index=0,
                    key="clf_cm_model_pick",
                )
                cm_clf = metrics[sel_cm_clf].get("confusion_matrix")
                if cm_clf:
                    st.plotly_chart(
                        plot_confusion_matrix(
                            cm_clf,
                            labels=["Standard (0)", "Long / Élevé (1)"],
                            title=f"Matrice de Confusion — {sel_cm_clf} (Accuracy = {metrics[sel_cm_clf]['accuracy']*100:.1f}%)",
                        ),
                        width="stretch",
                    )

            if suite.get("cv_results"):
                mk = "r2" if task_type == "regression" else "f1"
                st.plotly_chart(plot_cv_boxplot(suite["cv_results"], metric_key=mk), width="stretch")

    with tab_colab:
        render_colab_install_box(expanded=True)
        up_zip = st.file_uploader("📤 Importer un bundle `colab_artifacts.zip` généré sur Google Colab", type=["zip"])
        if up_zip is not None:
            ext = import_colab_zip_bundle(up_zip.read())
            st.success(f"✅ Artefacts Colab importés : {ext}")

        art = load_task_artifacts(task_key)
        if art:
            st.info(f"📦 Artefacts disponibles sur disque pour `{task_key}` ({len(art.get('pipelines', {}))} modèles, {art.get('saved_at')}).")
            if st.button("📥 Charger ces Artefacts Officiels dans la Session (Alternative au Calcul Live)"):
                st.session_state["live_suite"] = {
                    "task_type": art.get("task_type", task_type),
                    "fitted_pipelines": art.get("pipelines", {}),
                    "metrics": art.get("metrics", {}),
                    "importances": art.get("importances", {}),
                    "cv_results": art.get("cv_results", {}),
                    "y_test_sample": art.get("y_test_sample"),
                    "baseline_median": art.get("meta", {}).get("baseline_median"),
                    "loaded_from_artifacts": True,
                }
                st.success("✅ Artefacts chargés !")

    render_validation_gate(
        step_num=6,
        next_page_label=PAGE_OPTIONS[7],
        ready="live_suite" in st.session_state and len(st.session_state["live_suite"].get("metrics", {})) > 0,
        missing_msg="Entraînez les modèles dans l'onglet « Entraînement & Paramétrage » (ou chargez les artefacts Colab).",
        summary_text=(
            f"{len(st.session_state['live_suite']['metrics'])} modèles entraînés et comparés pour `{cfg['title']}`."
            if "live_suite" in st.session_state
            else ""
        ),
    )
