"""Step 7: Chronological Validation, Permutation Importance, Real-Time Simulator, Limits & Exports."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline as SkPipeline

from src.config import FEATURE_SETS, PROJECT_META, RATECODE_LABELS, VENDOR_LABELS, get_zone_label
from src.evaluation import compute_regression_metrics
from src.feature_engineering import build_trip_features
from src.modeling import get_regression_models
from src.reporting import (
    export_excel_workbook,
    generate_markdown_report,
    markdown_to_html_document,
)
from src.ui.page_diaporama import _collect_slides_payload
from src.ui.styles import (
    PAGE_OPTIONS,
    render_colab_install_box,
    render_section,
    render_step_problem_and_defs,
    require_step_gate,
    validate_and_go_callback,
)
from src.visualizations import (
    plot_duration_by_hour_error,
    plot_feature_importance,
    plot_regression_diagnostics,
)
from src.reporting import build_html_diaporama_deck


def render_validation_reports_page(quality_audit: dict | None) -> None:
    render_section("🔮 Étape 7 : Validation Finale, Explicabilité, Simulateur & Exports")

    if not require_step_gate(6, "Étape 7 · Validation, Prédiction & Rapports"):
        return

    render_step_problem_and_defs(
        "Un bon score sur split aléatoire ne suffit pas : il faut vérifier la stabilité dans le temps, comprendre de quoi dépend la durée et reconnaître les limites du modèle.",
        section_key="regression_models",
        solution_text="Validation chronologique (J1–24 → J25–31), importance par permutation, simulateur relié aux clusters 24h et exports soutenance complets.",
        step_num=7,
    )

    task_key = st.session_state.get("task_key", "regression_duration_pretrip")
    cfg = FEATURE_SETS[task_key]
    unit = cfg.get("target_unit", "min")
    suite = st.session_state["live_suite"]
    pipelines = suite.get("fitted_pipelines", {})
    metrics = suite.get("metrics", {})
    X_train = st.session_state["X_train"]
    y_train = st.session_state["y_train"]
    X_test = st.session_state["X_test"]
    y_test = st.session_state["y_test"]
    prep = st.session_state["preprocessor"]

    t_val, t_sim, t_crit, t_exp = st.tabs(
        [
            "🔬 Validation & Permutation Importance",
            "🔮 Simulateur Temps Réel & Batch",
            "⚖️ Lecture Critique & Limites",
            "📄 Rapports, Excel & Notebook Colab",
        ]
    )

    with t_val:
        if not pipelines:
            st.warning("Aucun pipeline entraîné disponible.")
        else:
            best_default = (
                max(metrics.items(), key=lambda kv: kv[1].get("r2", -999))[0]
                if cfg["task_type"] == "regression"
                else max(metrics.items(), key=lambda kv: kv[1].get("f1_score", 0))[0]
            )
            sel_m = st.selectbox("Inspecter la validation pour le modèle :", list(pipelines.keys()), index=list(pipelines.keys()).index(best_default))
            sel_pipe = pipelines[sel_m]

            if cfg["task_type"] == "regression":
                preds_dict = suite.get("predictions", {})
                if sel_m in preds_dict:
                    y_pred_te = np.asarray(preds_dict[sel_m]["y_pred"])
                else:
                    y_pred_te = np.asarray(sel_pipe.predict(X_test))

                fig_pva, fig_res, fig_hist = plot_regression_diagnostics(np.asarray(y_test), y_pred_te, sel_m, unit=unit)
                c1, c2 = st.columns(2)
                with c1:
                    st.plotly_chart(fig_pva, width="stretch")
                with c2:
                    st.plotly_chart(fig_res, width="stretch")
                if "pickup_hour" in X_test.columns:
                    st.plotly_chart(
                        plot_duration_by_hour_error(X_test["pickup_hour"].to_numpy(), np.asarray(y_test), y_pred_te, sel_m),
                        width="stretch",
                    )

            c_btn1, c_btn2 = st.columns(2)
            with c_btn1:
                if st.button("🎯 Calculer Importance par Permutation (Sur X_test)", type="primary", width="stretch"):
                    with st.spinner("Calcul des baisses de score par permutation sur le jeu Test..."):
                        n_perm = min(2500, len(X_test))
                        scoring = "r2" if cfg["task_type"] == "regression" else "f1"
                        perm = permutation_importance(
                            sel_pipe,
                            X_test.iloc[:n_perm],
                            np.asarray(y_test)[:n_perm],
                            n_repeats=4,
                            scoring=scoring,
                            random_state=42,
                            n_jobs=1,
                        )
                        p_df = pd.DataFrame(
                            {
                                "Variable": [str(c) for c in X_test.columns],
                                "Importance": perm.importances_mean,
                                "EcartType": perm.importances_std,
                            }
                        ).sort_values("Importance", ascending=False).reset_index(drop=True)
                        st.session_state["ml_perm_df"] = p_df

            with c_btn2:
                if "pickup_day" in X_train.columns and st.button("📅 Exécuter Validation Chronologique (J1–24 vs J25–31)", width="stretch"):
                    with st.spinner("Entraînement sur jours 1–24 et test strict sur jours 25–31..."):
                        X_all = pd.concat([X_train, X_test], ignore_index=True)
                        y_all = pd.concat([y_train, y_test], ignore_index=True)
                        m_tr = X_all["pickup_day"] <= 24
                        m_te = X_all["pickup_day"] > 24
                        if m_tr.sum() >= 200 and m_te.sum() >= 50:
                            est_base = clone(sel_pipe.named_steps["model"]) if hasattr(sel_pipe, "named_steps") else clone(get_regression_models()["HistGradientBoosting"])
                            ch_pipe = SkPipeline([("prep", clone(prep)), ("model", est_base)])
                            ch_pipe.fit(X_all.loc[m_tr], np.asarray(y_all.loc[m_tr]))
                            yp_ch = ch_pipe.predict(X_all.loc[m_te])
                            if cfg["task_type"] == "regression":
                                cm = compute_regression_metrics(y_all.loc[m_te], yp_ch)
                                st.session_state["chrono_val_res"] = {
                                    "model": sel_m,
                                    "train_n": int(m_tr.sum()),
                                    "test_n": int(m_te.sum()),
                                    "mae": cm["mae"],
                                    "rmse": cm["rmse"],
                                    "r2": cm["r2"],
                                }
                        else:
                            st.warning("Nombre de lignes insuffisant sur Jours 25–31 dans cet échantillon.")

            if "ml_perm_df" in st.session_state:
                p_df = st.session_state["ml_perm_df"]
                st.plotly_chart(plot_feature_importance(p_df, f"Permutation Importance ({sel_m})"), width="stretch")
                st.caption("Interprétation : mesure la chute de score quand une variable est mélangée aléatoirement (exprime la dépendance prédictive, non une causalité).")

            if "chrono_val_res" in st.session_state:
                cvr = st.session_state["chrono_val_res"]
                st.success(
                    f"📅 **Validation Chronologique ({cvr['model']})** — Train J1–24 (`{cvr['train_n']:,}`) → Test J25–31 (`{cvr['test_n']:,}`) : "
                    f"MAE = **{cvr['mae']:.3f} {unit}** | RMSE = **{cvr['rmse']:.3f} {unit}** | R² = **{cvr['r2']:.4f}**"
                )

    with t_sim:
        if pipelines:
            sim_model = st.selectbox("🤖 Modèle déployé :", list(pipelines.keys()), key="sim_model_pick")
            pipe = pipelines[sim_model]
            is_pretrip = task_key in ("regression_duration_pretrip", "classification_long_trip")
            lookup_map = st.session_state.get("zone_lookup_map")
            cres = st.session_state.get("cluster_results")

            c1, c2, c3 = st.columns(3)
            with c1:
                pu_zone = int(st.number_input("Zone Départ (PULocationID)", 1, 265, 161))
                do_zone = int(st.number_input("Zone Arrivée (DOLocationID)", 1, 265, 132))
                passenger_count = st.slider("Passagers", 1, 6, 1)
            with c2:
                pickup_hour = st.slider("Heure de prise en charge", 0, 23, 18)
                pickup_dow = st.selectbox(
                    "Jour de semaine",
                    options=[0, 1, 2, 3, 4, 5, 6],
                    index=4,
                    format_func=lambda d: ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"][d],
                )
                pickup_day = st.slider("Jour du mois", 1, 31, 15)
            with c3:
                vendor_id = st.selectbox("Fournisseur (VendorID)", [1, 2], format_func=lambda v: f"{v} — {VENDOR_LABELS.get(v, v)}")
                ratecode = st.selectbox("Code Tarif (RatecodeID)", [1, 2, 3, 4, 5], format_func=lambda r: f"{r} — {RATECODE_LABELS.get(r, r)}")
                if not is_pretrip:
                    trip_distance = st.number_input("Distance (miles)", 0.2, 80.0, 5.0, 0.2)
                else:
                    trip_distance = 5.0
                    st.info("🧭 Mode Au Départ : distance exclue (zéro fuite).")

            if st.button("🔮 Prédire cette Course", type="primary", width="stretch"):
                dow_to_day = {0: 6, 1: 7, 2: 8, 3: 9, 4: 10, 5: 11, 6: 12}
                raw_row = pd.DataFrame(
                    [
                        {
                            "VendorID": vendor_id,
                            "tpep_pickup_datetime": datetime(2025, 1, min(28, dow_to_day[pickup_dow]), pickup_hour, 15),
                            "tpep_dropoff_datetime": datetime(2025, 1, min(28, dow_to_day[pickup_dow]), pickup_hour, 15),
                            "duration_min": 15.0,
                            "passenger_count": float(passenger_count),
                            "trip_distance": float(trip_distance),
                            "RatecodeID": float(ratecode),
                            "store_and_fwd_flag": "N",
                            "PULocationID": pu_zone,
                            "DOLocationID": do_zone,
                            "payment_type": 1,
                            "fare_amount": 18.0,
                        }
                    ]
                )
                feat = build_trip_features(raw_row)
                feat["pickup_day"] = pickup_day
                feat["pickup_dayofweek"] = pickup_dow
                feat["is_weekend"] = int(pickup_dow >= 5)
                zone_t_cols = cfg.get("zone_target_features", [])
                req_cols = [
                    c
                    for c in dict.fromkeys(cfg["numeric_features"] + cfg["zone_features"] + zone_t_cols + cfg["categorical_features"])
                    if c in X_train.columns
                ]
                X_in = feat[req_cols]

                if cfg["task_type"] == "classification":
                    pred_c = int(pipe.predict(X_in)[0])
                    prob_c = float(pipe.predict_proba(X_in)[0, 1]) if hasattr(pipe, "predict_proba") else 0.0
                    st.success(f"**Résultat :** {'✅ ' + cfg['positive_label'] if pred_c == 1 else cfg['negative_label']} (Probabilité : {prob_c:.1%})")
                else:
                    pred_val = max(0.5, float(pipe.predict(X_in)[0]))
                    st.success(f"⏱️ **Prédiction ({sim_model}) : {pred_val:.1f} {unit}**")

                # Link departure zone to Step 5 clustering
                zone_msg = f"Trajet : {get_zone_label(pu_zone, lookup_map)} → {get_zone_label(do_zone, lookup_map)}"
                if cres is not None:
                    plab = cres["profiles_labeled"]
                    hit = plab[plab["PULocationID"] == pu_zone]
                    if not hit.empty:
                        cid = int(hit.iloc[0]["Cluster"])
                        cname = "Bruit (-1)" if cid == -1 else f"Cluster {cid}"
                        zone_msg += f" | Profil horaire départ (Étape 5) : **{cname}**"
                st.caption(zone_msg)

    with t_crit:
        c_ok, c_lim = st.columns(2)
        with c_ok:
            st.markdown("#### ✅ Ce que les données permettent d'établir")
            st.markdown(
                "- **Deux+ profils horaires distincts** émergent sur New York (rythme matinal pendulaire vs activité soirée / aéroports).\n"
                "- **Les variables Origine, Destination et Paire OD** ainsi que l'heure portent la majeure partie du pouvoir prédictif sur la durée.\n"
                "- **Les modèles non linéaires (HistGradientBoosting / Random Forest)** réduisent nettement la MAE face à la Baseline Médiane et aux modèles linéaires.\n"
                "- **L'échantillonnage stratifié (heure × jour)** conserve fidèlement les rythmes temporels (faible MAD)."
            )
        with c_lim:
            st.markdown("#### ⚠️ Limites Méthodologiques & Précautions")
            st.markdown(
                "- **Horizon temporel limité :** un seul mois ne prouve pas à lui seul la généralisation saisonnière.\n"
                "- **Variables absentes :** pas de météo, travaux, accidents ni trafic routier en temps réel.\n"
                "- **Corrélation ≠ Causalité :** l'importance par permutation mesure une utilité prédictive, pas un effet causal isolé.\n"
                "- **Zones rares & prédiction au départ :** sans distance connue, une incertitude résiduelle (~4–5 min MAE) demeure normale."
            )

    with t_exp:
        st.markdown("#### 📄 Téléchargements Complets (Soutenance & Notebook)")
        qa = st.session_state.get("quality_audit") or quality_audit
        cres = st.session_state.get("cluster_results")
        samp_comp = st.session_state.get("sampling_comparison")
        md_txt = generate_markdown_report(
            quality_audit=qa,
            task_title=cfg["title"],
            metrics_dict=metrics,
            task_type=cfg["task_type"],
            target_unit=unit,
            sampling_comp=samp_comp,
            cluster_results=cres,
        )
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.download_button("📝 Rapport Markdown", data=md_txt, file_name="rapport_equipe10_nyc_taxi.md", mime="text/markdown", width="stretch")
        with c2:
            st.download_button("🌐 Rapport HTML", data=markdown_to_html_document(md_txt), file_name="rapport_equipe10_nyc_taxi.html", mime="text/html", width="stretch")
        with c3:
            metrics_df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "Modèle"})
            drop_nested = [c for c in ["roc_curve", "pr_curve", "threshold_sweep", "confusion_matrix"] if c in metrics_df.columns]
            clust_df = pd.DataFrame(cres["cluster_summary"]) if cres else None
            q_df = pd.DataFrame(st.session_state.get("cleaning_audit_log", []))
            xlsx_b = export_excel_workbook(metrics_df.drop(columns=drop_nested), balancing_df=clust_df, quality_df=q_df, sample_df=st.session_state.get("df_sample"))
            st.download_button("📊 Classeur Excel (.xlsx)", data=xlsx_b, file_name="resultats_equipe10_nyc_taxi.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
        with c4:
            slides = _collect_slides_payload(qa)
            st.download_button("🎬 Diaporama HTML", data=build_html_diaporama_deck(slides), file_name="diaporama_equipe10_nyc_taxi.html", mime="text/html", width="stretch")

        render_colab_install_box(expanded=True)

    st.markdown("---")
    c_fin1, c_fin2 = st.columns([2, 1])
    with c_fin1:
        st.success(f"🎓 **Projet {PROJECT_META['equipe']} complet** — Toutes les étapes (Collecte → Validation) sont opérationnelles pour votre soutenance.")
    with c_fin2:
        st.button(
            "✅ Valider Étape 7 & Ouvrir Diaporama →",
            type="primary",
            width="stretch",
            key="gate_btn_7",
            on_click=validate_and_go_callback,
            args=(7, PAGE_OPTIONS[1]),
        )
