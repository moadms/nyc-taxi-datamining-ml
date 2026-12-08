"""Step 7: Real-Time Single Trip Prediction & Batch Scoring with Loaded Production Pipelines."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import FEATURE_SETS
from src.feature_engineering import build_trip_features
from src.reporting import load_task_artifacts
from src.ui.styles import render_section


def render_prediction_page() -> None:
    render_section("🔮 Étape 7 : Prédiction en Temps Réel & Scoring Batch")

    task_key = st.selectbox(
        "🎯 Choisir le pipeline prédictif à utiliser :",
        options=list(FEATURE_SETS.keys()),
        index=list(FEATURE_SETS.keys()).index(st.session_state.get("task_key", "classification_high_tip")),
        format_func=lambda k: FEATURE_SETS[k]["title"],
        key="pred_task_select",
    )
    cfg = FEATURE_SETS[task_key]

    art = load_task_artifacts(task_key)
    pipelines = art.get("pipelines", {}) if art else {}
    if not pipelines and "live_suite" in st.session_state and st.session_state.get("task_key") == task_key:
        pipelines = st.session_state["live_suite"].get("fitted_pipelines", {})

    if not pipelines:
        st.error("❌ Aucun pipeline `.joblib` entraîné disponible pour cette tâche. Lancez Colab ou l'Étape 6.")
        return

    model_name = st.selectbox("🤖 Modèle déployé :", list(pipelines.keys()))
    pipe = pipelines[model_name]

    tab_single, tab_batch = st.tabs(["🚕 Simulateur d'une Course", "📂 Scoring Batch (CSV / Parquet)"])

    with tab_single:
        is_pretrip_dur = task_key == "regression_duration_pretrip"
        is_posttrip_dur = task_key == "regression_duration_posttrip"
        is_fare_reg = task_key == "regression_fare"

        c1, c2, c3 = st.columns(3)
        with c1:
            if not is_pretrip_dur:
                trip_distance = st.number_input("Distance (miles)", min_value=0.1, max_value=80.0, value=4.5, step=0.2)
            else:
                trip_distance = 1.0
                st.info("🧭 Mode **Au Départ** : distance réelle exclue (zéro fuite).")
            if not (is_pretrip_dur or is_posttrip_dur):
                duration_min = st.number_input("Durée estimée (min)", min_value=1.5, max_value=180.0, value=18.0, step=1.0)
            else:
                duration_min = 10.0
            passenger_count = st.slider("Passagers", 1, 6, 1)
            vendor_id = st.selectbox("Fournisseur (VendorID)", [1, 2, 6, 7], index=1)
        with c2:
            pu_zone = st.number_input("Zone Départ (PULocationID)", min_value=1, max_value=265, value=161)
            do_zone = st.number_input("Zone Arrivée (DOLocationID)", min_value=1, max_value=265, value=132)
            ratecode = st.selectbox("Code Tarif (RatecodeID)", [1, 2, 3, 4, 5], index=0)
            store_fwd = st.selectbox("Store & Forward", ["N", "Y"], index=0)
        with c3:
            pickup_hour = st.slider("Heure de prise en charge", 0, 23, 18)
            pickup_dow = st.selectbox(
                "Jour de la semaine",
                options=list(range(7)),
                format_func=lambda d: ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"][d],
                index=4,
            )
            pickup_day = st.slider("Jour du mois (Janvier 2025)", 1, 31, 15)
            tolls_amount = st.number_input("Péages (tolls_amount $)", min_value=0.0, max_value=50.0, value=0.0, step=0.5) if cfg["task_type"] == "classification" else 0.0
            airport_fee = st.selectbox("Frais Aéroport ($)", [0.0, 1.75], index=0) if cfg["task_type"] == "classification" else 0.0

        if cfg["task_type"] == "classification":
            c4, c5, c6, c7 = st.columns(4)
            with c4:
                extra = st.number_input("Supplément extra ($)", 0.0, 15.0, 2.5, 0.5)
            with c5:
                congestion = st.selectbox("Congestion Surcharge ($)", [0.0, 2.5], index=1)
            with c6:
                cbd_fee = st.selectbox("CBD Congestion Fee 2025 ($)", [0.0, 0.75], index=1)
            with c7:
                fare_input = (
                    st.number_input("Montant compteur (fare_amount $)", 2.5, 400.0, 18.0, 1.0)
                    if task_key == "classification_zero_tip"
                    else 18.0
                )
        else:
            extra, congestion, cbd_fee, fare_input = 0.0, 2.5, 0.75, 18.0

        if st.button("🔮 Exécuter la Prédiction via le Pipeline", type="primary", width="stretch"):
            raw_row = pd.DataFrame(
                [
                    {
                        "VendorID": vendor_id,
                        "tpep_pickup_datetime": datetime(2025, 1, pickup_day, pickup_hour, 15),
                        "tpep_dropoff_datetime": datetime(2025, 1, pickup_day, pickup_hour, 15),
                        "duration_min": duration_min,
                        "passenger_count": float(passenger_count),
                        "trip_distance": float(trip_distance),
                        "RatecodeID": float(ratecode),
                        "store_and_fwd_flag": store_fwd,
                        "PULocationID": int(pu_zone),
                        "DOLocationID": int(do_zone),
                        "payment_type": 1,
                        "fare_amount": float(fare_input),
                        "extra": float(extra),
                        "tolls_amount": float(tolls_amount),
                        "congestion_surcharge": float(congestion),
                        "Airport_fee": float(airport_fee),
                        "cbd_congestion_fee": float(cbd_fee),
                    }
                ]
            )
            featured = build_trip_features(raw_row)
            zone_t_cols = cfg.get("zone_target_features", [])
            req_cols = list(dict.fromkeys(cfg["numeric_features"] + cfg["zone_features"] + zone_t_cols + cfg["categorical_features"]))
            X_in = featured[req_cols]

            if cfg["task_type"] == "classification":
                pred = int(pipe.predict(X_in)[0])
                prob = float(pipe.predict_proba(X_in)[0, 1]) if hasattr(pipe, "predict_proba") else float(pred)

                col_r1, col_r2 = st.columns([1, 1.3])
                with col_r1:
                    if pred == 1:
                        st.success(f"### 🎯 Prédiction : **{cfg['positive_label']}**")
                    else:
                        st.info(f"### ✅ Prédiction : **{cfg['negative_label']}**")
                    st.metric("Probabilité Classe Positive", f"{prob:.1%}")
                    st.metric("Vitesse calculée", f"{featured['speed_mph'].iloc[0]:.1f} mph")
                with col_r2:
                    fig_g = go.Figure(
                        go.Indicator(
                            mode="gauge+number",
                            value=prob * 100,
                            title={"text": f"Score Probabiliste ({model_name})"},
                            gauge={
                                "axis": {"range": [0, 100]},
                                "bar": {"color": "#1B5E20"},
                                "steps": [
                                    {"range": [0, 35], "color": "#E8F5E9"},
                                    {"range": [35, 70], "color": "#FFF8E1"},
                                    {"range": [70, 100], "color": "#FFEBEE"},
                                ],
                            },
                        )
                    )
                    fig_g.update_layout(height=260, margin=dict(t=40, b=10, l=20, r=20))
                    st.plotly_chart(fig_g, width="stretch")
            elif is_fare_reg:
                pred_fare = float(pipe.predict(X_in)[0])
                st.success(f"### 💵 Tarif Estimé (`fare_amount`) : **${pred_fare:.2f}**")
                st.caption(
                    f"Vitesse moyenne : {featured['speed_mph'].iloc[0]:.1f} mph | "
                    f"Zone Aéroport : {'Oui' if featured['is_airport_zone'].iloc[0] else 'Non'}"
                )
            else:
                pred_dur = float(pipe.predict(X_in)[0])
                st.success(f"### ⏱️ Durée Estimée du Trajet : **{pred_dur:.1f} minutes**")
                st.caption(
                    f"Trajet Zone `{pu_zone}` → `{do_zone}` | "
                    f"Heure : {pickup_hour:02d}h | "
                    f"Zone Aéroport : {'Oui' if featured['is_airport_zone'].iloc[0] else 'Non'}"
                )

    with tab_batch:
        st.markdown("Importez un fichier **CSV** ou **Parquet** avec les colonnes brutes NYC Taxi pour scorer tout un lot en un clic.")
        up_file = st.file_uploader("Fichier CSV ou Parquet", type=["csv", "parquet"])
        if up_file is not None:
            df_batch = pd.read_parquet(up_file) if up_file.name.endswith(".parquet") else pd.read_csv(up_file)
            feat_b = build_trip_features(df_batch)
            zone_t_cols = cfg.get("zone_target_features", [])
            req_cols = list(dict.fromkeys(cfg["numeric_features"] + cfg["zone_features"] + zone_t_cols + cfg["categorical_features"]))
            missing = [c for c in req_cols if c not in feat_b.columns]
            if missing:
                st.error(f"Colonnes manquantes après feature engineering : {missing}")
            else:
                preds = pipe.predict(feat_b[req_cols])
                df_batch["prediction"] = preds
                if cfg["task_type"] == "classification" and hasattr(pipe, "predict_proba"):
                    df_batch["probability"] = pipe.predict_proba(feat_b[req_cols])[:, 1].round(4)
                st.dataframe(df_batch.head(50), width="stretch")
                st.download_button(
                    "💾 Télécharger les Prédictions (CSV)",
                    data=df_batch.to_csv(index=False).encode("utf-8"),
                    file_name=f"predictions_{task_key}.csv",
                    mime="text/csv",
                )
