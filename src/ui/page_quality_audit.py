"""Step 1: Data Engineering Schema Contract, 6-Dimension Quality Audit & Deterministic Lineage."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import ARTIFACTS_DIR
from src.data_engineering import load_clean_polars, run_full_quality_audit
from src.ui.styles import render_section
from src.visualizations import plot_audit_funnel, plot_missing_values, plot_quality_dimensions


def render_quality_audit_page(parquet_path: Path | None, quality_audit: dict | None) -> None:
    render_section("📥 Étape 1 : Ingestion, Contrat de Schéma & Audit Qualité (3.47M Lignes)")

    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.info(
            "Le moteur **Polars / PyArrow** scanne l'intégralité du fichier Parquet (`3,475,226` trajets) "
            "pour diagnostiquer les **6 dimensions de qualité** (Exactitude, Complétude, Cohérence, Unicité, Validité, Actualité) "
            "et vérifier le **Contrat de Schéma** avant toute transformation."
        )
    with col_b:
        if parquet_path and st.button("🔄 Relancer Audit Polars Complet", width="stretch", type="primary"):
            with st.spinner("Scan colonnaire des 3.47M trajets en cours..."):
                fresh_audit = run_full_quality_audit(parquet_path)
                _, log_all = load_clean_polars(parquet_path, filter_credit_card=False)
                fresh_audit["cleaning_audit_log"] = log_all
                ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
                with open(ARTIFACTS_DIR / "data_quality_audit.json", "w", encoding="utf-8") as f:
                    json.dump(fresh_audit, f, indent=2, ensure_ascii=False)
                st.session_state["quality_audit"] = fresh_audit
                quality_audit = fresh_audit
                st.success("✅ Audit complet actualisé !")

    if not quality_audit:
        st.warning("Aucun audit disponible. Placez le fichier Parquet et cliquez sur **Relancer Audit Polars Complet**.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Trajets Bruts", f"{quality_audit['n_rows']:,}")
    m2.metric("Doublons Exacts", f"{quality_audit['n_duplicates']:,}")
    m3.metric("Période Pickup Min", quality_audit["pickup_min"][:10])
    m4.metric("Période Pickup Max", quality_audit["pickup_max"][:10])

    tab1, tab2, tab3 = st.tabs(
        ["📐 Contrat & 6 Dimensions Qualité", "🕳️ Valeurs Manquantes & MNAR", "🚨 Anomalies & Lineage Nettoyage"]
    )

    with tab1:
        c_left, c_right = st.columns([1.2, 1])
        with c_left:
            st.plotly_chart(
                plot_quality_dimensions(quality_audit["quality_dimensions"]),
                width="stretch",
            )
        with c_right:
            contract = quality_audit.get("contract", {})
            st.markdown("#### 📜 Validation du Contrat de Schéma")
            if contract.get("contract_valid"):
                st.success(
                    f"✅ Contrat valide : {contract.get('n_found')}/{contract.get('n_expected')} colonnes conformes."
                )
            else:
                st.error("❌ Écart détecté par rapport au schéma attendu.")
            checks_df = pd.DataFrame(contract.get("type_checks", []))
            st.dataframe(checks_df, width="stretch", hide_index=True, height=300)

    with tab2:
        st.plotly_chart(plot_missing_values(quality_audit["missing_pct"]), width="stretch")
        anom = quality_audit["anomalies"]
        st.success(
            f"🔍 **Découverte Structurelle (MNAR / MAR)** : Exactement **{anom['flex_fare_mnar_rows']:,}** lignes "
            f"(15.54%) ont simultanément les 5 colonnes nulles (`passenger_count`, `RatecodeID`, `store_and_fwd_flag`, "
            f"`congestion_surcharge`, `Airport_fee`), et **100% d'entre elles correspondent à `payment_type == 0` (Flex Fare / E-Hail)**.\n\n"
            f"👉 Plutôt que de supprimer aveuglément ces 540k courses, notre pipeline crée l'indicateur `is_flex_fare_missing` "
            f"et ajuste l'imputation **uniquement sur X_train** !"
        )
        miss_df = pd.DataFrame(
            {
                "Colonne": list(quality_audit["missing_counts"].keys()),
                "Manquants": list(quality_audit["missing_counts"].values()),
                "%": list(quality_audit["missing_pct"].values()),
                "Type Polars": [quality_audit["dtypes"][c] for c in quality_audit["missing_counts"].keys()],
            }
        )
        st.dataframe(miss_df, width="stretch", hide_index=True)

    with tab3:
        anom = quality_audit["anomalies"]
        anom_table = pd.DataFrame(
            [
                {"Règle Métier / Anomalie": "Pickup hors Janvier 2025", "Nombre de trajets": anom["out_of_month_pickup"], "Action Déterministe": "Filtrer hors période"},
                {"Règle Métier / Anomalie": "Durée ≤ 0 min (dropoff ≤ pickup)", "Nombre de trajets": anom["non_positive_duration"], "Action Déterministe": "Supprimer (erreur horodatage)"},
                {"Règle Métier / Anomalie": "Durée > 180 min (> 3h)", "Nombre de trajets": anom["extreme_duration_gt180"], "Action Déterministe": "Supprimer (course aberrante)"},
                {"Règle Métier / Anomalie": "Distance ≤ 0 mile", "Nombre de trajets": anom["non_positive_distance"], "Action Déterministe": "Supprimer"},
                {"Règle Métier / Anomalie": "Distance > 100 miles (jusqu'à 276k mi!)", "Nombre de trajets": anom["extreme_distance_gt100"], "Action Déterministe": "Supprimer (erreur GPS/compteur)"},
                {"Règle Métier / Anomalie": "Tarif fare_amount ≤ 0 $ (remboursements/erreurs)", "Nombre de trajets": anom["non_positive_fare"], "Action Déterministe": "Supprimer du périmètre nominal"},
                {"Règle Métier / Anomalie": "Tarif fare_amount > 500 $ (jusqu'à 863k $!)", "Nombre de trajets": anom["extreme_fare_gt500"], "Action Déterministe": "Supprimer"},
                {"Règle Métier / Anomalie": "Pourboire négatif (tip_amount < 0)", "Nombre de trajets": anom["negative_tip"], "Action Déterministe": "Supprimer"},
                {"Règle Métier / Anomalie": "RatecodeID == 99 (code sentinelle invalide)", "Nombre de trajets": anom["ratecode_99"], "Action Déterministe": "Convertir 99 → NaN (imputé sur Train)"},
                {"Règle Métier / Anomalie": "passenger_count == 0", "Nombre de trajets": anom["zero_passengers"], "Action Déterministe": "Convertir 0 → NaN (imputé sur Train)"},
            ]
        )
        st.dataframe(anom_table, width="stretch", hide_index=True)

        if "cleaning_audit_log" in quality_audit:
            st.plotly_chart(plot_audit_funnel(quality_audit["cleaning_audit_log"]), width="stretch")
            st.dataframe(pd.DataFrame(quality_audit["cleaning_audit_log"]), width="stretch", hide_index=True)
