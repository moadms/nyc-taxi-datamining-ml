"""Step 1: Data Collection (User Upload / Local File), Variable Roles & 6-Dimension Problem Audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.clustering import parse_zone_lookup_csv
from src.config import ARTIFACTS_DIR, UPLOADS_DIR
from src.data_engineering import run_full_quality_audit
from src.ui.styles import (
    PAGE_OPTIONS,
    invalidate_from_step,
    render_colab_install_box,
    render_section,
    render_step_problem_and_defs,
    render_validation_gate,
)
from src.visualizations import plot_missing_values, plot_quality_dimensions


def _save_uploaded_dataset(uploaded_file) -> Path:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    raw_bytes = uploaded_file.getvalue()
    digest = hashlib.md5(raw_bytes[:65536]).hexdigest()[:8]
    safe_name = Path(uploaded_file.name).name.replace(" ", "_")
    dest = UPLOADS_DIR / f"{digest}_{safe_name}"
    if not dest.exists():
        dest.write_bytes(raw_bytes)
    return dest


def render_quality_audit_page(default_parquet_path: Path | None, default_audit: dict | None) -> None:
    render_section("📥 Étape 1 : Collecte, Upload des Données & Audit des Problèmes")

    render_step_problem_and_defs(
        "Les données brutes contiennent souvent des millions de lignes avec doublons, valeurs manquantes (MNAR) et anomalies de saisie. "
        "Avant de choisir comment nettoyer, nous devons mesurer précisément chaque défaut.",
        section_key="quality",
    )

    c_up1, c_up2 = st.columns([1.4, 1])
    with c_up1:
        up_data = st.file_uploader(
            "📤 Importer votre jeu de données (.parquet ou .csv — jusqu'à 500 Mo)",
            type=["parquet", "csv"],
            key="uploader_main_dataset",
        )
        if up_data is not None:
            saved_path = _save_uploaded_dataset(up_data)
            if st.session_state.get("active_data_path") != str(saved_path):
                invalidate_from_step(1)
                st.session_state["active_data_path"] = str(saved_path)
                with st.spinner(f"Audit Polars complet de `{up_data.name}` en cours..."):
                    fresh = run_full_quality_audit(saved_path)
                    st.session_state["quality_audit"] = fresh
                    st.success(f"✅ Fichier uploadé et audité : `{up_data.name}` ({fresh['n_rows']:,} lignes)")

    with c_up2:
        up_lookup = st.file_uploader(
            "🗺️ Lookup Zones TLC (.csv, optionnel pour noms des quartiers)",
            type=["csv"],
            key="uploader_zone_lookup",
        )
        if up_lookup is not None:
            lmap = parse_zone_lookup_csv(up_lookup.getvalue())
            if lmap:
                st.session_state["zone_lookup_map"] = lmap
                st.success(f"✅ {len(lmap)} zones NYC mappées.")

        if default_parquet_path is not None:
            if st.button(f"📂 Charger & Auditer le fichier local ({default_parquet_path.name})", width="stretch"):
                invalidate_from_step(1)
                st.session_state["active_data_path"] = str(default_parquet_path)
                with st.spinner("Scan colonnaire Polars complet en cours..."):
                    if (
                        default_audit
                        and default_audit.get("n_rows")
                        and default_audit.get("variable_roles")
                    ):
                        st.session_state["quality_audit"] = default_audit
                    else:
                        fresh = run_full_quality_audit(default_parquet_path)
                        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
                        with open(ARTIFACTS_DIR / "data_quality_audit.json", "w", encoding="utf-8") as f:
                            json.dump(fresh, f, indent=2, ensure_ascii=False)
                        st.session_state["quality_audit"] = fresh
                st.rerun()

    render_colab_install_box(expanded=False)

    audit = st.session_state.get("quality_audit")
    active_path = st.session_state.get("active_data_path")

    if not audit or not active_path:
        st.info(
            "👆 **Commencez ici :** Glissez votre fichier `.parquet` / `.csv` ci-dessus "
            "(ou cliquez sur **Charger & Auditer le fichier local**) pour inspecter les problèmes et débloquer l'Étape 2."
        )
        render_validation_gate(
            step_num=1,
            next_page_label=PAGE_OPTIONS[3],
            ready=False,
            missing_msg="Importez ou chargez un jeu de données et lancez son audit.",
        )
        return

    # KPI bar on user's dataset
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Fichier Actif", str(audit.get("file_name", Path(active_path).name))[:22])
    m2.metric("Trajets Bruts", f"{audit['n_rows']:,}")
    m3.metric("Doublons Exacts", f"{audit['n_duplicates']:,}")
    m4.metric("Zones Départ", f"{audit.get('n_zones_pu', 0)}")
    m5.metric("Mois Dominant", audit.get("dominant_month", "-"))

    t_prev, t_dim, t_miss, t_anom = st.tabs(
        ["👀 Aperçu & Rôles Variables", "📐 6 Dimensions & Contrat", "🕳️ Valeurs Manquantes & MNAR", "🚨 Problèmes Détectés"]
    )

    with t_prev:
        if audit.get("preview_rows"):
            st.markdown("#### Aperçu des 12 premières courses brutes")
            st.dataframe(pd.DataFrame(audit["preview_rows"]), width="stretch", hide_index=True)
        if audit.get("variable_roles"):
            st.markdown("#### Types et Rôles des Variables (Chapitre 02)")
            st.dataframe(pd.DataFrame(audit["variable_roles"]), width="stretch", hide_index=True)

    with t_dim:
        c_l, c_r = st.columns([1.15, 1])
        with c_l:
            st.plotly_chart(plot_quality_dimensions(audit["quality_dimensions"]), width="stretch")
        with c_r:
            contract = audit.get("contract", {})
            if contract.get("contract_valid"):
                st.success(f"✅ Contrat schéma conforme ({contract.get('n_found')}/{contract.get('n_expected')} colonnes).")
            else:
                st.warning(f"⚠️ Écart partiel par rapport au schéma complet : manquantes = {contract.get('missing_columns', [])}")
            st.dataframe(pd.DataFrame(contract.get("type_checks", [])), width="stretch", hide_index=True, height=300)

    with t_miss:
        st.plotly_chart(plot_missing_values(audit["missing_pct"]), width="stretch")
        mnar_n = audit["anomalies"].get("flex_fare_mnar_rows", 0)
        if mnar_n > 0:
            st.info(
                f"🔍 **Problème MNAR détecté :** **{mnar_n:,}** courses ({mnar_n/max(audit['n_rows'],1)*100:.2f}%) "
                "correspondent à `payment_type == 0` (Flex Fare) où 5 colonnes sont nulles simultanément. "
                "Elles seront gérées par indicateur + imputation sur Train uniquement (pas de suppression aveugle)."
            )
        miss_df = pd.DataFrame(
            {
                "Colonne": list(audit["missing_counts"].keys()),
                "Manquants": list(audit["missing_counts"].values()),
                "%": list(audit["missing_pct"].values()),
            }
        )
        st.dataframe(miss_df, width="stretch", hide_index=True)

    with t_anom:
        anom = audit["anomalies"]
        anom_table = pd.DataFrame(
            [
                {"Problème Détecté": "Doublons exacts", "Occurrences": audit["n_duplicates"], "Traitement proposé (Étape 2)": "Supprimer doublons"},
                {"Problème Détecté": f"Pickup hors mois dominant ({audit.get('dominant_month', '-')})", "Occurrences": anom["out_of_month_pickup"], "Traitement proposé (Étape 2)": "Filtrer période"},
                {"Problème Détecté": "Durée négative ou nulle (≤ 0 min)", "Occurrences": anom["non_positive_duration"], "Traitement proposé (Étape 2)": "Filtrer durée > min"},
                {"Problème Détecté": "Durée extrême (> 180 min)", "Occurrences": anom["extreme_duration_gt180"], "Traitement proposé (Étape 2)": "Filtrer durée ≤ max"},
                {"Problème Détecté": "Distance ≤ 0 mile", "Occurrences": anom["non_positive_distance"], "Traitement proposé (Étape 2)": "Filtrer distance > 0"},
                {"Problème Détecté": "Distance extrême (> 100 miles)", "Occurrences": anom["extreme_distance_gt100"], "Traitement proposé (Étape 2)": "Filtrer distance ≤ max"},
                {"Problème Détecté": "Vitesse irréaliste (> 80 mph)", "Occurrences": anom.get("extreme_speed_gt80", 0), "Traitement proposé (Étape 2)": "Filtrer vitesse cohérente"},
                {"Problème Détecté": "Tarif fare_amount ≤ 0 $", "Occurrences": anom["non_positive_fare"], "Traitement proposé (Étape 2)": "Filtrer tarifs cohérents"},
                {"Problème Détecté": "RatecodeID == 99 (sentinelle)", "Occurrences": anom["ratecode_99"], "Traitement proposé (Étape 2)": "Convertir 99 → NaN"},
                {"Problème Détecté": "passenger_count == 0", "Occurrences": anom["zero_passengers"], "Traitement proposé (Étape 2)": "Convertir 0 → NaN"},
            ]
        )
        st.dataframe(anom_table, width="stretch", hide_index=True)

    render_validation_gate(
        step_num=1,
        next_page_label=PAGE_OPTIONS[3],
        ready=True,
        missing_msg="",
        summary_text=f"Dataset `{audit.get('file_name', 'Parquet')}` ({audit['n_rows']:,} courses) audité.",
    )
