"""Step 2: Parameterized Problem Inspection & Deterministic Cleaning Rules (Before Split)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_engineering import load_clean_polars
from src.ui.styles import (
    PAGE_OPTIONS,
    invalidate_from_step,
    render_section,
    render_step_problem_and_defs,
    render_validation_gate,
    require_step_gate,
)
from src.visualizations import plot_audit_funnel


def render_cleaning_page() -> None:
    render_section("🧼 Étape 2 : Diagnostic des Problèmes & Nettoyage Paramétrable (Ch. 02)")

    if not require_step_gate(1, "Étape 2 · Problèmes & Nettoyage"):
        return

    render_step_problem_and_defs(
        "Les erreurs de capteurs (durées négatives, distances nulles, vitesses > 100 mph), doublons et codes sentinelles faussent la moyenne et les modèles. "
        "Choisissez vos règles fixes ci-dessous (aucune moyenne/médiane n'est encore calculée ici : zéro fuite !).",
        section_key="cleaning",
    )

    audit = st.session_state["quality_audit"]
    data_path = st.session_state["active_data_path"]
    anom = audit["anomalies"]

    st.markdown(
        f"**Rappel des anomalies détectées :** `{audit['n_duplicates']:,}` doublons | "
        f"`{anom['non_positive_duration']:,}` durées ≤ 0 min | `{anom['non_positive_distance']:,}` distances ≤ 0 | "
        f"`{anom.get('extreme_speed_gt80', 0):,}` vitesses > 80 mph | `{anom['ratecode_99'] + anom['zero_passengers']:,}` sentinelles."
    )

    with st.container(border=True):
        st.markdown("#### 🎛️ Paramétrer vos Règles de Nettoyage Déterministes")
        c1, c2, c3 = st.columns(3)
        with c1:
            drop_dups = st.checkbox("Supprimer doublons exacts", value=True, help="Retire les lignes strictement identiques.")
            filter_month = st.checkbox(
                f"Garder uniquement mois dominant ({audit.get('dominant_month', '-')})",
                value=True,
                help="Évite les trajets résiduels d'autres mois.",
            )
            enforce_fin = st.checkbox("Filtrer tarifs cohérents (fare ∈ ]0, 500])", value=True)
            conv_sent = st.checkbox("Sentinelles (Ratecode=99, pass=0) → NaN", value=True, help="Ne supprime pas la ligne ; impute plus tard sur Train.")
        with c2:
            dur_range = st.slider(
                "Durée plausible (minutes) :]min, max]",
                min_value=0.0,
                max_value=240.0,
                value=(1.0, 180.0),
                step=1.0,
            )
            dist_range = st.slider(
                "Distance plausible (miles) :]min, max]",
                min_value=0.0,
                max_value=150.0,
                value=(0.0, 100.0),
                step=1.0,
            )
        with c3:
            spd_range = st.slider(
                "Vitesse moyenne réaliste (mph) :",
                min_value=0.0,
                max_value=120.0,
                value=(0.5, 80.0),
                step=0.5,
            )
            st.caption("La vitesse (`distance / durée`) élimine les trajets stationnaires ou erreurs GPS.")

    chosen_params = {
        "drop_duplicates": drop_dups,
        "filter_dominant_month": filter_month,
        "min_duration": float(dur_range[0]),
        "max_duration": float(dur_range[1]),
        "min_distance": float(dist_range[0]),
        "max_distance": float(dist_range[1]),
        "min_speed": float(spd_range[0]),
        "max_speed": float(spd_range[1]),
        "enforce_financial_rules": enforce_fin,
        "convert_sentinels": conv_sent,
    }

    if st.session_state.get("clean_params") and st.session_state["clean_params"] != chosen_params:
        invalidate_from_step(2)
        st.info("ℹ️ Paramètres modifiés : cliquez ci-dessous pour recalculer et re-valider le nettoyage.")

    if st.button("🧹 Appliquer & Inspecter l'Entonnoir de Nettoyage (Polars)", type="primary", width="stretch"):
        with st.spinner("Application des règles fixes via Polars sur l'ensemble du dataset..."):
            df_pl, audit_log = load_clean_polars(data_path, filter_credit_card=False, **chosen_params)
            n_clean = df_pl.height
            n_raw = audit["n_rows"]
            del df_pl

            invalidate_from_step(2)
            st.session_state["clean_params"] = chosen_params
            st.session_state["cleaning_audit_log"] = audit_log
            st.session_state["clean_stats"] = {
                "n_raw": n_raw,
                "n_clean": n_clean,
                "n_removed": n_raw - n_clean,
                "pct_kept": round(n_clean / max(n_raw, 1) * 100, 2),
            }
            st.success(f"✅ Nettoyage simulé : **{n_clean:,}** / {n_raw:,} trajets conservés ({st.session_state['clean_stats']['pct_kept']}%).")

    clean_stats = st.session_state.get("clean_stats")
    cleaning_log = st.session_state.get("cleaning_audit_log")

    if clean_stats and cleaning_log:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Brut", f"{clean_stats['n_raw']:,}")
        k2.metric("Nettoyé Conservé", f"{clean_stats['n_clean']:,}")
        k3.metric("Anomalies Écartées", f"{clean_stats['n_removed']:,}")
        k4.metric("Taux Conservation", f"{clean_stats['pct_kept']} %")

        st.plotly_chart(plot_audit_funnel(cleaning_log), width="stretch")
        st.dataframe(pd.DataFrame(cleaning_log), width="stretch", hide_index=True)

    render_validation_gate(
        step_num=2,
        next_page_label=PAGE_OPTIONS[4],
        ready=bool(clean_stats),
        missing_msg="Cliquez sur « Appliquer & Inspecter l'Entonnoir de Nettoyage » pour mesurer l'impact.",
        summary_text=f"{clean_stats['n_clean']:,} courses propres ({clean_stats['pct_kept']}%) prêtes pour l'échantillonnage." if clean_stats else "",
    )
