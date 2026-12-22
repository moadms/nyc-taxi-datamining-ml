"""Step 2: Parameterized Cleaning Rules, % Missing-Value Thresholds & Mean/Median Diagnostics (Ch. 02)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_engineering import (
    PROTECTED_CORE_COLUMNS,
    compute_variable_analysis_table,
    load_clean_polars,
)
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
    render_section("2️⃣ Étape 2 : Nettoyage & Seuils sur Valeurs Manquantes")

    if not require_step_gate(1, "Étape 2 · Problèmes & Nettoyage"):
        return

    render_step_problem_and_defs(
        "Les erreurs de capteurs (durées négatives, distances nulles, vitesses > 100 mph), doublons et valeurs manquantes faussent la moyenne et les modèles. "
        "Diagnostiquez chaque variable (Moyenne vs Médiane, % manquants) puis paramétrez vos règles fixes et seuils de suppression ci-dessous (avant split : zéro fuite !).",
        section_key="cleaning",
    )

    audit = st.session_state["quality_audit"]
    data_path = st.session_state["active_data_path"]
    anom = audit["anomalies"]
    rows_null_pct = audit.get("rows_with_null_pct")

    st.markdown(
        f"**Rappel des anomalies détectées :** `{audit['n_duplicates']:,}` doublons | "
        f"`{anom['non_positive_duration']:,}` durées ≤ 0 min | `{anom['non_positive_distance']:,}` distances ≤ 0 | "
        f"`{anom.get('extreme_speed_gt80', 0):,}` vitesses > 80 mph | `{anom['ratecode_99'] + anom['zero_passengers']:,}` sentinelles"
        + (f" | `{rows_null_pct}%` lignes avec ≥ 1 NaN." if rows_null_pct is not None else ".")
    )

    saved_clean = st.session_state.get("clean_params", {})
    saved_col_pct = float(saved_clean.get("drop_col_missing_pct", 50.0))
    saved_enable_col = saved_col_pct < 100.0
    saved_slider_pct = saved_col_pct if saved_enable_col else 50.0
    row_opts = ["keep", "drop_if_dataset_pct_below", "drop_above_pct", "drop_all_any_null"]
    saved_row_act = saved_clean.get("row_missing_action", "keep")
    saved_row_idx = row_opts.index(saved_row_act) if saved_row_act in row_opts else 0

    with st.container(border=True):
        st.markdown("#### 🎛️ 1. Règles Déterministes de Domaine & Sentinelles")
        c1, c2, c3 = st.columns(3)
        with c1:
            drop_dups = st.checkbox("Supprimer doublons exacts", value=bool(saved_clean.get("drop_duplicates", True)), help="Retire les lignes strictement identiques.")
            filter_month = st.checkbox(
                f"Garder uniquement mois dominant ({audit.get('dominant_month', '-')})",
                value=bool(saved_clean.get("filter_dominant_month", True)),
                help="Évite les trajets résiduels d'autres mois.",
            )
            enforce_fin = st.checkbox("Filtrer tarifs cohérents (fare ∈ ]0, 500])", value=bool(saved_clean.get("enforce_financial_rules", True)))
            conv_sent = st.checkbox("Sentinelles (Ratecode=99, pass=0) → NaN", value=bool(saved_clean.get("convert_sentinels", True)), help="Convertit les faux codes en NaN propres avant comptage du % manquant.")
        with c2:
            dur_range = st.slider(
                "Durée plausible (minutes) :]min, max]",
                min_value=0.0,
                max_value=240.0,
                value=(float(saved_clean.get("min_duration", 1.0)), float(saved_clean.get("max_duration", 180.0))),
                step=1.0,
            )
            dist_range = st.slider(
                "Distance plausible (miles) :]min, max]",
                min_value=0.0,
                max_value=150.0,
                value=(float(saved_clean.get("min_distance", 0.0)), float(saved_clean.get("max_distance", 100.0))),
                step=1.0,
            )
        with c3:
            spd_range = st.slider(
                "Vitesse moyenne réaliste (mph) :",
                min_value=0.0,
                max_value=120.0,
                value=(float(saved_clean.get("min_speed", 0.5)), float(saved_clean.get("max_speed", 80.0))),
                step=0.5,
            )
            st.caption("La vitesse (`distance / durée`) élimine les trajets stationnaires ou erreurs GPS.")

        st.divider()
        st.markdown("#### 🗑️ 2. Valeurs Manquantes : Seuils de Suppression (%) & Analyse (Ch. 02 Slide 37)")
        mc1, mc2 = st.columns(2)
        with mc1:
            enable_col_drop = st.checkbox(
                "Supprimer automatiquement une colonne si % NaN ≥ seuil",
                value=saved_enable_col,
            )
            col_drop_slider = st.slider(
                "Seuil suppression colonne (% manquants ≥) :",
                min_value=5.0,
                max_value=95.0,
                value=saved_slider_pct,
                step=5.0,
                disabled=not enable_col_drop,
            )
            protect_core = st.checkbox(
                "Protéger les colonnes clés du sujet (horodatage, zones, distance, tarif)",
                value=bool(saved_clean.get("protect_core_cols", True)),
                disabled=not enable_col_drop,
            )
            eff_col_drop_pct = float(col_drop_slider) if enable_col_drop else 100.0
            miss_pct_map = audit.get("missing_pct", {})
            targeted_cols = [
                f"{c} ({pct}%)"
                for c, pct in miss_pct_map.items()
                if pct >= eff_col_drop_pct and (not protect_core or c not in PROTECTED_CORE_COLUMNS)
            ]
            if enable_col_drop:
                st.caption(
                    f"Colonnes brutes ≥ {col_drop_slider:g}% : "
                    + (", ".join(targeted_cols) if targeted_cols else "aucune à ce seuil (les sentinelles converties peuvent augmenter le % réel).")
                )

        with mc2:
            row_missing_action = st.selectbox(
                "Stratégie sur les lignes contenant des valeurs manquantes :",
                options=row_opts,
                index=saved_row_idx,
                format_func=lambda m: {
                    "keep": "Conserver → Imputer à l'Étape 4 (Médiane / Moyenne / Mode sur Train — Recommandé MNAR)",
                    "drop_if_dataset_pct_below": "Supprimer lignes NaN seulement si taux global ≤ seuil % (Règle Ch. 02 ex. ≤ 5%)",
                    "drop_above_pct": "Supprimer une ligne si ses NaN ≥ seuil % de ses colonnes",
                    "drop_all_any_null": "Supprimer toute ligne contenant ≥ 1 NaN (dropna strict)",
                }[m],
            )
            if row_missing_action == "drop_if_dataset_pct_below":
                drop_any_thresh = st.slider(
                    "Seuil global toléré pour dropna (% lignes avec NaN ≤) :",
                    min_value=1.0,
                    max_value=50.0,
                    value=float(saved_clean.get("drop_any_null_threshold_pct", 5.0)),
                    step=1.0,
                )
                max_row_pct = 50.0
            elif row_missing_action == "drop_above_pct":
                max_row_pct = st.slider(
                    "Supprimer la ligne si % colonnes vides ≥ :",
                    min_value=5.0,
                    max_value=95.0,
                    value=float(saved_clean.get("max_row_missing_pct", 25.0)),
                    step=5.0,
                )
                drop_any_thresh = 5.0
            else:
                drop_any_thresh = 5.0
                max_row_pct = 50.0
            st.caption("💡 Astuce Ch. 02 : si peu de lignes sont touchées (≤ 5%) et aléatoires, on peut supprimer ; sinon on garde et on impute sur `X_train`.")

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
        "drop_col_missing_pct": float(eff_col_drop_pct),
        "protect_core_cols": bool(protect_core),
        "row_missing_action": row_missing_action,
        "max_row_missing_pct": float(max_row_pct),
        "drop_any_null_threshold_pct": float(drop_any_thresh),
    }

    if st.session_state.get("clean_params") and st.session_state["clean_params"] != chosen_params:
        invalidate_from_step(2)
        st.info("ℹ️ Paramètres modifiés : cliquez ci-dessous pour recalculer et re-valider le nettoyage.")

    run_clean = st.button("🧹 Appliquer le Nettoyage & Analyser les Variables", type="primary", width="stretch")

    if run_clean:
        with st.spinner("Application des règles fixes & seuils % via Polars + diagnostic statistique..."):
            df_pl, audit_log = load_clean_polars(data_path, filter_credit_card=False, **chosen_params)
            n_clean = df_pl.height
            n_raw = audit["n_rows"]
            var_df = compute_variable_analysis_table(
                df_pl,
                col_drop_pct=float(col_drop_slider) if enable_col_drop else 50.0,
                row_drop_threshold_pct=float(drop_any_thresh),
                skew_threshold=0.5,
            )
            del df_pl

            invalidate_from_step(2)
            st.session_state["clean_params"] = chosen_params
            st.session_state["cleaning_audit_log"] = audit_log
            st.session_state["cleaning_var_analysis"] = var_df
            st.session_state["clean_stats"] = {
                "n_raw": n_raw,
                "n_clean": n_clean,
                "n_removed": n_raw - n_clean,
                "pct_kept": round(n_clean / max(n_raw, 1) * 100, 2),
            }
            st.success(f"✅ Nettoyage appliqué : **{n_clean:,}** / {n_raw:,} trajets conservés ({st.session_state['clean_stats']['pct_kept']}%).")

    clean_stats = st.session_state.get("clean_stats")
    cleaning_log = st.session_state.get("cleaning_audit_log")
    var_analysis = st.session_state.get("cleaning_var_analysis")

    if clean_stats and cleaning_log:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Brut", f"{clean_stats['n_raw']:,}")
        k2.metric("Nettoyé Conservé", f"{clean_stats['n_clean']:,}")
        k3.metric("Anomalies Écartées", f"{clean_stats['n_removed']:,}")
        k4.metric("Taux Conservation", f"{clean_stats['pct_kept']} %")

        t_fun, t_stat = st.tabs(["🪵 Entonnoir de Nettoyage & Seuils %", "📊 Analyse Moyenne vs Médiane vs Mode (Ch. 02)"])
        with t_fun:
            st.plotly_chart(plot_audit_funnel(cleaning_log), width="stretch")
            st.dataframe(pd.DataFrame(cleaning_log).drop(columns=["colonnes_supprimees"], errors="ignore"), width="stretch", hide_index=True)
        with t_stat:
            if var_analysis is not None:
                st.caption(
                    "Règle du cours (Ch. 02 Slide 34 & 37) : si **Moyenne ≠ Médiane** ou `|Skewness| > 0.5`, préférez la **Médiane** à l'Étape 4 ; "
                    "si `% Manquants ≥ seuil`, supprimez la colonne ; si peu de lignes touchées (`≤ 5%`), `dropna()` est envisageable."
                )
                st.dataframe(var_analysis, width="stretch", hide_index=True)
    elif var_analysis is not None:
        st.markdown("#### 📊 Pré-diagnostic Statistique (Moyenne, Médiane, Asymétrie & Seuils %)")
        st.dataframe(var_analysis, width="stretch", hide_index=True)

    render_validation_gate(
        step_num=2,
        next_page_label=PAGE_OPTIONS[3],
        ready=bool(clean_stats),
        missing_msg="Cliquez sur « Appliquer & Inspecter l'Entonnoir de Nettoyage » pour mesurer l'impact.",
        summary_text=f"{clean_stats['n_clean']:,} courses propres ({clean_stats['pct_kept']}%) prêtes pour l'échantillonnage." if clean_stats else "",
    )
