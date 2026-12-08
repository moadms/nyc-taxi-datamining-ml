"""Home & KDD Pipeline Architecture page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import FEATURE_SETS
from src.reporting import load_task_artifacts
from src.ui.styles import render_hero, render_section


def render_home_page(parquet_path, quality_audit) -> None:
    render_hero(
        "🚕 NYC Yellow Taxi 2025 — Studio Data Mining & ML",
        "Pipeline complet KDD (Chapitres 01–05) • Bonnes pratiques Data Engineering & Data Science • Entraînement Google Colab & Déploiement Streamlit",
    )

    c1, c2, c3, c4 = st.columns(4)
    n_rows = quality_audit["n_rows"] if quality_audit else 3_475_226
    n_cols = quality_audit["n_cols"] if quality_audit else 20
    mnar_rows = quality_audit["anomalies"]["flex_fare_mnar_rows"] if quality_audit else 540_149
    cc_rate = quality_audit["target_overview"]["cc_high_tip_pct"] if quality_audit else 7.4

    c1.metric("Volume Brut Parquet", f"{n_rows:,}", f"{n_cols} colonnes")
    c2.metric("Pattern MNAR Flex Fare", f"{mnar_rows:,}", f"{mnar_rows / max(n_rows,1) * 100:.2f}% struct.")
    c3.metric("Classe Minoritaire (≥10$)", f"{cc_rate:.2f}%", "Données déséquilibrées")
    c4.metric("Source Dataset", "Trouvé ✅" if parquet_path else "Upload / Colab", "Janvier 2025")

    render_section("🧭 Architecture du Pipeline KDD (Sans ACP/ACM — Focus Prétraitement & ML)")
    st.markdown(
        """
        <div class="leakage-guard">
        <b>🛡️ Règle d'Or Anti-Data Leakage (Chapitre 02, Slide 50 & Chapitre 03, Slide 62) :</b><br/>
        1. <b>Diagnostic & Règles Déterministes</b> sur jeu complet (contrat schéma, doublons, règles domaine).<br/>
        2. <b>Échantillonnage Probabiliste & Séparation Train/Test Stratifiée (80% / 20%)</b> AVANT tout calcul statistique.<br/>
        3. <b>Pipeline Scikit-Learn / Imbalanced-Learn</b> ajusté <b>uniquement sur X_train</b> :
        <code>IQROutlierCapper → SimpleImputer → ZoneFrequencyEncoder → OneHotEncoder → StandardScaler → SelectKBest/RFE → SMOTE/ADASYN → Modèle ML</code>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown(
            """
            <div class="info-card">
            <h4>🏗️ Bonnes Pratiques Data Engineering</h4>
            <ul>
                <li>Lecture colonnaire ultra-rapide via <b>Polars / PyArrow</b> sur 3.47M lignes.</li>
                <li>Validation du <b>Contrat de Schéma</b> et audit des <b>6 dimensions qualité</b>.</li>
                <li>Nettoyage déterministe traçable (<b>Lineage Audit Log</b>).</li>
                <li>Sérialisation reproductible (<code>.joblib</code> + <code>summary.json</code>) compatible <b>Google Colab</b>.</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown(
            """
            <div class="info-card">
            <h4>🔬 Bonnes Pratiques Data Science & Data Mining</h4>
            <ul>
                <li>4 méthodes d'<b>Échantillonnage Probabiliste</b> (Aléatoire, Systématique, Stratifié, Grappes).</li>
                <li><b>12 stratégies d'Équilibrage</b> (SMOTE, ADASYN, Borderline, Tomek, ENN, NearMiss, Hybrides).</li>
                <li><b>Toutes les métriques</b> : Confusion Matrix, Balanced Acc, Precision, Recall, Specificity, F1, MCC, ROC-AUC, <b>PR-AUC (AP)</b>, Seuil optimal, MAE, RMSE, R², Résidus.</li>
                <li><b>Classification (Ch. 4) & Régression (Ch. 5)</b> avec Validation Croisée 5-Fold & Tuning.</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section("📦 État des Modèles Pré-entraînés (Colab / Pipeline Local)")
    artifact_rows = []
    for tkey, cfg in FEATURE_SETS.items():
        art = load_task_artifacts(tkey)
        if art:
            metrics = art.get("metrics", {})
            if cfg["task_type"] == "classification" and metrics:
                best_m = max(metrics.items(), key=lambda kv: kv[1].get("f1_score", 0))
                perf = f"{best_m[0]} (F1={best_m[1]['f1_score']:.3f}, AUC={best_m[1].get('roc_auc', 0):.3f})"
            elif metrics:
                best_m = max(metrics.items(), key=lambda kv: kv[1].get("r2", -999))
                unit = cfg.get("target_unit", "$")
                perf = f"{best_m[0]} (R²={best_m[1]['r2']:.4f}, MAE={best_m[1]['mae']:.2f} {unit})"
            else:
                perf = "N/A"
            artifact_rows.append(
                {
                    "Tâche": cfg["title"],
                    "Type": cfg["task_type"].capitalize(),
                    "Statut": "✅ Prêt",
                    "Modèles": len(art.get("pipelines", {})),
                    "Meilleur Modèle": perf,
                    "Entraîné le": art.get("saved_at", "-"),
                }
            )
        else:
            artifact_rows.append(
                {
                    "Tâche": cfg["title"],
                    "Type": cfg["task_type"].capitalize(),
                    "Statut": "⏳ Non entraîné",
                    "Modèles": 0,
                    "Meilleur Modèle": "Lancez Colab ou l'étape ML",
                    "Entraîné le": "-",
                }
            )
    st.dataframe(pd.DataFrame(artifact_rows), width="stretch", hide_index=True)

    st.info(
        "💡 **Workflow recommandé** : Parcourez les étapes 1 → 6 dans le menu latéral, ou entraînez sur **Google Colab** avec `notebooks/NYC_Taxi_2025_Colab_Training.ipynb` puis importez `colab_artifacts.zip` dans **Étape 6 : Modèles ML & Colab**."
    )
