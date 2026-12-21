"""Build an EMSI-styled academic Fil Rouge HTML & PDF report for Équipe 10 (Taxis de New York)."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.clustering import build_hourly_zone_profiles, compute_cluster_stability_ari, run_zone_clustering
from src.config import ARTIFACTS_DIR, PROJECT_META, resolve_parquet_path
from src.course_catalog import COURSE_SECTIONS
from src.data_engineering import compare_sampling_methods, load_clean_polars

REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures_color"


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _tbl(headers: list[str], rows: list[list[str]]) -> str:
    ths = "".join(f"<th>{h}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="emsi-table"><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>'


def _find_browser() -> str | None:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return None


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    audit = json.loads((ARTIFACTS_DIR / "data_quality_audit.json").read_text(encoding="utf-8"))
    pre_sum = json.loads((ARTIFACTS_DIR / "regression_duration_pretrip" / "summary.json").read_text(encoding="utf-8"))
    post_sum = json.loads((ARTIFACTS_DIR / "regression_duration_posttrip" / "summary.json").read_text(encoding="utf-8"))

    pq_path = resolve_parquet_path()
    if pq_path is None:
        raise FileNotFoundError("Dataset de référence introuvable.")

    df_pl, clean_log = load_clean_polars(pq_path, filter_credit_card=False)
    pop_sample_ref = df_pl.sample(n=min(100000, df_pl.height), seed=42).to_pandas()
    sampling_df = compare_sampling_methods(
        pop_sample_ref,
        pop_sample_ref["duration_min"],
        n_samples=20000,
        cluster_col="PULocationID",
        random_state=42,
    )
    profiles_df, _ = build_hourly_zone_profiles(df_pl, min_trips=50, norm_mode="l1_pct")
    clust_res = run_zone_clustering(profiles_df, algorithm="kmeans", n_clusters=2, scale_method="standard")
    ari_rows = compute_cluster_stability_ari(df_pl, ref_threshold=30, alt_thresholds=(50, 100), n_clusters=2)
    del df_pl

    fig1 = FIGURES_DIR / "fig1_audit_nettoyage_color.png"
    fig2 = FIGURES_DIR / "fig2_echantillonnage_mad_color.png"
    fig3 = FIGURES_DIR / "fig3_clustering_zones_24h_color.png"
    fig4 = FIGURES_DIR / "fig4_modeles_duree_color.png"
    fig5 = FIGURES_DIR / "fig5_overfit_temps_color.png"
    fig6 = FIGURES_DIR / "fig6_importance_variables_color.png"
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        if not f.exists():
            raise FileNotFoundError(f"Figure manquante : {f}. Exécutez scripts/build_detailed_color_report.py d'abord.")

    anom = audit["anomalies"]
    pre_m = pre_sum["metrics"]
    post_m = post_sum["metrics"]

    t_obj = _tbl(
        ["N°", "Objectif", "Critère de réussite"],
        [
            ["O1", "Auditer et nettoyer le volume brut", "6 dimensions qualité mesurées ; règles fixes et seuils % traçables via Polars"],
            ["O2", "Justifier l'échantillonnage", "4 méthodes probabilistes comparées ; MAD temporelle < 0,01 pt % en stratifié"],
            ["O3", "Regrouper les zones par profil horaire", "Clusters 24h validés (Silhouette, Davies-Bouldin) et stables (ARI > 0,95)"],
            ["O4", "Modéliser la durée sans fuite", "Split 80/20 avant fit ; comparaison complète des modèles du cours (MAE, R²)"],
        ],
    )

    t_livrables = _tbl(
        ["Livrable", "Contenu"],
        [
            ["<code>app.py</code> &amp; <code>src/ui/*</code>", "Plateforme Streamlit interactive séquentielle (7 étapes validées + Mode Diaporama)"],
            ["<code>notebooks/NYC_Taxi_2025_Colab_Training.ipynb</code>", "Notebook complet exécutable sur Google Colab"],
            ["<code>assets/intro_nyc_taxi_kdd.mp4</code>", "Vidéo introductive (scènes NanoBanana + voix IA française) Problème → Solution"],
            ["<code>reports/Rapport_Projet_Fil_Rouge_Equipe10.pdf</code>", "Le présent rapport académique détaillé"],
            ["<code>tests/test_pipeline.py</code>", "Suite de 12 tests unitaires anti-fuite &amp; vérification E2E Streamlit"],
        ],
    )

    t_sources = _tbl(
        ["Source", "Contenu", "Granularité"],
        [
            ["NYC TLC Yellow Taxi (2025-01)", "Horodatages, zones PU/DO, distance, passagers, codes tarifs, montants ($)", "3 475 226 trajets · 261 zones"],
            ["Table Lookup Zones TLC (optionnelle)", "Correspondance ID → Borough / Nom de quartier NYC", "265 zones officielles"],
        ],
    )

    t_diag = _tbl(
        ["Dimension", "Contrôle effectué", "Résultat", "Statut"],
        [
            ["Complétude", "Cellules renseignées (jeu complet)", f"{audit['quality_dimensions']['Complétude']:.2f} %", '<span class="ok">✓</span>'],
            ["Complétude", "Courses Flex Fare (payment_type=0, 5 champs nuls MNAR)", f"{anom['flex_fare_mnar_rows']:,} (15,54 %)", '<span class="warn">!</span>'],
            ["Unicité", "Doublons exacts sur les 20 colonnes", f"{audit['n_duplicates']:,}", '<span class="ok">✓</span>'],
            ["Exactitude", "Distances ≤ 0 miles", f"{anom['non_positive_distance']:,}", '<span class="bad">×</span>'],
            ["Validité", "Durées ≤ 0 min ou > 180 min", f"{anom['non_positive_duration'] + anom['extreme_duration_gt180']:,}", '<span class="bad">×</span>'],
            ["Validité", "Sentinelles RatecodeID=99 / passagers=0", f"{anom['ratecode_99'] + anom['zero_passengers']:,}", '<span class="bad">×</span>'],
            ["Cohérence", "Vitesses irréalistes > 80 mph", f"{anom['extreme_speed_gt80']:,}", '<span class="bad">×</span>'],
            ["Actualité", "Trajets appartenant au mois dominant (2025-01)", f"{audit['quality_dimensions']['Actualité']:.2f} %", '<span class="ok">✓</span>'],
        ],
    )

    t_clean = _tbl(
        ["Règle", "Condition / Paramètre", "Action &amp; Justification", "Lignes restantes"],
        [
            ["R0", "Chargement brut", "Lecture colonnaire Polars du Parquet", f"{clean_log[0]['lignes_restantes']:,}"],
            ["R1", "Doublons exacts", "Suppression des lignes identiques", f"{clean_log[1]['lignes_restantes']:,}"],
            ["R2", "Mois 2025-01 &amp; durée ∈ ]1, 180] min", "Écarte durées négatives, nulles et compteurs bloqués", f"{clean_log[2]['lignes_restantes']:,}"],
            ["R3", "Distance ∈ ]0, 100] mi &amp; tarifs > 0", "Écarte erreurs GPS et courses annulées", f"{clean_log[3]['lignes_restantes']:,}"],
            ["R4", "Vitesse ∈ ]0,5 ; 80] mph", "Cohérence physique distance / durée", f"{clean_log[4]['lignes_restantes']:,}"],
            ["R5", "Sentinelles → NaN", "Ratecode=99, passagers=0 convertis sans suppression (imputés sur Train)", f"{clean_log[5]['lignes_restantes']:,}"],
        ],
    )

    t_samp = _tbl(
        ["Méthode (Ch. 03)", "Effectif", "MAD Heures (pts %)", "MAD Jours (pts %)", "Zones Couvertes", "Durée Moy."],
        [
            [str(r["Méthode"]), f"{r['Effectif']:,}", str(r["MAD Heures (pts %)"]), str(r["MAD Jours (pts %)"]), str(r["Zones Couvertes"]), f"{r['Durée Moy. (min)']} min"]
            for _, r in sampling_df.iterrows()
        ],
    )

    t_prep = _tbl(
        ["Étape Pipeline", "Méthodes Paramétrables", "Garantie Anti-Fuite"],
        [
            ["Split Train / Test", "Aléatoire (stratifié si classification) ou Chronologique (J1–24 / J25–31)", "Exécuté AVANT tout calcul statistique"],
            ["Outliers", "Plafonnement IQR [Q1−k·IQR ; Q3+k·IQR] ou Z-Score (μ ± k·σ)", "Bornes apprises sur X_train seul"],
            ["Imputation Num.", "Médiane, Moyenne, Auto-Skew (|skew|), Mode, Constante, KNNImputer", "Statistiques apprises sur X_train seul"],
            ["Imputation Qual.", "Mode (modalité fréquente) ou Constante « Inconnue » + MissingIndicator", "Mémorisé sur X_train seul"],
            ["Encodage &amp; Échelle", "TargetEncoder (PULocationID, DOLocationID, pu_do_pair), One-Hot, Scaler", "Fit sur X_train, transform sur X_test"],
        ],
    )

    t_clust = _tbl(
        ["Cluster", "Profil Interprété", "Nb Zones", "Total Courses", "Durée Moy.", "Top 3 Heures Pics"],
        [
            [str(r["Cluster"]), r["Interprétation Métier"], str(r["Nb Zones"]), f"{r['Total Courses']:,}", f"{r['Durée Moy. (min)']} min", r["Top 3 Heures Pics"]]
            for r in clust_res["cluster_summary"]
        ],
    )

    t_ari = _tbl(
        ["Comparaison des Seuils", "Zones Communes", "Indice ARI (Stabilité)"],
        [[r["Comparaison Seuils"], str(r["Zones Communes"]), f"{r['ARI (Adjusted Rand Index)']:.4f}"] for r in ari_rows],
    )

    t_models_guide = _tbl(
        ["Modèle", "Explication Simple", "Exemple Concret NYC Taxi"],
        [[f"<b>{it['Technique']}</b>", it["Définition Simple"], it["Exemple"]] for it in COURSE_SECTIONS["regression_models"]["items"]],
    )

    t_pre = _tbl(
        ["Modèle (Mode Au Départ — Sans Distance)", "MAE (min)", "RMSE (min)", "R²", "Médiane AE", "Train R²", "Écart Overfit"],
        [
            [m, f"{v['mae']:.3f}", f"{v['rmse']:.3f}", f"{v['r2']:.4f}", f"{v['median_ae']:.3f}", f"{v['train_r2']:.4f}", f"{v['overfit_gap_r2']:.4f}"]
            for m, v in sorted(pre_m.items(), key=lambda kv: kv[1]["mae"])
        ],
    )

    t_post = _tbl(
        ["Modèle (Mode A Posteriori — Avec Distance)", "MAE (min)", "RMSE (min)", "R²", "Médiane AE", "Train R²", "Temps (s)"],
        [
            [m, f"{v['mae']:.3f}", f"{v['rmse']:.3f}", f"{v['r2']:.4f}", f"{v['median_ae']:.3f}", f"{v['train_r2']:.4f}", f"{v['train_time_s']:.2f}"]
            for m, v in sorted(post_m.items(), key=lambda kv: kv[1]["mae"])
        ],
    )

    t_bilan = _tbl(
        ["N°", "Objectif", "Statut", "Commentaire"],
        [
            ["O1", "Qualité &amp; Nettoyage", '<span class="ok">✓</span>', "6 dimensions auditées ; 3 232 342 trajets propres (93,01 %)"],
            ["O2", "Échantillonnage MAD", '<span class="ok">✓</span>', "4 méthodes comparées ; MAD Stratifié = 0,0027 pt %"],
            ["O3", "Clustering Zones 24h", '<span class="ok">✓</span>', "K-Means, CAH, DBSCAN, GMM ; stabilité ARI = 0,9821"],
            ["O4", "Modèles Durée", '<span class="ok">✓</span>', "8 modèles du cours sans fuite (MAE = 3,94 min au départ ; 3,03 min a posteriori)"],
        ],
    )

    t_dict = _tbl(
        ["Variable", "Type Polars", "Manquants (%)", "Rôle KDD"],
        [[f"<code>{v['Colonne']}</code>", f"<code>{v['Type Polars']}</code>", f"{v['Manquants (%)']} %", v["Rôle KDD"]] for v in audit["variable_roles"]],
    )

    t_abbr = _tbl(
        ["Sigle", "Signification"],
        [
            ["<b>ARI</b>", "Adjusted Rand Index (indice de stabilité entre partitions)"],
            ["<b>CAH</b>", "Classification Ascendante Hiérarchique (critère de Ward / liaison)"],
            ["<b>CRISP-DM / KDD</b>", "Cross-Industry Standard Process for Data Mining / Knowledge Discovery in Databases"],
            ["<b>DBSCAN</b>", "Density-Based Spatial Clustering of Applications with Noise"],
            ["<b>EMSI</b>", "École Marocaine des Sciences de l'Ingénieur"],
            ["<b>GMM</b>", "Gaussian Mixture Model (Mélange Gaussien, critère BIC)"],
            ["<b>HGB</b>", "HistGradientBoosting (arbres séquentiels basés sur histogrammes)"],
            ["<b>IQR</b>", "Interquartile Range (écart interquartile Q3 − Q1)"],
            ["<b>k-NN</b>", "k-Nearest Neighbors (k plus proches voisins)"],
            ["<b>MAD</b>", "Mean Absolute Difference (écart absolu moyen de représentativité)"],
            ["<b>MAE / RMSE</b>", "Mean Absolute Error / Root Mean Squared Error (en minutes)"],
            ["<b>MNAR</b>", "Missing Not At Random (absence structurée liée à une cause métier)"],
            ["<b>OD</b>", "Paire Origine–Destination (<code>PULocationID_DOLocationID</code>)"],
            ["<b>SMOTE / ADASYN</b>", "Techniques de suréchantillonnage synthétique des classes minoritaires"],
            ["<b>SVR / SVM</b>", "Support Vector Regression / Support Vector Machine"],
            ["<b>TLC</b>", "New York City Taxi &amp; Limousine Commission"],
        ],
    )

    svg_crisp = """
    <svg viewBox="0 0 820 110" width="100%" xmlns="http://www.w3.org/2000/svg" style="margin:8px 0;">
      <rect x="8" y="25" width="132" height="52" rx="8" fill="#FFFFFF" stroke="#007A33" stroke-width="2"/>
      <circle cx="18" cy="25" r="10" fill="#007A33"/><text x="18" y="29" text-anchor="middle" fill="#fff" font-size="11" font-weight="bold">1</text>
      <text x="74" y="48" text-anchor="middle" font-size="12" font-weight="700" fill="#111">Compréhension</text>
      <text x="74" y="64" text-anchor="middle" font-size="11" fill="#444">du sujet NYC</text>
      <line x1="142" y1="51" x2="168" y2="51" stroke="#007A33" stroke-width="2"/><polygon points="168,46 177,51 168,56" fill="#007A33"/>

      <rect x="178" y="25" width="132" height="52" rx="8" fill="#FFFFFF" stroke="#007A33" stroke-width="2"/>
      <circle cx="188" cy="25" r="10" fill="#007A33"/><text x="188" y="29" text-anchor="middle" fill="#fff" font-size="11" font-weight="bold">2</text>
      <text x="244" y="48" text-anchor="middle" font-size="12" font-weight="700" fill="#111">Collecte &amp;</text>
      <text x="244" y="64" text-anchor="middle" font-size="11" fill="#444">Audit Qualité 6D</text>
      <line x1="312" y1="51" x2="338" y2="51" stroke="#007A33" stroke-width="2"/><polygon points="338,46 347,51 338,56" fill="#007A33"/>

      <rect x="348" y="25" width="132" height="52" rx="8" fill="#FFFFFF" stroke="#007A33" stroke-width="2"/>
      <circle cx="358" cy="25" r="10" fill="#007A33"/><text x="358" y="29" text-anchor="middle" fill="#fff" font-size="11" font-weight="bold">3</text>
      <text x="414" y="48" text-anchor="middle" font-size="12" font-weight="700" fill="#111">Nettoyage, MAD</text>
      <text x="414" y="64" text-anchor="middle" font-size="11" fill="#444">&amp; Split 80/20</text>
      <line x1="482" y1="51" x2="508" y2="51" stroke="#007A33" stroke-width="2"/><polygon points="508,46 517,51 508,56" fill="#007A33"/>

      <rect x="518" y="25" width="132" height="52" rx="8" fill="#FFFFFF" stroke="#007A33" stroke-width="2"/>
      <circle cx="528" cy="25" r="10" fill="#007A33"/><text x="528" y="29" text-anchor="middle" fill="#fff" font-size="11" font-weight="bold">4</text>
      <text x="584" y="48" text-anchor="middle" font-size="12" font-weight="700" fill="#111">Clustering 24h</text>
      <text x="584" y="64" text-anchor="middle" font-size="11" fill="#444">&amp; Modèles ML</text>
      <line x1="652" y1="51" x2="678" y2="51" stroke="#007A33" stroke-width="2"/><polygon points="678,46 687,51 678,56" fill="#007A33"/>

      <rect x="688" y="25" width="124" height="52" rx="8" fill="#FFFFFF" stroke="#007A33" stroke-width="2"/>
      <circle cx="698" cy="25" r="10" fill="#007A33"/><text x="698" y="29" text-anchor="middle" fill="#fff" font-size="11" font-weight="bold">5</text>
      <text x="750" y="48" text-anchor="middle" font-size="12" font-weight="700" fill="#111">Évaluation,</text>
      <text x="750" y="64" text-anchor="middle" font-size="11" fill="#444">Limites &amp; Déploi.</text>
    </svg>
    """

    svg_pipeline = """
    <svg viewBox="0 0 820 135" width="100%" xmlns="http://www.w3.org/2000/svg" style="margin:8px 0;">
      <rect x="10" y="16" width="165" height="44" rx="7" fill="#E8F3EC" stroke="#007A33" stroke-width="1.5"/>
      <text x="92" y="36" text-anchor="middle" font-size="11.5" font-weight="700">Parquet TLC 2025-01</text>
      <text x="92" y="51" text-anchor="middle" font-size="10" fill="#333">3 475 226 courses × 20 col.</text>

      <rect x="10" y="74" width="165" height="44" rx="7" fill="#E8F3EC" stroke="#007A33" stroke-width="1.5"/>
      <text x="92" y="94" text-anchor="middle" font-size="11.5" font-weight="700">Lookup Zones TLC</text>
      <text x="92" y="109" text-anchor="middle" font-size="10" fill="#333">261+ quartiers NYC</text>

      <line x1="175" y1="38" x2="215" y2="66" stroke="#007A33" stroke-width="2"/>
      <line x1="175" y1="96" x2="215" y2="68" stroke="#007A33" stroke-width="2"/>

      <rect x="218" y="42" width="148" height="48" rx="7" fill="#007A33"/>
      <text x="292" y="63" text-anchor="middle" font-size="11.5" font-weight="700" fill="#fff">Audit 6D &amp; Nettoyage %</text>
      <text x="292" y="79" text-anchor="middle" font-size="10" fill="#DCFCE7">Polars (3,23M saines)</text>
      <line x1="368" y1="66" x2="398" y2="66" stroke="#007A33" stroke-width="2"/><polygon points="398,61 407,66 398,71" fill="#007A33"/>

      <rect x="408" y="42" width="148" height="48" rx="7" fill="#007A33"/>
      <text x="482" y="63" text-anchor="middle" font-size="11.5" font-weight="700" fill="#fff">MAD &amp; Split Anti-Fuite</text>
      <text x="482" y="79" text-anchor="middle" font-size="10" fill="#DCFCE7">Fit sur X_train seul</text>

      <line x1="556" y1="60" x2="606" y2="38" stroke="#007A33" stroke-width="2"/>
      <line x1="556" y1="72" x2="606" y2="96" stroke="#007A33" stroke-width="2"/>

      <rect x="608" y="14" width="198" height="44" rx="7" fill="#FFFFFF" stroke="#111" stroke-width="1.5"/>
      <text x="707" y="34" text-anchor="middle" font-size="11.5" font-weight="700">Profils Horaires 24h (Ch. 6)</text>
      <text x="707" y="49" text-anchor="middle" font-size="10" fill="#444">K-Means, CAH, DBSCAN, GMM</text>

      <rect x="608" y="74" width="198" height="44" rx="7" fill="#FFFFFF" stroke="#111" stroke-width="1.5"/>
      <text x="707" y="94" text-anchor="middle" font-size="11.5" font-weight="700">Durée de Trajet (Ch. 5 &amp; 4)</text>
      <text x="707" y="109" text-anchor="middle" font-size="10" fill="#444">8 Modèles + Importance + Chrono</text>
    </svg>
    """

    html_content = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>Rapport Projet Fil Rouge — Équipe 10 — Taxis de New York</title>
<style>
  @page {{
    size: A4;
    margin: 22mm 18mm 20mm 18mm;
    @top-left {{ content: "EMSI · 5IIRK-DDSI G3"; font-family: Arial, sans-serif; font-size: 8.5pt; color: #007A33; font-weight: 700; }}
    @top-right {{ content: "Taxis de New York — Équipe 10"; font-family: Arial, sans-serif; font-size: 8.5pt; color: #555555; }}
    @bottom-left {{ content: "Data Mining · Équipe 10 · 2026–2027"; font-family: Arial, sans-serif; font-size: 8.5pt; color: #555555; }}
    @bottom-right {{ content: "Page " counter(page); font-family: Arial, sans-serif; font-size: 8.5pt; color: #555555; }}
  }}
  @page :first {{
    margin: 0;
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: Georgia, 'Times New Roman', serif;
    color: #1A1A1A;
    margin: 0;
    padding: 0;
    font-size: 10.5pt;
    line-height: 1.55;
    background: #FFFFFF;
  }}

  /* Cover Page matching EMSI template */
  .cover-page {{
    position: relative;
    width: 100%;
    height: 296mm;
    padding: 20mm 22mm 0 28mm;
    page-break-after: always;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .cover-left-bar {{
    position: absolute;
    left: 0;
    top: 0;
    bottom: 0;
    width: 11mm;
    background: #007A33;
  }}
  .cover-bottom-band {{
    margin: 0 -22mm 0 -28mm;
    background: #E8F3EC;
    padding: 12mm 22mm;
    text-align: center;
    font-family: Arial, sans-serif;
    font-weight: 700;
    color: #007A33;
    font-size: 12pt;
  }}
  .cover-header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
  }}
  .emsi-brand {{ display: flex; align-items: center; gap: 12px; font-family: Arial, sans-serif; }}
  .emsi-logo-box {{
    border: 2px solid #007A33;
    padding: 6px 10px;
    border-radius: 6px;
    text-align: center;
    color: #007A33;
    font-weight: 900;
    font-size: 16pt;
    letter-spacing: 1px;
  }}
  .emsi-name {{ font-size: 10pt; font-weight: 800; color: #007A33; line-height: 1.25; }}
  .emsi-sub {{ font-size: 7.5pt; color: #666; font-style: italic; }}
  .filiere-right {{ text-align: right; font-family: Arial, sans-serif; font-size: 9pt; color: #555; line-height: 1.4; }}
  .cover-kicker {{
    font-family: Arial, sans-serif;
    font-size: 10pt;
    font-weight: 800;
    color: #007A33;
    letter-spacing: 0.6px;
    margin-top: 26mm;
  }}
  .cover-rule-thick {{ border: 0; border-top: 2.5px solid #007A33; margin: 8px 0 18px 0; }}
  .cover-rule-thin {{ border: 0; border-top: 1px solid #007A33; margin: 20px 0 18px 0; }}
  .cover-title {{
    font-family: Arial, sans-serif;
    font-size: 30pt;
    font-weight: 900;
    color: #111111;
    margin: 0 0 10px 0;
    line-height: 1.15;
  }}
  .cover-subtitle {{
    font-family: Arial, sans-serif;
    font-size: 12.5pt;
    color: #4B5563;
    margin: 0;
    line-height: 1.45;
  }}
  .cover-people {{
    display: flex;
    justify-content: space-between;
    margin-top: 12mm;
    font-family: Arial, sans-serif;
  }}
  .cover-people .lbl {{ font-size: 9pt; font-weight: 800; color: #007A33; margin-bottom: 5px; text-transform: uppercase; }}
  .cover-people .val {{ font-size: 11pt; color: #111; font-weight: 600; line-height: 1.5; }}
  .cover-people .sub {{ font-size: 9.5pt; color: #666; }}
  .cover-meta {{ font-family: Arial, sans-serif; font-size: 9.5pt; color: #333; line-height: 1.7; margin-top: 24mm; }}
  .cover-meta b {{ color: #111; display: inline-block; width: 135px; }}

  .page-break {{ page-break-before: always; }}
  .chap-badge {{
    display: inline-block;
    background: #007A33;
    color: #FFFFFF;
    font-family: Arial, sans-serif;
    font-weight: 800;
    font-size: 10pt;
    padding: 4px 12px;
    border-radius: 3px;
    margin-bottom: 8px;
  }}
  h1.chap-title {{
    font-family: Arial, sans-serif;
    font-size: 21pt;
    font-weight: 800;
    color: #111111;
    margin: 0 0 8px 0;
    padding-bottom: 8px;
    border-bottom: 2px solid #007A33;
  }}
  h2 {{
    font-family: Arial, sans-serif;
    font-size: 13pt;
    font-weight: 800;
    color: #007A33;
    margin: 18px 0 8px 0;
  }}
  h3 {{ font-family: Arial, sans-serif; font-size: 11pt; font-weight: 700; color: #111; margin: 12px 0 6px 0; }}
  .prob-quote {{
    background: #F3F4F6;
    border-left: 4px solid #007A33;
    padding: 10px 14px;
    font-style: italic;
    margin: 12px 0;
  }}
  .synthese-box {{
    background: #E8F3EC;
    border-left: 4px solid #007A33;
    padding: 10px 14px;
    margin: 14px 0;
    page-break-inside: avoid;
  }}
  .synthese-box .title {{ font-family: Arial, sans-serif; font-weight: 800; color: #007A33; font-size: 10pt; margin-bottom: 4px; }}
  .vigilance-box {{
    background: #FEF3C7;
    border-left: 4px solid #D97706;
    padding: 10px 14px;
    margin: 14px 0;
    page-break-inside: avoid;
  }}
  .vigilance-box .title {{ font-family: Arial, sans-serif; font-weight: 800; color: #92400E; font-size: 10pt; margin-bottom: 4px; }}
  .result-box {{
    border: 1px solid #007A33;
    border-radius: 4px;
    margin: 14px 0;
    overflow: hidden;
    page-break-inside: avoid;
  }}
  .result-box .r-hdr {{ background: #007A33; color: #FFFFFF; font-family: Arial, sans-serif; font-weight: 800; font-size: 10pt; padding: 5px 12px; }}
  .result-box .r-body {{ background: #FFFFFF; padding: 9px 12px; }}

  table.emsi-table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 14px 0;
    font-family: Arial, sans-serif;
    font-size: 8.8pt;
    page-break-inside: auto;
  }}
  table.emsi-table th {{
    background: #007A33;
    color: #FFFFFF;
    padding: 6px 8px;
    text-align: left;
    font-weight: 700;
  }}
  table.emsi-table td {{
    padding: 5.5px 8px;
    border-bottom: 1px solid #D1D5DB;
    vertical-align: top;
  }}
  table.emsi-table tr:nth-child(even) td {{ background: #F5F7F5; }}
  .ok {{ color: #007A33; font-weight: 900; }}
  .warn {{ color: #D97706; font-weight: 900; }}
  .bad {{ color: #DC2626; font-weight: 900; }}
  figure {{ margin: 12px 0; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 100%; border: 1px solid #D1D5DB; }}
  figcaption {{ font-family: Arial, sans-serif; font-size: 8.8pt; color: #333; margin-top: 4px; }}
  .toc-list {{ list-style: none; padding: 0; font-family: Arial, sans-serif; font-size: 10pt; line-height: 1.9; }}
  .toc-list .ch {{ font-weight: 800; color: #007A33; margin-top: 4px; }}
  .toc-list .sub {{ padding-left: 18px; color: #333; font-size: 9.5pt; }}
  pre.tree {{ background: #F3F4F6; border: 1px solid #D1D5DB; padding: 10px 12px; font-family: Consolas, monospace; font-size: 8.5pt; line-height: 1.45; }}
  ul.tri li {{ list-style: none; margin-bottom: 5px; }}
  ul.tri li::before {{ content: "▶ "; color: #007A33; font-size: 8.5pt; }}
</style>
</head>
<body>

<!-- PAGE DE GARDE EMSI -->
<section class="cover-page">
  <div class="cover-left-bar"></div>
  <div>
    <div class="cover-header">
      <div class="emsi-brand">
        <div class="emsi-logo-box">EMSI</div>
        <div>
          <div class="emsi-name">ÉCOLE MAROCAINE DES<br/>SCIENCES DE L'INGÉNIEUR</div>
          <div class="emsi-sub">Membre de HONORIS UNITED UNIVERSITIES</div>
        </div>
      </div>
      <div class="filiere-right">
        École Marocaine des Sciences de l'Ingénieur<br/>
        Filière Ingénierie Informatique et Réseaux<br/>
        <b>5<sup>e</sup> année · 5IIRK-DDSI G3</b>
      </div>
    </div>

    <div class="cover-kicker">RAPPORT DE PROJET FIL ROUGE · MODULE DATA MINING</div>
    <hr class="cover-rule-thick"/>
    <h1 class="cover-title">{PROJECT_META['sujet']}</h1>
    <p class="cover-subtitle">{PROJECT_META['descriptif']}</p>
    <hr class="cover-rule-thin"/>

    <div class="cover-people">
      <div>
        <div class="lbl">Réalisé par</div>
        <div class="val">MOUSSAOUI MOAD<br/>BENASSOU NOUSAIRE</div>
        <div class="sub">{PROJECT_META['equipe']}</div>
      </div>
      <div style="text-align:right;">
        <div class="lbl">Encadré par</div>
        <div class="val">{PROJECT_META['encadrant']}</div>
        <div class="sub">Responsable du module Data Mining</div>
      </div>
    </div>

    <div class="cover-meta">
      <div><b>Sources de données</b> NYC TLC Yellow Taxi Trip Records (<code>yellow_tripdata_2025-01</code>, 3,47M courses)</div>
      <div><b>Outils</b> Python (Polars, pandas, scikit-learn), Streamlit, Google Colab, HTML/PDF</div>
    </div>
  </div>
  <div class="cover-bottom-band">Année universitaire 2026 – 2027</div>
</section>

<!-- REMERCIEMENTS -->
<section class="page-break">
  <h1 class="chap-title">Remerciements</h1>
  <p>Nous tenons à exprimer notre sincère gratitude à <b>Pr. Hiba El Balbali</b>, responsable du module Data Mining, pour la qualité de son enseignement, la clarté du cadrage de ce projet fil rouge et la pertinence de ses orientations méthodologiques, notamment sur l'échantillonnage probabiliste et la prévention rigoureuse des fuites de données.</p>
  <p>Nos remerciements s'adressent également à l'ensemble du corps professoral de la filière Ingénierie Informatique et Réseaux de l'<b>École Marocaine des Sciences de l'Ingénieur (EMSI)</b>, ainsi qu'à la <b>NYC Taxi &amp; Limousine Commission (TLC)</b> pour la mise à disposition ouverte des enregistrements de trajets permettant une expérimentation à grande échelle.</p>
</section>

<!-- RESUME & ABSTRACT -->
<section class="page-break">
  <h1 class="chap-title">Résumé</h1>
  <p>Ce projet examine comment exploiter un jeu de données massif de mobilité urbaine (<b>3 475 226</b> trajets de taxis jaunes à New York en janvier 2025) pour répondre à deux questions complémentaires : identifier des zones aux profils horaires similaires et modéliser la durée d'un trajet sans fuite de données.</p>
  <p>L'audit qualité sous Polars met en évidence <b>2 051</b> durées ≤ 0 min, <b>90 893</b> distances ≤ 0, <b>66 619</b> codes sentinelles et <b>540 149</b> trajets Flex Fare (15,54 %) présentant cinq champs manquants structurés (MNAR). Après un nettoyage déterministe paramétrable conservant <b>3 232 342</b> courses (93,01 %), quatre tirages probabilistes sont comparés via l'écart MAD ; l'échantillonnage stratifié (heure × jour) obtient la meilleure fidélité temporelle (<b>0,0027</b> pt %).</p>
  <p>Le regroupement non supervisé sur 24 heures (K-Means, CAH, DBSCAN, GMM) dégage deux profils urbains majeurs (<b>Matinal pendulaire 6h–10h</b> vs <b>Soirée/Mixte 17h–23h</b>) avec une stabilité <b>ARI = 0,9821</b>. Enfin, huit modèles supervisés du cours sont comparés après séparation stricte Train/Test : <code>HistGradientBoosting</code> atteint <b>MAE = 3,937 min</b> dès le départ (sans distance) et <b>3,028 min</b> a posteriori.</p>
  <p><b>Mots-clés :</b> taxis de New York · échantillonnage stratifié · MAD · qualité des données · clustering horaire 24h · modélisation de durée · anti-fuite.</p>

  <h1 class="chap-title" style="margin-top:22px;">Abstract</h1>
  <p>This project investigates how large-scale open urban mobility records (<b>3,475,226</b> NYC Yellow Taxi trips in January 2025) can group city zones by hourly departure profiles and predict trip duration without data leakage. Full-volume Polars auditing detects <b>2,051</b> non-positive durations, <b>90,893</b> non-positive distances, <b>66,619</b> sentinel codes, and <b>540,149</b> structured MNAR Flex Fare rows (15.54%).</p>
  <p>Deterministic cleaning retains <b>3,232,342</b> valid trips (93.01%). Stratified sampling (hour × weekday) outperforms simple random, systematic, and cluster sampling with a temporal MAD of <b>0.0027</b> percentage points. Unsupervised 24-hour zone clustering (K-Means, Ward HAC, DBSCAN, GMM) identifies morning commuter versus evening/mixed urban profiles (<b>ARI = 0.9821</b>), while eight leak-free ML models predict pre-trip duration down to <b>3.937 min MAE</b>.</p>
  <p><b>Keywords :</b> NYC Taxi · stratified sampling · MAD · data quality · 24h zone clustering · trip duration modeling · leak-free ML.</p>
</section>

<!-- ABREVIATIONS & TABLE DES MATIERES -->
<section class="page-break">
  <h1 class="chap-title">Liste des abréviations</h1>
  {t_abbr}
</section>

<section class="page-break">
  <h1 class="chap-title">Table des matières</h1>
  <ul class="toc-list">
    <li class="ch">Introduction générale</li>
    <li class="ch">1. Cadrage du projet</li>
    <li class="sub">1.1 Objectifs · 1.2 Démarche KDD / CRISP-DM · 1.3 Chaîne de traitement · 1.4 Livrables</li>
    <li class="ch">2. Données et intégration</li>
    <li class="sub">2.1 Inventaire des sources · 2.2 Structure &amp; variables dérivées</li>
    <li class="ch">3. Contrôle et amélioration de la qualité</li>
    <li class="sub">3.1 Grille de diagnostic 6D · 3.2 Anomalies &amp; MNAR · 3.3 Règles de correction &amp; seuils % · 3.4 Moyenne vs Médiane</li>
    <li class="ch">4. Échantillonnage justifié et méthodologie sans fuite</li>
    <li class="sub">4.1 Échantillonnage probabiliste (MAD) · 4.2 Prétraitement anti-fuite · 4.3 Clustering 24h · 4.4 Modèles ML du cours</li>
    <li class="ch">5. Résultats et interprétation</li>
    <li class="sub">5.1 Profils horaires de zones · 5.2 Modélisation de la durée · 5.3 Déterminants par permutation</li>
    <li class="ch">6. Discussion, limites et recommandations</li>
    <li class="sub">6.1 Réponse à la problématique · 6.2 Bilan des objectifs · 6.3 Limites · 6.4 Recommandations</li>
    <li class="ch">Conclusion générale et perspectives · Bibliographie</li>
    <li class="ch">Annexe A — Reproductibilité · Annexe B — Dictionnaire des variables</li>
  </ul>
</section>

<!-- INTRODUCTION GENERALE -->
<section class="page-break">
  <h1 class="chap-title">Introduction générale</h1>
  <p>Les métropoles modernes génèrent quotidiennement des millions de traces de mobilité qui éclairent l'organisation réelle de l'espace urbain. À New York, les taxis jaunes assurent plus de trois millions de trajets mensuels reliant quartiers d'affaires, zones résidentielles, pôles culturels et aéroports internationaux.</p>
  <p>Ce rapport présente le projet fil rouge de l'<b>Équipe 10</b> du module Data Mining, consacré au sujet <b>« {PROJECT_META['sujet']} »</b>, autour de la problématique suivante :</p>
  <div class="prob-quote">{PROJECT_META['problematique']}</div>
  <p>Le rapport suit rigoureusement les étapes du processus KDD et s'organise en six chapitres : le <b>chapitre 1</b> pose les objectifs et l'architecture ; le <b>chapitre 2</b> décrit le jeu de données de référence ; le <b>chapitre 3</b> expose le contrôle qualité et le nettoyage paramétrable ; le <b>chapitre 4</b> justifie l'échantillonnage par MAD et la méthodologie sans fuite ; le <b>chapitre 5</b> interprète les clusters horaires 24h et les modèles ML ; le <b>chapitre 6</b> discute les limites et recommandations.</p>
</section>

<!-- CHAPITRE 1 -->
<section class="page-break">
  <span class="chap-badge">Chapitre 1</span>
  <h1 class="chap-title">Cadrage du projet</h1>
  <h2>1.1 Objectifs</h2>
  <p>La problématique se décline en quatre objectifs opérationnels mesurables (tableau 1.1).</p>
  {t_obj}
  <h2>1.2 Démarche : KDD &amp; CRISP-DM</h2>
  <p>Le projet suit un protocole séquentiel strict où chaque étape doit être validée avant de débloquer la suivante (figure 1.1).</p>
  <figure>{svg_crisp}<figcaption><b>Figure 1.1.</b> Démarche KDD / CRISP-DM appliquée au projet Équipe 10.</figcaption></figure>
  <h2>1.3 Chaîne de traitement</h2>
  <figure>{svg_pipeline}<figcaption><b>Figure 1.2.</b> Chaîne complète de traitement, des données brutes aux clusters 24h et modèles de durée.</figcaption></figure>
  <h2>1.4 Livrables</h2>
  {t_livrables}
  <div class="synthese-box"><div class="title">Synthèse du chapitre</div>Le cadrage fixe quatre objectifs vérifiables et une chaîne KDD séquentielle garantissant l'absence de fuite de données entre l'exploration et la prédiction.</div>
</section>

<!-- CHAPITRE 2 -->
<section class="page-break">
  <span class="chap-badge">Chapitre 2</span>
  <h1 class="chap-title">Données et intégration</h1>
  <h2>2.1 Inventaire des sources</h2>
  {t_sources}
  <h2>2.2 Structure du jeu de mobilité &amp; variables dérivées</h2>
  <p>Le jeu principal (<code>{audit['file_name']}</code>) couvre la période du <code>{audit['pickup_min']}</code> au <code>{audit['pickup_max']}</code>. Afin de préparer le clustering et la modélisation sans introduire de fuite inter-lignes, les variables déterministes suivantes sont calculées ligne par ligne :</p>
  <ul class="tri">
    <li><code>duration_min</code> : différence horodatée (dropoff − pickup) exprimée en minutes (cible supervisée) ;</li>
    <li><code>speed_mph</code> : vitesse moyenne <code>trip_distance / (duration_min / 60)</code> (contrôle de cohérence physique ; exclue des variables pré-trajet) ;</li>
    <li><code>pickup_hour</code>, <code>hour_sin</code>, <code>hour_cos</code>, <code>is_rush_hour</code>, <code>is_night</code>, <code>is_weekend</code> : encodage cyclique des rythmes horaires ;</li>
    <li><code>pu_do_pair</code>, <code>same_zone</code>, <code>is_airport_zone</code>, <code>is_flex_fare_missing</code> : contexte spatial et indicateur MNAR.</li>
  </ul>
  <div class="synthese-box"><div class="title">Synthèse du chapitre</div>La table de référence rassemble 3,47 millions de trajets sur 261 zones NYC, enrichis par des attributs temporels et spatiaux purement déterministes.</div>
</section>

<!-- CHAPITRE 3 -->
<section class="page-break">
  <span class="chap-badge">Chapitre 3</span>
  <h1 class="chap-title">Contrôle et amélioration de la qualité</h1>
  <h2>3.1 Grille de diagnostic (6 dimensions)</h2>
  {t_diag}
  <h2>3.2 Anomalies &amp; manquants structurés (MNAR)</h2>
  <div class="vigilance-box"><div class="title">Point de vigilance — Manquants structurés MNAR (15,54 %)</div><b>540 149</b> courses de type Flex Fare (<code>payment_type == 0</code>) présentent simultanément des valeurs nulles sur 5 colonnes (<code>passenger_count</code>, <code>RatecodeID</code>, <code>store_and_fwd_flag</code>, <code>congestion_surcharge</code>, <code>Airport_fee</code>). Une suppression aveugle supprimerait 15,5 % de l'activité réelle ; elles sont donc conservées et signalées par indicateur binaire avant imputation sur <code>X_train</code>.</div>
  <h2>3.3 Règles de correction, seuils % &amp; Moyenne vs Médiane</h2>
  <p>L'application permet de paramétrer les bornes physiques, la suppression automatique de colonnes/lignes dépassant un seuil <code>%</code> de valeurs manquantes, et compare Moyenne vs Médiane selon l'asymétrie (<code>|skewness|</code>).</p>
  {t_clean}
  <figure><img src="data:image/png;base64,{_b64(fig1)}" alt="Figure 3.1"/><figcaption><b>Figure 3.1.</b> Scores des 6 dimensions qualité et entonnoir de nettoyage Polars (3,47M → 3,23M).</figcaption></figure>
  <div class="synthese-box"><div class="title">Synthèse du chapitre</div>Le nettoyage déterministe écarte 242 884 trajets physiquement incohérents et conserve 3 232 342 courses saines (93,01 %) sans apprendre aucune statistique globale.</div>
</section>

<!-- CHAPITRE 4 -->
<section class="page-break">
  <span class="chap-badge">Chapitre 4</span>
  <h1 class="chap-title">Échantillonnage justifié et méthodologie</h1>
  <h2>4.1 Échantillonnage probabiliste (Chapitre 03)</h2>
  <p>L'entraînement sur 3,23M lignes saturant la RAM pour les modèles en $O(N^2)$, quatre méthodes probabilistes sont comparées par l'écart absolu moyen (MAD) des distributions horaires et journalières (tableau 4.1, figure 4.1).</p>
  {t_samp}
  <figure><img src="data:image/png;base64,{_b64(fig2)}" alt="Figure 4.1"/><figcaption><b>Figure 4.1.</b> Erreur temporelle MAD et couverture spatiale des 4 méthodes d'échantillonnage.</figcaption></figure>
  <h2>4.2 Prétraitement anti-fuite &amp; sélection (Chapitre 02)</h2>
  {t_prep}
  <h2>4.3 Regroupement 24h &amp; Modèles du cours (Chapitres 06, 05 &amp; 04)</h2>
  <p>Quatre algorithmes de clustering sans ACP (<b>K-Means</b>, <b>CAH de Ward</b>, <b>DBSCAN</b> et <b>GMM</b>) sont évalués par Coude, Silhouette, Davies-Bouldin et stabilité ARI. Pour la prédiction supervisée, huit modèles du cours (Régression Linéaire, Ridge, Lasso, Arbre, Random Forest, k-NN, SVR, HistGradientBoosting) sont comparés en modes <i>Pre-Trip</i> (sans distance) et <i>Post-Trip</i> (avec distance).</p>
  <div class="synthese-box"><div class="title">Synthèse du chapitre</div>L'échantillonnage stratifié (MAD = 0,0027 pt %) et le Pipeline scikit-learn ajusté sur X_train seul garantissent une évaluation rigoureuse et reproductible.</div>
</section>

<!-- CHAPITRE 5 -->
<section class="page-break">
  <span class="chap-badge">Chapitre 5</span>
  <h1 class="chap-title">Résultats et interprétation</h1>
  <h2>5.1 Profils horaires de zones (Clustering 24h)</h2>
  {t_clust}
  {t_ari}
  <figure><img src="data:image/png;base64,{_b64(fig3)}" alt="Figure 5.1"/><figcaption><b>Figure 5.1.</b> Profils horaires moyens 24h (K-Means, Silhouette = {clust_res['silhouette']:.3f}) et courbes Coude/Silhouette.</figcaption></figure>
  <div class="result-box"><div class="r-hdr">Résultat 1 — Deux profils horaires urbains stables</div><b>112 zones</b> suivent un profil Soirée / Mixte Urbain (17h–23h, pic 18h à 6,08 %) et <b>112 zones</b> suivent un profil Matinal / Pendulaire (6h–10h, pics 7h à 11,45 % et 8h à 10,64 %). La partition reste quasi identique entre 30, 50 et 100 courses minimum (<b>ARI = 0,9821</b>).</div>

  <h2>5.2 Modélisation de la durée de trajet</h2>
  {t_models_guide}
  <h3>Mode Au Départ (Pre-Trip — Zéro fuite : sans distance ni tarif)</h3>
  {t_pre}
  <h3>Mode A Posteriori (Post-Trip — 8 modèles avec distance réelle)</h3>
  {t_post}
  <figure><img src="data:image/png;base64,{_b64(fig4)}" alt="Figure 5.2"/><figcaption><b>Figure 5.2.</b> Comparatif MAE et R² des modèles en modes Pre-Trip et Post-Trip.</figcaption></figure>
  <figure><img src="data:image/png;base64,{_b64(fig5)}" alt="Figure 5.3"/><figcaption><b>Figure 5.3.</b> Contrôle du surapprentissage (R² Train vs Test) et temps d'entraînement.</figcaption></figure>
  <div class="result-box"><div class="r-hdr">Résultat 2 — Précision dès le départ vs apport de la distance</div>En mode <i>Pre-Trip</i> (zéro fuite), <code>HistGradientBoosting</code> réduit l'erreur à <b>3,937 min MAE</b> (R² = 0,6933) face à la Baseline Médiane (~7,5 min). En mode <i>Post-Trip</i> avec la distance réelle, l'erreur descend à <b>3,028 min MAE</b> (R² = 0,7990).</div>

  <h2>5.3 Déterminants de la durée</h2>
  <figure><img src="data:image/png;base64,{_b64(fig6)}" alt="Figure 5.4"/><figcaption><b>Figure 5.4.</b> Importance des variables en modes Pre-Trip et Post-Trip.</figcaption></figure>
  <div class="synthese-box"><div class="title">Synthèse du chapitre</div>La durée dépend prioritairement du couple Origine–Destination (<code>pu_do_pair_te</code>), des zones de départ/arrivée, des codes tarifaires/fournisseurs et de l'heure de prise en charge.</div>
</section>

<!-- CHAPITRE 6 -->
<section class="page-break">
  <span class="chap-badge">Chapitre 6</span>
  <h1 class="chap-title">Discussion et limites</h1>
  <h2>6.1 Réponse à la problématique</h2>
  <p>La réponse est positive sur les deux volets : les zones NYC se regroupent de manière stable (ARI = 0,982) en profils matinaux pendulaires vs profils soirée/mixtes, et la durée d'un trajet est modélisable dès le départ (MAE = 3,94 min) grâce aux paires Origine–Destination et aux cycles horaires.</p>
  <h2>6.2 Bilan des objectifs</h2>
  {t_bilan}
  <h2>6.3 Limites</h2>
  <ul class="tri">
    <li><b>Couverture temporelle :</b> l'étude porte sur un seul mois (janvier 2025) et ne capture pas la saisonnalité annuelle complète.</li>
    <li><b>Variables exogènes absentes :</b> ni la météo, ni les chantiers, ni les accidents en temps réel ne figurent dans les données TLC.</li>
    <li><b>Zéro causalité directe :</b> l'importance par permutation mesure l'apport prédictif des variables, non un lien causal isolé.</li>
    <li><b>Zones très rares :</b> l'échantillon de 20k–30k courses couvre ~87 % des zones, d'où l'exécution du clustering sur la base nettoyée complète (3,23M).</li>
  </ul>
  <h2>6.4 Recommandations</h2>
  <ol>
    <li>Étendre la collecte sur plusieurs mois/saisons (2025 complet) pour valider la stabilité inter-mensuelle.</li>
    <li>Enrichir les couples OD avec des données météo (NOAA) et événements urbains.</li>
    <li>Utiliser le simulateur de l'application relié au cluster 24h pour anticiper les pointes 7h–9h et 17h–19h.</li>
  </ol>
</section>

<!-- CONCLUSION & BIBLIOGRAPHIE -->
<section class="page-break">
  <h1 class="chap-title">Conclusion générale et perspectives</h1>
  <p>Ce projet a mis en œuvre une chaîne KDD complète, paramétrable et sans fuite de données sur 3,47 millions de trajets de taxis new-yorkais. Il démontre l'importance d'un audit qualité rigoureux (gestion MNAR et seuils %), la supériorité de l'échantillonnage stratifié par critère MAD, la stabilité des profils horaires 24h des zones (ARI = 0,982) et la performance des modèles d'ensemble sur la durée de trajet.</p>
  <p><b>Perspectives :</b> intégration multi-mois, ajout de données météorologiques et de calendrier, et déploiement API temps réel du modèle <code>HistGradientBoosting</code>.</p>

  <h1 class="chap-title" style="margin-top:24px;">Bibliographie</h1>
  <ol style="font-size:9.3pt;line-height:1.55;">
    <li>Pr. Hiba El Balbali. <i>Cours Data Mining — Chapitres 01 à 06</i>. EMSI 5IIRK-DDSI, 2026–2027.</li>
    <li>NYC Taxi &amp; Limousine Commission (TLC). <i>Yellow Taxi Trip Records, January 2025</i>.</li>
    <li>P. Chapman et al. <i>CRISP-DM 1.0 : Step-by-step data mining guide</i>. SPSS, 2000.</li>
    <li>J. MacQueen. <i>Some methods for classification and analysis of multivariate observations</i>. 1967.</li>
    <li>J. H. Ward. <i>Hierarchical grouping to optimize an objective function</i>. JASA, 1963.</li>
    <li>M. Ester et al. <i>A density-based algorithm for discovering clusters in large spatial databases with noise (DBSCAN)</i>. KDD, 1996.</li>
    <li>P. J. Rousseeuw. <i>Silhouettes : a graphical aid to the interpretation of cluster analysis</i>. 1987.</li>
    <li>L. Hubert, P. Arabie. <i>Comparing partitions (ARI)</i>. Journal of Classification, 1985.</li>
    <li>F. Pedregosa et al. <i>Scikit-learn : machine learning in Python</i>. JMLR, 2011.</li>
  </ol>
</section>

<!-- ANNEXE A -->
<section class="page-break">
  <span class="chap-badge">Annexe A</span>
  <h1 class="chap-title">Reproductibilité</h1>
  <h2>A.1 Organisation du projet</h2>
  <pre class="tree">dataminiing/
├── app.py                                # Application Streamlit séquentielle (7 étapes + Diaporama)
├── src/
│   ├── config.py                         # Métadonnées Équipe 10, schémas &amp; FEATURE_SETS
│   ├── data_engineering.py               # Audit 6D Polars, nettoyage %, MAD &amp; échantillonnage
│   ├── feature_engineering.py            # Variables temporelles/spatiales déterministes
│   ├── preprocessing.py                  # Pipeline fit Train seul (IQR, Z-Score, Auto-Skew, KNN)
│   ├── clustering.py                     # Profils 24h : K-Means, CAH, DBSCAN, GMM &amp; ARI
│   ├── modeling.py &amp; balancing.py        # 8 modèles ML + SMOTE/ADASYN sur Train seul
│   └── ui/                               # Pages guidées + animations + vidéo d'intro
├── notebooks/NYC_Taxi_2025_Colab_Training.ipynb
├── scripts/build_intro_video.py &amp; build_emsi_pdf_report.py
└── tests/test_pipeline.py                # 12 tests unitaires validés (0 fuite)</pre>
  <h2>A.2 Exécution</h2>
  <pre class="tree">pip install -r requirements.txt
py -3.14 -m unittest discover -s tests -v
py -3.14 -m streamlit run app.py --server.port 8501</pre>
</section>

<!-- ANNEXE B -->
<section class="page-break">
  <span class="chap-badge">Annexe B</span>
  <h1 class="chap-title">Dictionnaire des variables</h1>
  {t_dict}
</section>

</body>
</html>
"""

    html_out = REPORTS_DIR / "Rapport_Projet_Fil_Rouge_Equipe10.html"
    pdf_out = REPORTS_DIR / "Rapport_Projet_Fil_Rouge_Equipe10.pdf"
    html_out.write_text(html_content, encoding="utf-8")

    browser = _find_browser()
    if browser:
        subprocess.run(
            [
                browser,
                "--headless",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_out}",
                html_out.as_uri(),
            ],
            check=True,
            capture_output=True,
        )
        print(f"[EMSI PDF READY] {pdf_out} ({pdf_out.stat().st_size / 1024:.1f} KB)")
    else:
        print(f"[EMSI HTML READY] {html_out} (no headless browser found for PDF)")


if __name__ == "__main__":
    main()
