"""Generate a clean, structured Black & White (Noir & Blanc) academic report with monochrome figures from project artifacts."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.clustering import build_hourly_zone_profiles, compute_cluster_stability_ari, run_zone_clustering
from src.config import ARTIFACTS_DIR, PROJECT_META, resolve_parquet_path
from src.data_engineering import compare_sampling_methods, load_clean_polars

REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Global strict Black & White Matplotlib styling
plt.rcParams.update(
    {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#111111",
        "axes.labelcolor": "#111111",
        "xtick.color": "#111111",
        "ytick.color": "#111111",
        "text.color": "#111111",
        "font.family": "DejaVu Sans",
        "axes.grid": True,
        "grid.color": "#D0D0D0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
    }
)


def _img_to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load real saved audit & regression summaries
    audit = json.loads((ARTIFACTS_DIR / "data_quality_audit.json").read_text(encoding="utf-8"))
    pre_sum = json.loads((ARTIFACTS_DIR / "regression_duration_pretrip" / "summary.json").read_text(encoding="utf-8"))
    post_sum = json.loads((ARTIFACTS_DIR / "regression_duration_posttrip" / "summary.json").read_text(encoding="utf-8"))

    # 2. Run Polars cleaning, MAD sampling benchmark, and 24h clustering on the reference dataset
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

    # --- FIGURE 1: Qualite 6D + Entonnoir Nettoyage (N&B) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=220)
    dims = list(audit["quality_dimensions"].keys())
    scores = list(audit["quality_dimensions"].values())
    y_pos = np.arange(len(dims))
    ax1.barh(y_pos, scores, color="#333333", edgecolor="#000000", height=0.58)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(dims, fontsize=9.5)
    ax1.set_xlim(90, 101.5)
    ax1.set_xlabel("Score (%)")
    ax1.set_title("A. Les 6 Dimensions Qualité (Données Brutes)", fontsize=10.5, fontweight="bold")
    for idx_b, val in enumerate(scores):
        ax1.text(val + 0.15, idx_b, f"{val:.2f}%", va="center", fontsize=8.5, fontweight="bold")

    # Cleaning funnel bars
    funnel_steps = [r["etape"].split("(")[0].strip()[:26] for r in clean_log if r["lignes_restantes"] > 0]
    funnel_vals = [r["lignes_restantes"] / 1e6 for r in clean_log if r["lignes_restantes"] > 0]
    xf = np.arange(len(funnel_steps))
    ax2.bar(xf, funnel_vals, color="#555555", edgecolor="#000000", width=0.55)
    ax2.set_xticks(xf)
    ax2.set_xticklabels(funnel_steps, rotation=22, ha="right", fontsize=8)
    ax2.set_ylabel("Millions de courses")
    ax2.set_ylim(0, max(funnel_vals) * 1.15)
    ax2.set_title("B. Entonnoir de Nettoyage Polars (3,47M → 3,23M)", fontsize=10.5, fontweight="bold")
    for idx_f, val in enumerate(funnel_vals):
        ax2.text(idx_f, val + 0.06, f"{val:.2f}M", ha="center", fontsize=8, fontweight="bold")
    fig.tight_layout()
    fig1_path = FIGURES_DIR / "fig1_audit_nettoyage_nb.png"
    fig.savefig(fig1_path)
    plt.close(fig)

    # --- FIGURE 2: Comparaison Echantillonnage MAD (N&B) ---
    samp_plot = sampling_df[sampling_df["Méthode"] != "Population Complète (Référence)"].copy()
    fig, ax = plt.subplots(figsize=(9.5, 4.0), dpi=220)
    xm = np.arange(len(samp_plot))
    w = 0.36
    b1 = ax.bar(xm - w / 2, samp_plot["MAD Heures (pts %)"], width=w, color="#222222", edgecolor="#000000", label="MAD Heures (pts %)")
    b2 = ax.bar(xm + w / 2, samp_plot["MAD Jours (pts %)"], width=w, color="#CCCCCC", edgecolor="#000000", hatch="///", label="MAD Jours (pts %)")
    ax.set_xticks(xm)
    ax.set_xticklabels(samp_plot["Méthode"], fontsize=9.5)
    ax.set_ylabel("Erreur MAD (points de %, plus bas = mieux)")
    ax.set_title("Fidélité Temporelle des 4 Méthodes d'Échantillonnage Probabilistes (Ch. 03)", fontsize=11, fontweight="bold")
    ax.legend(frameon=True, edgecolor="#111111")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig2_path = FIGURES_DIR / "fig2_echantillonnage_mad_nb.png"
    fig.savefig(fig2_path)
    plt.close(fig)

    # --- FIGURE 3: Clustering Zones 24h (N&B) ---
    curves_df = clust_res["hourly_curves"]
    fig, ax = plt.subplots(figsize=(10.0, 4.2), dpi=220)
    styles = [("-", "o", "#000000"), ("--", "^", "#555555"), (":", "s", "#888888")]
    hours = np.arange(24)
    for ci, clbl in enumerate(curves_df["Cluster"].unique()):
        ls, mk, col = styles[ci % len(styles)]
        sub_c = curves_df[curves_df["Cluster"] == clbl].sort_values("Heure")
        ax.plot(
            sub_c["Heure"],
            sub_c["Part Relative (%)"],
            linestyle=ls,
            marker=mk,
            markersize=4.5,
            linewidth=2.0,
            color=col,
            label=clbl,
        )
    ax.set_xticks(hours)
    ax.set_xlabel("Heure de la journée (0h à 23h)")
    ax.set_ylabel("Part moyenne des départs (%)")
    ax.set_title(
        f"Profils Horaires 24h des Zones NYC — K-Means (Silhouette = {clust_res['silhouette']:.3f}, DB = {clust_res['davies_bouldin']:.3f})",
        fontsize=10.8,
        fontweight="bold",
    )
    ax.legend(frameon=True, edgecolor="#111111")
    fig.tight_layout()
    fig3_path = FIGURES_DIR / "fig3_clustering_zones_24h_nb.png"
    fig.savefig(fig3_path)
    plt.close(fig)

    # --- FIGURE 4: Comparaison Modeles ML Regression (N&B) ---
    pre_m = pre_sum["metrics"]
    post_m = post_sum["metrics"]
    common_models = list(dict.fromkeys(list(pre_m.keys()) + list(post_m.keys())))
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=220)

    # Left: Pre-trip MAE
    pre_names = sorted(pre_m.keys(), key=lambda k: pre_m[k]["mae"], reverse=True)
    pre_maes = [pre_m[k]["mae"] for k in pre_names]
    yp1 = np.arange(len(pre_names))
    axl.barh(yp1, pre_maes, color="#222222", edgecolor="#000000", height=0.55)
    axl.set_yticks(yp1)
    axl.set_yticklabels(pre_names, fontsize=9)
    axl.set_xlabel("MAE (minutes — plus bas = meilleur)")
    axl.set_xlim(0, max(pre_maes) * 1.18)
    axl.set_title("A. Mode Au Départ (Pre-Trip, Zéro Fuite)", fontsize=10.5, fontweight="bold")
    for idx_m, v in enumerate(pre_maes):
        axl.text(v + 0.08, idx_m, f"{v:.2f} min", va="center", fontsize=8.5, fontweight="bold")

    # Right: Post-trip MAE (all 8 course models)
    post_names = sorted(post_m.keys(), key=lambda k: post_m[k]["mae"], reverse=True)
    post_maes = [post_m[k]["mae"] for k in post_names]
    yp2 = np.arange(len(post_names))
    axr.barh(yp2, post_maes, color="#777777", edgecolor="#000000", hatch="///", height=0.58)
    axr.set_yticks(yp2)
    axr.set_yticklabels(post_names, fontsize=8.5)
    axr.set_xlabel("MAE (minutes — avec distance réelle)")
    axr.set_xlim(0, max(post_maes) * 1.2)
    axr.set_title("B. Mode A Posteriori (8 Modèles du Cours)", fontsize=10.5, fontweight="bold")
    for idx_m, v in enumerate(post_maes):
        axr.text(v + 0.08, idx_m, f"{v:.2f} min", va="center", fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig4_path = FIGURES_DIR / "fig4_modeles_duree_nb.png"
    fig.savefig(fig4_path)
    plt.close(fig)

    # 3. Build Markdown report
    clean_rows_md = "\n".join(
        f"| {r['etape']} | {r['lignes_restantes']:,} | {r['supprimees']:,} |" for r in clean_log
    )
    samp_rows_md = "\n".join(
        f"| {r['Méthode']} | {r['Effectif']:,} | {r['MAD Heures (pts %)']} | {r['MAD Jours (pts %)']} | {r['Zones Couvertes']} | {r['Durée Moy. (min)']} |"
        for _, r in sampling_df.iterrows()
    )
    clust_rows_md = "\n".join(
        f"| {r['Cluster']} | {r['Interprétation Métier']} | {r['Nb Zones']} | {r['Total Courses']:,} | {r['Top 3 Heures Pics']} |"
        for r in clust_res["cluster_summary"]
    )
    ari_md = "\n".join(
        f"| {r['Comparaison Seuils']} | {r['Zones Communes']} | {r['ARI (Adjusted Rand Index)']} |"
        for r in ari_rows
    )
    pre_rows_md = "\n".join(
        f"| {m} | {v['mae']:.3f} | {v['rmse']:.3f} | {v['r2']:.4f} |"
        for m, v in sorted(pre_m.items(), key=lambda kv: kv[1]["mae"])
    )
    post_rows_md = "\n".join(
        f"| {m} | {v['mae']:.3f} | {v['rmse']:.3f} | {v['r2']:.4f} |"
        for m, v in sorted(post_m.items(), key=lambda kv: kv[1]["mae"])
    )

    md_content = f"""# Rapport Détaillé du Projet Data Mining — {PROJECT_META['sujet']}

**Équipe :** {PROJECT_META['equipe']} ({' & '.join(PROJECT_META['membres'])})  
**Filière :** {PROJECT_META['filiere']} | **Encadrant :** {PROJECT_META['encadrant']}  
**Jeu de données de référence :** `{audit['file_name']}` ({audit['n_rows']:,} trajets × {audit['n_cols']} colonnes, {audit['file_size_mb']} Mo, mois dominant `{audit['dominant_month']}`)

---

## 1. Sujet, Problématique et Objectifs

- **Sujet :** {PROJECT_META['sujet']}
- **Problématique :** *{PROJECT_META['problematique']}*
- **Descriptif :** {PROJECT_META['descriptif']}
- **Objectifs :**
  1. {PROJECT_META['objectifs'][0]}
  2. {PROJECT_META['objectifs'][1]}
  3. {PROJECT_META['objectifs'][2]}
  4. {PROJECT_META['objectifs'][3]}

---

## 2. Jeu de Données de Référence (`yellow_tripdata_2025-01`)

| Caractéristique | Valeur Observée |
|---|---|
| Fichier source | `{audit['file_name']}` ({audit['file_size_mb']} Mo) |
| Volume brut | {audit['n_rows']:,} courses × {audit['n_cols']} variables |
| Zones de départ distinctes | {audit['n_zones_pu']} zones TLC |
| Doublons exacts | {audit['n_duplicates']:,} |
| Lignes MNAR (`payment_type == 0`, 5 champs nuls) | {audit['anomalies']['flex_fare_mnar_rows']:,} ({audit['anomalies']['flex_fare_mnar_rows']/audit['n_rows']*100:.2f} %) |
| Sentinelles détectées | {audit['anomalies']['ratecode_99']:,} (`RatecodeID=99`), {audit['anomalies']['zero_passengers']:,} (`passenger_count=0`) |

---

## 3. Étape 1 & Étape 2 — Collecte, Audit Qualité (6D) et Nettoyage Paramétrable

Les 6 dimensions qualité mesurées sur les données brutes via Polars sont : Complétude (`{audit['quality_dimensions']['Complétude']}%`), Exactitude (`{audit['quality_dimensions']['Exactitude']}%`), Validité (`{audit['quality_dimensions']['Validité']}%`), Cohérence (`{audit['quality_dimensions']['Cohérence']}%`), Unicité (`{audit['quality_dimensions']['Unicité']}%`) et Actualité (`{audit['quality_dimensions']['Actualité']}%`).

| Étape de Nettoyage (Règles Fixes Avant Split) | Lignes Restantes | Lignes Écartées |
|---|---:|---:|
{clean_rows_md}

![Audit Qualité et Entonnoir de Nettoyage](figures/fig1_audit_nettoyage_nb.png)

---

## 4. Étape 3 — Échantillonnage Probabiliste Justifié (Chapitre 03)

Afin d'entraîner des modèles coûteux (k-NN, SVR, Random Forest) sans saturer la mémoire tout en préservant fidèlement les cycles horaires et hebdomadaires, quatre méthodes probabilistes ont été comparées face à la population nettoyée via le critère **MAD (Mean Absolute Difference)**.

| Méthode | Effectif | MAD Heures (pts %) | MAD Jours (pts %) | Zones Couvertes | Durée Moy. (min) |
|---|---:|---:|---:|---:|---:|
{samp_rows_md}

![Comparaison MAD des 4 Méthodes d'Échantillonnage](figures/fig2_echantillonnage_mad_nb.png)

---

## 5. Étape 4 — Prétraitement & Sélection Sans Fuite de Données (Chapitre 02)

1. **Séparation stricte Train (80 %) / Test (20 %)** avant tout calcul statistique (split aléatoire ou chronologique Jours 1–24 vs Jours 25–31).
2. **Traitement des valeurs extrêmes & manquantes sur `X_train` uniquement :** plafonnement IQR / Z-Score, imputation paramétrable (**Médiane**, **Moyenne**, **Auto-Skew**, **Mode**, **Constante « Inconnue »**, **KNNImputer** + indicateur binaire MNAR).
3. **Encodage & Mise à l'échelle :** `TargetEncoder` sur les paires Origine–Destination (`PULocationID`, `DOLocationID`, `pu_do_pair`), `OneHotEncoder`, et `StandardScaler` / `MinMaxScaler` / `RobustScaler`.

---

## 6. Étape 5 — Regroupement des Zones par Profil Horaire 24h (Chapitre 06)

Chaque zone NYC (`≥ 50` courses) est représentée par sa distribution relative sur 24 heures (`h_00` à `h_23`), normalisée puis regroupée sans ACP (K-Means, CAH, DBSCAN, GMM).

| Cluster | Interprétation | Nb Zones | Total Courses | Top 3 Heures Pics |
|---|---|---:|---:|---|
{clust_rows_md}

**Stabilité ARI (Adjusted Rand Index) :**

| Comparaison Seuils | Zones Communes | ARI |
|---|---:|---:|
{ari_md}

![Profils Horaires 24h des Zones NYC](figures/fig3_clustering_zones_24h_nb.png)

---

## 7. Étape 6 — Modèles de Machine Learning du Cours (Chapitres 05 & 04)

### A. Prédiction de la Durée au Départ (Mode Pre-Trip — Zéro Fuite : sans distance ni tarif)

| Modèle | MAE (min) | RMSE (min) | R² |
|---|---:|---:|---:|
{pre_rows_md}

### B. Prédiction A Posteriori (Mode Post-Trip — 8 Modèles avec `trip_distance`)

| Modèle | MAE (min) | RMSE (min) | R² |
|---|---:|---:|---:|
{post_rows_md}

![Comparaison des Modèles ML Durée](figures/fig4_modeles_duree_nb.png)

---

## 8. Étape 7 — Validation, Limites et Conclusions

- **Déterminants principaux de la durée :** la paire Origine–Destination (`pu_do_pair`), les zones de départ/arrivée et l'heure de prise en charge (prouvé par importance par permutation).
- **Limites méthodologiques :** analyse restreinte à un seul mois (`2025-01`), absence de données météo/travaux/trafic temps réel, et distinction stricte entre dépendance prédictive et causalité.
"""

    md_path = REPORTS_DIR / "Rapport_Projet_Equipe10_NB.md"
    md_path.write_text(md_content, encoding="utf-8")

    # 4. Build crisp printable Black & White HTML document with embedded PNGs
    def _tbl(headers: list[str], rows_list: list[list[str]]) -> str:
        ths = "".join(f"<th>{h}</th>" for h in headers)
        trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows_list)
        return f"<table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>"

    t_clean = _tbl(
        ["Étape de Nettoyage", "Lignes Restantes", "Supprimées"],
        [[r["etape"], f"{r['lignes_restantes']:,}", f"{r['supprimees']:,}"] for r in clean_log],
    )
    t_samp = _tbl(
        ["Méthode", "Effectif", "MAD Heures (%)", "MAD Jours (%)", "Zones Couvertes", "Durée Moy. (min)"],
        [[str(r["Méthode"]), f"{r['Effectif']:,}", str(r["MAD Heures (pts %)"]), str(r["MAD Jours (pts %)"]), str(r["Zones Couvertes"]), str(r["Durée Moy. (min)"])] for _, r in sampling_df.iterrows()],
    )
    t_clust = _tbl(
        ["Cluster", "Interprétation", "Nb Zones", "Total Courses", "Top 3 Heures Pics"],
        [[str(r["Cluster"]), r["Interprétation Métier"], str(r["Nb Zones"]), f"{r['Total Courses']:,}", r["Top 3 Heures Pics"]] for r in clust_res["cluster_summary"]],
    )
    t_pre = _tbl(
        ["Modèle (Au Départ — Sans Distance)", "MAE (min)", "RMSE (min)", "R²"],
        [[m, f"{v['mae']:.3f}", f"{v['rmse']:.3f}", f"{v['r2']:.4f}"] for m, v in sorted(pre_m.items(), key=lambda kv: kv[1]["mae"])],
    )
    t_post = _tbl(
        ["Modèle (A Posteriori — Avec Distance)", "MAE (min)", "RMSE (min)", "R²"],
        [[m, f"{v['mae']:.3f}", f"{v['rmse']:.3f}", f"{v['r2']:.4f}"] for m, v in sorted(post_m.items(), key=lambda kv: kv[1]["mae"])],
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>Rapport Noir &amp; Blanc — Équipe 10 — Taxis de New York</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    font-family: Georgia, 'Times New Roman', serif;
    background: #FFFFFF;
    color: #111111;
    max-width: 960px;
    margin: 32px auto;
    padding: 0 24px 48px 24px;
    line-height: 1.55;
    font-size: 14.5px;
  }}
  .print-btn {{
    float: right;
    background: #111111;
    color: #FFFFFF;
    border: 1px solid #111111;
    padding: 7px 14px;
    cursor: pointer;
    font-family: Arial, sans-serif;
    font-size: 12.5px;
    font-weight: 700;
  }}
  header {{
    border-top: 3px solid #111111;
    border-bottom: 2px solid #111111;
    padding: 16px 0;
    margin-bottom: 22px;
  }}
  h1 {{ margin: 0 0 6px 0; font-size: 23px; font-family: Arial, sans-serif; text-transform: uppercase; letter-spacing: 0.4px; }}
  .meta {{ font-size: 13.5px; color: #333333; }}
  h2 {{
    font-family: Arial, sans-serif;
    font-size: 16px;
    border-bottom: 1.5px solid #111111;
    padding-bottom: 4px;
    margin-top: 26px;
    text-transform: uppercase;
  }}
  h3 {{ font-family: Arial, sans-serif; font-size: 14px; margin-top: 16px; }}
  .box {{
    border: 1px solid #111111;
    padding: 12px 15px;
    margin: 12px 0;
    background: #FAFAFA;
  }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0 18px 0; font-family: Arial, sans-serif; font-size: 12.5px; }}
  th, td {{ border: 1px solid #222222; padding: 6px 9px; text-align: left; }}
  th {{ background: #EAEAEA; font-weight: 700; }}
  tr:nth-child(even) td {{ background: #F8F8F8; }}
  figure {{ margin: 16px 0; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 100%; border: 1px solid #222222; }}
  figcaption {{ font-size: 12px; color: #333333; margin-top: 5px; font-style: italic; }}
  @media print {{
    .print-btn {{ display: none; }}
    body {{ margin: 0; padding: 0; max-width: 100%; }}
    h2 {{ page-break-after: avoid; }}
  }}
</style>
</head>
<body>
<button class="print-btn" onclick="window.print()">Imprimer / Sauvegarder PDF</button>
<header>
  <h1>Rapport de Projet Data Mining — {PROJECT_META['sujet']}</h1>
  <div class="meta">
    <b>{PROJECT_META['equipe']}</b> : {' &amp; '.join(PROJECT_META['membres'])} |
    <b>Filière :</b> {PROJECT_META['filiere']} |
    <b>Encadrant :</b> {PROJECT_META['encadrant']}<br/>
    <b>Dataset de référence :</b> {audit['file_name']} ({audit['n_rows']:,} courses × {audit['n_cols']} colonnes, {audit['file_size_mb']} Mo, mois {audit['dominant_month']})
  </div>
</header>

<h2>1. Sujet, Problématique et Objectifs</h2>
<div class="box">
  <b>Problématique :</b> {PROJECT_META['problematique']}<br/><br/>
  <b>Descriptif :</b> {PROJECT_META['descriptif']}
</div>
<ul>
  {''.join(f'<li>{o}</li>' for o in PROJECT_META['objectifs'])}
</ul>

<h2>2. Collecte, Jeu de Données &amp; Audit Qualité (Étapes 1–2)</h2>
<p>Le jeu de données brut comprend <b>{audit['n_rows']:,}</b> trajets répartis sur <b>{audit['n_zones_pu']}</b> zones de départ. L'audit Polars met en évidence <b>{audit['n_duplicates']:,}</b> doublons exacts, <b>{audit['anomalies']['non_positive_duration']:,}</b> durées ≤ 0 min, <b>{audit['anomalies']['non_positive_distance']:,}</b> distances ≤ 0, <b>{audit['anomalies']['ratecode_99'] + audit['anomalies']['zero_passengers']:,}</b> codes sentinelles, et <b>{audit['anomalies']['flex_fare_mnar_rows']:,}</b> courses Flex Fare (15,54 %) présentant 5 valeurs manquantes structurées (MNAR).</p>
{t_clean}
<figure>
  <img src="data:image/png;base64,{_img_to_b64(fig1_path)}" alt="Figure 1"/>
  <figcaption>Figure 1 — Scores des 6 dimensions qualité et entonnoir de nettoyage déterministe Polars.</figcaption>
</figure>

<h2>3. Échantillonnage Probabiliste Justifié (Étape 3 — Chapitre 03)</h2>
<p>Pour entraîner les algorithmes coûteux (k-NN, SVR, Random Forest) sans saturer la mémoire vive tout en conservant la structure horaire et hebdomadaire, quatre tirages probabilistes ont été comparés par l'écart absolu moyen (MAD).</p>
{t_samp}
<figure>
  <img src="data:image/png;base64,{_img_to_b64(fig2_path)}" alt="Figure 2"/>
  <figcaption>Figure 2 — Comparaison de l'erreur MAD temporelle des 4 méthodes d'échantillonnage.</figcaption>
</figure>

<h2>4. Prétraitement Anti-Fuite &amp; Sélection (Étape 4 — Chapitre 02)</h2>
<p>Conformément à la règle d'or anti-fuite, la séparation <b>Train (80 %) / Test (20 %)</b> précède tout calcul statistique. Les bornes d'outliers (IQR / Z-Score), l'imputation (Médiane, Moyenne, Auto-Skew, Mode/« Inconnue », KNN), l'encodage TargetEncoder des paires Origine–Destination et la standardisation sont appris exclusivement sur <code>X_train</code>.</p>

<h2>5. Clustering des Zones par Profil Horaire 24h (Étape 5 — Chapitre 06)</h2>
<p>Chaque zone (≥ 50 courses) est décrite par sa distribution relative sur 24 heures (<code>h_00..h_23</code>) et segmentée sans ACP (K-Means, CAH, DBSCAN, GMM). La stabilité est contrôlée par l'indice ARI entre seuils de filtrage (30, 50 et 100 courses).</p>
{t_clust}
<figure>
  <img src="data:image/png;base64,{_img_to_b64(fig3_path)}" alt="Figure 3"/>
  <figcaption>Figure 3 — Courbes horaires 24h des clusters de zones NYC obtenus par K-Means.</figcaption>
</figure>

<h2>6. Modèles de Machine Learning &amp; Résultats (Étape 6 — Chapitres 05 &amp; 04)</h2>
<h3>6.1 Modèles Au Départ (Pre-Trip, sans distance ni tarif — zéro fuite)</h3>
{t_pre}
<h3>6.2 Modèles A Posteriori (Post-Trip, avec distance réelle)</h3>
{t_post}
<figure>
  <img src="data:image/png;base64,{_img_to_b64(fig4_path)}" alt="Figure 4"/>
  <figcaption>Figure 4 — Erreur moyenne absolue (MAE) des modèles du cours en modes Pre-Trip et Post-Trip.</figcaption>
</figure>

<h2>7. Validation, Déterminants et Limites (Étape 7)</h2>
<ul>
  <li><b>Déterminants majeurs :</b> couple Origine–Destination (<code>pu_do_pair</code>), zones de départ/arrivée et heure de prise en charge.</li>
  <li><b>Limites :</b> périmètre d'un seul mois (janvier 2025), absence de variables météo/travaux/trafic temps réel, et corrélation prédictive non causale.</li>
</ul>
</body>
</html>
"""

    html_path = REPORTS_DIR / "Rapport_Projet_Equipe10_NB.html"
    html_path.write_text(html_doc, encoding="utf-8")
    print(f"[REPORT READY] {md_path} & {html_path} (4 B&W figures in {FIGURES_DIR})")


if __name__ == "__main__":
    main()
