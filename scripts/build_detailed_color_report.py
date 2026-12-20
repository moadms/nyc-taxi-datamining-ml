"""Generate a comprehensive, richly detailed COLOR academic report with 6 analytical Matplotlib figures."""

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
from src.course_catalog import COURSE_SECTIONS
from src.data_engineering import compare_sampling_methods, load_clean_polars

REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures_color"

# Rich modern editorial color palette
PALETTE = {
    "emerald": "#0D5C34",
    "emerald_light": "#10B981",
    "gold": "#D97706",
    "amber": "#F59E0B",
    "navy": "#1E3A8A",
    "teal": "#0F766E",
    "coral": "#DC2626",
    "slate": "#475569",
    "bg": "#FFFFFF",
}

plt.rcParams.update(
    {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FAFDFB",
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": "#0F172A",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
        "font.family": "DejaVu Sans",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    }
)


def _img_to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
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

    profiles_df, zone_meta = build_hourly_zone_profiles(df_pl, min_trips=50, norm_mode="l1_pct")
    clust_res = run_zone_clustering(profiles_df, algorithm="kmeans", n_clusters=2, scale_method="standard")
    ari_rows = compute_cluster_stability_ari(df_pl, ref_threshold=30, alt_thresholds=(50, 100), n_clusters=2)
    del df_pl

    # --- FIGURE 1: 6 Dimensions Qualite + Entonnoir Nettoyage (Couleur) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=220)
    dims = list(audit["quality_dimensions"].keys())
    scores = list(audit["quality_dimensions"].values())
    dim_colors = [PALETTE["emerald"] if s >= 99 else (PALETTE["teal"] if s >= 97 else PALETTE["gold"]) for s in scores]
    y_pos = np.arange(len(dims))
    ax1.barh(y_pos, scores, color=dim_colors, edgecolor="#0F172A", linewidth=0.6, height=0.58)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(dims, fontsize=9.5, fontweight="bold")
    ax1.set_xlim(90, 101.8)
    ax1.set_xlabel("Score Qualité (%)")
    ax1.set_title("A. Les 6 Dimensions Qualité (Jeu Brut)", fontsize=11, fontweight="bold", color=PALETTE["emerald"])
    for idx_b, val in enumerate(scores):
        ax1.text(val + 0.15, idx_b, f"{val:.2f}%", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")

    funnel_steps = [r["etape"].split("(")[0].strip()[:26] for r in clean_log if r["lignes_restantes"] > 0]
    funnel_vals = [r["lignes_restantes"] / 1e6 for r in clean_log if r["lignes_restantes"] > 0]
    xf = np.arange(len(funnel_steps))
    bar_cols = plt.cm.Greens(np.linspace(0.85, 0.45, len(funnel_steps)))
    ax2.bar(xf, funnel_vals, color=bar_cols, edgecolor=PALETTE["emerald"], linewidth=0.8, width=0.56)
    ax2.set_xticks(xf)
    ax2.set_xticklabels(funnel_steps, rotation=22, ha="right", fontsize=8.2)
    ax2.set_ylabel("Volume (Millions de courses)")
    ax2.set_ylim(0, max(funnel_vals) * 1.16)
    ax2.set_title("B. Entonnoir de Nettoyage Polars (3,47M → 3,23M)", fontsize=11, fontweight="bold", color=PALETTE["emerald"])
    for idx_f, val in enumerate(funnel_vals):
        ax2.text(idx_f, val + 0.06, f"{val:.2f}M", ha="center", fontsize=8.2, fontweight="bold")
    fig.tight_layout()
    fig1_path = FIGURES_DIR / "fig1_audit_nettoyage_color.png"
    fig.savefig(fig1_path)
    plt.close(fig)

    # --- FIGURE 2: Echantillonnage Probabiliste MAD & Couverture Zones (Couleur) ---
    samp_plot = sampling_df[sampling_df["Méthode"] != "Population Complète (Référence)"].copy()
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=220)
    xm = np.arange(len(samp_plot))
    w = 0.36
    b1 = axl.bar(xm - w / 2, samp_plot["MAD Heures (pts %)"], width=w, color=PALETTE["navy"], edgecolor="#0F172A", label="MAD Heures (pts %)")
    b2 = axl.bar(xm + w / 2, samp_plot["MAD Jours (pts %)"], width=w, color=PALETTE["amber"], edgecolor="#0F172A", label="MAD Jours (pts %)")
    axl.set_xticks(xm)
    axl.set_xticklabels(samp_plot["Méthode"], rotation=12, ha="right", fontsize=8.8)
    axl.set_ylabel("Erreur MAD (pts %, plus bas = meilleur)")
    axl.set_title("A. Erreur Temporelle MAD par Méthode (Ch. 03)", fontsize=10.8, fontweight="bold", color=PALETTE["navy"])
    axl.legend(frameon=True)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axl.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    cov_pcts = [float(str(z).split("/")[0]) / float(str(z).split("/")[1]) * 100 for z in samp_plot["Zones Couvertes"]]
    cov_cols = [PALETTE["coral"] if c < 30 else PALETTE["teal"] for c in cov_pcts]
    b3 = axr.bar(xm, cov_pcts, color=cov_cols, edgecolor="#0F172A", width=0.52)
    axr.set_xticks(xm)
    axr.set_xticklabels(samp_plot["Méthode"], rotation=12, ha="right", fontsize=8.8)
    axr.set_ylim(0, 108)
    axr.set_ylabel("Zones NYC Couvertes (%)")
    axr.set_title("B. Couverture Spatiale des Zones (230 zones réf.)", fontsize=10.8, fontweight="bold", color=PALETTE["teal"])
    for bar, v in zip(b3, cov_pcts):
        axr.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    fig.tight_layout()
    fig2_path = FIGURES_DIR / "fig2_echantillonnage_mad_color.png"
    fig.savefig(fig2_path)
    plt.close(fig)

    # --- FIGURE 3: Clustering Zones 24h + Coude / Silhouette (Couleur) ---
    curves_df = clust_res["hourly_curves"]
    k_df = clust_res["k_range_df"]
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(12.4, 4.4), dpi=220)
    c_styles = [(PALETTE["emerald"], "-o"), (PALETTE["gold"], "--^"), (PALETTE["navy"], ":s")]
    for ci, clbl in enumerate(curves_df["Cluster"].unique()):
        col, fmt = c_styles[ci % len(c_styles)]
        sub_c = curves_df[curves_df["Cluster"] == clbl].sort_values("Heure")
        axl.plot(sub_c["Heure"], sub_c["Part Relative (%)"], fmt, linewidth=2.3, markersize=5, color=col, label=clbl)
        axl.fill_between(sub_c["Heure"], sub_c["Part Relative (%)"], alpha=0.08, color=col)
    axl.set_xticks(range(0, 24, 2))
    axl.set_xlabel("Heure de la journée (0h–23h)")
    axl.set_ylabel("Part moyenne des départs (%)")
    axl.set_title("A. Profils Horaires 24h des Clusters (K-Means)", fontsize=10.8, fontweight="bold", color=PALETTE["emerald"])
    axl.legend(fontsize=8.3, frameon=True)

    axr_twin = axr.twinx()
    l1 = axr.plot(k_df["K"], k_df["Inertie"], "-o", color=PALETTE["navy"], linewidth=2.2, label="Inertie (Coude)")
    l2 = axr_twin.plot(k_df["K"], k_df["Silhouette"], "--s", color=PALETTE["coral"], linewidth=2.2, label="Score Silhouette")
    axr.set_xlabel("Nombre de clusters K")
    axr.set_ylabel("Inertie intra-classe", color=PALETTE["navy"])
    axr_twin.set_ylabel("Score Silhouette", color=PALETTE["coral"])
    axr.set_title("B. Choix Optimal de K (Coude & Silhouette)", fontsize=10.8, fontweight="bold", color=PALETTE["navy"])
    lines_k = l1 + l2
    labels_k = [ln.get_label() for ln in lines_k]
    axr.legend(lines_k, labels_k, loc="center right", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig3_path = FIGURES_DIR / "fig3_clustering_zones_24h_color.png"
    fig.savefig(fig3_path)
    plt.close(fig)

    # --- FIGURE 4: Comparaison Modeles ML Regression Pre-Trip vs Post-Trip (Couleur) ---
    pre_m = pre_sum["metrics"]
    post_m = post_sum["metrics"]
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=220)

    pre_names = sorted(pre_m.keys(), key=lambda k: pre_m[k]["mae"], reverse=True)
    pre_maes = [pre_m[k]["mae"] for k in pre_names]
    pre_r2s = [pre_m[k]["r2"] for k in pre_names]
    pre_cols = [PALETTE["emerald"] if i == len(pre_names) - 1 else PALETTE["teal"] for i in range(len(pre_names))]
    yp1 = np.arange(len(pre_names))
    axl.barh(yp1, pre_maes, color=pre_cols, edgecolor="#0F172A", height=0.52)
    axl.set_yticks(yp1)
    axl.set_yticklabels(pre_names, fontsize=9.2, fontweight="bold")
    axl.set_xlabel("MAE (minutes — plus bas = meilleur)")
    axl.set_xlim(0, max(pre_maes) * 1.28)
    axl.set_title("A. Mode Au Départ (Pre-Trip, Zéro Fuite)", fontsize=10.8, fontweight="bold", color=PALETTE["emerald"])
    for idx_m, (v, r2v) in enumerate(zip(pre_maes, pre_r2s)):
        axl.text(v + 0.08, idx_m, f"{v:.2f} min (R²={r2v:.3f})", va="center", fontsize=8.3, fontweight="bold")

    post_names = sorted(post_m.keys(), key=lambda k: post_m[k]["mae"], reverse=True)
    post_maes = [post_m[k]["mae"] for k in post_names]
    post_r2s = [post_m[k]["r2"] for k in post_names]
    post_cols = [PALETTE["navy"] if i >= len(post_names) - 2 else "#3B82F6" for i in range(len(post_names))]
    yp2 = np.arange(len(post_names))
    axr.barh(yp2, post_maes, color=post_cols, edgecolor="#0F172A", height=0.56)
    axr.set_yticks(yp2)
    axr.set_yticklabels(post_names, fontsize=8.6, fontweight="bold")
    axr.set_xlabel("MAE (minutes — avec trip_distance)")
    axr.set_xlim(0, max(post_maes) * 1.32)
    axr.set_title("B. Mode A Posteriori (8 Modèles du Cours)", fontsize=10.8, fontweight="bold", color=PALETTE["navy"])
    for idx_m, (v, r2v) in enumerate(zip(post_maes, post_r2s)):
        axr.text(v + 0.07, idx_m, f"{v:.2f} min (R²={r2v:.3f})", va="center", fontsize=8.0, fontweight="bold")
    fig.tight_layout()
    fig4_path = FIGURES_DIR / "fig4_modeles_duree_color.png"
    fig.savefig(fig4_path)
    plt.close(fig)

    # --- FIGURE 5: Generalisation Train R2 vs Test R2 & Temps Entrainement (Couleur) ---
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=220)
    names_8 = list(post_m.keys())
    x8 = np.arange(len(names_8))
    tr_r2 = [post_m[n]["train_r2"] for n in names_8]
    te_r2 = [post_m[n]["r2"] for n in names_8]
    axl.bar(x8 - 0.18, tr_r2, width=0.35, color=PALETTE["amber"], edgecolor="#0F172A", label="R² Train")
    axl.bar(x8 + 0.18, te_r2, width=0.35, color=PALETTE["emerald"], edgecolor="#0F172A", label="R² Test")
    axl.set_xticks(x8)
    axl.set_xticklabels([n.replace(" Regressor", "") for n in names_8], rotation=22, ha="right", fontsize=8.2)
    axl.set_ylim(0.5, 1.0)
    axl.set_ylabel("Coefficient R²")
    axl.set_title("A. Contrôle du Surapprentissage (Train vs Test R²)", fontsize=10.5, fontweight="bold", color=PALETTE["emerald"])
    axl.legend(frameon=True)

    times_s = [post_m[n]["train_time_s"] for n in names_8]
    t_cols = [PALETTE["coral"] if t > 3 else PALETTE["teal"] for t in times_s]
    b_t = axr.bar(x8, times_s, color=t_cols, edgecolor="#0F172A", width=0.52)
    axr.set_xticks(x8)
    axr.set_xticklabels([n.replace(" Regressor", "") for n in names_8], rotation=22, ha="right", fontsize=8.2)
    axr.set_ylabel("Temps d'entraînement (secondes)")
    axr.set_title("B. Coût de Calcul par Algorithme (secondes)", fontsize=10.5, fontweight="bold", color=PALETTE["teal"])
    for bar, tv in zip(b_t, times_s):
        axr.text(bar.get_x() + bar.get_width() / 2, tv + 0.25, f"{tv:.2f}s", ha="center", fontsize=8.0, fontweight="bold")
    fig.tight_layout()
    fig5_path = FIGURES_DIR / "fig5_overfit_temps_color.png"
    fig.savefig(fig5_path)
    plt.close(fig)

    # --- FIGURE 6: Importance des Variables (Pre-Trip & Post-Trip) ---
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(12.4, 4.4), dpi=220)
    pre_imp_key = "HistGradientBoosting" if "HistGradientBoosting" in pre_sum["importances"] else next(iter(pre_sum["importances"]))
    imp_pre = pd.DataFrame(pre_sum["importances"][pre_imp_key]).head(10).iloc[::-1]
    axl.barh(imp_pre["Variable"], imp_pre["Importance"], color=PALETTE["emerald_light"], edgecolor=PALETTE["emerald"], height=0.6)
    axl.set_xlabel("Importance")
    axl.set_title(f"A. Déterminants Durée Au Départ ({pre_imp_key})", fontsize=10.5, fontweight="bold", color=PALETTE["emerald"])

    post_imp_key = "HistGradientBoosting" if "HistGradientBoosting" in post_sum["importances"] else next(iter(post_sum["importances"]))
    imp_post = pd.DataFrame(post_sum["importances"][post_imp_key]).head(10).iloc[::-1]
    axr.barh(imp_post["Variable"], imp_post["Importance"], color=PALETTE["navy"], edgecolor="#0F172A", height=0.6)
    axr.set_xlabel("Importance")
    axr.set_title(f"B. Déterminants Durée A Posteriori ({post_imp_key})", fontsize=10.5, fontweight="bold", color=PALETTE["navy"])
    fig.tight_layout()
    fig6_path = FIGURES_DIR / "fig6_importance_variables_color.png"
    fig.savefig(fig6_path)
    plt.close(fig)

    # Build rich detail tables
    schema_rows_md = "\n".join(
        f"| `{v['Colonne']}` | `{v['Type Polars']}` | {v['Manquants (%)']} % | {v['Rôle KDD']} |"
        for v in audit["variable_roles"]
    )
    anom = audit["anomalies"]
    anom_rows_md = "\n".join(
        [
            f"| Durées ≤ 0 min (négatives ou nulles) | {anom['non_positive_duration']:,} | Erreur d'horodatage / courses annulées |",
            f"| Durées extrêmes (> 180 min) | {anom['extreme_duration_gt180']:,} | Compteurs non fermés |",
            f"| Distances ≤ 0 miles | {anom['non_positive_distance']:,} | Capteur GPS inactif / courses fixes |",
            f"| Vitesses irréalistes (> 80 mph) | {anom['extreme_speed_gt80']:,} | Incohérence distance/durée |",
            f"| Tarifs ≤ 0 $ (`fare_amount`) | {anom['non_positive_fare']:,} | Annulations ou litiges |",
            f"| Sentinelle `RatecodeID == 99` | {anom['ratecode_99']:,} | Faux code converti en `NaN` |",
            f"| Sentinelle `passenger_count == 0` | {anom['zero_passengers']:,} | Faux zéro converti en `NaN` |",
            f"| Manquants structurés MNAR (`payment_type == 0`) | {anom['flex_fare_mnar_rows']:,} | 5 colonnes nulles simultanément (15.54 %) |",
        ]
    )
    clean_rows_md = "\n".join(
        f"| {r['etape']} | {r['lignes_restantes']:,} | {r['supprimees']:,} |" for r in clean_log
    )
    samp_rows_md = "\n".join(
        f"| {r['Méthode']} | {r['Effectif']:,} | {r['MAD Heures (pts %)']} | {r['MAD Jours (pts %)']} | {r['Zones Couvertes']} | {r['Durée Moy. (min)']} |"
        for _, r in sampling_df.iterrows()
    )
    clust_rows_md = "\n".join(
        f"| {r['Cluster']} | {r['Interprétation Métier']} | {r['Nb Zones']} | {r['Total Courses']:,} | {r['Durée Moy. (min)']} min | {r['Top 3 Heures Pics']} | {r['Zones Représentatives']} |"
        for r in clust_res["cluster_summary"]
    )
    ari_md = "\n".join(
        f"| {r['Comparaison Seuils']} | {r['Zones Communes']} | {r['ARI (Adjusted Rand Index)']} |"
        for r in ari_rows
    )
    pre_rows_md = "\n".join(
        f"| {m} | {v['mae']:.3f} | {v['rmse']:.3f} | {v['r2']:.4f} | {v['median_ae']:.3f} | {v['train_r2']:.4f} | {v['overfit_gap_r2']:.4f} | {v['train_time_s']:.3f} s |"
        for m, v in sorted(pre_m.items(), key=lambda kv: kv[1]["mae"])
    )
    post_rows_md = "\n".join(
        f"| {m} | {v['mae']:.3f} | {v['rmse']:.3f} | {v['r2']:.4f} | {v['median_ae']:.3f} | {v['train_r2']:.4f} | {v['overfit_gap_r2']:.4f} | {v['train_time_s']:.3f} s |"
        for m, v in sorted(post_m.items(), key=lambda kv: kv[1]["mae"])
    )
    reg_models_desc_md = "\n".join(
        f"| **{it['Technique']}** | {it['Définition Simple']} | {it['Exemple']} |"
        for it in COURSE_SECTIONS["regression_models"]["items"]
    )
    clust_models_desc_md = "\n".join(
        f"| **{it['Technique']}** | {it['Définition Simple']} | {it['Exemple']} |"
        for it in COURSE_SECTIONS["clustering"]["items"]
    )

    md_text = f"""# Rapport Détaillé du Projet Data Mining — {PROJECT_META['sujet']}

**Équipe :** {PROJECT_META['equipe']} ({' & '.join(PROJECT_META['membres'])})  
**Filière :** {PROJECT_META['filiere']} | **Encadrant :** {PROJECT_META['encadrant']}  
**Dataset de référence :** `{audit['file_name']}` (`{audit['n_rows']:,}` trajets × `{audit['n_cols']}` colonnes, `{audit['file_size_mb']}` Mo, mois `{audit['dominant_month']}`)

---

## 1. Cadre Académique : Sujet, Problématique et Objectifs

- **Sujet officiel :** {PROJECT_META['sujet']}
- **Problématique :** *{PROJECT_META['problematique']}*
- **Descriptif :** {PROJECT_META['descriptif']}
- **Objectifs détaillés :**
  1. {PROJECT_META['objectifs'][0]}
  2. {PROJECT_META['objectifs'][1]}
  3. {PROJECT_META['objectifs'][2]}
  4. {PROJECT_META['objectifs'][3]}

---

## 2. Jeu de Données de Référence & Dictionnaire des Variables

Le fichier `{audit['file_name']}` provient de la *NYC Taxi & Limousine Commission (TLC)* pour janvier 2025 (`{audit['pickup_min']}` → `{audit['pickup_max']}`), couvrant `{audit['n_zones_pu']}` zones géographiques.

| Variable | Type Polars | Manquants (%) | Rôle dans le Pipeline KDD |
|---|---|---:|---|
{schema_rows_md}

---

## 3. Étape 1 & Étape 2 — Collecte, Audit Qualité 6D & Nettoyage Paramétrable

### 3.1 Anomalies Diagnostiquées avant Nettoyage

| Type d'Anomalie | Volume Détecté | Origine Technique |
|---|---:|---|
{anom_rows_md}

### 3.2 Entonnoir de Nettoyage Déterministe (Avant Split — Zéro Fuite)

Conformément au Chapitre 02, aucune statistique globale (moyenne, médiane, bornes IQR) n'est apprise avant le split. Seules des règles physiques fixes et des seuils de pourcentage (`%`) de valeurs manquantes paramétrables sont appliqués via Polars :

| Étape de Nettoyage | Lignes Restantes | Lignes Écartées |
|---|---:|---:|
{clean_rows_md}

![Audit Qualité 6D et Entonnoir de Nettoyage](figures_color/fig1_audit_nettoyage_color.png)

---

## 4. Étape 3 — Échantillonnage Probabiliste Justifié par l'Erreur MAD (Chapitre 03)

Traiter `3 232 342` courses directement sature la mémoire et ralentit les algorithmes en $O(N^2)$ (k-NN, SVR). L'échantillonnage **Stratifié Proportionnel (Heure × Jour)** préserve la distribution temporelle avec une erreur **MAD Heures = `0.0027` pts %** et **MAD Jours = `0.0038` pts %**, nettement inférieure aux trois autres tirages probabilistes :

| Méthode Probabiliste | Effectif | MAD Heures (pts %) | MAD Jours (pts %) | Zones Couvertes | Durée Moy. (min) |
|---|---:|---:|---:|---:|---:|
{samp_rows_md}

![Comparaison MAD et Couverture Spatiale](figures_color/fig2_echantillonnage_mad_color.png)

---

## 5. Étape 4 — Prétraitement Anti-Fuite, Imputation & Sélection (Chapitre 02)

1. **Règle d'or Anti-Fuite :** séparation stricte **Train (80 %) / Test (20 %)** (aléatoire ou chronologique Jours 1–24 vs Jours 25–31) avant tout calcul statistique.
2. **Traitement des Outliers (Train seul) :** plafonnement IQR (`[Q1 − k·IQR ; Q3 + k·IQR]`) ou Z-Score (`μ ± k·σ`).
3. **Imputation paramétrable (Train seul) :** Médiane (distributions asymétriques), Moyenne (symétriques), **Auto-Skew** (sélection automatique Moyenne vs Médiane selon `|skewness|`), Mode, Constante (`« Inconnue »`), ou **KNNImputer** + indicateur binaire MNAR (`MissingIndicator`).
4. **Encodage & Sélection :** `TargetEncoder` out-of-fold sur (`PULocationID`, `DOLocationID`, `pu_do_pair`), `OneHotEncoder`, `StandardScaler`/`RobustScaler`, et consensus de sélection (Information Mutuelle, ANOVA F-Score, RFE, Lasso L1, Random Forest).

---

## 6. Étape 5 — Clustering des Zones par Profil Horaire 24h (Chapitre 06)

### 6.1 Explication & Exemples des Algorithmes Implémentés (Sans ACP)

| Algorithme / Métrique | Explication Simple | Exemple Concret NYC Taxi |
|---|---|---|
{clust_models_desc_md}

### 6.2 Résultats K-Means (`K = 2`, Silhouette = `{clust_res['silhouette']:.4f}`, Davies-Bouldin = `{clust_res['davies_bouldin']:.4f}`)

| Cluster | Interprétation | Nb Zones | Total Courses | Durée Moy. | Top 3 Heures Pics | Zones Représentatives |
|---|---|---:|---:|---:|---|---|
{clust_rows_md}

**Validation de Stabilité (ARI) :**

| Comparaison Seuils | Zones Communes | ARI |
|---|---:|---:|
{ari_md}

![Clustering Zones 24h et Courbe du Coude/Silhouette](figures_color/fig3_clustering_zones_24h_color.png)

---

## 7. Étape 6 — Modèles de Machine Learning du Cours (Chapitres 05 & 04)

### 7.1 Guide Pédagogique & Exemples Concrets des Modèles Utilisés

| Modèle | Explication Simple | Exemple Concret NYC Taxi |
|---|---|---|
{reg_models_desc_md}

### 7.2 Performances Complètes — Mode Au Départ (`Pre-Trip`, Zéro Fuite : sans distance ni tarif)

| Modèle | MAE (min) | RMSE (min) | R² | Médiane AE | Train R² | Écart Overfit | Temps |
|---|---:|---:|---:|---:|---:|---:|---:|
{pre_rows_md}

### 7.3 Performances Complètes — Mode A Posteriori (`Post-Trip`, 8 Modèles avec `trip_distance`)

| Modèle | MAE (min) | RMSE (min) | R² | Médiane AE | Train R² | Écart Overfit | Temps |
|---|---:|---:|---:|---:|---:|---:|---:|
{post_rows_md}

![Comparatif MAE et R2 des Modèles ML](figures_color/fig4_modeles_duree_color.png)

![Contrôle Surapprentissage et Temps de Calcul](figures_color/fig5_overfit_temps_color.png)

---

## 8. Étape 7 — Explicabilité, Validation Critique et Limites

L'analyse d'importance par permutation montre que :
- **Au départ (Pre-Trip)**, la durée dépend principalement des **fournisseurs/codes tarifs (`VendorID`, `RatecodeID`)**, de la **paire Origine–Destination (`pu_do_pair_te`)**, des zones de départ/arrivée et de l'heure (`hour_cos`).
- **A posteriori (Post-Trip)**, `trip_distance` devient le facteur dominant suivi du couple `pu_do_pair_te` et de l'heure.

![Importance des Variables par Permutation](figures_color/fig6_importance_variables_color.png)

### Limites Méthodologiques Assumées
1. **Horizon mensuel unique (`2025-01`)** : ne capture pas la saisonnalité annuelle complète (été vs hiver).
2. **Variables externes absentes** : pas de données météo, travaux, événements ou congestion routière en temps réel.
3. **Prédiction ≠ Causalité** : l'importance par permutation mesure l'utilité prédictive, non un effet causal isolé.
"""

    md_path = REPORTS_DIR / "Rapport_Detaille_Equipe10_Couleur.md"
    md_path.write_text(md_text, encoding="utf-8")

    # Styled Rich Color HTML Report
    def _tbl(headers: list[str], rows_list: list[list[str]]) -> str:
        ths = "".join(f"<th>{h}</th>" for h in headers)
        trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows_list)
        return f"<table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>"

    t_schema = _tbl(
        ["Variable", "Type Polars", "Manquants (%)", "Rôle KDD"],
        [[f"<code>{v['Colonne']}</code>", f"<code>{v['Type Polars']}</code>", f"{v['Manquants (%)']} %", v["Rôle KDD"]] for v in audit["variable_roles"]],
    )
    t_clean = _tbl(
        ["Étape de Nettoyage", "Lignes Restantes", "Supprimées"],
        [[r["etape"], f"{r['lignes_restantes']:,}", f"{r['supprimees']:,}"] for r in clean_log],
    )
    t_samp = _tbl(
        ["Méthode", "Effectif", "MAD Heures (%)", "MAD Jours (%)", "Zones Couvertes", "Durée Moy."],
        [[str(r["Méthode"]), f"{r['Effectif']:,}", str(r["MAD Heures (pts %)"]), str(r["MAD Jours (pts %)"]), str(r["Zones Couvertes"]), f"{r['Durée Moy. (min)']} min"] for _, r in sampling_df.iterrows()],
    )
    t_clust = _tbl(
        ["Cluster", "Interprétation", "Zones", "Courses", "Durée Moy.", "Top 3 Heures Pics", "Zones Représentatives"],
        [[str(r["Cluster"]), r["Interprétation Métier"], str(r["Nb Zones"]), f"{r['Total Courses']:,}", f"{r['Durée Moy. (min)']} min", r["Top 3 Heures Pics"], r["Zones Représentatives"]] for r in clust_res["cluster_summary"]],
    )
    t_models_guide = _tbl(
        ["Modèle", "Explication Simple", "Exemple Concret NYC Taxi"],
        [[f"<b>{it['Technique']}</b>", it["Définition Simple"], it["Exemple"]] for it in COURSE_SECTIONS["regression_models"]["items"]],
    )
    t_pre = _tbl(
        ["Modèle (Pre-Trip)", "MAE (min)", "RMSE (min)", "R²", "Médiane AE", "Train R²", "Écart Overfit", "Temps"],
        [[m, f"{v['mae']:.3f}", f"{v['rmse']:.3f}", f"{v['r2']:.4f}", f"{v['median_ae']:.3f}", f"{v['train_r2']:.4f}", f"{v['overfit_gap_r2']:.4f}", f"{v['train_time_s']:.2f} s"] for m, v in sorted(pre_m.items(), key=lambda kv: kv[1]["mae"])],
    )
    t_post = _tbl(
        ["Modèle (Post-Trip)", "MAE (min)", "RMSE (min)", "R²", "Médiane AE", "Train R²", "Écart Overfit", "Temps"],
        [[m, f"{v['mae']:.3f}", f"{v['rmse']:.3f}", f"{v['r2']:.4f}", f"{v['median_ae']:.3f}", f"{v['train_r2']:.4f}", f"{v['overfit_gap_r2']:.4f}", f"{v['train_time_s']:.2f} s"] for m, v in sorted(post_m.items(), key=lambda kv: kv[1]["mae"])],
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>Rapport Détaillé Couleur — Équipe 10 — Taxis de New York</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: #F4F7F5;
    color: #0F172A;
    margin: 0;
    padding: 28px 18px 60px 18px;
    line-height: 1.6;
    font-size: 15px;
  }}
  .container {{
    max-width: 1080px;
    margin: 0 auto;
    background: #FFFFFF;
    border-radius: 16px;
    box-shadow: 0 14px 40px rgba(13, 92, 52, 0.10);
    padding: 36px 44px;
    border-top: 8px solid #0D5C34;
  }}
  .print-btn {{
    float: right;
    background: linear-gradient(135deg, #0D5C34, #15803D);
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    padding: 10px 18px;
    cursor: pointer;
    font-weight: 700;
    font-size: 13px;
  }}
  .hero {{
    background: linear-gradient(125deg, #072614 0%, #0E4A28 58%, #156237 100%);
    color: #FFFFFF;
    border-radius: 14px;
    padding: 24px 28px;
    border-left: 7px solid #EAB308;
    margin-bottom: 24px;
  }}
  .hero h1 {{ margin: 0 0 8px 0; font-size: 26px; }}
  .hero p {{ margin: 0; color: #DCFCE7; font-size: 14.5px; }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin: 18px 0 26px 0;
  }}
  .kpi {{
    background: #F8FAF9;
    border: 1px solid #D1FAE5;
    border-top: 4px solid #0D5C34;
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .kpi .v {{ font-size: 22px; font-weight: 800; color: #0D5C34; display: block; }}
  .kpi .l {{ font-size: 12.5px; color: #475569; }}
  h2 {{
    color: #0D5C34;
    border-bottom: 3px solid #EAB308;
    padding-bottom: 5px;
    margin-top: 32px;
    font-size: 19px;
  }}
  h3 {{ color: #1E3A8A; margin-top: 20px; font-size: 16px; }}
  .callout-prob {{
    background: #FFFBEB;
    border: 1px solid #FCD34D;
    border-left: 5px solid #D97706;
    border-radius: 10px;
    padding: 14px 18px;
    margin: 12px 0;
  }}
  .callout-sol {{
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    border-left: 5px solid #0D5C34;
    border-radius: 10px;
    padding: 14px 18px;
    margin: 12px 0;
  }}
  table {{ width: 100%; border-collapse: collapse; margin: 14px 0 22px 0; font-size: 13px; }}
  th, td {{ border: 1px solid #CBD5E1; padding: 8px 10px; text-align: left; }}
  th {{ background: #0D5C34; color: #FFFFFF; font-weight: 700; }}
  tr:nth-child(even) td {{ background: #F8FAFC; }}
  figure {{ margin: 20px 0; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 100%; border-radius: 10px; border: 1px solid #CBD5E1; box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08); }}
  figcaption {{ font-size: 12.5px; color: #475569; margin-top: 6px; font-style: italic; }}
  @media print {{
    body {{ background: #FFFFFF; padding: 0; }}
    .container {{ box-shadow: none; padding: 0; border-top: none; }}
    .print-btn {{ display: none; }}
  }}
</style>
</head>
<body>
<div class="container">
  <button class="print-btn" onclick="window.print()">🖨️ Imprimer / Exporter PDF</button>
  <div class="hero">
    <h1>🚕 Rapport Détaillé Data Mining — {PROJECT_META['sujet']}</h1>
    <p><b>{PROJECT_META['equipe']}</b> : {' &amp; '.join(PROJECT_META['membres'])} • {PROJECT_META['filiere']} • Encadrant : {PROJECT_META['encadrant']}<br/>
    Dataset de référence : {audit['file_name']} ({audit['n_rows']:,} trajets × {audit['n_cols']} colonnes, {audit['file_size_mb']} Mo, mois {audit['dominant_month']})</p>
  </div>

  <div class="kpi-row">
    <div class="kpi"><span class="v">{audit['n_rows']:,}</span><span class="l">Trajets Bruts Analysés</span></div>
    <div class="kpi"><span class="v">{clean_log[-1]['lignes_restantes']:,}</span><span class="l">Trajets Sains (93,01 %)</span></div>
    <div class="kpi"><span class="v">ARI {ari_rows[0]['ARI (Adjusted Rand Index)']}</span><span class="l">Stabilité Clusters 24h</span></div>
    <div class="kpi"><span class="v">{pre_m['HistGradientBoosting']['mae']:.2f} min</span><span class="l">Meilleure MAE Pre-Trip</span></div>
  </div>

  <h2>1. Sujet, Problématique et Objectifs</h2>
  <div class="callout-prob">
    <b>🎯 Problématique Officielle :</b> {PROJECT_META['problematique']}<br/>
    <b>🧭 Descriptif :</b> {PROJECT_META['descriptif']}
  </div>
  <div class="callout-sol">
    <b>📌 Objectifs Méthodologiques :</b>
    <ul>{''.join(f'<li>{o}</li>' for o in PROJECT_META['objectifs'])}</ul>
  </div>

  <h2>2. Jeu de Données de Référence &amp; Dictionnaire des Variables</h2>
  <p>Le jeu de données officiel couvre la période du <code>{audit['pickup_min']}</code> au <code>{audit['pickup_max']}</code> sur <b>{audit['n_zones_pu']}</b> zones TLC de New York.</p>
  {t_schema}

  <h2>3. Étapes 1 &amp; 2 — Audit Qualité 6D &amp; Nettoyage Paramétrable</h2>
  <p>L'audit Polars met en évidence <b>{anom['non_positive_duration']:,}</b> durées ≤ 0 min, <b>{anom['non_positive_distance']:,}</b> distances ≤ 0, <b>{anom['extreme_speed_gt80']:,}</b> vitesses &gt; 80 mph, <b>{anom['ratecode_99'] + anom['zero_passengers']:,}</b> sentinelles et <b>{anom['flex_fare_mnar_rows']:,}</b> trajets Flex Fare (15,54 %) avec valeurs manquantes structurées MNAR.</p>
  {t_clean}
  <figure>
    <img src="data:image/png;base64,{_img_to_b64(fig1_path)}" alt="Figure 1"/>
    <figcaption>Figure 1 — Scores des 6 dimensions qualité et entonnoir de nettoyage Polars (3,47M → 3,23M).</figcaption>
  </figure>

  <h2>4. Étape 3 — Échantillonnage Probabiliste Justifié (MAD — Chapitre 03)</h2>
  <p>Le tirage <b>Stratifié Proportionnel (Heure × Jour)</b> réduit le volume à 20 000–30 000 courses tout en maintenant une erreur temporelle quasi nulle (<code>MAD Heures = 0.0027</code> pts %).</p>
  {t_samp}
  <figure>
    <img src="data:image/png;base64,{_img_to_b64(fig2_path)}" alt="Figure 2"/>
    <figcaption>Figure 2 — Comparaison de l'erreur MAD temporelle et de la couverture des zones.</figcaption>
  </figure>

  <h2>5. Étape 4 — Prétraitement Anti-Fuite &amp; Sélection (Chapitre 02)</h2>
  <div class="callout-sol">
    <b>🛡️ Garantie Anti-Fuite :</b> Séparation stricte <b>80 % Train / 20 % Test</b> AVANT tout calcul statistique. Les bornes IQR/Z-Score, l'imputation (Médiane, Moyenne, Auto-Skew, Mode/« Inconnue », KNN + MissingIndicator), le <code>TargetEncoder</code> des paires OD et la standardisation sont ajustés uniquement sur <code>X_train</code>.
  </div>

  <h2>6. Étape 5 — Clustering Zones 24h (Chapitre 06)</h2>
  <p>Les <b>224 zones</b> ayant au moins 50 trajets se séparent clairement en deux profils urbains distincts (Silhouette = <code>{clust_res['silhouette']:.4f}</code>, Davies-Bouldin = <code>{clust_res['davies_bouldin']:.4f}</code>, Stabilité ARI = <code>{ari_rows[0]['ARI (Adjusted Rand Index)']}</code>).</p>
  {t_clust}
  <figure>
    <img src="data:image/png;base64,{_img_to_b64(fig3_path)}" alt="Figure 3"/>
    <figcaption>Figure 3 — Profils horaires 24h (Matinal pendulaire vs Soirée/Mixte) et courbes Coude/Silhouette.</figcaption>
  </figure>

  <h2>7. Étape 6 — Explication, Exemples &amp; Résultats des Modèles ML (Chapitres 05 &amp; 04)</h2>
  {t_models_guide}
  <h3>7.1 Mode Au Départ (Pre-Trip — Sans distance ni tarif, zéro fuite)</h3>
  {t_pre}
  <h3>7.2 Mode A Posteriori (Post-Trip — 8 Modèles du Cours avec distance réelle)</h3>
  {t_post}
  <figure>
    <img src="data:image/png;base64,{_img_to_b64(fig4_path)}" alt="Figure 4"/>
    <figcaption>Figure 4 — Comparatif MAE et R² des modèles du cours en modes Pre-Trip et Post-Trip.</figcaption>
  </figure>
  <figure>
    <img src="data:image/png;base64,{_img_to_b64(fig5_path)}" alt="Figure 5"/>
    <figcaption>Figure 5 — Contrôle de généralisation (Train R² vs Test R²) et temps de calcul par modèle.</figcaption>
  </figure>

  <h2>8. Étape 7 — Déterminants de la Durée &amp; Limites Méthodologiques</h2>
  <figure>
    <img src="data:image/png;base64,{_img_to_b64(fig6_path)}" alt="Figure 6"/>
    <figcaption>Figure 6 — Importance par permutation : facteurs déterminants en mode Pre-Trip et Post-Trip.</figcaption>
  </figure>
  <ul>
    <li><b>Horizon mensuel unique (janvier 2025) :</b> ne capture pas la saisonnalité annuelle complète.</li>
    <li><b>Variables externes absentes :</b> pas de météo, travaux ou trafic en temps réel.</li>
    <li><b>Prédiction ≠ Causalité :</b> l'importance par permutation quantifie une utilité prédictive, non une relation causale isolée.</li>
  </ul>
</div>
</body>
</html>
"""

    html_path = REPORTS_DIR / "Rapport_Detaille_Equipe10_Couleur.html"
    html_path.write_text(html_doc, encoding="utf-8")
    print(f"[COLOR REPORT READY] {md_path} & {html_path} (6 color figures in {FIGURES_DIR})")


if __name__ == "__main__":
    main()
