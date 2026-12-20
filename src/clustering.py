"""Zone Hourly-Profile Clustering Module (Chapter 06 — K-Means, CAH, DBSCAN, GMM)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import polars as pl
from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram
from scipy.cluster.hierarchy import linkage as scipy_linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from src.config import get_zone_label

HOUR_COLS: List[str] = [f"h_{h:02d}" for h in range(24)]

CLUSTERING_ALGORITHMS: Dict[str, str] = {
    "kmeans": "K-Means (Partitionnement par centroïdes)",
    "cah": "CAH — Classification Ascendante Hiérarchique",
    "dbscan": "DBSCAN (Densité & détection bruit -1)",
    "gmm": "GMM — Mélange Gaussien (Probabiliste + BIC)",
}


def parse_zone_lookup_csv(csv_bytes: bytes) -> Dict[int, str]:
    """Parse an optional TLC taxi_zone_lookup.csv upload into {LocationID: ZoneName}."""
    from io import BytesIO

    df = pd.read_csv(BytesIO(csv_bytes))
    cols_lower = {c.lower(): c for c in df.columns}
    id_col = cols_lower.get("locationid")
    zone_col = cols_lower.get("zone") or cols_lower.get("borough")
    if not id_col or not zone_col:
        return {}
    mapping: Dict[int, str] = {}
    for _, r in df.iterrows():
        try:
            zid = int(r[id_col])
            mapping[zid] = str(r[zone_col])
        except Exception:
            continue
    return mapping


def build_hourly_zone_profiles(
    df_input: pl.DataFrame | pd.DataFrame,
    min_trips: int = 50,
    norm_mode: str = "l1_pct",
    lookup_map: Optional[Dict[int, str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Aggregate trips into N_zones x 24h normalized hourly pickup profiles."""
    if isinstance(df_input, pd.DataFrame):
        cols_keep = [c for c in ["PULocationID", "tpep_pickup_datetime", "duration_min", "trip_distance"] if c in df_input.columns]
        df_pl = pl.from_pandas(df_input[cols_keep])
    else:
        df_pl = df_input

    if "tpep_pickup_datetime" in df_pl.columns:
        dt_type = str(df_pl.schema["tpep_pickup_datetime"]).lower()
        if "datetime" not in dt_type:
            df_pl = df_pl.with_columns(pl.col("tpep_pickup_datetime").str.to_datetime(strict=False))
        df_pl = df_pl.with_columns(pl.col("tpep_pickup_datetime").dt.hour().cast(pl.Int8).alias("_hour"))
    elif "pickup_hour" in df_pl.columns:
        df_pl = df_pl.with_columns(pl.col("pickup_hour").cast(pl.Int8).alias("_hour"))
    else:
        raise ValueError("Colonne horaire introuvable (tpep_pickup_datetime ou pickup_hour requis).")

    agg_exprs = [pl.len().alias("total_trips")]
    if "duration_min" in df_pl.columns:
        agg_exprs.append(pl.col("duration_min").mean().alias("mean_duration_min"))
    if "trip_distance" in df_pl.columns:
        agg_exprs.append(pl.col("trip_distance").mean().alias("mean_distance"))

    zone_totals = (
        df_pl.filter(pl.col("PULocationID").is_not_null() & pl.col("_hour").is_not_null())
        .group_by("PULocationID")
        .agg(agg_exprs)
        .to_pandas()
    )
    hourly_counts = (
        df_pl.filter(pl.col("PULocationID").is_not_null() & pl.col("_hour").is_not_null())
        .group_by(["PULocationID", "_hour"])
        .len()
        .to_pandas()
    )

    piv = hourly_counts.pivot(index="PULocationID", columns="_hour", values="len").fillna(0.0)
    for h in range(24):
        if h not in piv.columns:
            piv[h] = 0.0
    piv = piv[list(range(24))]
    piv.columns = HOUR_COLS
    piv = piv.reset_index()

    merged = zone_totals.merge(piv, on="PULocationID", how="inner")
    n_zones_total = int(len(merged))
    kept = merged[merged["total_trips"] >= int(min_trips)].copy().reset_index(drop=True)
    n_zones_kept = int(len(kept))

    if n_zones_kept == 0:
        raise ValueError(
            f"Aucune zone n'atteint le seuil min_trips={min_trips}. Réduisez ce seuil."
        )

    mat = kept[HOUR_COLS].to_numpy(dtype=float)
    if norm_mode == "l1_pct":
        sums = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        mat_norm = (mat / sums) * 100.0
    elif norm_mode == "minmax":
        rmin = mat.min(axis=1, keepdims=True)
        rmax = np.maximum(mat.max(axis=1, keepdims=True) - rmin, 1e-9)
        mat_norm = (mat - rmin) / rmax * 100.0
    else:
        mat_norm = mat

    for i, hc in enumerate(HOUR_COLS):
        kept[hc] = mat_norm[:, i]

    # Business interpretability axes (without PCA/ACP!)
    morning_cols = [f"h_{h:02d}" for h in range(6, 11)]
    evening_cols = [f"h_{h:02d}" for h in range(17, 24)]
    night_cols = [f"h_{h:02d}" for h in range(0, 6)]
    if norm_mode == "l1_pct":
        kept["part_matin_6_10_%"] = kept[morning_cols].sum(axis=1).round(2)
        kept["part_soir_17_23_%"] = kept[evening_cols].sum(axis=1).round(2)
        kept["part_nuit_0_5_%"] = kept[night_cols].sum(axis=1).round(2)
    else:
        row_sum = np.maximum(mat.sum(axis=1), 1.0)
        kept["part_matin_6_10_%"] = np.round(mat[:, 6:11].sum(axis=1) / row_sum * 100.0, 2)
        kept["part_soir_17_23_%"] = np.round(mat[:, 17:24].sum(axis=1) / row_sum * 100.0, 2)
        kept["part_nuit_0_5_%"] = np.round(mat[:, 0:6].sum(axis=1) / row_sum * 100.0, 2)

    kept["Zone"] = kept["PULocationID"].apply(lambda z: get_zone_label(int(z), lookup_map))
    kept = kept.sort_values("total_trips", ascending=False).reset_index(drop=True)

    meta = {
        "n_zones_total": n_zones_total,
        "n_zones_kept": n_zones_kept,
        "n_zones_excluded": n_zones_total - n_zones_kept,
        "total_trips_kept": int(kept["total_trips"].sum()),
        "min_trips": int(min_trips),
        "norm_mode": norm_mode,
        "hour_cols": HOUR_COLS,
    }
    return kept, meta


def scale_cluster_matrix(X_raw: np.ndarray, scale_method: str = "standard") -> np.ndarray:
    """Apply Chapter 06 scaling prior to distance-based clustering."""
    if scale_method == "standard":
        return StandardScaler().fit_transform(X_raw)
    if scale_method == "minmax":
        return MinMaxScaler().fit_transform(X_raw)
    if scale_method == "robust":
        return RobustScaler().fit_transform(X_raw)
    return X_raw.copy()


def evaluate_k_range(
    X_scaled: np.ndarray,
    k_min: int = 2,
    k_max: int = 8,
    algorithm: str = "kmeans",
    linkage_method: str = "ward",
    covariance_type: str = "full",
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute Elbow (Inertia), Silhouette, Davies-Bouldin (and BIC for GMM) over K."""
    max_possible = min(int(k_max), len(X_scaled) - 1)
    rows = []
    for k in range(max(2, int(k_min)), max_possible + 1):
        inertia = np.nan
        bic = np.nan
        if algorithm == "cah":
            labels = AgglomerativeClustering(n_clusters=k, linkage=linkage_method).fit_predict(X_scaled)
        elif algorithm == "gmm":
            gm = GaussianMixture(n_components=k, covariance_type=covariance_type, random_state=random_state)
            labels = gm.fit_predict(X_scaled)
            bic = float(gm.bic(X_scaled))
        else:
            km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
            labels = km.fit_predict(X_scaled)
            inertia = float(km.inertia_)

        n_unique = len(set(labels))
        sil = float(silhouette_score(X_scaled, labels)) if 2 <= n_unique < len(X_scaled) else np.nan
        db = float(davies_bouldin_score(X_scaled, labels)) if 2 <= n_unique < len(X_scaled) else np.nan
        rows.append(
            {
                "K": k,
                "Inertie": round(inertia, 2) if np.isfinite(inertia) else None,
                "Silhouette": round(sil, 4) if np.isfinite(sil) else None,
                "Davies-Bouldin": round(db, 4) if np.isfinite(db) else None,
                "BIC (GMM)": round(bic, 2) if np.isfinite(bic) else None,
            }
        )
    return pd.DataFrame(rows)


def run_zone_clustering(
    profiles_df: pd.DataFrame,
    algorithm: str = "kmeans",
    n_clusters: int = 2,
    linkage_method: str = "ward",
    eps: float = 2.5,
    min_samples: int = 5,
    covariance_type: str = "full",
    scale_method: str = "standard",
    n_init: int = 10,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Execute chosen Chapter 06 clustering algorithm on zone 24h profiles."""
    X_raw = profiles_df[HOUR_COLS].to_numpy(dtype=float)
    X_scaled = scale_cluster_matrix(X_raw, scale_method=scale_method)
    k_eff = max(2, min(int(n_clusters), len(X_scaled) - 1))

    inertia = None
    bic = None
    dendro_data = None
    max_proba = None

    if algorithm == "kmeans":
        model = KMeans(n_clusters=k_eff, init="k-means++", n_init=int(n_init), random_state=random_state)
        labels = model.fit_predict(X_scaled)
        inertia = float(model.inertia_)
    elif algorithm == "cah":
        model = AgglomerativeClustering(n_clusters=k_eff, linkage=linkage_method)
        labels = model.fit_predict(X_scaled)
        Z = scipy_linkage(X_scaled, method=linkage_method)
        dend = scipy_dendrogram(
            Z,
            truncate_mode="lastp",
            p=min(30, len(X_scaled)),
            no_plot=True,
        )
        dendro_data = {"icoord": dend["icoord"], "dcoord": dend["dcoord"], "ivl": dend["ivl"]}
    elif algorithm == "dbscan":
        model = DBSCAN(eps=float(eps), min_samples=int(min_samples))
        labels = model.fit_predict(X_scaled)
    elif algorithm == "gmm":
        model = GaussianMixture(
            n_components=k_eff,
            covariance_type=covariance_type,
            random_state=random_state,
        )
        labels = model.fit_predict(X_scaled)
        bic = float(model.bic(X_scaled))
        max_proba = model.predict_proba(X_scaled).max(axis=1)
    else:
        raise ValueError(f"Algorithme clustering inconnu : {algorithm}")

    valid_mask = labels != -1
    unique_valid = set(labels[valid_mask])
    n_noise = int((labels == -1).sum())
    n_clusters_found = len(unique_valid)

    silhouette = None
    davies_bouldin = None
    if n_clusters_found >= 2 and valid_mask.sum() > n_clusters_found:
        silhouette = float(silhouette_score(X_scaled[valid_mask], labels[valid_mask]))
        davies_bouldin = float(davies_bouldin_score(X_scaled[valid_mask], labels[valid_mask]))

    out_df = profiles_df.copy()
    out_df["Cluster"] = labels.astype(int)
    if max_proba is not None:
        out_df["Proba Max (GMM)"] = np.round(max_proba, 3)

    summary_rows, hourly_curves_df = summarize_zone_clusters(out_df)

    k_eval_algo = algorithm if algorithm != "dbscan" else "kmeans"
    k_range_df = evaluate_k_range(
        X_scaled,
        k_min=2,
        k_max=min(8, len(X_scaled) - 1),
        algorithm=k_eval_algo,
        linkage_method=linkage_method,
        covariance_type=covariance_type,
        random_state=random_state,
    )

    return {
        "algorithm": algorithm,
        "algorithm_label": CLUSTERING_ALGORITHMS.get(algorithm, algorithm),
        "scale_method": scale_method,
        "n_clusters_found": n_clusters_found,
        "n_noise_zones": n_noise,
        "silhouette": silhouette,
        "davies_bouldin": davies_bouldin,
        "inertia": inertia,
        "bic": bic,
        "profiles_labeled": out_df,
        "cluster_summary": summary_rows,
        "hourly_curves": hourly_curves_df,
        "k_range_df": k_range_df,
        "dendro_data": dendro_data,
    }


def summarize_zone_clusters(labeled_df: pd.DataFrame) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """Generate cluster names, top 3 peak hours, and 24h mean curves per cluster."""
    summary_rows: List[Dict[str, Any]] = []
    curve_records: List[Dict[str, Any]] = []

    for cid in sorted(labeled_df["Cluster"].unique()):
        sub = labeled_df[labeled_df["Cluster"] == cid]
        mean_curve = sub[HOUR_COLS].mean(axis=0).to_numpy(dtype=float)
        top_idx = np.argsort(mean_curve)[::-1][:3]
        peak_str = ", ".join(f"{int(h)}h ({mean_curve[h]:.2f}%)" for h in top_idx)

        if cid == -1:
            interpretation = "Bruit / Zones Atypiques Isolées (DBSCAN)"
        else:
            m_share = float(sub["part_matin_6_10_%"].mean())
            e_share = float(sub["part_soir_17_23_%"].mean())
            n_share = float(sub["part_nuit_0_5_%"].mean())
            if m_share >= e_share and m_share > 22.0:
                interpretation = "Profil Matinal / Pendulaire (6h–10h)"
            elif e_share > m_share and e_share > 32.0:
                interpretation = "Profil Soirée / Mixte Urbain (17h–23h)"
            elif n_share > 15.0:
                interpretation = "Profil Nocturne / Aéroports"
            else:
                interpretation = f"Profil Journée / Mixte ({int(top_idx[0])}h pic)"

        top_zones = ", ".join(
            f"{r['Zone']} ({int(r['total_trips']):,})"
            for _, r in sub.sort_values("total_trips", ascending=False).head(5).iterrows()
        )
        summary_rows.append(
            {
                "Cluster": f"Bruit (-1)" if cid == -1 else f"Cluster {cid}",
                "Interprétation Métier": interpretation,
                "Nb Zones": int(len(sub)),
                "Total Courses": int(sub["total_trips"].sum()),
                "Durée Moy. (min)": round(float(sub["mean_duration_min"].mean()), 2) if "mean_duration_min" in sub.columns else 0.0,
                "Top 3 Heures Pics": peak_str,
                "Zones Représentatives": top_zones,
            }
        )

        label_curve = f"Bruit (-1)" if cid == -1 else f"Cluster {cid} — {interpretation}"
        for h in range(24):
            curve_records.append(
                {
                    "Cluster": label_curve,
                    "Cluster_ID": int(cid),
                    "Heure": h,
                    "Part Relative (%)": round(float(mean_curve[h]), 3),
                }
            )

    return summary_rows, pd.DataFrame(curve_records)


def compute_cluster_stability_ari(
    df_input: pl.DataFrame | pd.DataFrame,
    ref_threshold: int = 50,
    alt_thresholds: Tuple[int, ...] = (30, 100),
    n_clusters: int = 2,
    norm_mode: str = "l1_pct",
    scale_method: str = "standard",
    algorithm: str = "kmeans",
    linkage_method: str = "ward",
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """Measure clustering stability (ARI) when varying min_trips zone threshold."""
    if algorithm == "dbscan":
        return []

    ref_prof, _ = build_hourly_zone_profiles(df_input, min_trips=ref_threshold, norm_mode=norm_mode)
    ref_res = run_zone_clustering(
        ref_prof,
        algorithm=algorithm,
        n_clusters=n_clusters,
        linkage_method=linkage_method,
        scale_method=scale_method,
        random_state=random_state,
    )["profiles_labeled"][["PULocationID", "Cluster"]].rename(columns={"Cluster": "ref"})

    ari_rows: List[Dict[str, Any]] = []
    for alt in alt_thresholds:
        if alt == ref_threshold:
            continue
        try:
            alt_prof, _ = build_hourly_zone_profiles(df_input, min_trips=alt, norm_mode=norm_mode)
            alt_res = run_zone_clustering(
                alt_prof,
                algorithm=algorithm,
                n_clusters=n_clusters,
                linkage_method=linkage_method,
                scale_method=scale_method,
                random_state=random_state,
            )["profiles_labeled"][["PULocationID", "Cluster"]].rename(columns={"Cluster": "alt"})
            joined = ref_res.merge(alt_res, on="PULocationID", how="inner")
            if len(joined) >= 5:
                ari = float(adjusted_rand_score(joined["ref"], joined["alt"]))
                ari_rows.append(
                    {
                        "Comparaison Seuils": f"{ref_threshold} vs {alt} courses min",
                        "Zones Communes": int(len(joined)),
                        "ARI (Adjusted Rand Index)": round(ari, 4),
                    }
                )
        except Exception:
            continue
    return ari_rows
