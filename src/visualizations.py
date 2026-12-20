"""Modular Plotly visualizations for Data Quality, EDA, Balancing, Classification, and Regression."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

PALETTE_PRIMARY = "#1B5E20"
PALETTE_SECONDARY = "#2E7D32"
PALETTE_ACCENT = "#C59B27"
PALETTE_DANGER = "#C62828"
PALETTE_BLUE = "#1565C0"
COLOR_SEQ = ["#1B5E20", "#1565C0", "#C59B27", "#C62828", "#6A1B9A", "#00838F", "#EF6C00", "#455A64"]


def _apply_clean_layout(fig: go.Figure, title: str, height: int = 430) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#1A1F1C")),
        template="plotly_white",
        height=height,
        margin=dict(l=40, r=30, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_quality_dimensions(dimensions: Dict[str, float]) -> go.Figure:
    """Radar / bar chart of the 6 Data Quality dimensions (Chapter 02 Slide 26)."""
    df_dim = pd.DataFrame(
        {"Dimension": list(dimensions.keys()), "Score (%)": list(dimensions.values())}
    )
    fig = px.bar(
        df_dim,
        x="Score (%)",
        y="Dimension",
        orientation="h",
        text="Score (%)",
        color="Score (%)",
        color_continuous_scale=["#C62828", "#C59B27", "#1B5E20"],
        range_color=[70, 100],
    )
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig.update_xaxes(range=[0, 108])
    return _apply_clean_layout(fig, "Score des 6 Dimensions de Qualité des Données (3.47M trajets)", 380)


def plot_missing_values(missing_pct: Dict[str, float]) -> go.Figure:
    """Horizontal bar chart of missing percentage per column."""
    items = [(k, v) for k, v in missing_pct.items() if v > 0]
    if not items:
        fig = go.Figure()
        return _apply_clean_layout(fig, "Aucune valeur manquante détectée", 260)
    df_m = pd.DataFrame(items, columns=["Colonne", "% Manquants"]).sort_values("% Manquants")
    fig = px.bar(
        df_m,
        x="% Manquants",
        y="Colonne",
        orientation="h",
        text="% Manquants",
        color_discrete_sequence=[PALETTE_ACCENT],
    )
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig.update_xaxes(range=[0, max(df_m["% Manquants"].max() * 1.25, 20)])
    return _apply_clean_layout(fig, "Colonnes Incomplètes (% Valeurs Manquantes)", 340)


def plot_audit_funnel(audit_log: List[Dict[str, Any]]) -> go.Figure:
    """Visualize deterministic cleaning lineage row counts."""
    df_log = pd.DataFrame(audit_log)
    fig = go.Figure(
        go.Funnel(
            y=df_log["etape"],
            x=df_log["lignes_restantes"],
            textinfo="value+percent initial",
            marker=dict(color=PALETTE_PRIMARY),
        )
    )
    return _apply_clean_layout(fig, "Traçabilité du Nettoyage Déterministe (Lineage)", 420)


def plot_sampling_comparison(comp_df: pd.DataFrame) -> go.Figure:
    """Compare Chapter 3 sampling methods against true population target rate."""
    fig = px.bar(
        comp_df,
        x="Méthode",
        y="Taux Cible / Moyenne",
        text="Taux Cible / Moyenne",
        color="Écart Cible",
        color_continuous_scale=["#1B5E20", "#C59B27", "#C62828"],
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    return _apply_clean_layout(fig, "Comparaison de Représentativité : Méthodes d'Échantillonnage", 400)


def plot_distribution_with_box(df: pd.DataFrame, column: str, color_col: Optional[str] = None) -> go.Figure:
    """Histogram with marginal box plot."""
    fig = px.histogram(
        df,
        x=column,
        color=color_col,
        marginal="box",
        nbins=50,
        barmode="overlay",
        opacity=0.75,
        color_discrete_sequence=COLOR_SEQ,
    )
    return _apply_clean_layout(fig, f"Distribution & Boîte à Moustaches : {column}", 420)


def plot_qq_normality(series: pd.Series, column: str) -> go.Figure:
    """Create a Q-Q plot against the normal distribution."""
    clean_vals = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean_vals) > 5000:
        clean_vals = clean_vals.sample(5000, random_state=42)
    (osm, osr), (slope, intercept, _) = stats.probplot(clean_vals, dist="norm")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=osm, y=osr, mode="markers", name="Observations", marker=dict(color=PALETTE_BLUE, size=5, opacity=0.7))
    )
    fig.add_trace(
        go.Scatter(
            x=osm,
            y=slope * osm + intercept,
            mode="lines",
            name="Droite Normale Théorique",
            line=dict(color=PALETTE_DANGER, dash="dash", width=2),
        )
    )
    fig.update_xaxes(title_text="Quantiles Théoriques")
    fig.update_yaxes(title_text="Quantiles Observés")
    return _apply_clean_layout(fig, f"Q-Q Plot de Normalité : {column}", 400)


def plot_correlation_heatmap(df_num: pd.DataFrame, method: str = "pearson") -> go.Figure:
    """Correlation matrix heatmap."""
    corr = df_num.corr(method=method, numeric_only=True)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale="RdBu_r",
            zmid=0,
            zmin=-1,
            zmax=1,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=9),
        )
    )
    return _apply_clean_layout(fig, f"Matrice de Corrélation ({method.capitalize()})", 560)


def plot_skewness_before_after(
    before_s: pd.Series,
    after_s: pd.Series,
    col_name: str,
    method_label: str,
) -> go.Figure:
    """Overlay original vs transformed numeric distribution."""
    fig = go.Figure()
    before_ser = pd.Series(before_s).dropna()
    after_ser = pd.Series(after_s).dropna()
    fig.add_trace(
        go.Histogram(x=before_ser, name=f"Avant (skew={before_ser.skew():.2f})", opacity=0.65, marker_color=PALETTE_ACCENT)
    )
    fig.add_trace(
        go.Histogram(
            x=after_ser,
            name=f"Après {method_label} (skew={after_ser.skew():.2f})",
            opacity=0.65,
            marker_color=PALETTE_PRIMARY,
        )
    )
    fig.update_layout(barmode="overlay")
    return _apply_clean_layout(fig, f"Impact Transformation ({method_label}) sur {col_name}", 390)


def plot_class_balance_comparison(
    orig_dist: Dict[int, int],
    bal_dist: Dict[int, int],
    method_label: str,
    pos_label: str = "Classe 1",
    neg_label: str = "Classe 0",
) -> go.Figure:
    """Grouped bar chart showing Train class distribution before vs after balancing."""
    labels = [neg_label, pos_label]
    orig_vals = [orig_dist.get(0, 0), orig_dist.get(1, 0)]
    bal_vals = [bal_dist.get(0, 0), bal_dist.get(1, 0)]

    fig = go.Figure(
        data=[
            go.Bar(name="Train Avant Équilibrage", x=labels, y=orig_vals, text=orig_vals, textposition="auto", marker_color="#78909C"),
            go.Bar(name=f"Train Après {method_label}", x=labels, y=bal_vals, text=bal_vals, textposition="auto", marker_color=PALETTE_PRIMARY),
        ]
    )
    fig.update_layout(barmode="group")
    return _apply_clean_layout(fig, f"Distribution des Classes sur Train : Avant vs {method_label}", 400)


def plot_balancing_radar(bench_df: pd.DataFrame, top_n: int = 5) -> go.Figure:
    """Radar chart comparing top balancing techniques across key imbalanced metrics."""
    valid_df = bench_df[bench_df["Statut"] == "OK"].head(top_n)
    metrics = ["F1-Score", "Recall", "Precision", "Balanced Accuracy", "PR-AUC (AP)", "ROC-AUC"]
    fig = go.Figure()
    for i, (_, row) in enumerate(valid_df.iterrows()):
        vals = [float(row[m]) for m in metrics]
        fig.add_trace(
            go.Scatterpolar(
                r=vals + [vals[0]],
                theta=metrics + [metrics[0]],
                fill="toself",
                name=row["Méthode"],
                line=dict(color=COLOR_SEQ[i % len(COLOR_SEQ)]),
            )
        )
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])))
    return _apply_clean_layout(fig, f"Radar Multi-Métriques — Top {len(valid_df)} Techniques d'Équilibrage", 470)


def plot_balancing_bars_and_speed(bench_df: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    """Return grouped metric bar chart and speed-vs-F1 scatter plot."""
    valid_df = bench_df[bench_df["Statut"] == "OK"].copy()
    melted = valid_df.melt(
        id_vars=["Méthode", "Famille"],
        value_vars=["F1-Score", "Recall", "Precision", "PR-AUC (AP)"],
        var_name="Métrique",
        value_name="Score",
    )
    fig_bar = px.bar(
        melted,
        x="Méthode",
        y="Score",
        color="Métrique",
        barmode="group",
        color_discrete_sequence=[PALETTE_PRIMARY, PALETTE_DANGER, PALETTE_BLUE, PALETTE_ACCENT],
    )
    fig_bar.update_xaxes(tickangle=-35)
    _apply_clean_layout(fig_bar, "F1-Score, Recall, Precision et PR-AUC par Technique d'Équilibrage", 460)

    fig_scatter = px.scatter(
        valid_df,
        x="Temps (s)",
        y="F1-Score",
        size="Train Après",
        color="PR-AUC (AP)",
        text="Méthode",
        hover_data=["Recall", "Precision", "Balanced Accuracy", "MCC"],
        color_continuous_scale="YlGn",
    )
    fig_scatter.update_traces(textposition="top center")
    _apply_clean_layout(fig_scatter, "Compromis Performance (F1) vs Temps d'Exécution", 440)
    return fig_bar, fig_scatter


def plot_confusion_matrix(
    cm: List[List[int]],
    labels: List[str] = ["Négatif (0)", "Positif (1)"],
    title: str = "Matrice de Confusion",
) -> go.Figure:
    """Interactive Plotly confusion matrix with counts and row percentages."""
    cm_arr = np.asarray(cm, dtype=int)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    pct = np.divide(
        cm_arr,
        row_sums,
        out=np.zeros_like(cm_arr, dtype=float),
        where=row_sums > 0,
    ) * 100.0
    text_mat = [[f"{cm_arr[i, j]:,}<br>({pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm_arr,
            x=labels,
            y=labels,
            text=text_mat,
            texttemplate="%{text}",
            textfont=dict(size=14),
            colorscale="Greens",
        )
    )
    fig.update_xaxes(title_text="Prédiction du Modèle")
    fig.update_yaxes(title_text="Réalité Terrain", autorange="reversed")
    return _apply_clean_layout(fig, title, 400)


def plot_multi_roc_curves(metrics_by_model: Dict[str, Dict[str, Any]]) -> go.Figure:
    """Overlay ROC curves for all models."""
    fig = go.Figure()
    for i, (name, m) in enumerate(metrics_by_model.items()):
        rc = m.get("roc_curve")
        if not rc:
            continue
        fig.add_trace(
            go.Scatter(
                x=rc["fpr"],
                y=rc["tpr"],
                mode="lines",
                name=f"{name} (AUC = {m['roc_auc']:.3f})",
                line=dict(color=COLOR_SEQ[i % len(COLOR_SEQ)], width=2.5),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Hasard (AUC = 0.500)",
            line=dict(color="#616161", dash="dash"),
        )
    )
    fig.update_xaxes(title_text="Taux de Faux Positifs (1 - Specificity)")
    fig.update_yaxes(title_text="Taux de Vrais Positifs (Recall)")
    return _apply_clean_layout(fig, "Comparaison Multi-Modèles : Courbes ROC & AUC", 470)


def plot_multi_pr_curves(
    metrics_by_model: Dict[str, Dict[str, Any]],
    positive_rate: float = 0.074,
) -> go.Figure:
    """Overlay Precision-Recall curves (critical for imbalanced classes, Chapter 03 Slide 78)."""
    fig = go.Figure()
    for i, (name, m) in enumerate(metrics_by_model.items()):
        pc = m.get("pr_curve")
        if not pc:
            continue
        fig.add_trace(
            go.Scatter(
                x=pc["recall"],
                y=pc["precision"],
                mode="lines",
                name=f"{name} (AP = {m['pr_auc']:.3f})",
                line=dict(color=COLOR_SEQ[i % len(COLOR_SEQ)], width=2.5),
            )
        )
    fig.add_hline(
        y=positive_rate,
        line_dash="dash",
        line_color="#616161",
        annotation_text=f"Hasard (prévalence = {positive_rate:.1%})",
    )
    fig.update_xaxes(title_text="Recall (Sensibilité)")
    fig.update_yaxes(title_text="Precision (Fiabilité)")
    return _apply_clean_layout(fig, "Courbes Precision-Recall (Indispensable sur Données Déséquilibrées)", 470)


def plot_threshold_optimization(sweep: List[Dict[str, float]], model_name: str) -> go.Figure:
    """Plot Precision, Recall, Specificity, and F1 across decision thresholds."""
    df_sw = pd.DataFrame(sweep)
    fig = go.Figure()
    for col, color in [
        ("f1_score", PALETTE_PRIMARY),
        ("recall", PALETTE_DANGER),
        ("precision", PALETTE_BLUE),
        ("specificity", PALETTE_ACCENT),
    ]:
        fig.add_trace(go.Scatter(x=df_sw["threshold"], y=df_sw[col], mode="lines+markers", name=col.upper(), line=dict(color=color)))
    fig.update_xaxes(title_text="Seuil de Décision (Probabilité ≥ θ)")
    fig.update_yaxes(title_text="Score", range=[0, 1.05])
    return _apply_clean_layout(fig, f"Optimisation du Seuil de Décision — {model_name}", 410)


def plot_train_vs_test_gap(metrics_by_model: Dict[str, Dict[str, Any]], task_type: str = "classification") -> go.Figure:
    """Compare Train vs Test score to diagnose overfitting/underfitting (Chapter 03 Slide 68)."""
    rows = []
    metric_label = "F1-Score" if task_type == "classification" else "R²"
    train_key = "train_f1" if task_type == "classification" else "train_r2"
    test_key = "f1_score" if task_type == "classification" else "r2"

    for name, m in metrics_by_model.items():
        if train_key in m and test_key in m:
            rows.append({"Modèle": name, "Jeu": "Train", metric_label: m[train_key]})
            rows.append({"Modèle": name, "Jeu": "Test", metric_label: m[test_key]})
    df_gap = pd.DataFrame(rows)
    fig = px.bar(
        df_gap,
        x="Modèle",
        y=metric_label,
        color="Jeu",
        barmode="group",
        color_discrete_map={"Train": PALETTE_ACCENT, "Test": PALETTE_PRIMARY},
    )
    fig.update_xaxes(tickangle=-25)
    return _apply_clean_layout(fig, f"Diagnostic Surapprentissage : {metric_label} Train vs Test", 410)


def plot_cv_boxplot(cv_dict: Dict[str, Dict[str, Any]], metric_key: str = "f1") -> go.Figure:
    """Boxplot of K-Fold Cross-Validation scores across models."""
    fig = go.Figure()
    for i, (mname, metrics) in enumerate(cv_dict.items()):
        if metric_key in metrics:
            fig.add_trace(
                go.Box(
                    y=metrics[metric_key]["scores"],
                    name=mname,
                    marker_color=COLOR_SEQ[i % len(COLOR_SEQ)],
                    boxmean="sd",
                )
            )
    fig.update_yaxes(title_text=metric_key.upper())
    return _apply_clean_layout(fig, f"Stabilité Validation Croisée ({metric_key.upper()})", 410)


def plot_feature_importance(imp_df: pd.DataFrame, model_name: str, top_n: int = 15) -> go.Figure:
    """Horizontal bar chart of top N feature importances."""
    top_df = imp_df.head(top_n).sort_values("Importance", ascending=True)
    fig = px.bar(
        top_df,
        x="Importance",
        y="Variable",
        orientation="h",
        text="Importance",
        color="Importance",
        color_continuous_scale="Greens",
    )
    fig.update_traces(texttemplate="%{text:.1%}", textposition="outside")
    return _apply_clean_layout(fig, f"Top {len(top_df)} Variables Importantes — {model_name}", 440)


def plot_regression_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    unit: str = "$",
) -> tuple[go.Figure, go.Figure, go.Figure]:
    """Return Predicted vs Actual, Residuals vs Predicted, and Residual Distribution plots."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    if len(y_t) > 3000:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(y_t), size=3000, replace=False)
        y_t_p, y_p_p = y_t[idx], y_p[idx]
    else:
        y_t_p, y_p_p = y_t, y_p

    residuals = y_t_p - y_p_p
    lim_max = float(max(y_t_p.max(), y_p_p.max()))

    fig_pva = go.Figure()
    fig_pva.add_trace(
        go.Scatter(x=y_t_p, y=y_p_p, mode="markers", name="Prédictions", marker=dict(color=PALETTE_BLUE, size=5, opacity=0.55))
    )
    fig_pva.add_trace(
        go.Scatter(x=[0, lim_max], y=[0, lim_max], mode="lines", name="Idéal (y = ŷ)", line=dict(color=PALETTE_DANGER, dash="dash"))
    )
    fig_pva.update_xaxes(title_text=f"Valeur Réelle ({unit})")
    fig_pva.update_yaxes(title_text=f"Valeur Prédite ({unit})")
    _apply_clean_layout(fig_pva, f"Prédictions vs Valeurs Réelles — {model_name}", 420)

    fig_res = go.Figure()
    fig_res.add_trace(
        go.Scatter(x=y_p_p, y=residuals, mode="markers", name="Résidus (y - ŷ)", marker=dict(color=PALETTE_PRIMARY, size=5, opacity=0.55))
    )
    fig_res.add_hline(y=0, line_dash="dash", line_color=PALETTE_DANGER)
    fig_res.update_xaxes(title_text=f"Valeur Prédite ({unit})")
    fig_res.update_yaxes(title_text=f"Résidu (y - ŷ) ({unit})")
    _apply_clean_layout(fig_res, f"Graphique des Résidus (Ch. 05 Slide 104) — {model_name}", 400)

    fig_hist = px.histogram(x=residuals, nbins=50, color_discrete_sequence=[PALETTE_ACCENT])
    fig_hist.update_xaxes(title_text=f"Résidu (y - ŷ) en {unit}")
    _apply_clean_layout(fig_hist, f"Distribution des Erreurs de Régression — {model_name}", 360)

    return fig_pva, fig_res, fig_hist


def plot_sampling_mad_bars(comp_df: pd.DataFrame) -> go.Figure:
    """Compare MAD Hours & MAD Days across Chapter 03 probabilistic sampling methods."""
    sub = comp_df[comp_df["Méthode"] != "Population Complète (Référence)"].copy()
    if "MAD Heures (pts %)" not in sub.columns:
        return go.Figure()
    melted = sub.melt(
        id_vars=["Méthode"],
        value_vars=["MAD Heures (pts %)", "MAD Jours (pts %)"],
        var_name="Critère",
        value_name="Écart MAD (pts %)",
    )
    fig = px.bar(
        melted,
        x="Méthode",
        y="Écart MAD (pts %)",
        color="Critère",
        barmode="group",
        text_auto=".3f",
        color_discrete_sequence=[PALETTE_PRIMARY, PALETTE_ACCENT],
    )
    return _apply_clean_layout(fig, "Fidélité Temporelle (MAD Heures & Jours — Plus Bas = Plus Fidèle)", 390)


def plot_clustering_k_selection(k_df: pd.DataFrame, algorithm: str = "kmeans") -> go.Figure:
    """Plot Elbow (Inertia), Silhouette, Davies-Bouldin (and BIC if GMM) across K."""
    has_inertia = "Inertie" in k_df.columns and k_df["Inertie"].notna().any()
    has_bic = "BIC (GMM)" in k_df.columns and k_df["BIC (GMM)"].notna().any()

    cols = 3 if (has_inertia or has_bic) else 2
    subtitles = (
        ["Méthode du Coude (Inertie)", "Score Silhouette (Plus haut = Mieux)", "Davies-Bouldin (Plus bas = Mieux)"]
        if has_inertia
        else (
            ["Critère BIC GMM (Plus bas = Mieux)", "Score Silhouette (Plus haut = Mieux)", "Davies-Bouldin (Plus bas = Mieux)"]
            if has_bic
            else ["Score Silhouette (Plus haut = Mieux)", "Davies-Bouldin (Plus bas = Mieux)"]
        )
    )
    fig = make_subplots(rows=1, cols=cols, subplot_titles=subtitles)

    col_idx = 1
    if has_inertia:
        fig.add_trace(
            go.Scatter(x=k_df["K"], y=k_df["Inertie"], mode="lines+markers", name="Inertie", line=dict(color=PALETTE_BLUE, width=3)),
            row=1,
            col=col_idx,
        )
        col_idx += 1
    elif has_bic:
        fig.add_trace(
            go.Scatter(x=k_df["K"], y=k_df["BIC (GMM)"], mode="lines+markers", name="BIC", line=dict(color=PALETTE_BLUE, width=3)),
            row=1,
            col=col_idx,
        )
        col_idx += 1

    fig.add_trace(
        go.Scatter(x=k_df["K"], y=k_df["Silhouette"], mode="lines+markers", name="Silhouette", line=dict(color=PALETTE_PRIMARY, width=3)),
        row=1,
        col=col_idx,
    )
    fig.add_trace(
        go.Scatter(x=k_df["K"], y=k_df["Davies-Bouldin"], mode="lines+markers", name="Davies-Bouldin", line=dict(color=PALETTE_ACCENT, width=3)),
        row=1,
        col=col_idx + 1,
    )
    return _apply_clean_layout(fig, f"Choix du Nombre de Clusters K ({algorithm.upper()}) — Coude, Silhouette & Davies-Bouldin", 390)


def plot_cluster_hourly_profiles(hourly_curves_df: pd.DataFrame) -> go.Figure:
    """Plot 24-hour departure profiles for each discovered zone cluster."""
    fig = px.line(
        hourly_curves_df,
        x="Heure",
        y="Part Relative (%)",
        color="Cluster",
        markers=True,
        color_discrete_sequence=COLOR_SEQ,
    )
    fig.update_xaxes(dtick=2, title_text="Heure de prise en charge (0h–23h)")
    fig.update_yaxes(title_text="Part moyenne des départs (%)")
    return _apply_clean_layout(fig, "Signatures Horaires 24h des Clusters de Zones NYC", 430)


def plot_cluster_scatter_profiles(labeled_df: pd.DataFrame) -> go.Figure:
    """Plot interpretable business scatter (Morning 6h-10h % vs Evening 17h-23h %) by cluster."""
    work = labeled_df.copy()
    work["Cluster_Label"] = work["Cluster"].apply(lambda c: "Bruit (-1)" if int(c) == -1 else f"Cluster {int(c)}")
    fig = px.scatter(
        work,
        x="part_matin_6_10_%",
        y="part_soir_17_23_%",
        color="Cluster_Label",
        size="total_trips",
        size_max=34,
        hover_name="Zone",
        hover_data={"total_trips": ":,", "part_nuit_0_5_%": ":.1f", "Cluster_Label": True},
        color_discrete_sequence=COLOR_SEQ,
    )
    fig.update_xaxes(title_text="Part des départs Matin 6h–10h (%)")
    fig.update_yaxes(title_text="Part des départs Soir 17h–23h (%)")
    return _apply_clean_layout(fig, "Positionnement Horaires des Zones : Activité Matin vs Soir (Sans ACP)", 450)


def plot_zone_profiles_heatmap(labeled_df: pd.DataFrame, hour_cols: List[str], top_n: int = 80) -> go.Figure:
    """Render Zone x 24h heatmap sorted by Cluster ID and volume."""
    sub = (
        labeled_df.sort_values(["Cluster", "total_trips"], ascending=[True, False])
        .head(top_n)
        .copy()
    )
    z_mat = sub[hour_cols].to_numpy(dtype=float)
    y_labels = [f"[C{r['Cluster']}] {r['Zone']}" for _, r in sub.iterrows()]
    x_labels = [f"{h}h" for h in range(len(hour_cols))]
    fig = px.imshow(
        z_mat,
        x=x_labels,
        y=y_labels,
        aspect="auto",
        color_continuous_scale="YlGn",
        labels={"color": "Part (%)"},
    )
    return _apply_clean_layout(fig, f"Carte de Chaleur des Profils 24h par Cluster (Top {len(sub)} Zones)", max(460, min(850, 12 * len(sub))))


def plot_cah_dendrogram(dendro_data: Dict[str, Any]) -> go.Figure:
    """Render SciPy CAH linkage dendrogram cleanly in Plotly."""
    fig = go.Figure()
    for xs, ys in zip(dendro_data["icoord"], dendro_data["dcoord"]):
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(color=PALETTE_PRIMARY, width=1.8),
                showlegend=False,
                hoverinfo="y",
            )
        )
    fig.update_xaxes(title_text="Fusions hiérarchiques (groupes tronqués)", showticklabels=False)
    fig.update_yaxes(title_text="Distance de fusion (Linkage)")
    return _apply_clean_layout(fig, "Dendrogramme CAH (Chapitre 06 — Hauteur de Coupe)", 410)


def plot_duration_by_hour_error(hours: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> go.Figure:
    """Compare real vs predicted duration and MAE across the 24 hours of the day."""
    df_h = pd.DataFrame(
        {
            "Heure": np.asarray(hours, dtype=int),
            "Durée Réelle": np.asarray(y_true, dtype=float),
            "Durée Prédite": np.asarray(y_pred, dtype=float),
        }
    )
    df_h["Erreur Abs (min)"] = np.abs(df_h["Durée Réelle"] - df_h["Durée Prédite"])
    grp = df_h.groupby("Heure", as_index=False).mean().sort_values("Heure")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=grp["Heure"], y=grp["Durée Réelle"], name="Réel moy. (min)", mode="lines+markers", line=dict(color=PALETTE_PRIMARY, width=3)),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=grp["Heure"], y=grp["Durée Prédite"], name="Prédit moy. (min)", mode="lines+markers", line=dict(color=PALETTE_BLUE, dash="dash", width=2.5)),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(x=grp["Heure"], y=grp["Erreur Abs (min)"], name="MAE horaire (min)", opacity=0.35, marker_color=PALETTE_ACCENT),
        secondary_y=True,
    )
    fig.update_xaxes(dtick=2, title_text="Heure de la journée (0h–23h)")
    fig.update_yaxes(title_text="Durée moyenne (min)", secondary_y=False)
    fig.update_yaxes(title_text="MAE horaire (min)", secondary_y=True)
    return _apply_clean_layout(fig, f"Durée Réelle vs Prédite & Erreur MAE par Heure — {model_name}", 420)
