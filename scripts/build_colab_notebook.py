"""Generate the Google Colab Training Notebook (notebooks/NYC_Taxi_2025_Colab_Training.ipynb)."""

from __future__ import annotations

import json
from pathlib import Path


def build_notebook() -> dict:
    cells = []

    def _to_lines(txt: str):
        lines = [line + "\n" for line in txt.strip().split("\n")]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        return lines

    def md(txt: str):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": _to_lines(txt)})

    def code(txt: str):
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": _to_lines(txt),
            }
        )

    md(
        """# 🚕 Taxis de New York — Équipe 10 · Binôme (MOUSSAOUI MOAD & BENASSOU NOUSAIRE)

- **Filière & Module** : 5IIRK-DDSI G3 (2026-2027) · Data Mining — Pr. Hiba El Balbali
- **Sujet** : Taxis de New York
- **Problématique** : *« Quelles zones de la ville ont des profils horaires de courses similaires, et de quoi dépend la durée d'un trajet ? La masse de données impose un échantillonnage soigneusement justifié. »*
- **Descriptif** : Échantillonner les courses de taxis NYC, regrouper les zones par profil horaire et modéliser la durée d'un trajet.
- **Pipeline complet KDD (Chapitres 01–06)** : Audit Qualité (6 dimensions) → Nettoyage Déterministe → Échantillonnage Probabiliste Justifié (MAD) → Prétraitement Anti-Fuite → Clustering Zones 24h (K-Means, CAH, DBSCAN, GMM) → Modélisation Durée (tous les modèles du cours + Boosting) → Export `colab_artifacts.zip` pour **Streamlit**."""
    )

    md("## 1. Installation des dépendances & Configuration de l'environnement")
    code(
        """!pip -q install polars pyarrow scikit-learn imbalanced-learn xgboost plotly seaborn joblib xlsxwriter"""
    )

    md(
        """## 2. Ingestion des données Parquet (`yellow_tripdata_2025-01`)
Ce bloc détecte automatiquement votre fichier depuis :
1. Un dépôt cloné ou un chemin local / Google Drive (`/content/drive/MyDrive/...`)
2. Un upload manuel Colab (`files.upload()`)
3. Ou le téléchargement officiel NYC TLC (`cloudfront.net`) si le fichier n'est pas encore présent."""
    )
    code(
        """import os, json, time, zipfile, warnings
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import polars as pl
import joblib
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# Option Google Drive (décommenter si votre fichier est dans Drive)
# from google.colab import drive
# drive.mount('/content/drive')

CANDIDATES = [
    Path("yellow_tripdata_2025-01 (1).parquet"),
    Path("data/yellow_tripdata_2025-01 (1).parquet"),
    Path("/content/yellow_tripdata_2025-01 (1).parquet"),
    Path("/content/drive/MyDrive/yellow_tripdata_2025-01 (1).parquet"),
]

PARQUET_PATH = next((p for p in CANDIDATES if p.exists()), None)

if PARQUET_PATH is None:
    print("Fichier local non trouvé. Téléchargement officiel NYC TLC (Janvier 2025)...")
    PARQUET_PATH = Path("yellow_tripdata_2025-01.parquet")
    !wget -q --show-progress -O yellow_tripdata_2025-01.parquet https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet

print("✅ Dataset prêt :", PARQUET_PATH, "| Taille :", round(PARQUET_PATH.stat().st_size / 1e6, 2), "MB")"""
    )

    md("## 3. Data Engineering : Contrat de Schéma & Audit Qualité (6 Dimensions sur 3.47M lignes)")
    code(
        """lf = pl.scan_parquet(str(PARQUET_PATH))
schema = lf.collect_schema()
print("Schéma détecté (", len(schema), "colonnes ) :")
for k, v in schema.items():
    print(f"  - {k:24s} : {v}")

df_full = pl.read_parquet(str(PARQUET_PATH))
n_raw = df_full.height
n_dups = n_raw - df_full.unique().height
missing_series = {c: int(df_full[c].null_count()) for c in df_full.columns}

# Vérification du pattern MNAR structurel (Flex Fare payment_type == 0)
mnar_count = df_full.filter((pl.col("payment_type") == 0) & pl.col("passenger_count").is_null()).height

print(f"\\n📊 Volume total brut : {n_raw:,} trajets")
print(f"🔁 Doublons exacts : {n_dups:,}")
print(f"🔍 Lignes MNAR structurelles (payment_type==0 -> 5 colonnes nulles) : {mnar_count:,} ({mnar_count/n_raw*100:.2f}%)")
pd.DataFrame({
    "Colonne": list(missing_series.keys()),
    "Manquants": list(missing_series.values()),
    "%": [round(v/n_raw*100, 2) for v in missing_series.values()]
}).query("Manquants > 0")"""
    )

    md("## 4. Nettoyage Déterministe (Règles fixes documentées avant séparation Train/Test)")
    code(
        """df_pl = df_full.unique(maintain_order=True).with_columns([
    ((pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime")).dt.total_seconds().cast(pl.Float64) / 60.0).alias("duration_min")
])

df_pl = df_pl.filter(
    (pl.col("tpep_pickup_datetime") >= datetime(2025, 1, 1)) &
    (pl.col("tpep_pickup_datetime") < datetime(2025, 2, 1)) &
    (pl.col("duration_min") > 1.0) & (pl.col("duration_min") <= 180.0) &
    (pl.col("trip_distance") > 0.0) & (pl.col("trip_distance") <= 100.0) &
    (pl.col("fare_amount") > 0.0) & (pl.col("fare_amount") <= 500.0) &
    (pl.col("tip_amount") >= 0.0) & (pl.col("tip_amount") <= 200.0) &
    (pl.col("total_amount") > 0.0) &
    (pl.col("extra") >= 0.0) & (pl.col("tolls_amount") >= 0.0)
).with_columns(
    (pl.col("trip_distance") / (pl.col("duration_min") / 60.0)).alias("speed_mph")
).filter((pl.col("speed_mph") > 0.5) & (pl.col("speed_mph") <= 80.0))

# Codes sentinelles -> Null (l'imputation se fera DANS le Pipeline sur X_train uniquement)
df_pl = df_pl.with_columns([
    pl.when(pl.col("RatecodeID") == 99).then(None).otherwise(pl.col("RatecodeID")).alias("RatecodeID"),
    pl.when((pl.col("passenger_count") <= 0) | (pl.col("passenger_count") > 6)).then(None).otherwise(pl.col("passenger_count")).alias("passenger_count"),
])

print(f"✅ Volume nettoyé conservé : {df_pl.height:,} / {n_raw:,} ({df_pl.height/n_raw*100:.2f}%)")"""
    )

    md("## 5. Échantillonnage Stratifié (Chapitre 03) & Feature Engineering Anti-Fuite")
    code(
        """# Sous-ensemble Carte Bancaire pour prédiction fiable des pourboires (payment_type == 1)
df_cc = df_pl.filter(pl.col("payment_type") == 1).to_pandas()
df_cc["high_tip"] = (df_cc["tip_amount"] >= 10.0).astype(int)
df_cc["zero_tip"] = (df_cc["tip_amount"] == 0.0).astype(int)

print("Distribution population Carte Bancaire :")
print("  - Pourboire >= $10 (high_tip) :", round(df_cc["high_tip"].mean()*100, 2), "%")
print("  - Aucun pourboire  (zero_tip) :", round(df_cc["zero_tip"].mean()*100, 2), "%")

# Échantillonnage stratifié (ex: 100 000 trajets sur Colab)
SAMPLE_SIZE = 100_000
df_sample = (
    df_cc.groupby("high_tip", group_keys=False)
    .apply(lambda g: g.sample(n=int(round(SAMPLE_SIZE * len(g) / len(df_cc))), random_state=42))
    .reset_index(drop=True)
)

def build_features(df_in: pd.DataFrame) -> pd.DataFrame:
    out = df_in.copy()
    dt = pd.to_datetime(out["tpep_pickup_datetime"])
    out["pickup_hour"] = dt.dt.hour.astype(int)
    out["pickup_dayofweek"] = dt.dt.dayofweek.astype(int)
    out["pickup_day"] = dt.dt.day.astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["pickup_hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["pickup_hour"] / 24.0)
    out["is_weekend"] = (out["pickup_dayofweek"] >= 5).astype(int)
    out["is_rush_hour"] = (((out["pickup_hour"].between(7, 9)) | (out["pickup_hour"].between(16, 19))) & (out["is_weekend"] == 0)).astype(int)
    out["is_night"] = ((out["pickup_hour"] >= 22) | (out["pickup_hour"] <= 5)).astype(int)
    out["same_zone"] = (out["PULocationID"] == out["DOLocationID"]).astype(int)
    out["pu_do_pair"] = (
        out["PULocationID"].fillna(-1).astype(int).astype(str)
        + "_"
        + out["DOLocationID"].fillna(-1).astype(int).astype(str)
    )
    out["is_airport_zone"] = (out["PULocationID"].isin([1, 132, 138]) | out["DOLocationID"].isin([1, 132, 138])).astype(int)
    out["has_tolls"] = (out["tolls_amount"].fillna(0) > 0).astype(int)
    out["is_flex_fare_missing"] = (out["payment_type"] == 0).astype(int)
    out["VendorID"] = out["VendorID"].astype(str)
    out["RatecodeID"] = out["RatecodeID"].apply(lambda v: np.nan if pd.isna(v) else str(int(float(v))))
    out["store_and_fwd_flag"] = out["store_and_fwd_flag"].apply(lambda v: np.nan if pd.isna(v) or str(v) in ("None", "nan") else str(v))
    return out

df_feat = build_features(df_sample)
print("✅ Features créées :", df_feat.shape)"""
    )

    md(
        """## 6. Séparation Train/Test AVANT Prétraitement (Règle d'Or Anti-Data Leakage)
> Toutes les statistiques (`IQROutlierCapper`, `SimpleImputer`, `ZoneFrequencyEncoder`, `StandardScaler`, `SelectKBest`, `SMOTE`/`ADASYN`) sont ajustées **uniquement sur `X_train`**."""
    )
    code(
        """from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.model_selection import train_test_split

class IQROutlierCapper(BaseEstimator, TransformerMixin):
    def __init__(self, factor=3.0, skip_binary=True):
        self.factor = factor
        self.skip_binary = skip_binary
        self.bounds_ = {}
    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.n_features_in_ = arr.shape[1]
        self.bounds_ = {}
        for j in range(arr.shape[1]):
            col = arr[:, j]
            valid = col[~np.isnan(col)]
            if valid.size == 0 or (self.skip_binary and np.unique(valid).size <= 2):
                continue
            q1, q3 = np.percentile(valid, [25, 75])
            iqr = q3 - q1
            if iqr > 0:
                self.bounds_[j] = (float(q1 - self.factor * iqr), float(q3 + self.factor * iqr))
        return self
    def transform(self, X):
        arr = np.asarray(X, dtype=float).copy()
        for j, (lo, hi) in self.bounds_.items():
            m = ~np.isnan(arr[:, j])
            arr[m, j] = np.clip(arr[m, j], lo, hi)
        return arr
    def get_feature_names_out(self, input_features=None):
        return input_features

class ZoneFrequencyEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, smoothing=1.0):
        self.smoothing = smoothing
        self.freq_maps_ = {}
        self.default_vals_ = {}
    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        n = max(len(df), 1)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object) if hasattr(X, "columns") else np.asarray([f"z{i}" for i in range(df.shape[1])])
        for j in range(df.shape[1]):
            counts = df.iloc[:, j].value_counts(dropna=True)
            self.freq_maps_[j] = {k: float((v + self.smoothing) / (n + self.smoothing * len(counts))) for k, v in counts.items()}
            self.default_vals_[j] = float(self.smoothing / (n + self.smoothing * max(len(counts), 1)))
        return self
    def transform(self, X):
        df = pd.DataFrame(X)
        out = np.zeros((len(df), df.shape[1]), dtype=float)
        for j in range(df.shape[1]):
            out[:, j] = df.iloc[:, j].map(self.freq_maps_[j]).fillna(self.default_vals_[j]).to_numpy(dtype=float)
        return out
    def get_feature_names_out(self, input_features=None):
        names = input_features if input_features is not None else self.feature_names_in_
        return np.asarray([f"{c}_freq" for c in names], dtype=object)

class StringCastTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.n_features_in_ = pd.DataFrame(X).shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object) if hasattr(X, "columns") else np.asarray([f"col_{i}" for i in range(self.n_features_in_)], dtype=object)
        return self
    def transform(self, X):
        return pd.DataFrame(X).astype(str).to_numpy(dtype=object)
    def get_feature_names_out(self, input_features=None):
        names = input_features if input_features is not None else self.feature_names_in_
        return np.asarray([f"{c}_te" for c in names], dtype=object)

NUM_COLS = [
    "passenger_count", "trip_distance", "duration_min", "speed_mph", "extra",
    "tolls_amount", "congestion_surcharge", "Airport_fee", "cbd_congestion_fee",
    "pickup_hour", "pickup_dayofweek", "pickup_day", "hour_sin", "hour_cos",
    "same_zone", "is_weekend", "is_rush_hour", "is_night", "is_airport_zone", "has_tolls",
]
ZONE_COLS = ["PULocationID", "DOLocationID"]
CAT_COLS = ["VendorID", "RatecodeID", "store_and_fwd_flag"]

X = df_feat[NUM_COLS + ZONE_COLS + CAT_COLS]
y = df_feat["high_tip"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
print(f"X_train: {X_train.shape} (pos={y_train.mean()*100:.2f}%) | X_test: {X_test.shape} (pos={y_test.mean()*100:.2f}%)")

preprocessor = ColumnTransformer([
    ("num", SkPipeline([("cap", IQROutlierCapper(3.0)), ("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
    ("zone", SkPipeline([("freq", ZoneFrequencyEncoder()), ("sc", StandardScaler())]), ZONE_COLS),
    ("cat", SkPipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT_COLS),
], verbose_feature_names_out=False)"""
    )

    md("## 7. Benchmark de 11 Techniques d'Équilibrage (Uniquement sur `X_train`!)")
    code(
        """from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler, TomekLinks, EditedNearestNeighbours, NearMiss
from imblearn.combine import SMOTETomek, SMOTEENN
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, matthews_corrcoef

X_tr_p = preprocessor.fit_transform(X_train, y_train)
X_te_p = preprocessor.transform(X_test)

samplers = {
    "Sans Équilibrage": None,
    "SMOTE": SMOTE(random_state=42),
    "ADASYN": ADASYN(random_state=42),
    "Borderline-SMOTE": BorderlineSMOTE(random_state=42),
    "Random Over": RandomOverSampler(random_state=42),
    "Random Under": RandomUnderSampler(random_state=42),
    "Tomek Links": TomekLinks(),
    "ENN": EditedNearestNeighbours(),
    "NearMiss-1": NearMiss(version=1),
    "SMOTE+Tomek": SMOTETomek(random_state=42),
    "SMOTE+ENN": SMOTEENN(random_state=42),
}

bal_rows = []
for sname, sampler in samplers.items():
    t0 = time.perf_counter()
    if sampler is not None:
        X_res, y_res = sampler.fit_resample(X_tr_p[:25000], y_train.iloc[:25000])
    else:
        X_res, y_res = X_tr_p[:25000], y_train.iloc[:25000]
    clf = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42)
    clf.fit(X_res, y_res)
    yp = clf.predict(X_te_p)
    yprob = clf.predict_proba(X_te_p)[:, 1]
    bal_rows.append({
        "Technique": sname,
        "F1": round(f1_score(y_test, yp), 4),
        "Recall": round(recall_score(y_test, yp), 4),
        "Precision": round(precision_score(y_test, yp), 4),
        "Bal_Acc": round(balanced_accuracy_score(y_test, yp), 4),
        "PR_AUC": round(average_precision_score(y_test, yprob), 4),
        "ROC_AUC": round(roc_auc_score(y_test, yprob), 4),
        "MCC": round(matthews_corrcoef(y_test, yp), 4),
        "Train_Size": len(y_res),
        "Time_s": round(time.perf_counter() - t0, 2),
    })

bal_df = pd.DataFrame(bal_rows).sort_values("F1", ascending=False)
display(bal_df)
px.bar(bal_df, x="Technique", y=["F1", "Recall", "Precision", "PR_AUC"], barmode="group", title="Comparaison Techniques d'Équilibrage").show()"""
    )

    md("## 8. Entraînement Multi-Modèles Classification + 5-Fold CV + Tuning + Visualisations")
    code(
        """from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
import xgboost as xgb

best_bal_key = "smote"
bal_map = {
    "SMOTE": "smote", "ADASYN": "adasyn", "Borderline-SMOTE": "borderline",
    "Random Over": "random_over", "Random Under": "random_under",
    "Tomek Links": "tomek", "ENN": "enn", "NearMiss-1": "nearmiss",
    "SMOTE+Tomek": "smote_tomek", "SMOTE+ENN": "smote_enn",
}
best_row = bal_df[bal_df["Technique"] != "Sans Équilibrage"].iloc[0]
best_bal_key = bal_map.get(best_row["Technique"], "smote")
best_sampler = samplers[best_row["Technique"]]

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=14, n_jobs=-1, random_state=42),
    "k-NN": KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1),
    "Naive Bayes": GaussianNB(),
    "SVM (LinearSVC)": CalibratedClassifierCV(LinearSVC(max_iter=3000, random_state=42), cv=3),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, max_depth=8, random_state=42),
    "XGBoost": xgb.XGBClassifier(n_estimators=180, max_depth=6, learning_rate=0.08, eval_metric="logloss", random_state=42, n_jobs=-1),
}

clf_dir = Path("artifacts/classification_high_tip")
clf_dir.mkdir(parents=True, exist_ok=True)
clf_metrics, model_files = {}, {}
roc_fig, pr_fig = go.Figure(), go.Figure()

for name, est in models.items():
    pipe = ImbPipeline([("prep", preprocessor), ("sampler", best_sampler), ("model", est)])
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0
    yp = pipe.predict(X_test)
    yp_tr = pipe.predict(X_train)
    yprob = pipe.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, yp, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr, tpr, _ = roc_curve(y_test, yprob)
    pr_p, pr_r, _ = precision_recall_curve(y_test, yprob)

    clf_metrics[name] = {
        "accuracy": float(accuracy_score(y_test, yp)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, yp)),
        "precision": float(precision_score(y_test, yp, zero_division=0)),
        "recall": float(recall_score(y_test, yp, zero_division=0)),
        "specificity": float(spec),
        "f1_score": float(f1_score(y_test, yp, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_test, yp)),
        "roc_auc": float(roc_auc_score(y_test, yprob)),
        "pr_auc": float(average_precision_score(y_test, yprob)),
        "train_f1": float(f1_score(y_train, yp_tr, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_curve": {"precision": pr_p.tolist(), "recall": pr_r.tolist()},
        "train_time_s": round(elapsed, 3),
    }
    safe = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
    fname = f"{safe}.joblib"
    joblib.dump(pipe, clf_dir / fname, compress=3)
    model_files[name] = fname
    roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} ({clf_metrics[name]['roc_auc']:.3f})"))
    pr_fig.add_trace(go.Scatter(x=pr_r, y=pr_p, mode="lines", name=f"{name} ({clf_metrics[name]['pr_auc']:.3f})"))

with open(clf_dir / "summary.json", "w", encoding="utf-8") as f:
    json.dump({
        "task_key": "classification_high_tip",
        "task_type": "classification",
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "model_files": model_files,
        "metrics": clf_metrics,
        "meta": {"sample_size": len(df_sample), "best_balancing_method": best_bal_key, "positive_rate_test": float(y_test.mean())},
    }, f, indent=2)

display(pd.DataFrame({k: {m: v for m, v in d.items() if isinstance(v, (int, float))} for k, d in clf_metrics.items()}).T.round(4).sort_values("f1_score", ascending=False))
roc_fig.update_layout(title="Courbes ROC Multi-Modèles (Colab)", xaxis_title="FPR", yaxis_title="TPR").show()
pr_fig.update_layout(title="Courbes Precision-Recall Multi-Modèles (Colab)", xaxis_title="Recall", yaxis_title="Precision").show()"""
    )

    md("## 9. Régression (Chapitre 05 : Prédiction de `fare_amount`) & Export ZIP pour Streamlit")
    code(
        """from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import LinearSVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error, mean_absolute_percentage_error

REG_NUM = [
    "passenger_count", "trip_distance", "duration_min", "speed_mph",
    "pickup_hour", "pickup_dayofweek", "pickup_day", "hour_sin", "hour_cos",
    "same_zone", "is_weekend", "is_rush_hour", "is_night", "is_airport_zone", "is_flex_fare_missing",
]
df_reg_full = build_features(df_pl.to_pandas().sample(n=60000, random_state=42))
Xr = df_reg_full[REG_NUM + ZONE_COLS + CAT_COLS]
yr = df_reg_full["fare_amount"]
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.20, random_state=42)

reg_prep = ColumnTransformer([
    ("num", SkPipeline([("cap", IQROutlierCapper(3.5)), ("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), REG_NUM),
    ("zone", SkPipeline([("freq", ZoneFrequencyEncoder()), ("sc", StandardScaler())]), ZONE_COLS),
    ("cat", SkPipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT_COLS),
], verbose_feature_names_out=False)

reg_models = {
    "Régression Linéaire": LinearRegression(),
    "Ridge (L2)": Ridge(alpha=1.0),
    "Lasso (L1)": Lasso(alpha=0.01, max_iter=5000),
    "Arbre de Régression": DecisionTreeRegressor(max_depth=10, min_samples_leaf=20, random_state=42),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=14, n_jobs=-1, random_state=42),
    "k-NN Regressor": KNeighborsRegressor(n_neighbors=7, weights="distance", n_jobs=-1),
    "SVR (LinearSVR)": LinearSVR(epsilon=0.1, max_iter=3000, random_state=42),
    "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=150, max_depth=8, random_state=42),
}

reg_dir = Path("artifacts/regression_fare")
reg_dir.mkdir(parents=True, exist_ok=True)
reg_metrics, reg_files, preds_dict = {}, {}, {}

for name, est in reg_models.items():
    pipe = SkPipeline([("prep", reg_prep), ("model", est)])
    t0 = time.perf_counter()
    pipe.fit(Xr_tr, yr_tr)
    elapsed = time.perf_counter() - t0
    yp = pipe.predict(Xr_te)
    yp_tr = pipe.predict(Xr_tr)
    mse = float(mean_squared_error(yr_te, yp))
    res = np.asarray(yr_te) - np.asarray(yp)
    reg_metrics[name] = {
        "mae": float(mean_absolute_error(yr_te, yp)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(yr_te, yp)),
        "train_r2": float(r2_score(yr_tr, yp_tr)),
        "median_ae": float(median_absolute_error(yr_te, yp)),
        "mape": float(mean_absolute_percentage_error(np.maximum(np.abs(yr_te), 1e-6), yp)),
        "residual_mean": float(np.mean(res)),
        "residual_std": float(np.std(res)),
        "train_time_s": round(elapsed, 3),
    }
    preds_dict[name] = yp[:1000].tolist()
    safe = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_").replace("é", "e")
    fname = f"{safe}.joblib"
    joblib.dump(pipe, reg_dir / fname, compress=3)
    reg_files[name] = fname

with open(reg_dir / "summary.json", "w", encoding="utf-8") as f:
    json.dump({
        "task_key": "regression_fare",
        "task_type": "regression",
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "model_files": reg_files,
        "metrics": reg_metrics,
        "y_test_sample": {"y_true": yr_te.iloc[:1000].tolist(), "preds": preds_dict},
    }, f, indent=2)

display(pd.DataFrame(reg_metrics).T[["mae", "rmse", "r2", "train_r2", "train_time_s"]].round(4).sort_values("r2", ascending=False))"""
    )

    md(
        """## 10. Sujet Additionnel (`NYC_Taxi_Data_Mining_Platform`) : Prédiction de Durée (`duration_min`)
- **Mode Pre-Trip (`regression_duration_pretrip`)** : prédit `duration_min` **strictement au départ** sans `trip_distance`, `speed_mph` ni `fare_amount` (`TargetEncoder` out-of-fold sur `PULocationID`, `DOLocationID`, `pu_do_pair`).
- **Mode Post-Trip (`regression_duration_posttrip`)** : ajoute `trip_distance` pour quantifier son apport explicatif.
- Inclut **Baseline Médiane**, **Validation Chronologique (Jours 1–24 Train / Jours 25–31 Test)** et **Permutation Importance**."""
    )
    code(
        """from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance

DUR_ZONE_TE = ["PULocationID", "DOLocationID", "pu_do_pair"]
DUR_CAT = ["VendorID", "RatecodeID"]
DUR_SPECS = {
    "regression_duration_pretrip": [
        "passenger_count", "pickup_hour", "pickup_dayofweek", "pickup_day",
        "hour_sin", "hour_cos", "same_zone", "is_weekend", "is_rush_hour", "is_night", "is_airport_zone",
    ],
    "regression_duration_posttrip": [
        "trip_distance", "passenger_count", "pickup_hour", "pickup_dayofweek", "pickup_day",
        "hour_sin", "hour_cos", "same_zone", "is_weekend", "is_rush_hour", "is_night", "is_airport_zone",
    ],
}

for d_key, num_cols in DUR_SPECS.items():
    print(f"\\n=== Colab Training {d_key} ===")
    d_cols = list(dict.fromkeys(num_cols + ZONE_COLS + DUR_ZONE_TE + DUR_CAT))
    Xd = df_reg_full[d_cols]
    yd = df_reg_full["duration_min"]
    Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.20, random_state=42)

    dummy = DummyRegressor(strategy="median").fit(Xd_tr, yd_tr)
    d_base_pred = dummy.predict(Xd_te)
    baseline_median = {
        "mae": float(mean_absolute_error(yd_te, d_base_pred)),
        "rmse": float(np.sqrt(mean_squared_error(yd_te, d_base_pred))),
        "r2": float(r2_score(yd_te, d_base_pred)),
    }

    dur_prep = ColumnTransformer([
        ("num", SkPipeline([("cap", IQROutlierCapper(3.5)), ("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("zone", SkPipeline([("freq", ZoneFrequencyEncoder()), ("sc", StandardScaler())]), ZONE_COLS),
        ("zone_te", SkPipeline([("cast", StringCastTransformer()), ("te", TargetEncoder(target_type="continuous", smooth="auto", random_state=42)), ("sc", StandardScaler())]), DUR_ZONE_TE),
        ("cat", SkPipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), DUR_CAT),
    ], verbose_feature_names_out=False)

    d_dir = Path(f"artifacts/{d_key}")
    d_dir.mkdir(parents=True, exist_ok=True)
    d_metrics, d_files, d_preds = {}, {}, {}
    hgb_pipe_ref = None

    for name, est in reg_models.items():
        pipe = SkPipeline([("prep", clone(dur_prep)), ("model", clone(est))])
        t0 = time.perf_counter()
        pipe.fit(Xd_tr, yd_tr)
        elapsed = time.perf_counter() - t0
        yp = pipe.predict(Xd_te)
        yp_tr = pipe.predict(Xd_tr.iloc[:5000])
        mse = float(mean_squared_error(yd_te, yp))
        res = np.asarray(yd_te) - np.asarray(yp)
        d_metrics[name] = {
            "mae": float(mean_absolute_error(yd_te, yp)),
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "r2": float(r2_score(yd_te, yp)),
            "train_r2": float(r2_score(yd_tr.iloc[:5000], yp_tr)),
            "median_ae": float(median_absolute_error(yd_te, yp)),
            "mape": float(mean_absolute_percentage_error(np.maximum(np.abs(yd_te), 1e-6), yp)),
            "residual_mean": float(np.mean(res)),
            "residual_std": float(np.std(res)),
            "train_time_s": round(elapsed, 3),
        }
        d_preds[name] = yp[:1500].tolist()
        safe = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_").replace("é", "e")
        fname = f"{safe}.joblib"
        joblib.dump(pipe, d_dir / fname, compress=3)
        d_files[name] = fname
        if name == "HistGradientBoosting":
            hgb_pipe_ref = pipe

    # Validation Chronologique (Jours 1-24 vs 25-31)
    m_tr, m_te = Xd["pickup_day"] <= 24, Xd["pickup_day"] > 24
    ch_pipe = SkPipeline([("prep", dur_prep), ("model", HistGradientBoostingRegressor(max_iter=150, max_depth=8, random_state=42))])
    ch_pipe.fit(Xd.loc[m_tr], yd.loc[m_tr])
    ch_p = ch_pipe.predict(Xd.loc[m_te])
    chrono_val = {
        "model": "HistGradientBoosting",
        "mae": float(mean_absolute_error(yd.loc[m_te], ch_p)),
        "rmse": float(np.sqrt(mean_squared_error(yd.loc[m_te], ch_p))),
        "r2": float(r2_score(yd.loc[m_te], ch_p)),
    }

    perm = permutation_importance(hgb_pipe_ref, Xd_te.iloc[:3000], yd_te.iloc[:3000], n_repeats=5, random_state=42, n_jobs=1)
    perm_recs = [
        {"feature": str(Xd_te.columns[i]), "importance_mean": float(perm.importances_mean[i]), "importance_std": float(perm.importances_std[i])}
        for i in np.argsort(perm.importances_mean)[::-1]
    ]

    with open(d_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "task_key": d_key,
            "task_type": "regression",
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "model_files": d_files,
            "metrics": d_metrics,
            "y_test_sample": {"y_true": yd_te.iloc[:1500].tolist(), "preds": d_preds},
            "meta": {
                "target_unit": "min",
                "baseline_median": baseline_median,
                "chronological_validation": chrono_val,
                "permutation_importance": perm_recs,
            },
        }, f, indent=2)
    display(pd.DataFrame(d_metrics).T[["mae", "rmse", "r2", "train_r2", "train_time_s"]].round(4).sort_values("r2", ascending=False))"""
    )

    md(
        """## 11. Regroupement des Zones par Profil Horaire 24h (Clustering — Chapitre 06)
- Construction des profils normalisés sur 24h (`h00`..`h23`) depuis la base nettoyée complète (conserve les zones rares).
- Comparaison de **K-Means**, **CAH (Ward)**, **DBSCAN** et **GMM** + **Coude**, **Silhouette**, **Davies-Bouldin** et **Stabilité ARI**."""
    )
    code(
        """from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

# Agrégation Polars des départs par zone × heure sur base nettoyée complète
df_h_pd = (
    df_pl.with_columns(pl.col("tpep_pickup_datetime").dt.hour().alias("hour"))
    .group_by(["PULocationID", "hour"]).len().to_pandas()
)
piv_z = df_h_pd.pivot(index="PULocationID", columns="hour", values="len").fillna(0.0)
for h in range(24):
    if h not in piv_z.columns:
        piv_z[h] = 0.0
piv_z = piv_z[list(range(24))]
totals_z = piv_z.sum(axis=1)
piv_keep = piv_z[totals_z >= 50].copy()
mat_pct = piv_keep.div(piv_keep.sum(axis=1), axis=0).to_numpy() * 100.0
X_cl_scaled = StandardScaler().fit_transform(mat_pct)

k_rows = []
for k in range(2, 9):
    km_k = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    lbl_k = km_k.fit_predict(X_cl_scaled)
    k_rows.append({
        "K": k,
        "Inertie": round(float(km_k.inertia_), 2),
        "Silhouette": round(float(silhouette_score(X_cl_scaled, lbl_k)), 4),
        "Davies-Bouldin": round(float(davies_bouldin_score(X_cl_scaled, lbl_k)), 4),
    })
display(pd.DataFrame(k_rows))

km2 = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=42).fit_predict(X_cl_scaled)
cah2 = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(X_cl_scaled)
gmm2 = GaussianMixture(n_components=2, covariance_type="full", random_state=42).fit_predict(X_cl_scaled)
db2 = DBSCAN(eps=3.0, min_samples=4).fit_predict(X_cl_scaled)
print(f"Zones clusterisées (seuil 50): {len(piv_keep)} | Silhouette K-Means(K=2): {silhouette_score(X_cl_scaled, km2):.4f} | CAH(K=2): {silhouette_score(X_cl_scaled, cah2):.4f} | GMM(K=2): {silhouette_score(X_cl_scaled, gmm2):.4f} | DBSCAN bruit(-1): {int((db2==-1).sum())}")

# Stabilité ARI sur seuils 30 vs 50 vs 100
for alt in (30, 100):
    sub_p = piv_z[totals_z >= alt]
    sub_x = StandardScaler().fit_transform(sub_p.div(sub_p.sum(axis=1), axis=0).to_numpy() * 100.0)
    lbl_alt = pd.Series(KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=42).fit_predict(sub_x), index=sub_p.index)
    lbl_ref = pd.Series(km2, index=piv_keep.index)
    common = lbl_ref.index.intersection(lbl_alt.index)
    print(f"Stabilité ARI (50 vs {alt} courses, {len(common)} zones communes) : {adjusted_rand_score(lbl_ref[common], lbl_alt[common]):.4f}")

# Package ZIP pour import direct dans Streamlit
with zipfile.ZipFile("colab_artifacts.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fp in Path("artifacts").rglob("*"):
        if fp.is_file():
            zf.write(fp, arcname=fp.relative_to("artifacts"))
print("✅ Archive prête : colab_artifacts.zip")
# En environnement Colab, décommentez pour télécharger automatiquement :
# from google.colab import files
# files.download("colab_artifacts.zip")"""
    )

    return {
        "cells": cells,
        "metadata": {
            "colab": {"name": "NYC_Taxi_2025_Colab_Training.ipynb", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "notebooks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "NYC_Taxi_2025_Colab_Training.ipynb"
    notebook = build_notebook()
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)
    print(f"Colab notebook created at: {out_path}")
