# 🚕 NYC Yellow Taxi 2025 — Studio Professionnel de Data Mining, Prétraitement & ML

Application modulaire de **Data Mining & Machine Learning** appliquée au jeu de données **NYC Yellow Taxi Trip Data (Janvier 2025 — 3 475 226 trajets)**, construite selon le processus **KDD (Chapitres 01–05)** et les bonnes pratiques **Data Engineering** et **Data Science** (sans ACP/ACM/AFD).

---

## 🎯 Objectifs & Architecture

1. **Data Engineering** :
   - Lecture colonnaire haute performance via **Polars & PyArrow** sur `yellow_tripdata_2025-01 (1).parquet`.
   - Validation du **Contrat de Schéma** (`EXPECTED_SCHEMA`) et audit des **6 Dimensions de Qualité** (Exactitude, Complétude, Cohérence, Unicité, Validité, Actualité).
   - Détection du pattern **MNAR structurel** (`540 149` lignes `payment_type == 0` Flex Fare).
   - Nettoyage déterministe traçable avec journal de lignage (`cleaning_audit_log`).

2. **Prétraitement & Pipeline Anti-Data Leakage (Chapitre 02)** :
   - Séparation stratifiée **Train / Test (80% / 20%) AVANT** toute statistique.
   - `ColumnTransformer` ajusté uniquement sur `X_train` :
     - `IQROutlierCapper` (bornes IQR apprises sur Train)
     - `SimpleImputer` (médiane / modalité la plus fréquente)
     - `ZoneFrequencyEncoder` (encodage fréquentiel des zones appris sur Train)
     - `TargetEncoder` (encodage cible *out-of-fold* sans fuite sur `PULocationID`, `DOLocationID`, `pu_do_pair`)
     - `OneHotEncoder(handle_unknown="ignore")`
     - `StandardScaler` / `MinMaxScaler` / `RobustScaler` + Transformations Skewness (`Yeo-Johnson`, `Quantile`).
   - Sélection de variables multi-familles : **Filtres** (Variance, Corrélation, Information Mutuelle, ANOVA F), **Wrapper** (`RFE`), **Embarquées** (`Lasso L1`, `Random Forest`).

3. **Échantillonnage & Équilibrage des Classes Déséquilibrées (Chapitre 03)** :
   - 4 méthodes d'échantillonnage probabiliste : **Aléatoire simple**, **Systématique ($k=N/n$)**, **Stratifié proportionnel**, **Par grappes (`PULocationID`)**.
   - **12+ stratégies d'équilibrage appliquées uniquement sur `X_train`** via `imblearn.pipeline.Pipeline` :
     - *Over-sampling* : `SMOTE`, `ADASYN`, `Borderline-SMOTE`, `SVM-SMOTE`, `KMeans-SMOTE`, `RandomOverSampler`
     - *Under-sampling* : `RandomUnderSampler`, `TomekLinks`, `ENN`, `NearMiss-1`
     - *Hybrides* : `SMOTE+Tomek`, `SMOTE+ENN`

4. **Modélisation Classification (Ch. 4) & Régression (Ch. 5) + Entraînement Google Colab** :
   - **Tâches Classification Déséquilibrées** :
     - `classification_high_tip` : Pourboire généreux (`tip_amount ≥ 10 $`, ~7.4% positifs)
     - `classification_zero_tip` : Absence de pourboire (`tip_amount = 0 $`, ~5.6% positifs — piège de l'Accuracy)
   - **Tâches Régression** :
     - `regression_fare` : Prédiction du montant compteur (`fare_amount` en $)
     - `regression_duration_pretrip` : Prédiction de la durée de trajet **au départ** (`duration_min` en min — sans `trip_distance`, `speed_mph` ni tarifs)
     - `regression_duration_posttrip` : Prédiction de la durée de trajet **a posteriori** (`duration_min` en min — avec `trip_distance`)
   - **Modèles** : Logistic Regression, Decision Tree, Random Forest, k-NN, Naive Bayes, SVM (`LinearSVC`), HistGradientBoosting, Gradient Boosting, XGBoost (Colab/optionnel), ainsi que LinearRegression, Ridge, Lasso, DecisionTreeRegressor, RandomForestRegressor, KNeighborsRegressor, LinearSVR, HistGradientBoostingRegressor.
   - **Métriques, Protocoles & Graphes complets** : Matrice de confusion, Accuracy, Balanced Accuracy, Precision, Recall, Specificity, F1-Score, MCC, ROC-AUC, **Precision-Recall AUC (AP)**, optimisation du seuil, diagnostic Train vs Test, Validation Croisée 5-Fold, **Baseline Médiane (`DummyRegressor`)**, **Validation Chronologique (Jours 1–24 Train / Jours 25–31 Test)**, **Permutation Importance**, MAE, MSE, RMSE, R², MAPE et graphiques des résidus.

---

## 📁 Structure du Projet

```text
dataminiing/
├── app.py                                      # Application Streamlit principale
├── requirements.txt
├── .streamlit/config.toml
├── notebooks/
│   └── NYC_Taxi_2025_Colab_Training.ipynb      # Notebook complet pour Google Colab
├── scripts/
│   ├── build_colab_notebook.py
│   └── run_colab_training.py                   # Pipeline d'entraînement complet -> artifacts/
├── src/
│   ├── config.py                               # Schémas, dictionnaires, cibles anti-fuite
│   ├── data_engineering.py                     # Audit Polars, contrat, nettoyage, échantillonnage
│   ├── feature_engineering.py                  # Features déterministes temporelles & spatiales
│   ├── preprocessing.py                        # IQROutlierCapper, ZoneFrequencyEncoder, ColumnTransformer
│   ├── balancing.py                            # 12+ techniques d'équilibrage & benchmark Train-only
│   ├── feature_selection.py                    # Filter, Wrapper (RFE), Embedded (L1, RF)
│   ├── evaluation.py                           # Métriques Classification & Régression + Seuil optimal
│   ├── modeling.py                             # Pipelines ImbLearn/Sklearn, CV 5-fold, Tuning
│   ├── visualizations.py                       # Graphiques interactifs Plotly
│   ├── reporting.py                            # Exports Markdown, HTML, Excel, ZIP Colab
│   └── ui/                                     # Pages modulaires Streamlit
├── artifacts/                                  # Modèles .joblib & résumés .json pré-entraînés
└── tests/
    └── test_pipeline.py                        # Tests unitaires & tests anti-Data Leakage
```

---

## 🚀 Démarrage Rapide

### 1. Entraînement sur Google Colab (ou en local)
- **Sur Google Colab** : Ouvrez `notebooks/NYC_Taxi_2025_Colab_Training.ipynb`, exécutez toutes les cellules, téléchargez `colab_artifacts.zip`, puis importez-le dans l'application Streamlit (**Étape 6 : Modèles ML & Colab**).
- **En local** :
  ```bash
  python scripts/run_colab_training.py --sample-size 40000 --cv-folds 5
  ```

### 2. Lancer l'application Streamlit
```bash
streamlit run app.py
```

### 3. Lancer les tests anti-fuite & qualité
```bash
python -m unittest discover -s tests -v
```
