# 🚕 Taxis de New York — Équipe 10 · Binôme (MOUSSAOUI MOAD & BENASSOU NOUSAIRE)

- **Module** : Data Mining (`5IIRK-DDSI G3 · 2026-2027`) — Encadrant : **Pr. Hiba El Balbali**
- **Sujet** : Taxis de New York
- **Problématique** : *« Quelles zones de la ville ont des profils horaires de courses similaires, et de quoi dépend la durée d'un trajet ? La masse de données impose un échantillonnage soigneusement justifié. »*
- **Descriptif** : Échantillonner les courses de taxis NYC, regrouper les zones par profil horaire et modéliser la durée d'un trajet.

---

## 🎯 Architecture Séquentielle & Fonctionnalités Clés

L'application Streamlit suit un **workflow KDD strict et paramétrable** : chaque étape diagnostique les données, présente des **définitions courtes et accessibles du cours**, laisse choisir outils/hyperparamètres et **exige la validation de l'étape précédente** avant d'ouvrir la suivante.

0. **🎬 Mode Diaporama Soutenance & Accueil** :
   - Démarre systématiquement par **Équipe 10 → Sujet → Problématique → Objectifs → Étapes KDD**.
   - Support de présentation interactif intégré + export HTML autonome (`diaporama_equipe10_nyc_taxi.html`) + **téléchargement/installation directe du Notebook Google Colab (`.ipynb`)**.

1. **📥 Étape 1 — Collecte, Upload & Audit Problèmes** :
   - Upload utilisateur de fichiers `.parquet` ou `.csv` (jusqu'à 500 Mo) + upload optionnel `taxi_zone_lookup.csv` (ou fichier local).
   - Audit Polars complet sur les **6 dimensions qualité**, rôles des variables, doublons, anomalies et pattern structurel **MNAR (`payment_type == 0`)**.

2. **🧼 Étape 2 — Diagnostic & Nettoyage Déterministe Paramétrable (Ch. 02)** :
   - Règles configurables par l'utilisateur : doublons, période dominante, bornes durée (`]1, 180] min`), distance (`]0, 100] mi`), vitesse (`]0.5, 80] mph`), tarifs et codes sentinelles (`Ratecode=99`, `pass=0` → `NaN`).

3. **🎲 Étape 3 — Échantillonnage Justifié (Ch. 03)** :
   - Choix libre parmi les 4 méthodes probabilistes (**Stratifié `heure × jour`**, **Aléatoire simple**, **Systématique $k=N/n$**, **Par grappes**), taille `n` configurable et justification par l'écart **MAD (Heures, Jours, Couverture Zones)**.

4. **⚙️ Étape 4 — Séparation Anti-Fuite, Prétraitement & Sélection (Ch. 02)** :
   - Split **Aléatoire** ou **Chronologique (Jours 1–24 / Jours 25–31)** avant toute statistique.
   - Choix IQR Outliers (Winsorisation vs Suppression sur Train seul), Imputation (`Médiane` / `Moyenne`), Encodage (`TargetEncoder out-of-fold` + `FrequencyEncoder` + `OneHot`), Scaling (`Standard`, `MinMax`, `Robust`), Sélection (`Filtres MI/F`, `Wrapper RFE`, `Embarquée Lasso/RF`).

5. **🗺️ Étape 5 — Clustering des Zones par Profil Horaire 24h (Ch. 06)** :
   - Construction des profils horaires normalisés sur 24h (`h00..h23`), seuil min de courses configurable, et choix parmi les **4 algorithmes du cours** : **K-Means**, **CAH (Dendrogramme + linkage)**, **DBSCAN (densité + bruit `-1`)**, **GMM (probabiliste + BIC)**.
   - Courbe du **Coude**, **Silhouette**, **Davies-Bouldin** et test de **stabilité ARI**.

6. **🤖 Étape 6 — Modèles ML Durée de Trajet (Ch. 05 & Ch. 04)** :
   - Tous les modèles du cours avec hyperparamètres réglables : **Régression Linéaire**, **Ridge (L2)**, **Lasso (L1)**, **Arbre de Régression**, **Random Forest**, **k-NN**, **SVR (linéaire/RBF)** et **HistGradientBoosting** (plus modèles de **Classification Ch. 04** & équilibrage `SMOTE`/`ADASYN`).
   - Comparaison **Mode Au Départ (zéro fuite)** vs **Mode A Posteriori (+ `trip_distance`)** et **Baseline Médiane**.

7. **🔮 Étape 7 — Validation Finale, Prédiction, Limites & Exports** :
   - Validation chronologique (J1–24 vs J25–31), **Permutation Importance**, erreur horaire MAE `0h–23h`, simulateur temps réel relié au cluster de zone, lecture critique (établi vs limites), exports Markdown / HTML / Excel / Diaporama HTML & Notebook Colab.

---

## 📁 Structure du Projet

```text
dataminiing/
├── app.py                                      # Point d'entrée Streamlit (workflow verrouillé par étape)
├── requirements.txt
├── .streamlit/config.toml                      # Thème EMSI & maxUploadSize = 500 Mo
├── notebooks/
│   └── NYC_Taxi_2025_Colab_Training.ipynb      # Notebook Google Colab (téléchargeable depuis le site)
├── scripts/
│   ├── build_colab_notebook.py
│   └── run_colab_training.py
├── src/
│   ├── config.py                               # PROJECT_META Équipe 10, schémas, cibles, zones TLC
│   ├── course_catalog.py                       # Fiches synthétiques des techniques & définitions du cours
│   ├── data_engineering.py                     # Audit dynamique Parquet/CSV, nettoyage paramétrable, MAD
│   ├── feature_engineering.py                  # Features déterministes temporelles & spatiales
│   ├── preprocessing.py                        # IQROutlierCapper, ZoneFrequencyEncoder, TargetEncoder
│   ├── balancing.py                            # 12 techniques d'équilibrage sur Train uniquement
│   ├── feature_selection.py                    # Filter, Wrapper (RFE), Embedded (L1, RF)
│   ├── clustering.py                           # K-Means, CAH, DBSCAN, GMM, Coude, Silhouette, DB, ARI
│   ├── evaluation.py                           # Métriques Classification & Régression
│   ├── modeling.py                             # Tous les modèles Ch. 4 & 5 avec hyperparamètres réglables
│   ├── visualizations.py                       # Graphiques Plotly (MAD, Clustering, Dendrogramme, Résidus)
│   ├── reporting.py                            # Rapports MD/HTML, Excel, Diaporama HTML, ZIP Colab
│   └── ui/                                     # Pages modulaires par étape + Diaporama Soutenance
├── artifacts/                                  # Modèles .joblib & résumés .json pré-entraînés
└── tests/
    └── test_pipeline.py                        # Tests unitaires complets & anti-Data Leakage
```

---

## 🚀 Lancement

```bash
streamlit run app.py
python -m unittest discover -s tests -v
```
