# Rapport Détaillé du Projet Data Mining — Taxis de New York

**Équipe :** Équipe 10 · Binôme (MOUSSAOUI MOAD & BENASSOU NOUSAIRE)  
**Filière :** 5IIRK-DDSI G3 · 2026-2027 | **Encadrant :** Pr. Hiba El Balbali  
**Jeu de données de référence :** `yellow_tripdata_2025-01 (1).parquet` (3,475,226 trajets × 20 colonnes, 56.42 Mo, mois dominant `2025-01`)

---

## 1. Sujet, Problématique et Objectifs

- **Sujet :** Taxis de New York
- **Problématique :** *Quelles zones de la ville ont des profils horaires de courses similaires, et de quoi dépend la durée d'un trajet ? La masse de données impose un échantillonnage soigneusement justifié.*
- **Descriptif :** Échantillonner les courses de taxis NYC, regrouper les zones par profil horaire et modéliser la durée d'un trajet.
- **Objectifs :**
  1. Auditer la qualité réelle des trajets uploadés et corriger chaque anomalie de façon paramétrable.
  2. Comparer les méthodes d'échantillonnage probabilistes (Ch. 3) et justifier le tirage par l'erreur MAD.
  3. Regrouper les zones NYC par similarité de profil horaire 24h via les algorithmes de Clustering (Ch. 6).
  4. Modéliser la durée d'un trajet sans fuite de données (Ch. 5 & Ch. 4) avec tous les modèles du cours et analyser leurs déterminants.

---

## 2. Jeu de Données de Référence (`yellow_tripdata_2025-01`)

| Caractéristique | Valeur Observée |
|---|---|
| Fichier source | `yellow_tripdata_2025-01 (1).parquet` (56.42 Mo) |
| Volume brut | 3,475,226 courses × 20 variables |
| Zones de départ distinctes | 261 zones TLC |
| Doublons exacts | 0 |
| Lignes MNAR (`payment_type == 0`, 5 champs nuls) | 540,149 (15.54 %) |
| Sentinelles détectées | 41,963 (`RatecodeID=99`), 24,656 (`passenger_count=0`) |

---

## 3. Étape 1 & Étape 2 — Collecte, Audit Qualité (6D) et Nettoyage Paramétrable

Les 6 dimensions qualité mesurées sur les données brutes via Polars sont : Complétude (`96.11%`), Exactitude (`97.73%`), Validité (`98.99%`), Cohérence (`99.21%`), Unicité (`100.0%`) et Actualité (`100.0%`).

| Étape de Nettoyage (Règles Fixes Avant Split) | Lignes Restantes | Lignes Écartées |
|---|---:|---:|
| 0. Chargement brut | 3,475,226 | 0 |
| 1. Suppression doublons exacts | 3,475,226 | 0 |
| 2. Règle temporelle (2025-01 & durée ∈ ]1, 180] min) | 3,433,356 | 41,870 |
| 3. Règles domaine (distance ∈ ]0, 100] mi, tarifs > 0) | 3,241,306 | 192,050 |
| 4. Cohérence vitesse (0.5 < speed_mph ≤ 80 mph) | 3,232,342 | 8,964 |
| 5. Conversion sentinelles (Ratecode=99, passagers=0) → NaN | 3,232,342 | 0 |
| 7. Lignes incomplètes conservées (imputation Médiane/Moyenne/Mode sur Train seul) | 3,232,342 | 0 |

![Audit Qualité et Entonnoir de Nettoyage](figures/fig1_audit_nettoyage_nb.png)

---

## 4. Étape 3 — Échantillonnage Probabiliste Justifié (Chapitre 03)

Afin d'entraîner des modèles coûteux (k-NN, SVR, Random Forest) sans saturer la mémoire tout en préservant fidèlement les cycles horaires et hebdomadaires, quatre méthodes probabilistes ont été comparées face à la population nettoyée via le critère **MAD (Mean Absolute Difference)**.

| Méthode | Effectif | MAD Heures (pts %) | MAD Jours (pts %) | Zones Couvertes | Durée Moy. (min) |
|---|---:|---:|---:|---:|---:|
| Population Complète (Référence) | 100,000 | 0.0 | 0.0 | 230/230 | 14.73 |
| Aléatoire Simple | 20,000 | 0.0878 | 0.2006 | 206/230 | 14.65 |
| Systématique (k = N/n) | 20,000 | 0.0647 | 0.1003 | 202/230 | 14.67 |
| Stratifié Proportionnel | 19,993 | 0.0027 | 0.0038 | 199/230 | 14.67 |
| Par Grappes (PULocationID) | 20,000 | 0.2021 | 0.244 | 38/230 | 14.71 |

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
| Cluster 0 | Profil Soirée / Mixte Urbain (17h–23h) | 112 | 3,115,860 | 18h (6.08%), 15h (5.66%), 22h (5.66%) |
| Cluster 1 | Profil Matinal / Pendulaire (6h–10h) | 112 | 116,040 | 7h (11.45%), 8h (10.64%), 6h (7.97%) |

**Stabilité ARI (Adjusted Rand Index) :**

| Comparaison Seuils | Zones Communes | ARI |
|---|---:|---:|
| 30 vs 50 courses min | 224 | 0.9821 |
| 30 vs 100 courses min | 214 | 0.9813 |

![Profils Horaires 24h des Zones NYC](figures/fig3_clustering_zones_24h_nb.png)

---

## 7. Étape 6 — Modèles de Machine Learning du Cours (Chapitres 05 & 04)

### A. Prédiction de la Durée au Départ (Mode Pre-Trip — Zéro Fuite : sans distance ni tarif)

| Modèle | MAE (min) | RMSE (min) | R² |
|---|---:|---:|---:|
| HistGradientBoosting | 3.937 | 5.912 | 0.6933 |
| Arbre de Régression | 4.367 | 6.648 | 0.6123 |
| Régression Linéaire | 4.563 | 6.846 | 0.5888 |
| Ridge (L2) | 4.563 | 6.845 | 0.5889 |

### B. Prédiction A Posteriori (Mode Post-Trip — 8 Modèles avec `trip_distance`)

| Modèle | MAE (min) | RMSE (min) | R² |
|---|---:|---:|---:|
| HistGradientBoosting | 3.028 | 5.195 | 0.7990 |
| Random Forest Regressor | 3.108 | 5.307 | 0.7903 |
| Arbre de Régression | 3.452 | 5.778 | 0.7514 |
| SVR (LinearSVR) | 3.651 | 6.306 | 0.7039 |
| Lasso (L1) | 3.743 | 6.161 | 0.7174 |
| Ridge (L2) | 3.747 | 6.158 | 0.7177 |
| Régression Linéaire | 3.747 | 6.158 | 0.7177 |
| k-NN Regressor | 3.828 | 6.162 | 0.7173 |

![Comparaison des Modèles ML Durée](figures/fig4_modeles_duree_nb.png)

---

## 8. Étape 7 — Validation, Limites et Conclusions

- **Déterminants principaux de la durée :** la paire Origine–Destination (`pu_do_pair`), les zones de départ/arrivée et l'heure de prise en charge (prouvé par importance par permutation).
- **Limites méthodologiques :** analyse restreinte à un seul mois (`2025-01`), absence de données météo/travaux/trafic temps réel, et distinction stricte entre dépendance prédictive et causalité.
