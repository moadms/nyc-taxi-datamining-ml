# Rapport Détaillé du Projet Data Mining — Taxis de New York

**Équipe :** Équipe 10 · Binôme (MOUSSAOUI MOAD & BENASSOU NOUSAIRE)  
**Filière :** 5IIRK-DDSI G3 · 2026-2027 | **Encadrant :** Pr. Hiba El Balbali  
**Dataset de référence :** `yellow_tripdata_2025-01 (1).parquet` (`3,475,226` trajets × `20` colonnes, `56.42` Mo, mois `2025-01`)

---

## 1. Cadre Académique : Sujet, Problématique et Objectifs

- **Sujet officiel :** Taxis de New York
- **Problématique :** *Quelles zones de la ville ont des profils horaires de courses similaires, et de quoi dépend la durée d'un trajet ? La masse de données impose un échantillonnage soigneusement justifié.*
- **Descriptif :** Échantillonner les courses de taxis NYC, regrouper les zones par profil horaire et modéliser la durée d'un trajet.
- **Objectifs détaillés :**
  1. Auditer la qualité réelle des trajets uploadés et corriger chaque anomalie de façon paramétrable.
  2. Comparer les méthodes d'échantillonnage probabilistes (Ch. 3) et justifier le tirage par l'erreur MAD.
  3. Regrouper les zones NYC par similarité de profil horaire 24h via les algorithmes de Clustering (Ch. 6).
  4. Modéliser la durée d'un trajet sans fuite de données (Ch. 5 & Ch. 4) avec tous les modèles du cours et analyser leurs déterminants.

---

## 2. Jeu de Données de Référence & Dictionnaire des Variables

Le fichier `yellow_tripdata_2025-01 (1).parquet` provient de la *NYC Taxi & Limousine Commission (TLC)* pour janvier 2025 (`2024-12-31 20:47:55` → `2025-02-01 00:00:44`), couvrant `261` zones géographiques.

| Variable | Type Polars | Manquants (%) | Rôle dans le Pipeline KDD |
|---|---|---:|---|
| `VendorID` | `Int32` | 0.0 % | Variable d'analyse (X) |
| `tpep_pickup_datetime` | `Datetime(time_unit='us', time_zone=None)` | 0.0 % | Horodatage → calcule duration_min |
| `tpep_dropoff_datetime` | `Datetime(time_unit='us', time_zone=None)` | 0.0 % | Horodatage → calcule duration_min |
| `passenger_count` | `Int64` | 15.54 % | Variable d'analyse (X) |
| `trip_distance` | `Float64` | 0.0 % | Variable d'analyse (X) |
| `RatecodeID` | `Int64` | 15.54 % | Variable d'analyse (X) |
| `store_and_fwd_flag` | `String` | 15.54 % | Variable d'analyse (X) |
| `PULocationID` | `Int32` | 0.0 % | Zone / Cluster géo (Analyse) |
| `DOLocationID` | `Int32` | 0.0 % | Zone / Cluster géo (Analyse) |
| `payment_type` | `Int64` | 0.0 % | Variable d'analyse (X) |
| `fare_amount` | `Float64` | 0.0 % | Tarif / Exclue en pré-trajet (Anti-fuite) |
| `extra` | `Float64` | 0.0 % | Variable d'analyse (X) |
| `mta_tax` | `Float64` | 0.0 % | Variable d'analyse (X) |
| `tip_amount` | `Float64` | 0.0 % | Tarif / Exclue en pré-trajet (Anti-fuite) |
| `tolls_amount` | `Float64` | 0.0 % | Variable d'analyse (X) |
| `improvement_surcharge` | `Float64` | 0.0 % | Variable d'analyse (X) |
| `total_amount` | `Float64` | 0.0 % | Tarif / Exclue en pré-trajet (Anti-fuite) |
| `congestion_surcharge` | `Float64` | 15.54 % | Variable d'analyse (X) |
| `Airport_fee` | `Float64` | 15.54 % | Variable d'analyse (X) |
| `cbd_congestion_fee` | `Float64` | 0.0 % | Variable d'analyse (X) |

---

## 3. Étape 1 & Étape 2 — Collecte, Audit Qualité 6D & Nettoyage Paramétrable

### 3.1 Anomalies Diagnostiquées avant Nettoyage

| Type d'Anomalie | Volume Détecté | Origine Technique |
|---|---:|---|
| Durées ≤ 0 min (négatives ou nulles) | 2,051 | Erreur d'horodatage / courses annulées |
| Durées extrêmes (> 180 min) | 1,377 | Compteurs non fermés |
| Distances ≤ 0 miles | 90,893 | Capteur GPS inactif / courses fixes |
| Vitesses irréalistes (> 80 mph) | 982 | Incohérence distance/durée |
| Tarifs ≤ 0 $ (`fare_amount`) | 145,516 | Annulations ou litiges |
| Sentinelle `RatecodeID == 99` | 41,963 | Faux code converti en `NaN` |
| Sentinelle `passenger_count == 0` | 24,656 | Faux zéro converti en `NaN` |
| Manquants structurés MNAR (`payment_type == 0`) | 540,149 | 5 colonnes nulles simultanément (15.54 %) |

### 3.2 Entonnoir de Nettoyage Déterministe (Avant Split — Zéro Fuite)

Conformément au Chapitre 02, aucune statistique globale (moyenne, médiane, bornes IQR) n'est apprise avant le split. Seules des règles physiques fixes et des seuils de pourcentage (`%`) de valeurs manquantes paramétrables sont appliqués via Polars :

| Étape de Nettoyage | Lignes Restantes | Lignes Écartées |
|---|---:|---:|
| 0. Chargement brut | 3,475,226 | 0 |
| 1. Suppression doublons exacts | 3,475,226 | 0 |
| 2. Règle temporelle (2025-01 & durée ∈ ]1, 180] min) | 3,433,356 | 41,870 |
| 3. Règles domaine (distance ∈ ]0, 100] mi, tarifs > 0) | 3,241,306 | 192,050 |
| 4. Cohérence vitesse (0.5 < speed_mph ≤ 80 mph) | 3,232,342 | 8,964 |
| 5. Conversion sentinelles (Ratecode=99, passagers=0) → NaN | 3,232,342 | 0 |
| 7. Lignes incomplètes conservées (imputation Médiane/Moyenne/Mode sur Train seul) | 3,232,342 | 0 |

![Audit Qualité 6D et Entonnoir de Nettoyage](figures_color/fig1_audit_nettoyage_color.png)

---

## 4. Étape 3 — Échantillonnage Probabiliste Justifié par l'Erreur MAD (Chapitre 03)

Traiter `3 232 342` courses directement sature la mémoire et ralentit les algorithmes en $O(N^2)$ (k-NN, SVR). L'échantillonnage **Stratifié Proportionnel (Heure × Jour)** préserve la distribution temporelle avec une erreur **MAD Heures = `0.0027` pts %** et **MAD Jours = `0.0038` pts %**, nettement inférieure aux trois autres tirages probabilistes :

| Méthode Probabiliste | Effectif | MAD Heures (pts %) | MAD Jours (pts %) | Zones Couvertes | Durée Moy. (min) |
|---|---:|---:|---:|---:|---:|
| Population Complète (Référence) | 100,000 | 0.0 | 0.0 | 230/230 | 14.73 |
| Aléatoire Simple | 20,000 | 0.0878 | 0.2006 | 206/230 | 14.65 |
| Systématique (k = N/n) | 20,000 | 0.0647 | 0.1003 | 202/230 | 14.67 |
| Stratifié Proportionnel | 19,993 | 0.0027 | 0.0038 | 199/230 | 14.67 |
| Par Grappes (PULocationID) | 20,000 | 0.2021 | 0.244 | 38/230 | 14.71 |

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
| **K-Means (Partitionnement par Centres)** | Regroupe les quartiers en K groupes autour de K profils horaires moyens (centroïdes). | Cluster 0 regroupe les quartiers d'affaires (pic 8h–9h) ; Cluster 1 les quartiers festifs/aéroports (pic 20h–23h). |
| **CAH (Classification Ascendante Hiérarchique)** | Fusionne progressivement les deux zones les plus similaires en un arbre (dendrogramme). | Midtown Center et Midtown East fusionnent très bas dans l'arbre car leurs courbes horaires sont quasi identiques. |
| **DBSCAN (Par Densité + Bruit -1)** | Relie les quartiers proches en zones denses et met à part les zones rares atypiques (`Bruit = -1`). | Si un terminal isolé a un horaire unique la nuit, DBSCAN le signale à part sans perturber les autres groupes. |
| **GMM (Mélange Gaussien Probabiliste)** | Donne pour chaque quartier sa probabilité (%) d'appartenir à chaque groupe (critère BIC). | Chelsea peut appartenir à 65 % au profil « Soirée » et à 35 % au profil « Bureaux en journée ». |
| **Coude, Silhouette, Davies-Bouldin & ARI** | Coude/Silhouette/DB mesurent si les groupes sont bien séparés ; ARI mesure leur stabilité. | Un ARI = 0.98 entre zones ≥ 30 courses et ≥ 100 courses prouve que les clusters découverts sont stables et fiables. |

### 6.2 Résultats K-Means (`K = 2`, Silhouette = `0.2424`, Davies-Bouldin = `1.6030`)

| Cluster | Interprétation | Nb Zones | Total Courses | Durée Moy. | Top 3 Heures Pics | Zones Représentatives |
|---|---|---:|---:|---:|---|---|
| Cluster 0 | Profil Soirée / Mixte Urbain (17h–23h) | 112 | 3,115,860 | 19.11 min | 18h (6.08%), 15h (5.66%), 22h (5.66%) | Midtown Center (161) (160,597), Upper East Side South (237) (157,432), Upper East Side North (236) (149,182), JFK Airport (132) (133,309), Times Sq / Theatre District (230) (117,783) |
| Cluster 1 | Profil Matinal / Pendulaire (6h–10h) | 112 | 116,040 | 31.14 min | 7h (11.45%), 8h (10.64%), 6h (7.97%) | Yorkville East (262) (46,115), Central Harlem North (42) (4,912), Hamilton Heights (116) (3,009), Zone #61 (2,572), Astoria (7) (2,544) |

**Validation de Stabilité (ARI) :**

| Comparaison Seuils | Zones Communes | ARI |
|---|---:|---:|
| 30 vs 50 courses min | 224 | 0.9821 |
| 30 vs 100 courses min | 214 | 0.9813 |

![Clustering Zones 24h et Courbe du Coude/Silhouette](figures_color/fig3_clustering_zones_24h_color.png)

---

## 7. Étape 6 — Modèles de Machine Learning du Cours (Chapitres 05 & 04)

### 7.1 Guide Pédagogique & Exemples Concrets des Modèles Utilisés

| Modèle | Explication Simple | Exemple Concret NYC Taxi |
|---|---|---|
| **Baseline Médiane** | Modèle naïf de référence qui prédit toujours la durée médiane globale (~12 min). | Erreur moyenne (MAE) ≈ 7,5 min : tout vrai modèle ML doit nettement battre cette base ! |
| **Régression Linéaire** | Additionne un poids fixe pour chaque information connue (équation droite simple). | Durée = 8 min de base + 5 min si heure de pointe + 20 min si trajet vers l'aéroport JFK. |
| **Ridge (L2)** | Régression linéaire régularisée (α) qui empêche les poids d'exploser quand deux indices se ressemblent. | Partage équitablement l'effet entre `pickup_hour` et `is_rush_hour` sans sur-apprendre le bruit. |
| **Lasso (L1)** | Régression linéaire qui annule carrément (`= 0`) le poids des variables inutiles. | Si `VendorID` n'aide pas à prédire les minutes, Lasso met son coefficient exactement à 0. |
| **Arbre de Régression** | Pose une suite logique de questions Oui/Non lisibles jusqu'à donner une durée moyenne. | Aéroport = Oui ? → Heure entre 16h et 19h ? → OUI → estimation directe = 46 min. |
| **Random Forest Regressor** | Entraîne 100+ arbres différents et prend la moyenne de leurs prédictions (effet sagesse de la foule). | Un arbre prédit 44 min, un autre 47 min, la forêt sort une prédiction stable ≈ 45,2 min. |
| **k-NN Régression** | Trouve les k trajets historiques les plus ressemblants et calcule la moyenne de leurs durées. | Cherche les 7 courses passées Midtown→JFK un vendredi à 18h et renvoie leur moyenne (~44 min). |
| **SVR (Support Vector Regression)** | Trace une courbe dans un couloir de tolérance ±ε sans se laisser dévier par quelques embouteillages rares. | Ignore une panne exceptionnelle de 150 min pour rester fidèle au trafic habituel du trajet. |
| **HistGradientBoosting** | Enchaîne de petits arbres : chaque nouvel arbre corrige uniquement les minutes d'erreur restantes. | Arbre 1 prédit 30 min (-14 min d'erreur) → Arbre 2 ajoute +10 min → Arbre 3 ajoute +3,5 min ≈ 43,5 min ! |

### 7.2 Performances Complètes — Mode Au Départ (`Pre-Trip`, Zéro Fuite : sans distance ni tarif)

| Modèle | MAE (min) | RMSE (min) | R² | Médiane AE | Train R² | Écart Overfit | Temps |
|---|---:|---:|---:|---:|---:|---:|---:|
| HistGradientBoosting | 3.937 | 5.912 | 0.6933 | 2.750 | 0.8257 | 0.1324 | 8.066 s |
| Arbre de Régression | 4.367 | 6.648 | 0.6123 | 2.929 | 0.7631 | 0.1508 | 0.424 s |
| Régression Linéaire | 4.563 | 6.846 | 0.5888 | 3.283 | 0.8056 | 0.2168 | 0.286 s |
| Ridge (L2) | 4.563 | 6.845 | 0.5889 | 3.285 | 0.8069 | 0.2180 | 0.878 s |

### 7.3 Performances Complètes — Mode A Posteriori (`Post-Trip`, 8 Modèles avec `trip_distance`)

| Modèle | MAE (min) | RMSE (min) | R² | Médiane AE | Train R² | Écart Overfit | Temps |
|---|---:|---:|---:|---:|---:|---:|---:|
| HistGradientBoosting | 3.028 | 5.195 | 0.7990 | 1.934 | 0.8650 | 0.0660 | 1.809 s |
| Random Forest Regressor | 3.108 | 5.307 | 0.7903 | 1.997 | 0.8801 | 0.0899 | 13.374 s |
| Arbre de Régression | 3.452 | 5.778 | 0.7514 | 2.206 | 0.8220 | 0.0706 | 0.528 s |
| SVR (LinearSVR) | 3.651 | 6.306 | 0.7039 | 2.270 | 0.7878 | 0.0840 | 0.801 s |
| Lasso (L1) | 3.743 | 6.161 | 0.7174 | 2.537 | 0.7834 | 0.0660 | 0.384 s |
| Ridge (L2) | 3.747 | 6.158 | 0.7177 | 2.538 | 0.7826 | 0.0650 | 0.309 s |
| Régression Linéaire | 3.747 | 6.158 | 0.7177 | 2.537 | 0.7826 | 0.0649 | 0.629 s |
| k-NN Regressor | 3.828 | 6.162 | 0.7173 | 2.675 | 0.8918 | 0.1745 | 0.525 s |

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
