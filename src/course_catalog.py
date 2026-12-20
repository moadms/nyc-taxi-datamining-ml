"""Course-aligned technical definitions with concrete NYC Taxi examples anyone can understand (Pr. Hiba El Balbali — EMSI)."""

from __future__ import annotations

from typing import Dict, List

COURSE_SECTIONS: Dict[str, Dict[str, List[Dict[str, str]]]] = {
    "quality": {
        "title": "📐 Les 6 Dimensions Qualité (Chapitre 02)",
        "items": [
            {
                "Technique": "Exactitude",
                "Définition Simple": "La valeur est physiquement réelle et fidèle à la course effectuée.",
                "Exemple": "Un trajet de 0 mile facturé 95 $ ou une vitesse de 400 mph sont détectés comme des erreurs de compteur.",
            },
            {
                "Technique": "Complétude",
                "Définition Simple": "Proportion de champs remplis par rapport aux valeurs manquantes (vides).",
                "Exemple": "Les 540k trajets Flex Fare (payment_type=0) ont 5 colonnes nulles ensemble (oubli structuré MNAR).",
            },
            {
                "Technique": "Cohérence",
                "Définition Simple": "Deux colonnes ne se contredisent pas entre elles sur la même ligne.",
                "Exemple": "Si `trip_distance = 5 mi`, il est incohérent d'avoir une heure d'arrivée antérieure au départ.",
            },
            {
                "Technique": "Unicité",
                "Définition Simple": "Chaque course n'apparaît qu'une seule fois dans le fichier.",
                "Exemple": "Si la même course apparaît 2 fois, elle compterait double dans les durées moyennes.",
            },
            {
                "Technique": "Validité",
                "Définition Simple": "Respect des codes officiels attendus par le dictionnaire du système.",
                "Exemple": "`RatecodeID = 99` ou `0 passager` sont des faux codes sentinelles à convertir en vrais `NaN`.",
            },
            {
                "Technique": "Actualité",
                "Définition Simple": "Les trajets appartiennent bien au mois cible étudié.",
                "Exemple": "On isole le mois dominant (ex. 2025-01) et on écarte les courses égarées d'années différentes.",
            },
        ],
    },
    "cleaning": {
        "title": "🧼 Règles de Nettoyage & Gestion des Manquants (Chapitre 02 — Avant Split)",
        "items": [
            {
                "Technique": "Suppression Doublons & Hors Domaine",
                "Définition Simple": "Écarte les copies exactes et valeurs physiquement impossibles avant toute statistique.",
                "Exemple": "On retire les trajets ≤ 1 min ou > 180 min et les vitesses irréalistes > 80 mph.",
            },
            {
                "Technique": "Sentinelles → NaN & Indicateur MNAR",
                "Définition Simple": "Transforme les faux codes en vrais vides (`NaN`) pour ne pas fausser la moyenne.",
                "Exemple": "`passenger_count = 0` devient `NaN` au lieu de faire baisser artificiellement la moyenne.",
            },
            {
                "Technique": "Suppression Colonne (Seuil %)",
                "Définition Simple": "Supprime une colonne dès que son `%` de vides atteint ou dépasse un seuil fixé.",
                "Exemple": "Avec un seuil à 50 %, une colonne vide à 65 % est retirée ; à 15 %, celles à 15,5 % sont supprimées.",
            },
            {
                "Technique": "Suppression Lignes (Seuil % / ≤ 5%)",
                "Définition Simple": "Retire les lignes trop vides ou toutes les lignes à `NaN` si peu de données sont touchées.",
                "Exemple": "Si seulement 2 % des lignes ont un vide, `dropna()` est sûr ; si c'est 15 % structuré (MNAR), on garde et on impute.",
            },
            {
                "Technique": "Moyenne vs Médiane (Règle Ch. 02)",
                "Définition Simple": "Moyenne pour données symétriques ; Médiane quand quelques valeurs extrêmes tirent vers le haut.",
                "Exemple": "Sur 9 trajets de 10 min et 1 bouchon de 180 min : la Moyenne = 27 min (trompeuse), la Médiane = 10 min (fidèle).",
            },
            {
                "Technique": "Mode / Constante (« Inconnue »)",
                "Définition Simple": "Pour une variable qualitative (texte/code), remplace par la catégorie majoritaire ou « Inconnue ».",
                "Exemple": "`RatecodeID` manquant reçoit le mode `1` (Tarif Standard) ou l'étiquette explicite `Inconnue`.",
            },
        ],
    },
    "sampling": {
        "title": "🎲 Échantillonnage Probabiliste Justifié (Chapitre 03)",
        "items": [
            {
                "Technique": "Stratifié Proportionnel (Recommandé)",
                "Définition Simple": "Découpe la ville en strates (Heure × Jour) puis tire la même proportion dans chacune.",
                "Exemple": "Si 1,2 % des courses partent un vendredi à 18h, notre échantillon de 30k contient aussi ~1,2 % (360 courses) à 18h le vendredi.",
            },
            {
                "Technique": "Aléatoire Simple",
                "Définition Simple": "Tire n lignes au hasard pur : simple mais peut sous-représenter les créneaux nocturnes rares.",
                "Exemple": "Tirage de 30 000 tickets à l'aveugle dans un chapeau de 3,23 millions de trajets.",
            },
            {
                "Technique": "Systématique (k = N/n)",
                "Définition Simple": "Prend 1 course toutes les k lignes depuis un point de départ aléatoire.",
                "Exemple": "Sur 3 000 000 lignes triées pour en garder 30 000, on prélève 1 course toutes les 100 lignes.",
            },
            {
                "Technique": "Par Grappes (Clusters)",
                "Définition Simple": "Tire quelques zones entières (ex. 20 quartiers) et garde tous leurs trajets.",
                "Exemple": "Plus rapide sur le terrain, mais risque d'omettre 90 % des autres quartiers (MAD plus élevée).",
            },
        ],
    },
    "preprocessing": {
        "title": "⚙️ Prétraitement & Sélection Sans Fuite (Chapitre 02 — Fit sur Train seul)",
        "items": [
            {
                "Technique": "Règle d'Or Anti-Fuite",
                "Définition Simple": "Toujours séparer Train (80%) et Test (20%) AVANT de calculer moyennes, médianes ou bornes.",
                "Exemple": "Comme un élève qui révise sur le jeu d'entraînement (80%) sans jamais voir le sujet d'examen (20%).",
            },
            {
                "Technique": "Détection Outliers (IQR vs Z-Score)",
                "Définition Simple": "Plafonne les valeurs extrêmes apprises sur Train (`[Q1−k·IQR ; Q3+k·IQR]` ou `μ ± k·σ`).",
                "Exemple": "Un trajet rare de 140 min est plafonné à la borne haute IQR (ex. 45 min) apprise sur X_train seul.",
            },
            {
                "Technique": "Imputation Médiane / Moyenne / Auto-Skew",
                "Définition Simple": "Comble les vides sur Train : Auto-Skew choisit Moyenne si symétrique et Médiane si asymétrique.",
                "Exemple": "`trip_distance` (asymétrique) reçoit la Médiane (1,7 mi), une variable symétrique reçoit sa Moyenne.",
            },
            {
                "Technique": "Mode, Constante & KNNImputer",
                "Définition Simple": "Mode/« Inconnue » pour les catégories ; KNN estime la valeur manquante d'après les k trajets voisins.",
                "Exemple": "Un trajet sans nombre de passagers reçoit la valeur observée chez les 5 courses les plus similaires.",
            },
            {
                "Technique": "Indicateur de Manquance (MNAR)",
                "Définition Simple": "Crée une colonne 0/1 mémorisant qu'une information manquait avant d'imputer.",
                "Exemple": "Même après imputation de `RatecodeID`, le modèle sait via `0/1` que la course venait d'un statut Flex Fare.",
            },
            {
                "Technique": "Encodage & Mise à l'échelle",
                "Définition Simple": "Transforme zones/catégories en nombres et met toutes les colonnes à la même échelle.",
                "Exemple": "TargetEncoder associe à `Midtown → JFK` sa durée moyenne apprise sur Train (~44 min) au lieu d'un code ID arbitraire.",
            },
        ],
    },
    "clustering": {
        "title": "🗺️ Algorithmes & Métriques de Clustering (Chapitre 06)",
        "items": [
            {
                "Technique": "K-Means (Partitionnement par Centres)",
                "Définition Simple": "Regroupe les quartiers en K groupes autour de K profils horaires moyens (centroïdes).",
                "Exemple": "Cluster 0 regroupe les quartiers d'affaires (pic 8h–9h) ; Cluster 1 les quartiers festifs/aéroports (pic 20h–23h).",
            },
            {
                "Technique": "CAH (Classification Ascendante Hiérarchique)",
                "Définition Simple": "Fusionne progressivement les deux zones les plus similaires en un arbre (dendrogramme).",
                "Exemple": "Midtown Center et Midtown East fusionnent très bas dans l'arbre car leurs courbes horaires sont quasi identiques.",
            },
            {
                "Technique": "DBSCAN (Par Densité + Bruit -1)",
                "Définition Simple": "Relie les quartiers proches en zones denses et met à part les zones rares atypiques (`Bruit = -1`).",
                "Exemple": "Si un terminal isolé a un horaire unique la nuit, DBSCAN le signale à part sans perturber les autres groupes.",
            },
            {
                "Technique": "GMM (Mélange Gaussien Probabiliste)",
                "Définition Simple": "Donne pour chaque quartier sa probabilité (%) d'appartenir à chaque groupe (critère BIC).",
                "Exemple": "Chelsea peut appartenir à 65 % au profil « Soirée » et à 35 % au profil « Bureaux en journée ».",
            },
            {
                "Technique": "Coude, Silhouette, Davies-Bouldin & ARI",
                "Définition Simple": "Coude/Silhouette/DB mesurent si les groupes sont bien séparés ; ARI mesure leur stabilité.",
                "Exemple": "Un ARI = 0.98 entre zones ≥ 30 courses et ≥ 100 courses prouve que les clusters découverts sont stables et fiables.",
            },
        ],
    },
    "regression_models": {
        "title": "📈 Explication Simple & Exemples — Modèles de Régression (Chapitre 05 + Ensemble)",
        "items": [
            {
                "Technique": "Baseline Médiane",
                "Définition Simple": "Modèle naïf de référence qui prédit toujours la durée médiane globale (~12 min).",
                "Exemple": "Erreur moyenne (MAE) ≈ 7,5 min : tout vrai modèle ML doit nettement battre cette base !",
            },
            {
                "Technique": "Régression Linéaire",
                "Définition Simple": "Additionne un poids fixe pour chaque information connue (équation droite simple).",
                "Exemple": "Durée = 8 min de base + 5 min si heure de pointe + 20 min si trajet vers l'aéroport JFK.",
            },
            {
                "Technique": "Ridge (L2)",
                "Définition Simple": "Régression linéaire régularisée (α) qui empêche les poids d'exploser quand deux indices se ressemblent.",
                "Exemple": "Partage équitablement l'effet entre `pickup_hour` et `is_rush_hour` sans sur-apprendre le bruit.",
            },
            {
                "Technique": "Lasso (L1)",
                "Définition Simple": "Régression linéaire qui annule carrément (`= 0`) le poids des variables inutiles.",
                "Exemple": "Si `VendorID` n'aide pas à prédire les minutes, Lasso met son coefficient exactement à 0.",
            },
            {
                "Technique": "Arbre de Régression",
                "Définition Simple": "Pose une suite logique de questions Oui/Non lisibles jusqu'à donner une durée moyenne.",
                "Exemple": "Aéroport = Oui ? → Heure entre 16h et 19h ? → OUI → estimation directe = 46 min.",
            },
            {
                "Technique": "Random Forest Regressor",
                "Définition Simple": "Entraîne 100+ arbres différents et prend la moyenne de leurs prédictions (effet sagesse de la foule).",
                "Exemple": "Un arbre prédit 44 min, un autre 47 min, la forêt sort une prédiction stable ≈ 45,2 min.",
            },
            {
                "Technique": "k-NN Régression",
                "Définition Simple": "Trouve les k trajets historiques les plus ressemblants et calcule la moyenne de leurs durées.",
                "Exemple": "Cherche les 7 courses passées Midtown→JFK un vendredi à 18h et renvoie leur moyenne (~44 min).",
            },
            {
                "Technique": "SVR (Support Vector Regression)",
                "Définition Simple": "Trace une courbe dans un couloir de tolérance ±ε sans se laisser dévier par quelques embouteillages rares.",
                "Exemple": "Ignore une panne exceptionnelle de 150 min pour rester fidèle au trafic habituel du trajet.",
            },
            {
                "Technique": "HistGradientBoosting",
                "Définition Simple": "Enchaîne de petits arbres : chaque nouvel arbre corrige uniquement les minutes d'erreur restantes.",
                "Exemple": "Arbre 1 prédit 30 min (-14 min d'erreur) → Arbre 2 ajoute +10 min → Arbre 3 ajoute +3,5 min ≈ 43,5 min !",
            },
        ],
    },
    "classification_models": {
        "title": "🏷️ Explication Simple & Exemples — Classification (Chapitre 04)",
        "items": [
            {
                "Technique": "Régression Logistique",
                "Définition Simple": "Calcule un score linéaire puis le convertit en probabilité entre 0 % et 100 %.",
                "Exemple": "Renvoie `84 % de chance` qu'une course Midtown → JFK dépasse 20 minutes (= Trajet Long).",
            },
            {
                "Technique": "k-NN Classification",
                "Définition Simple": "Vote majoritaire des k trajets passés les plus proches dans l'espace normalisé.",
                "Exemple": "Si 6 des 7 trajets les plus similaires ont duré ≥ 20 min, le modèle classe la course en « Trajet Long ».",
            },
            {
                "Technique": "Arbre de Décision",
                "Définition Simple": "Règles « Si… Alors… » guidées par la pureté (Gini / Entropie).",
                "Exemple": "Si `is_airport_zone = 1`, alors 92 % de probabilité de trajet long (≥ 20 min).",
            },
            {
                "Technique": "Naive Bayes",
                "Définition Simple": "Multiplie rapidement les probabilités indépendantes de chaque indice via le théorème de Bayes.",
                "Exemple": "Combine P(Long | JFK) × P(Long | 18h) en quelques millisecondes même sur de gros volumes.",
            },
            {
                "Technique": "SVM (Marges Maximales)",
                "Définition Simple": "Cherche la frontière la plus large possible entre « Trajet Standard » et « Trajet Long ».",
                "Exemple": "Trace une séparation nette avec marge de sécurité (paramètre C) autour des cas limites (~19–21 min).",
            },
            {
                "Technique": "Random Forest & HistGradientBoosting",
                "Définition Simple": "Agrègent de nombreux arbres pour classer avec robustesse même sur données complexes.",
                "Exemple": "Détectent les combinaisons rares (ex. aéroport + week-end + nuit) sans sur-apprendre.",
            },
        ],
    },
}
