"""Concise, course-aligned technical definitions and problem/solution cards (Pr. Hiba El Balbali — EMSI)."""

from __future__ import annotations

from typing import Dict, List

COURSE_SECTIONS: Dict[str, Dict[str, List[Dict[str, str]]]] = {
    "quality": {
        "title": "📐 Les 6 Dimensions Qualité (Chapitre 02)",
        "items": [
            {"Technique": "Exactitude", "Définition Simple": "La valeur est physiquement vraie (ex. distance > 0, pas de durée de 5000 min)."},
            {"Technique": "Complétude", "Définition Simple": "Taux de valeurs renseignées vs manquantes (MCAR, MAR ou structurel MNAR)."},
            {"Technique": "Cohérence", "Définition Simple": "Les colonnes ne se contredisent pas (ex. distance > 0 et vitesse plausible)."},
            {"Technique": "Unicité", "Définition Simple": "Aucune course enregistrée deux fois à l'identique (doublons exacts)."},
            {"Technique": "Validité", "Définition Simple": "Respect des formats et codes métier attendus (ex. RatecodeID ≠ 99)."},
            {"Technique": "Actualité", "Définition Simple": "Les observations appartiennent bien à la période cible étudiée."},
        ],
    },
    "cleaning": {
        "title": "🧼 Règles de Nettoyage Déterministes (Chapitre 02 — Avant Split)",
        "items": [
            {"Technique": "Suppression Doublons", "Définition Simple": "Évite qu'une course répétée pèse double dans les moyennes et modèles."},
            {"Technique": "Filtrage Hors Domaine", "Définition Simple": "Retire les erreurs de capteur/compteur (durée ≤ 0 ou extrême, distance ≤ 0)."},
            {"Technique": "Sentinelles → NaN", "Définition Simple": "Convertit les faux codes (ex. RatecodeID=99, passagers=0) en valeurs manquantes propres."},
            {"Technique": "Indicateur MNAR", "Définition Simple": "Crée un drapeau binaire quand des champs manquent ensemble pour une cause métier connue."},
        ],
    },
    "sampling": {
        "title": "🎲 Échantillonnage Probabiliste (Chapitre 03)",
        "items": [
            {"Technique": "Stratifié Proportionnel", "Définition Simple": "Découpe en strates homogènes (heure × jour) puis tire dans chaque strate : préserve les cycles."},
            {"Technique": "Aléatoire Simple", "Définition Simple": "Chaque course a la même probabilité n/N d'être tirée au hasard, sans biais d'enquêteur."},
            {"Technique": "Systématique (k = N/n)", "Définition Simple": "Prend 1 course toutes les k lignes depuis un départ aléatoire ; rapide sur fichier ordonné."},
            {"Technique": "Par Grappes (Clusters)", "Définition Simple": "Tire des zones entières (PULocationID) puis garde tous leurs trajets ; plus économique mais plus variable."},
        ],
    },
    "preprocessing": {
        "title": "⚙️ Prétraitement & Sélection Sans Fuite (Chapitre 02 — Fit sur Train seul)",
        "items": [
            {"Technique": "Règle d'Or Anti-Fuite", "Définition Simple": "Séparer Train/Test AVANT de calculer moyennes, médianes, bornes IQR ou écarts-types."},
            {"Technique": "Détection IQR", "Définition Simple": "Repère les valeurs extrêmes hors de [Q1 − k·IQR ; Q3 + k·IQR] pour les plafonner ou filtrer."},
            {"Technique": "Imputation (Médiane / Moyenne / Mode)", "Définition Simple": "Remplace les trous par la médiane (distribution asymétrique) ou la moyenne/mode apprises sur Train."},
            {"Technique": "Encodage (One-Hot / Fréquence / Target)", "Définition Simple": "Transforme les catégories en nombres sans créer d'ordre artificiel ; TargetEncoder encode chaque couple origine-destination."},
            {"Technique": "Standardisation / Normalisation", "Définition Simple": "StandardScaler (z=(x−μ)/σ) ou MinMaxScaler ([0,1]) évitent qu'une grande échelle écrase les autres."},
            {"Technique": "Sélection (Filtre / Wrapper RFE / Embarquée)", "Définition Simple": "Écarte le bruit : Filtres (statistiques), Wrapper RFE (pas à pas), Embarquée (Lasso L1 / Random Forest)."},
        ],
    },
    "clustering": {
        "title": "🗺️ Algorithmes & Métriques Clustering (Chapitre 06)",
        "items": [
            {"Technique": "K-Means (Partitionnement)", "Définition Simple": "Regroupe les zones en K clusters autour de centroïdes en minimisant la distance au centre."},
            {"Technique": "CAH (Hiérarchique)", "Définition Simple": "Fusionne pas à pas les zones les plus proches ; le dendrogramme montre où couper l'arbre."},
            {"Technique": "DBSCAN (Densité)", "Définition Simple": "Relie les zones denses (rayon ε, min_samples) et isole automatiquement les zones atypiques comme bruit (-1)."},
            {"Technique": "GMM (Mélange Gaussien)", "Définition Simple": "Modèle probabiliste : attribue à chaque zone une probabilité d'appartenir à chaque groupe elliptique (critère BIC)."},
            {"Technique": "Coude, Silhouette, Davies-Bouldin & ARI", "Définition Simple": "Coude (inertie), Silhouette ([-1,1], plus haut=mieux), Davies-Bouldin (plus bas=mieux), ARI (stabilité des groupes)."},
        ],
    },
    "regression_models": {
        "title": "📈 Modèles de Régression du Cours (Chapitre 05 + Ensemble)",
        "items": [
            {"Technique": "Régression Linéaire", "Définition Simple": "Ajuste une droite/hyperplan (ŷ = w·X + b) minimisant l'erreur quadratique ; simple et interprétable."},
            {"Technique": "Ridge (L2)", "Définition Simple": "Régression linéaire avec pénalité L2 (α) réduisant la taille des coefficients face à la multicolinéarité."},
            {"Technique": "Lasso (L1)", "Définition Simple": "Régression linéaire avec pénalité L1 (α) capable d'annuler certains coefficients pour sélectionner les variables."},
            {"Technique": "Arbre de Régression", "Définition Simple": "Découpe les trajets par questions successives (max_depth, min_samples_leaf) ; prédit la moyenne par feuille."},
            {"Technique": "Random Forest Regressor", "Définition Simple": "Moyenne de nombreux arbres entraînés sur échantillons bootstrap et sous-ensembles de variables."},
            {"Technique": "k-NN Régression", "Définition Simple": "Prédit la moyenne (ou moyenne pondérée) des durées des k trajets les plus proches (normalisation requise)."},
            {"Technique": "SVR (Support Vector Regression)", "Définition Simple": "Cherche une fonction la plus plate possible dans un tube de tolérance ε (noyau linéaire ou RBF, paramètre C)."},
            {"Technique": "HistGradientBoosting (Bonus)", "Définition Simple": "Arbres séquentiels corrigeant les erreurs résiduelles ; très rapide et précis sur grands tableaux tabulaires."},
        ],
    },
    "classification_models": {
        "title": "🏷️ Modèles de Classification du Cours (Chapitre 04)",
        "items": [
            {"Technique": "Régression Logistique", "Définition Simple": "Transforme un score linéaire z en probabilité entre 0 et 1 via la fonction sigmoïde (régularisation C)."},
            {"Technique": "k-NN Classification", "Définition Simple": "Attribue la classe majoritaire des k voisins les plus proches dans l'espace normalisé."},
            {"Technique": "Arbre de Décision", "Définition Simple": "Suite lisible de règles « si… alors… » guidée par Gini ou Entropie (profondeur max contrôlée)."},
            {"Technique": "Naive Bayes", "Définition Simple": "Applique le théorème de Bayes sous hypothèse d'indépendance des variables ; ultra rapide."},
            {"Technique": "SVM (Marges Maximales)", "Définition Simple": "Trouve l'hyperplan maximisant la marge entre les deux classes (tolérance C)."},
            {"Technique": "Random Forest Classifier", "Définition Simple": "Vote majoritaire d'une forêt d'arbres sur bootstrap ; robuste au bruit et aux outliers."},
        ],
    },
}
