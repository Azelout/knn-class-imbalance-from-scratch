# KNN Classification Challenge 2026

*[Read this in English](README.md)*

## Objectif du Projet
Ce projet consiste à implémenter de A à Z (from scratch) un algorithme des K-Nearest Neighbors (KNN) pour résoudre un problème de classification multiclasse. L'objectif était de maximiser l'Accuracy sur le leaderboard public Kaggle, en dépassant une métrique de base de `0.98731`.

## Le Jeu de Données
Le dataset est constitué de 1012 échantillons d'entraînement répartis sur 7 variables continues (`C1` à `C7`) et classés selon 4 labels (`0`, `1`, `2`, `3`).
Le principal défi (et piège) de ce jeu de données est l'**extrême déséquilibre des classes** :
- **Label 0 : ~80%** des données (814 échantillons)
- **Label 2 : ~8%** (78 échantillons)
- **Label 3 : ~7%** (73 échantillons)
- **Label 1 : ~5%** (47 échantillons)

Ce déséquilibre massif biaise structurellement un KNN "classique" vers la prédiction de la classe majoritaire de par son immense densité spatiale.

## Méthode Scientifique et Validation

### 1. Préparation de l'espace métrique
Les variables `C5`, `C6` et `C7` présentant une très faible variance naturelle face à `C1` et `C2`, une **Normalisation Z-Score** stricte a été appliquée. Sans elle, le classifieur serait aveugle à la moitié des descripteurs de l'espace.

### 2. Le Piège de l'évaluation sur 15%
Le "Public Score" Kaggle nous bloquant obstinément à `0.98731`, nous avons découvert qu'il n'évaluait que 15% du jeu de Test (soit $\sim$ 600 points). Sur un set aussi petit avec $\sim$ 99% de réussite, la précision est numériquement instable.

Nous avons donc bâti un système **Leave-One-Out Cross-Validation (LOO-CV)** sur les `1012` points d'entraînement, ce qui reste l'estimateur mathématique le plus strict pour un tel volume : on isole $1$ point, on l'entraîne sur les $1011$ restants, et ce $1012$ fois.

### 3. Tentatives asymétriques et Impasses
Notre framework LOO-CV nous a permis de tester rigoureusement plusieurs hypothèses :
* **Feature Selection** (retrait de `C5-C7`) : Baisse de l'accuracy LOO-CV (la faible variance de ces colonnes est porteuse d'une information inter-classes cruciale).
* **Inverse Distance Weighting (IDW) + pondération par classe** : Une première implémentation semblait ne pas échapper à la surdensité macroscopique du label `0` (Balanced Accuracy ~0.40), mais ce résultat provenait d'un bug (la colonne `Id`, non normalisée, était incluse dans le calcul de distance). Une fois corrigé, l'IDW pondéré atteint en réalité une Balanced Accuracy ~0.94 en Stratified K-Fold — un résultat correct, mais toujours en retrait par rapport à la solution finale.
* **Ensemble Voting et Polynomial Features** : L'ajout de 10 dimensions artificielles a dilué l'information topologique (la \textit{malédiction de la dimension}), entraînant une sévère dégradation du score ($0.985$).

## La Solution : "Class-Penalized Distance"
La vraie solution passait par la géométrie, pas par la donnée. Les rares erreurs commises par le KNN classique étaient systématiquement des points minoritaires (`Label 2` ou `3`) recouverts territorialement par le `Label 0`.

Plutôt que d'employer un oversampling synthétique lourd (SMOTE), nous avons "tordu" l'espace métrique lors du calcul d'inférence. Si le KNN scrute un point appartenant à une classe minoritaire, on multiplie artificiellement la distance mesurée par une pénalité $< 1$ (il aura l'air mathématiquement plus près qu'il ne l'est).

**Formule appliquée :**
$$ Distance_{Ajustée} = Distance_{Standard} \times \left(\frac{Freq_{classe}}{MaxFreq}\right)^\alpha $$

**Optimum : Manhattan $k=3$ avec $\alpha=0.07$.**
Avec ces variables, la distance locale vers les points Labels `1`, `2` et `3` est réduite par un multiplicateur de $\sim 0.85$. L'Accuracy sur le Leave-One-Out (entièreté du Train set) bondit à **`0.990119`**.

**Confirmation finale (Private Score Kaggle) : `0.99193`.**
Une fois la compétition terminée, le score privé (calculé sur l'intégralité du jeu de test, contrairement au score public limité à 15%) est venu confirmer la fiabilité de notre méthode : `0.99193`, une valeur bien plus proche de notre estimation LOO-CV (`0.990119`) que ne l'était le score public trompeur (`0.98731`). Cela valide a posteriori notre diagnostic initial : le score public était bien un estimateur trop bruité pour juger nos améliorations.

## Utilisation et Structure

```bash
.
├── report.pdf # Le rapport de projet détaillé (anglais)
├── report.tex # Source du rapport LaTeX (anglais)
├── rapport_fr.pdf # Le rapport de projet détaillé (français)
├── rapport_fr.tex # Source du rapport LaTeX (français)
├── notebook/
│ ├── main.ipynb # Notebook Jupyter contenant l'ensemble de l'implémentation (anglais),
│ │ # les fonctions distance, le LOO-CV et la génération csv.
│ ├── main.py # Miroir jupytext (format percent) de main.ipynb, synchronisé automatiquement.
│ ├── main_fr.ipynb # Même notebook, version française.
│ └── main_fr.py # Miroir jupytext de main_fr.ipynb.
├── scripts/
│ └── kernel.py # Utilitaire de dev : noyau Jupyter persistant pour l'itération rapide.
├── plots/ # Graphiques empiriques illustrant notre méthode
│ ├── class_distribution.png
│ ├── feature_variance.png
│ ├── pca_scatter.png
│ ├── alpha_opt.png
│ ├── confusion_matrices.png
│ └── model_comparison.png
└── data/ # Non versionné (voir "Données" ci-dessous)
 ├── train.csv # Données d'entraînement (1012 lignes)
 ├── test.csv # Jeu de challenge aveugle (4000 lignes)
 └── submission.csv # Résultat généré par le modèle final (généré, non versionné).
```

### Installation
```bash
pip install -r requirements.txt
```

### Données
Les fichiers `data/*.csv` proviennent de la compétition Kaggle associée à ce challenge et ne sont pas inclus dans ce dépôt (droits de redistribution non garantis). Pour reproduire les résultats :
1. Télécharger `train.csv`, `test.csv` et `sample_submission.csv` depuis la page de la compétition Kaggle.
2. Les placer dans un dossier `data/` à la racine du projet.
3. Exécuter le notebook comme décrit ci-dessus.

## Conclusion
Ce projet illustre l'importance d'une validation locale rigoureuse (LOO-CV) face au Leaderboard Public instable de Kaggle. L'implémentation finale de la Distance Pénalisée par les proportions résout majestueusement un lourd problème de Class-Imbalance de manière analytique, comme en témoigne le score privé final de `0.99193`, en ligne avec notre estimation LOO-CV.
