# Rapport complet LaTeX

Ce dossier contient les sources du rapport, découpées par pages liminaires et chapitres, les figures produites à partir des résultats présents dans le dépôt, la bibliographie BibTeX et le script de génération des figures.

## Structure

- `main.tex` : point d'entrée LaTeX.
- `preambule.tex` : mise en page, langues, typographie et styles.
- `pages/` : garde, remerciements, résumé, abstract et abréviations.
- `chapitres/` : introduction, quatre chapitres et conclusion générale.
- `bibliographie/references.bib` : références citées dans le texte.
- `figures/` : schémas vectoriels, graphiques et images extraites des rendus du dépôt.
- `scripts/generate_figures.py` : régénération des illustrations dérivées des artefacts existants; n'exécute aucun modèle.
- `build/rapport_complet_2d_3d.pdf` : PDF compilé.

Le document présente l'étude comme exploratoire. Les seules mesures numériques conservées concernent Nerfacto sur Lego; pixelNeRF et TripoSR sont illustrés par des rendus produits dans leurs protocoles respectifs. La galerie web est statique et les OBJ web sont schématiques. Aucune courbe d'apprentissage n'est inventée : bien qu'un fichier TensorBoard volumineux existe localement, ses séries n'ont pas été extraites et vérifiées dans cette édition.

## Compiler sous Windows avec MiKTeX

Depuis la racine du projet, exécuter :

```powershell
powershell -ExecutionPolicy Bypass -File reports/rapport_complet/compile.ps1
```

Le script utilise `pdflatex` et `bibtex`, compile plusieurs fois pour stabiliser les références et place le PDF dans `reports/rapport_complet/build/`. Il recherche d'abord les commandes dans `PATH`, puis dans l'installation utilisateur habituelle de MiKTeX. MiKTeX peut proposer d'installer des paquets manquants.

Pour régénérer uniquement les figures, depuis la racine du dépôt :

```powershell
py -3.15 reports/rapport_complet/scripts/generate_figures.py
```

La version finale vise 30 à 35 pages, références et pages liminaires comprises. Le nombre exact peut varier selon la version des paquets LaTeX; le script de compilation affiche le nombre de pages du PDF produit.
