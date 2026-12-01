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

Le document présente l'étude comme exploratoire et entièrement rédigée en français. Le troisième volet suit le paradigme **LRM (Hong et al., 2023)**, mis en œuvre concrètement via **TripoSR**. Les séries scalaires et images de progression (RVB et profondeur) ont été extraites et vérifiées depuis le journal TensorBoard local de Nerfacto (`scripts/nerfacto_tb_series.json`) afin de tracer les courbes réelles sur 30 000 itérations. La galerie web est statique et les OBJ web sont schématiques. La compilation produit un rapport de **41 pages** avec pages de titre isolées pour l'*Introduction générale* et chacun des 4 chapitres.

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

La version finale compile à 41 pages (pages liminaires, pages isolées de chapitres et bibliographie comprises). Le script de compilation affiche le nombre exact de pages du PDF produit.
