# État du projet — 28 novembre 2026

## Résumé

Les trois volets disposent d'un notebook et de rendus d'exemple. Le projet inclut maintenant des scripts d'inférence réels pour TripoSR et pixelNeRF, ainsi qu'un calculateur commun PSNR/SSIM/LPIPS. Les instructions d'exécution et les limites expérimentales sont dans [`docs/EXECUTION.md`](docs/EXECUTION.md).

Le dépôt ne contient pas de benchmark quantitatif commun aux trois méthodes : les images de référence et les prédictions appariées sont absentes. Les résultats doivent donc être présentés comme trois démonstrations et non comme un classement direct.

## Préparation à la soutenance

**État : base solide pour une soutenance exploratoire, mais vérifications finales nécessaires avant de la considérer prête.** La présentation doit annoncer clairement que les expériences utilisent des protocoles différents et ne constituent pas un classement quantitatif commun.

### Limites à présenter explicitement

- Seul Nerfacto dispose de métriques quantitatives enregistrées. Ces scores proviennent de son évaluation sur Lego et ne se comparent pas directement aux rendus pixelNeRF ou TripoSR.
- pixelNeRF est démontré sur une scène du dataset SRN Chairs, avec des poses caméra connues; ce n'est pas une inférence sur une photo arbitraire *in-the-wild*.
- Le dépôt exécute TripoSR. LRM (Hong et al.) est une référence théorique distincte et n'est pas le modèle utilisé pour les résultats TripoSR.
- La galerie web est une page statique de résultats pré-calculés. Les OBJ affichés dans l'interface sont schématiques et ne doivent pas être présentés comme des reconstructions issues des modèles.
- Les temps d'inférence ne sont pas mesurés avec un protocole reproductible commun.

### Vérifications à faire avant la présentation

- Ouvrir l'interface web et confirmer que la navigation et la page « Métriques & Benchmark » s'affichent correctement après les dernières modifications.
- Parcourir les notebooks et relire les vidéos et fichiers de résultats qui seront montrés; confirmer la provenance de chaque artefact.
- Harmoniser les diapositives et le rapport avec les limites ci-dessus, en distinguant Nerfacto de NeRF original et TripoSR de LRM.
- Préparer une explication orale des métriques disponibles, des différences de protocole et de l'absence de benchmark quantitatif commun.

La soutenance peut présenter le projet comme une **étude comparative exploratoire et qualitative** après ces vérifications. Ne pas revendiquer un classement mesuré entre les trois méthodes tant que des vues cibles et vérités terrain appariées ne sont pas disponibles.

## État des volets

| Volet | Artefacts présents | Portée vérifiable |
|---|---|---|
| NeRF / Nerfacto | Notebook Lego 30k, checkpoint local ignoré par Git, métriques JSON et rendus | PSNR 17.7616 ± 3.1408 dB, SSIM 0.7696 ± 0.0491, LPIPS 0.1299 ± 0.0960 dans l'évaluation Nerfstudio enregistrée |
| pixelNeRF | Notebook, vidéo SRN Chairs, image de vue source et lanceur de l'évaluateur officiel | Démonstration sur une scène SRN avec poses caméra connues; pas une photo arbitraire in-the-wild |
| TripoSR | Notebook d'inférence exécuté, vidéo, mesh notebook et lanceur CLI | Inférence image-vers-3D avec prétraitement optionnel; durée reproductible à mesurer sur l'environnement cible |
| Galerie web | Page statique, vidéos et OBJ d'illustration | Lecture des rendus enregistrés; aucun modèle n'est appelé depuis le navigateur. Les OBJ web sont schématiques. |
| Mesures communes | `src/common/metrics.py` | Calcul par paires de PSNR, SSIM et LPIPS si des dossiers d'images alignées sont fournis |

## Modèles et protocoles

- L'expérience NeRF du dépôt utilise **Nerfacto**, une méthode de Nerfstudio inspirée de NeRF, sur le dataset synthétique Lego. Elle ne constitue pas une reproduction de l'article original de Mildenhall et n'utilise pas COLMAP dans cette expérience.
- pixelNeRF utilise le dépôt et le checkpoint officiels sur SRN Chairs. Son évaluateur exige des caméras calibrées du dataset; une image libre ne suffit pas.
- **LRM (Hong et al.) et TripoSR sont des modèles distincts.** Ce dépôt exécute TripoSR; LRM sert de référence théorique.

## Commandes principales

TripoSR (après installation des dépendances du dépôt officiel amont) :

```bash
python web_app/models_inference/run_triposr_inference.py \
  --repo /chemin/vers/TripoSR \
  --input web_app/inputs/input_test.jpg \
  --output-dir outputs/lrm_renders \
  --device auto
```

pixelNeRF (après préparation du checkpoint et dataset SRN Chairs) :

```bash
python web_app/models_inference/run_pixelnerf_inference.py \
  --data-dir /chemin/vers/srn/chairs \
  --scene-index 0 --source-view 64 --gpu-id 0
```

Calcul de métriques à partir de paires portant les mêmes noms et dimensions :

```bash
python src/common/metrics.py \
  --ground-truth data/benchmark_samples/ground_truth \
  --predictions outputs/benchmark_samples/predictions \
  --output outputs/benchmark_results/paired_metrics.json
```

## Pour établir un benchmark commun

Préparer pour chaque méthode des images de prédiction et de vérité terrain correspondant exactement aux mêmes vues cibles, à la même résolution et au même prétraitement. Pour évaluer les maillages, fournir aussi un protocole géométrique distinct (alignement, unités, métriques de surface et gestion des zones inconnues). Tant que ces données n'existent pas, ne pas reporter de score ou classement pixelNeRF/TripoSR dans le rapport.
