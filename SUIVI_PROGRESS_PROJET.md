# État du projet — 28 novembre 2026

> Vérification complémentaire effectuée le 29 novembre 2026; voir « Contrôle des livrables » ci-dessous.

## Résumé

Les trois volets disposent d'un notebook et de rendus d'exemple. Le projet inclut maintenant des scripts d'inférence réels pour TripoSR et pixelNeRF, ainsi qu'un calculateur commun PSNR/SSIM/LPIPS. Les instructions d'exécution et les limites expérimentales sont dans [`docs/EXECUTION.md`](docs/EXECUTION.md).

Le dépôt ne contient pas de benchmark quantitatif commun aux trois méthodes : les images de référence et les prédictions appariées sont absentes. Les résultats doivent donc être présentés comme trois démonstrations et non comme un classement direct.

## Préparation à la soutenance

**État : base solide pour une soutenance exploratoire, mais vérifications finales nécessaires avant de la considérer prête.** La présentation doit annoncer clairement que les expériences utilisent des protocoles différents et ne constituent pas un classement quantitatif commun.

### Limites à présenter explicitement

- Seul Nerfacto dispose de métriques quantitatives enregistrées. Ces scores proviennent de son évaluation sur Lego et ne se comparent pas directement aux rendus pixelNeRF ou LRM (TripoSR).
- pixelNeRF est démontré sur une scène du dataset SRN Chairs, avec des poses caméra connues; ce n'est pas une inférence sur une photo arbitraire *in-the-wild*.
- Le troisième volet étudie le concept **LRM (Hong et al., 2023)** et s'appuie pratiquement sur l'implémentation open-source **TripoSR** (même paradigme Transformer → Triplane).
- La galerie web est une page statique de résultats pré-calculés. Les OBJ affichés dans l'interface sont schématiques et ne doivent pas être présentés comme des reconstructions issues des modèles.
- Les temps d'inférence ne sont pas mesurés avec un protocole reproductible commun.

### Vérifications à faire avant la présentation

- Ouvrir l'interface web et confirmer que la navigation et la page « Métriques & Benchmark » s'affichent correctement après les dernières modifications.
- Parcourir les notebooks et relire les vidéos et fichiers de résultats qui seront montrés; confirmer la provenance de chaque artefact.
- Harmoniser les diapositives et le rapport avec les limites ci-dessus, en précisant Nerfacto (variante NeRF) et TripoSR (implémentation open-source du paradigme LRM).
- Préparer une explication orale des métriques disponibles, des différences de protocole et de l'absence de benchmark quantitatif commun.

La soutenance peut présenter le projet comme une **étude comparative exploratoire et qualitative** après ces vérifications. Ne pas revendiquer un classement mesuré entre les trois méthodes tant que des vues cibles et vérités terrain appariées ne sont pas disponibles.

## État des volets

| Volet | Artefacts présents | Portée vérifiable |
|---|---|---|
| NeRF / Nerfacto | Notebook Lego 30k, checkpoint local ignoré par Git, métriques JSON et rendus | PSNR 17.7616 ± 3.1408 dB, SSIM 0.7696 ± 0.0491, LPIPS 0.1299 ± 0.0960 dans l'évaluation Nerfstudio enregistrée |
| pixelNeRF | Notebook, vidéo SRN Chairs, image de vue source et lanceur de l'évaluateur officiel | Démonstration sur une scène SRN avec poses caméra connues; pas une photo arbitraire in-the-wild |
| LRM / TripoSR | Notebook d'inférence exécuté, vidéo, mesh notebook et lanceur CLI | Inférence image-vers-3D basée sur le paradigme LRM (implémenté via TripoSR) avec prétraitement optionnel; durée reproductible à mesurer sur l'environnement cible |
| Galerie web | Page statique, vidéos et OBJ d'illustration | Lecture des rendus enregistrés; aucun modèle n'est appelé depuis le navigateur. Les OBJ web sont schématiques. |
| Mesures communes | `src/common/metrics.py` | Calcul par paires de PSNR, SSIM et LPIPS si des dossiers d'images alignées sont fournis |

## Modèles et protocoles

- L'expérience NeRF du dépôt utilise **Nerfacto**, une méthode de Nerfstudio inspirée de NeRF, sur le dataset synthétique Lego. Elle ne constitue pas une reproduction de l'article original de Mildenhall et n'utilise pas COLMAP dans cette expérience.
- pixelNeRF utilise le dépôt et le checkpoint officiels sur SRN Chairs. Son évaluateur exige des caméras calibrées du dataset; une image libre ne suffit pas.
- **Paradigme LRM et implémentation TripoSR :** Le concept de référence du 3ᵉ volet est **LRM (Hong et al., 2023)** (Vision Transformer → Triplane-NeRF); le code officiel d'Adobe n'étant pas ouvert, le dépôt l'expérimente via **TripoSR**, un modèle open-source de la même famille architecturale.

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

## Contrôle des livrables — 29 novembre 2026

- **Interface web :** inspection statique de `web_app/index.html` confirmant les trois onglets « Vue d'ensemble », « Les 3 Modèles » et « Métriques & Benchmark », l'absence de l'ancienne zone de test et la présence de l'explication détaillée PSNR/SSIM/LPIPS. Le contrôle visuel dans un navigateur reste à faire : le service d'automatisation Windows n'a pas pu démarrer.
- **Vidéos :** les vidéos pixelNeRF de `pixelnerf_results/visuals/srn_chair/`, `outputs/pixelnerf_renders/`, `results_renders/` et `web_app/` ont des empreintes SHA-256 identiques entre leurs copies. Les copies TripoSR présentes dans `outputs/`, `results_renders/` et `web_app/` ont également des empreintes identiques. Cela confirme les copies, pas à lui seul l'origine du calcul; les notebooks contiennent les commandes d'export correspondantes.
- **Maillages :** les seuls fichiers OBJ locaux sont `web_app/results/lrm/model.obj` et `web_app/results/pixelnerf/model.obj`. Ce sont des formes schématiques (14 sommets / 11 faces et 12 sommets / 7 faces), pas les maillages exportés des modèles. Leurs commentaires ont été corrigés pour le signaler; leur géométrie n'a pas été modifiée. L'export OBJ de la cellule TripoSR du notebook n'est pas conservé dans le dépôt.
- **Rapport :** le titre et les passages de cadrage présentent le travail comme une étude exploratoire; ils indiquent l'absence de benchmark contrôlé commun.
- **Diapositives :** aucun fichier de présentation (`.pptx`, `.ppt`, `.odp` ou `.key`) n'a été trouvé dans le dépôt. L'alignement des diapositives reste donc à faire lorsqu'elles seront disponibles.
- **Scripts d'inférence :** pas exécutés durant ce contrôle. Le dépôt amont TripoSR, ses dépendances et le dataset/checkpoint SRN nécessaires à pixelNeRF ne sont pas présents dans l'espace de travail.

- **Bilan du contrôle (29 nov.) :** la cohérence documentaire et la structure de l'interface ont été vérifiées sur les fichiers.

## Clôture technique et préparation soutenance — 1er décembre 2026

- **Alignement LRM / TripoSR :** l'ensemble du dépôt (`README.md`, `web_app/index.html`, `docs/EXECUTION.md`, `reports/RAPPORT_PROJET_2D_TO_3D.md` et `reports/rapport_complet/`) est désormais cohérent avec l'article LRM (Hong et al., 2023) transmis à l'enseignant, tout en précisant rigoureusement que son implémentation pratique dans le carnet 03 repose sur **TripoSR** (`stabilityai/TripoSR`).
- **Rapport complet LaTeX finalisé (100 % français, 41 pages) :**
  - Extraction et vérification des séries scalaires réelles et des images de progression (RVB + profondeur) depuis le journal TensorBoard local de Nerfacto (30 000 itérations, durée mesurée $12\,955{,}5$ s, pic VRAM $11\,911{,}1$ Mo).
  - Ajout de 5 nouvelles figures/courbes vectorielles (`architectures_3_modeles.pdf`, `courbes_convergence_nerfacto.pdf`, `courbes_metriques_eval_nerfacto.pdf`, `ressources_gpu_nerfacto.pdf`, `progression_rendus_nerfacto.pdf`) et de tableaux détaillés d'hyperparamètres et de jalons.
  - Mise en page académique complète : suppression de la section anglaise *Abstract*, ajout d'introductions et conclusions de transition dans les chapitres 1 à 4, et pages isolées centrées pour l'*Introduction générale* et les 4 chapitres.
  - PDF compilé et vérifié visuellement : [`reports/rapport_complet/build/rapport_complet_2d_3d.pdf`](reports/rapport_complet/build/rapport_complet_2d_3d.pdf).
- **Nettoyage du dépôt :** suppression des brouillons obsolètes (`rapport_exploratoire_2d_3d.*`), des doublons de logos WhatsApp, de `exemple_rapport.pdf`, du `.docx` périmé, des fichiers intermédiaires de compilation LaTeX et de `notebooks/archive/`.

### Ce qu'il reste uniquement pour passer à la soutenance :
1. **Validation Git :** commiter et pousser l'état final propre sur `main`.
2. **Contrôle visuel rapide de la galerie web :** ouvrir `web_app/index.html` (via `python -m http.server 8083` dans `web_app/`) pour confirmer l'affichage des 3 onglets avant le jour J.
3. **Création des diapositives de soutenance (PowerPoint / Beamer / PDF) :** préparer le support de présentation orale à partir du rapport complet de 41 pages et du plan de soutenance (10–15 min).
