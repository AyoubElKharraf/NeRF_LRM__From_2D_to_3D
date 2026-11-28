# Guide d'exécution

Les expériences utilisent des environnements distincts : les dépendances historiques de pixelNeRF ne sont pas compatibles avec toutes les versions de PyTorch/Nerfstudio. Les commandes ci-dessous sont à lancer depuis la racine du dépôt, dans Linux ou Colab avec un GPU NVIDIA pour un temps raisonnable. Les scripts ne téléchargent pas de code arbitraire et n'installent pas de paquets automatiquement.

## 1. NeRF (Nerfstudio)

L'expérience documentée est le dataset synthétique Lego de Nerfstudio, entraîné à 30 000 itérations. Le notebook [`notebooks/01_nerf_lego_30k_complete.ipynb`](../notebooks/01_nerf_lego_30k_complete.ipynb) contient les commandes Colab et les étapes de sauvegarde. Le checkpoint existe dans cet espace de travail, mais est ignoré par Git à cause de sa taille; pour un clone propre, il faut le récupérer depuis le stockage de l'équipe ou réexécuter l'entraînement.

Les métriques enregistrées sont : PSNR 17.7616 ± 3.1408 dB, SSIM 0.7696 ± 0.0491, LPIPS 0.1299 ± 0.0960. Elles décrivent l'évaluation Nerfstudio de cette expérience; elles ne sont pas directement comparables aux sorties d'autres jeux de données ou protocoles.

## 2. pixelNeRF (checkpoint officiel, SRN Chairs)

pixelNeRF n'accepte pas une photographie seule dans son évaluateur officiel : le rendu exige un objet du dataset SRN, des poses caméra calibrées et un identifiant de scène. Cette expérience est donc une démonstration monoculaire sur une vue de test SRN, pas une inférence *in-the-wild*.

1. Préparer l'environnement suivant les instructions et versions du dépôt officiel [`repos_reference/pixel-nerf-master`](../repos_reference/pixel-nerf-master).
2. Télécharger le checkpoint officiel et le dataset SRN Chairs de test; les placer comme indiqué dans le README amont.
3. Lancer le script depuis la racine du présent projet :

```bash
python web_app/models_inference/run_pixelnerf_inference.py \
  --data-dir /chemin/vers/srn/chairs \
  --scene-index 0 \
  --source-view 64 \
  --gpu-id 0
```

Le dossier de données doit contenir `chairs_test/`. Le MP4 de l'évaluateur officiel est copié vers `outputs/pixelnerf_renders/output.mp4`; `run_metadata.json` consigne les paramètres. pixelNeRF produit un champ volumique et une vidéo, pas un maillage OBJ. L'OBJ fourni dans `web_app/results/pixelnerf/` est schématique et réservé à l'illustration de l'interface.

## 3. TripoSR (inférence image vers 3D)

Le notebook [`notebooks/03_lrm_triposr_inference.ipynb`](../notebooks/03_lrm_triposr_inference.ipynb) contient une cellule d'inférence TripoSR exécutée et exportant un MP4 et un OBJ. TripoSR est présenté comme un modèle distinct de LRM, même si les deux appartiennent à la famille des méthodes image-vers-3D à représentation triplane.

1. Cloner le dépôt amont [VAST-AI-Research/TripoSR](https://github.com/VAST-AI-Research/TripoSR), installer ses dépendances dans un environnement isolé et vérifier l'accès au modèle `stabilityai/TripoSR` sur Hugging Face.
2. Lancer le script (le chemin amont par défaut est `repos_reference/TripoSR`) :

```bash
python web_app/models_inference/run_triposr_inference.py \
  --repo /chemin/vers/TripoSR \
  --input web_app/inputs/input_test.jpg \
  --output-dir outputs/lrm_renders \
  --device auto
```

Le script sauvegarde `model.obj`, `output.mp4` et `run_metadata.json`. La durée enregistrée inclut le chargement du modèle; comparez les temps uniquement si le matériel, le prétraitement, le chargement et le nombre de vues sont identiques.

## 4. Calcul de métriques sur des vues appariées

Préparer deux répertoires contenant des images RGB ayant les mêmes noms et dimensions. Chaque paire doit représenter la même caméra cible. Les métriques image ne mesurent pas la qualité d'un maillage et ne rendent pas comparable un rendu d'orbite sans vérité terrain correspondante.

Dans l'environnement de calcul choisi, installer `numpy`, `Pillow`, `scikit-image` et `lpips` (installer PyTorch séparément selon CPU/CUDA) :

```bash
pip install numpy Pillow scikit-image lpips
```

Puis lancer :

```bash
python src/common/metrics.py \
  --ground-truth data/benchmark_samples/ground_truth \
  --predictions outputs/benchmark_samples/predictions \
  --output outputs/benchmark_results/paired_metrics.json \
  --device auto
```

Pour calculer uniquement PSNR et SSIM sans installer LPIPS, ajouter `--no-lpips`. Le programme refuse les dimensions incompatibles, apparie les fichiers par nom exact et reporte les fichiers non appariés dans le JSON.

## 5. Galerie web

Ouvrir `web_app/index.html` dans un navigateur ou servir le dossier avec un serveur statique. La page est une galerie des résultats enregistrés; l'import d'une image ne fait qu'afficher un aperçu local. Les contrôles n'exécutent pas les modèles. Les fichiers OBJ présents dans `web_app/results/` sont des maillages schématiques, pas les exports des notebooks.

## État des données et limites de reproductibilité

- Les dossiers de référence et de prédiction du benchmark sont vides (`.gitkeep` uniquement). Aucun score comparatif à trois modèles n'est donc publié.
- Les poids pixelNeRF et les checkpoints TripoSR sont fournis par leurs sources amont et ne sont pas inclus dans le dépôt.
- Les poids NeRF et les données brutes volumineuses sont ignorés par Git. Il faut les obtenir séparément pour répéter les expériences.
- Les vidéos suivies dans le dépôt sont des preuves visuelles; une vidéo seule ne permet pas de vérifier PSNR, SSIM, LPIPS, précision géométrique ou étanchéité du maillage.
