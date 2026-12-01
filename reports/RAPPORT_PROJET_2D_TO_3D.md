# Rapport de Projet : De la 2D à la 3D
## Étude exploratoire de trois approches 2D vers 3D : NeRF (Nerfacto), pixelNeRF et LRM (TripoSR)

**Master M2I — Semestre 3 — Module Traitement d'Images & Vision par Ordinateur**  
**Binôme :** Membre 1 (NeRF & pixelNeRF) & Samir (LRM / TripoSR)  
**Date :** Novembre 2026

---

## 1. Introduction & Contexte Scientifique

Le passage d'une ou plusieurs projections 2D (images RGB) à une représentation 3D exploitable constitue un **problème inverse mal posé** (*ill-posed inverse problem*). Lors de l'acquisition photographique, l'information de profondeur ($Z$) est projetée et perdue : une infinité de configurations 3D peuvent théoriquement produire la même projection 2D.

Ce projet présente trois approches représentatives de la **synthèse de nouvelles vues (*Novel View Synthesis - NVS*)** et de la **reconstruction 3D à partir d'images**. Les expériences sont conduites séparément, sur des jeux de données et avec des protocoles différents; elles illustrent les méthodes, mais ne constituent pas un benchmark contrôlé ni un classement de performances :
1. **NeRF (Mildenhall et al., ECCV 2020) :** Représentation implicite continue optimisée par descente de gradient sur une scène unique (*per-scene optimization*).
2. **pixelNeRF (Yu et al., CVPR 2021) :** Généralisation *few-view / single-view* grâce au conditionnement spatial d'un champ de radiance par un encodeur convolutif (ResNet).
3. **LRM (Hong et al., 2023) — implémenté via TripoSR :** Paradigme des grands modèles de reconstruction (*Large Reconstruction Model*) qui prédisent une représentation 3D (Triplane-NeRF) à partir d'une seule image via Vision Transformer. Le code officiel d'Adobe n'étant pas entièrement public, l'expérimentation pratique s'appuie sur **TripoSR** (`stabilityai/TripoSR`), issu de la même famille architecturale.

---

## 2. Nerfacto : méthode de Nerfstudio inspirée de NeRF

### 2.1. Fondements Mathématiques & Architecture
NeRF représente une scène 3D statique continue sous la forme d'une fonction continue vectorielle approximée par un Perceptron Multicouche (MLP) :
$$F_\Theta : (\mathbf{x}, \mathbf{d}) \longrightarrow (\mathbf{c}, \sigma)$$
- $\mathbf{x} = (x, y, z)$ : coordonnées spatiales 3D du point dans l'espace.
- $\mathbf{d} = (\theta, \phi)$ : direction de vue de la caméra (2D unitaire).
- $\mathbf{c} = (r, g, b)$ : couleur RGB émise dépendant de l'angle de vue (gestion des reflets non-lambertiens).
- $\sigma$ : densité volumique (opacité intrinsèque indépendante de la direction).

#### Positional Encoding (Encodage Positionnel)
Pour permettre au MLP d'apprendre les hautes fréquences spatiales (bords nets, textures fines), les coordonnées subissent une projection harmonique :
$$\gamma(p) = \Big( \sin(2^0 \pi p), \cos(2^0 \pi p), \dots, \sin(2^{L-1} \pi p), \cos(2^{L-1} \pi p) \Big)$$

#### Rendu Volumique Numérique (Volume Rendering)
La couleur $C(\mathbf{r})$ d'un rayon $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ est obtenue par quadrature numérique :
$$\hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i \big(1 - \exp(-\sigma_i \delta_i)\big) \mathbf{c}_i \quad \text{avec} \quad T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$$
où $T_i$ désigne la transmittance accumulée (visibilité du rayon jusqu'au point $i$).

### 2.2. Protocole Expérimental & Résultats
- **Implémentation :** Framework Nerfstudio (`nerfacto`). Il s'agit de l'implémentation Nerfacto entraînée sur Lego, et non d'une reproduction exacte du NeRF original.
- **Dataset :** Dataset synthétique officiel *Lego* (Blender).
- **Entraînement :** Entraînement complet *from scratch* mené jusqu'à **30 000 itérations** sur GPU NVIDIA Tesla T4.
- **Rendus générés :**
  - Trajectoire orbitale à 5 000 itérations : `lego_5000_spiral.mp4` (ébauche géométrique visible, bords flous).
  - Checkpoint final : `step-000029999.ckpt` (242 Mo).
- **Métriques de l'évaluation Nerfstudio enregistrée** (ce ne sont pas des scores comparatifs inter-modèles) :
  - **PSNR :** `17.76 dB` ($\pm 3.14$)
  - **SSIM :** `0.7695` ($\pm 0.049$)
  - **LPIPS :** `0.1298` (distance perceptive basse, fidélité structurelle élevée)
  - **Débit de rayons :** 29 016 rayons / sec

---

## 3. Modèle 2 : pixelNeRF (Yu et al., CVPR 2021)

### 3.1. Rupture Conceptuelle & Mécanisme de Conditionnement Spatial
Alors que NeRF classique nécessite des dizaines de vues et des heures d'apprentissage par objet sans pouvoir généraliser, **pixelNeRF** permet la synthèse de nouvelles vues à partir d'**une seule image d'entrée (Single-View NVS)**.

1. **Extraction de Features 2D :**  
   L'image source $I$ traverse un encodeur CNN (**ResNet-34**), extrayant une pyramide de caractéristiques multi-échelles $W(I)$.
2. **Projection Perspective & Alignement Spatial :**  
   Pour chaque point 3D $X$ échantillonné le long d'un rayon de caméra virtuelle, on calcule sa projection perspective $\pi(X)$ sur le plan image source :
   $$f_X = W\big(\pi(X)\big)$$
   par interpolation bilinéaire sur la feature map.
3. **MLP Conditionné :**  
   Le MLP prédit couleur et densité en concaténant les coordonnées spatiales locales et le vecteur de caractéristiques visuelles :
   $$\text{pixelNeRF}(X, \mathbf{d}) = \text{MLP}\big(X, \mathbf{d}, f_X\big)$$

### 3.2. Expérimentation & Inférence Monoculaire
- **Méthodologie :** Inférence directe avec les poids officiels pré-entraînés sur le dataset **ShapeNet SRN Chairs** (`srn_chair`).
- **Entrée :** une vue source (`-P '64'`) d'une scène SRN dont les poses caméra sont connues. L'évaluateur ne prend pas une image arbitraire sans pose.
- **Résultat généré :** Vidéo de rotation 360° `pixelnerf_chair_1view.mp4`.
- **Analyse critique des résultats :**
  - **Forces :** Inférence directe sans réentraînement par scène; le rendu permet d'observer la silhouette prédite depuis une vue source.
  - **Limites :** Résolution native limitée ($128 \times 128$) propre au benchmark SRN ; présence de flou sur les faces masquées non visibles par la vue d'entrée (effet d'hallucination géométrique statistique).

---

## 4. Modèle 3 : LRM (Large Reconstruction Model — Hong et al., 2023) & Implémentation TripoSR — *Volet Samir*

### 4.1. Reconstruction image-vers-3D selon le paradigme LRM
Le troisième axe du projet repose sur le concept **LRM (Hong et al., 2023)** : utiliser un encodeur Vision Transformer et un décodeur Transformer vers une représentation **Triplane-NeRF** ($XY, XZ, YZ$) à grande échelle. Le modèle officiel d'Adobe n'étant pas disponible en open-source complet, l'expérimentation pratique est réalisée avec **TripoSR** (`stabilityai/TripoSR`, Stability AI & VAST), qui met en œuvre ce même paradigme Transformer → Triplane.

1. **Pipeline de Prétraitement Robuste :**
   - Utilisation de la bibliothèque `rembg` (modèle Bria-RMBG 2.0 ONNX) pour la segmentation et le détourage automatique de l'arrière-plan avec masque alpha.
   - Normalisation du canal alpha et redimensionnement du premier plan (`resize_foreground` à 0.85) sur fond neutre.
2. **Architecture DINO + Image-to-Triplane :**
   - Encodeur **Vision Transformer (DINO ViT)** extrayant des représentations sémantiques riches de l'image 2D.
   - Décodeur Transformer prédisant directement les 3 plans orthogonaux du **Triplane NeRF** ($XY, XZ, YZ$).
3. **Inférence et double représentation :**
   - Synthèse de nouvelles vues par rendu de la représentation prédite. Le temps dépend du matériel, du chargement des poids et du protocole; le dépôt ne contient pas de mesure isolant ces facteurs.
   - Extraction directe d'un **maillage 3D explicite (.obj)** via l'algorithme des Marching Cubes (`torchmcubes`) à une résolution de $256^3$.

### 4.2. Protocole Expérimental & Résultats de Samir
- **Implémentation :** TripoSR (`VAST-AI-Research/TripoSR` / `stabilityai/TripoSR`).
- **Données d'entraînement sous-jacentes :** Modèle fondation pré-entraîné sur Objaverse (millions d'objets 3D).
- **Notebook associé :** [`notebooks/03_lrm_triposr_inference.ipynb`](../notebooks/03_lrm_triposr_inference.ipynb).
- **Rendus générés :**
  - Vidéo d'exemple (30 vues, 30 fps) : [`results_renders/lrm_triposr_render.mp4`](../results_renders/lrm_triposr_render.mp4).
  - Extraction maillage : fichier mesh 3D `.obj` structuré.
- **État des résultats :** Le notebook contient une exécution TripoSR exportant une vidéo et un maillage. La durée d'environ 0,6 seconde indiquée dans les notes n'est pas accompagnée d'un protocole de chronométrage vérifiable; elle n'est pas retenue comme mesure comparative. Les faces non observées sont des prédictions du modèle et peuvent comporter des erreurs géométriques.

---

## 5. Mise en perspective des expériences (pas de benchmark commun)

| Propriété / Métrique | 1. Nerfacto (Nerfstudio) | 2. pixelNeRF (Yu 2021) | 3. LRM (Hong 2023) / TripoSR |
| :--- | :--- | :--- | :--- |
| **Auteurs & Date** | Nerfacto (Nerfstudio; inspiré de NeRF) | Yu et al. (CVPR 2021) | Hong et al. (LRM 2023) / Tochilkin et al. (TripoSR 2024) |
| **Paradigme d'apprentissage** | Optimisation continue par scène | Modèle conditionné spatialement (CNN) | Modèle pré-entraîné image-vers-3D |
| **Backbone IA** | Architecture Nerfacto | ResNet + MLP conditionné | Encodeur image + décodeur Transformer et représentation triplane |
| **Nombre de vues requises** | Images multi-vues calibrées | Une vue source SRN pour cette démonstration | Une image RGB |
| **Calibration caméra requise** | Poses fournies par le dataset Blender dans cette expérience; COLMAP n'a pas été utilisé | Poses de caméra fournies par SRN; entrée non calibrée arbitraire non prise en charge par l'évaluateur officiel | Pas de pose caméra d'entrée pour TripoSR |
| **Temps de reconstruction** | Environ 15 min selon le journal de projet; matériel et méthode de chronométrage à documenter | Non mesuré de façon reproductible dans le dépôt | Durée dépendante du matériel; à mesurer avec chargement et prétraitement séparés |
| **Résolution native** | Jusqu'à $800 \times 800$ dans cette expérience | $128 \times 128$ (SRN) | Dépend du prétraitement; extraction mesh paramétrée à $256^3$ |
| **Sortie produite** | Densité volumique continue | Densité volumique continue | **Maillage 3D (.obj) + Rendu vidéo** |
| **Qualité mesurée** | PSNR: **17.76 dB** / SSIM: **0.77** / LPIPS: **0.13** sur l'évaluation Nerfstudio enregistrée | Rendu visuel disponible; pas de métriques communes enregistrées | Rendu et OBJ disponibles dans le notebook; pas de métriques communes enregistrées |

---

## 6. Conclusion Générale

Ce projet illustre l'évolution des représentations de vision 3D entre 2020 et 2024 :
- D'une approche mathématique purement géométrique mais rigide (NeRF),
- À l'introduction du conditionnement par apprentissage profond convolutif (pixelNeRF),
- Jusqu'aux modèles fondation de la famille **LRM** (expérimentés via **TripoSR**), qui prédisent une forme 3D à partir d'une seule image.

Cette étude est exploratoire et met en regard trois démonstrations, sans prétendre mesurer quelle méthode est globalement la meilleure. Les expériences utilisent des données, des entrées et des sorties différentes. Seule l'expérience Nerfacto dispose de métriques quantitatives conservées; elles décrivent cette expérience sur Lego uniquement. Une comparaison quantitative commune nécessiterait des vues cibles appariées et un protocole identique pour chaque méthode. Le script de métriques fourni pourra être utilisé lorsque ces données seront disponibles.
