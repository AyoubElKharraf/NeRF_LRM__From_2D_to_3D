"""Build report illustrations from evidence already stored in the repository.

Run from the project root with: py -3.15 reports/rapport_complet/scripts/generate_figures.py
The script does not run or modify any model.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = Path(__file__).resolve().parent
OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


def box(ax, xy, wh, title, body, color="#e8f1f5", edge="#164e63", title_color="#123b4a"):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.018,rounding_size=0.025",
                           facecolor=color, edgecolor=edge, linewidth=1.25)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * .72, title, ha="center", va="center", weight="bold",
            color=title_color, fontsize=8.8)
    ax.text(x + w / 2, y + h * .34, body, ha="center", va="center", color="#263746",
            fontsize=7.5, linespacing=1.32, wrap=True)


def arrow(ax, start, end, color="#486581"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12,
                                 linewidth=1.15, color=color))


def architecture_figure() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(.5, .965, "Trois branches expérimentales indépendantes", ha="center", va="top",
            fontsize=14.5, weight="bold", color="#164e63")
    columns = [
        (.035, "A  NeRF (Nerfacto) / Lego", "Multi-vues synthétiques\nposes Blender connues",
         "Nerfacto\noptimisation par scène\n30 000 itérations", "Champ volumique\n+ rendus d'évaluation",
         "PSNR / SSIM / LPIPS\nenregistrés"),
        (.352, "B  pixelNeRF / SRN", "1 vue source\nChaises SRN, caméra connue",
         "Encodeur CNN + champ\nconditionné (poids officiels)", "Champ volumique\n+ vidéo de vues",
         "Résultat visuel ;\npas de score commun"),
        (.669, "C  LRM (TripoSR) / objet", "1 image d'objet\ndétourage alpha",
         "Encodeur + décodeur\nTransformeur / triplans", "Rendu orbital et\nexport OBJ en session",
         "Pas de métriques\ncommunes conservées"),
    ]
    for x, head, inp, model, output, eval_ in columns:
        ax.text(x + .14, .87, head, ha="center", va="center", fontsize=10, weight="bold", color="#164e63")
        ys = [.68, .46, .24, .045]
        titles = ["ENTRÉE", "TRAITEMENT", "ARTEFACTS", "ÉVALUATION"]
        bodies = [inp, model, output, eval_]
        for y, title, body in zip(ys, titles, bodies):
            box(ax, (x, y), (.28, .135), title, body,
                color="#eef5f7" if title != "ÉVALUATION" else "#fff3db",
                edge="#4f8294" if title != "ÉVALUATION" else "#b7791f")
        for y in [.68, .46, .24]:
            arrow(ax, (x + .14, y), (x + .14, y - .07))
    ax.text(.5, .005, "Protocoles, entrées et sorties distincts : aucune comparaison quantitative directe entre branches.",
            ha="center", va="bottom", fontsize=8, color="#9b2c2c", weight="bold")
    fig.tight_layout(pad=1.1)
    fig.savefig(OUT / "architecture_experimentale.pdf", bbox_inches="tight")
    fig.savefig(OUT / "architecture_experimentale.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def architectures_3_modeles_figure() -> None:
    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(.5, .96, "Comparaison interne des architectures : de NeRF à LRM", ha="center", va="top",
            fontsize=14, weight="bold", color="#164e63")

    rows = [
        (0.67, "1. NeRF / Nerfacto", "#e8f1f5", "#164e63", [
            ("Entrée multi-vues", "30–100+ photos\ncalibrées (x, d)"),
            ("Encodage spatial", "Encodage harmonique\nou hachage multirésol."),
            ("Réseau principal", "Perceptron multicouche\noptimisé par scène"),
            ("Sortie & rendu", "Densité σ + couleur\nRendu volumique"),
        ]),
        (0.38, "2. pixelNeRF", "#eef2ff", "#3730a3", [
            ("Entrée monoculaire", "1 vue calibrée\n(Chaises SRN)"),
            ("Encodeur 2D CNN", "ResNet-34 : pyramide\nde descripteurs W(I)"),
            ("Alignement spatial", "Projection π(X) +\nMLP conditionné"),
            ("Sortie & rendu", "Champ conditionné\nVidéo orbitale"),
        ]),
        (0.09, "3. LRM (via TripoSR)", "#ecfeff", "#0e7490", [
            ("Entrée quelconque", "1 image RVB\ndétourage alpha"),
            ("Encodeur visuel", "Transformeur visuel\nDINO (sans pose)"),
            ("Décodeur 3D", "Attention croisée ->\nTriplans (XY, XZ, YZ)"),
            ("Sortie & maillage", "Rendu rapide + Cubes\nmarchants (.OBJ)"),
        ]),
    ]

    xs = [0.21, 0.415, 0.62, 0.825]
    w = 0.165
    h = 0.19
    for y, label, bg, edge, stages in rows:
        ax.text(0.095, y + h / 2, label.replace(" (", "\n(").replace(" / ", "\n/ "), ha="center", va="center",
                fontsize=9.2, weight="bold", color=edge)
        for idx, (st_title, st_body) in enumerate(stages):
            patch = FancyBboxPatch((xs[idx], y), w, h, boxstyle="round,pad=0.005,rounding_size=0.02",
                                   facecolor=bg, edgecolor=edge, linewidth=1.25)
            ax.add_patch(patch)
            ax.text(xs[idx] + w / 2, y + h * .72, st_title, ha="center", va="center", weight="bold",
                    color=edge, fontsize=8.4)
            ax.text(xs[idx] + w / 2, y + h * .34, st_body, ha="center", va="center", color="#263746",
                    fontsize=7.3, linespacing=1.3)
            if idx < len(stages) - 1:
                arrow(ax, (xs[idx] + w + 0.006, y + h / 2), (xs[idx + 1] - 0.006, y + h / 2), color=edge)

    ax.text(.5, .02, "Évolution conceptuelle : de l'optimisation spécifique par scène (NeRF) à la généralisation par Transformeur (LRM / TripoSR).",
            ha="center", fontsize=8.2, color="#475569", style="italic")
    fig.tight_layout(pad=0.8)
    fig.savefig(OUT / "architectures_3_modeles.pdf", bbox_inches="tight")
    fig.savefig(OUT / "architectures_3_modeles.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def volume_rendering_figure() -> None:
    fig, ax = plt.subplots(figsize=(9.2, 3.5))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(.5, .92, "Principe du rendu volumique le long d'un rayon", ha="center",
            fontsize=14, weight="bold", color="#164e63")
    ax.add_patch(FancyBboxPatch((.035, .31), .11, .34, boxstyle="round,pad=.01",
                                fc="#edf2f7", ec="#718096"))
    ax.text(.09, .48, "Caméra\norigine $\\mathbf{o}$", ha="center", va="center", fontsize=9)
    ax.add_patch(FancyBboxPatch((.86, .31), .11, .34, boxstyle="round,pad=.01",
                                fc="#fff3db", ec="#b7791f"))
    ax.text(.915, .48, "Pixel\n$\\hat{C}(\\mathbf{r})$", ha="center", va="center", fontsize=9)
    ax.plot([.145, .86], [.48, .48], color="#164e63", lw=2)
    for idx, xx in enumerate(np.linspace(.27, .74, 6), 1):
        ax.add_patch(Circle((xx, .48), .026, fc=plt.cm.viridis(.12 + idx * .11), ec="white", lw=.8))
        ax.text(xx, .30, f"$t_{idx}$", ha="center", fontsize=8)
        ax.text(xx, .64, f"$\\sigma_{idx}, c_{idx}$", ha="center", fontsize=7.5)
    ax.text(.5, .14,
            r"$\\hat{C}(\\mathbf{r}) = \\sum_i T_i(1-e^{-\\sigma_i\\delta_i})\\,\\mathbf{c}_i$"
            .replace("\\\\", "\\"), ha="center", fontsize=13, color="#263746")
    ax.text(.5, .045, "La transmittance $T_i$ pondère la contribution visible de chaque échantillon.",
            ha="center", fontsize=8, color="#52606d")
    fig.tight_layout()
    fig.savefig(OUT / "rendu_volumique.pdf", bbox_inches="tight")
    fig.savefig(OUT / "rendu_volumique.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def software_architecture_figure() -> None:
    fig, ax = plt.subplots(figsize=(10, 5.3))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(.5, .96, "Architecture logicielle et circulation des artefacts",
            ha="center", va="top", fontsize=14, weight="bold", color="#164e63")
    box(ax, (.03, .68), (.27, .18), "Carnets d'expérimentation",
        "Nerfacto / Lego\npixelNeRF / SRN\nLRM (TripoSR) / image", color="#eef5f7")
    box(ax, (.365, .68), (.27, .18), "Adaptateurs d'inférence",
        "run_pixelnerf_inference.py\nrun_triposr_inference.py\n(appels aux dépôts amont)", color="#eef5f7")
    box(ax, (.70, .68), (.27, .18), "Artefacts de résultats",
        "vidéos et images\nJSON et journal TensorBoard\npoint de sauvegarde local", color="#eef5f7")
    arrow(ax, (.30, .77), (.365, .77)); arrow(ax, (.635, .77), (.70, .77))
    box(ax, (.08, .30), (.35, .20), "Calculateur commun de métriques",
        "src/common/metrics.py\nappariement par nom\nRVB et dimensions identiques", color="#eaf5ee", edge="#2d6a4f")
    box(ax, (.57, .30), (.35, .20), "Galerie web statique",
        "web_app/index.html\nlecture de médias pré-calculés\nOBJ d'illustration schématiques", color="#fff3db", edge="#b7791f")
    arrow(ax, (.80, .68), (.78, .50), color="#b7791f")
    arrow(ax, (.43, .40), (.57, .40), color="#718096")
    ax.text(.5, .12, "Aucun appel de modèle depuis le navigateur ; les scores communs exigent des paires de vues absentes du dépôt.",
            ha="center", fontsize=8.5, color="#9b2c2c", weight="bold")
    ax.text(.5, .05, "Le flux entre modèles, évaluation et interface reste modulaire ; la galerie ne constitue pas un service d'inférence.",
            ha="center", fontsize=8, color="#52606d")
    fig.tight_layout()
    fig.savefig(OUT / "architecture_logicielle.pdf", bbox_inches="tight")
    fig.savefig(OUT / "architecture_logicielle.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def pixelnerf_pair_figure() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.7))
    for ax, path, title in [(axes[0], OUT / "pixelnerf_entree.jpg", "Vue source SRN\ncaméra 64"),
                            (axes[1], OUT / "pixelnerf_vue_1.png", "Extrait du rendu orbital\npixelNeRF")]:
        with Image.open(path) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(title, fontsize=10, weight="bold", color="#164e63")
        ax.axis("off")
    fig.suptitle("Exemple d'entrée et de sortie pixelNeRF archivées", fontsize=13,
                 weight="bold", color="#164e63")
    fig.text(.5, .02, "Paire illustrative uniquement : l'image source et la caméra cible ne sont pas archivées avec une vérité terrain alignée.",
             ha="center", fontsize=8, color="#7b341e")
    fig.tight_layout(rect=[0, .07, 1, .90])
    fig.savefig(OUT / "pixelnerf_entree_sortie.pdf", bbox_inches="tight")
    fig.savefig(OUT / "pixelnerf_entree_sortie.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def metrics_figure() -> None:
    source = ROOT / "outputs/benchmark_results/metrics_30000.json"
    values = json.loads(source.read_text(encoding="utf-8"))["results"]
    specs = [("PSNR", values["psnr"], values["psnr_std"], "dB", "Plus haut est préférable"),
             ("SSIM", values["ssim"], values["ssim_std"], "indice", "Plus proche de 1 est préférable"),
             ("LPIPS", values["lpips"], values["lpips_std"], "distance", "Plus bas est préférable")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7))
    colors = ["#287d8e", "#4c956c", "#d08c36"]
    for ax, (title, mean, std, unit, direction), color in zip(axes, specs, colors):
        ax.bar([0], [mean], yerr=[std], color=color, width=.48, capsize=6,
               error_kw={"elinewidth": 1.5, "capthick": 1.5})
        ax.set_xticks([0], ["Évaluation\nNerfacto / Lego"])
        ax.set_title(title, weight="bold", color="#164e63", fontsize=12)
        ax.set_ylabel(unit)
        ax.set_ylim(0, mean + std + max(mean + std, .1) * .32)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(0, mean + std + max(mean + std, .1) * .035, f"{mean:.4f} ± {std:.4f}",
                ha="center", va="bottom", fontsize=8.5, weight="bold")
        ax.text(.5, -.27, direction, ha="center", va="top", transform=ax.transAxes,
                fontsize=8, color="#52606d")
    fig.suptitle("Scores enregistrés pour Nerfacto sur le jeu Lego (30 000 itérations)", fontsize=13.5,
                 weight="bold", color="#164e63", y=1.03)
    fig.text(.5, -.02, "Barres d'erreur : écarts-types reportés dans le JSON ; effectif d'évaluation non consigné.",
             ha="center", fontsize=8, color="#7b341e")
    fig.tight_layout(rect=[0, .04, 1, .94])
    fig.savefig(OUT / "metriques_nerfacto.pdf", bbox_inches="tight")
    fig.savefig(OUT / "metriques_nerfacto.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def tb_convergence_figure() -> None:
    tb_path = SCRIPTS_DIR / "nerfacto_tb_series.json"
    if not tb_path.is_file():
        return
    tb = json.loads(tb_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))

    ax = axes[0]
    s_tot, v_tot = zip(*tb["Train Loss"])
    s_rgb, v_rgb = zip(*tb["Train Loss Dict/rgb_loss"])
    ax.plot(s_tot, v_tot, color="#164e63", lw=1.2, alpha=0.85, label="Perte totale (entraînement)")
    ax.plot(s_rgb, v_rgb, color="#d08c36", lw=1.2, alpha=0.9, label="Perte RVB (reconstruction)")
    ax.axvline(5000, color="#64748b", ls="--", lw=1.0, label="Jalon 5 000 itérations")
    ax.set_yscale("log")
    ax.set_title("Convergence des pertes (0 à 30 000 itérations)", weight="bold", color="#164e63", fontsize=10.5)
    ax.set_xlabel("Itération d'entraînement")
    ax.set_ylabel("Valeur de perte (échelle logarithmique)")
    ax.grid(True, which="both", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.8, loc="upper right")

    ax = axes[1]
    s_tp, v_tp = zip(*tb["Train Metrics Dict/psnr"])
    s_ep, v_ep = zip(*tb["Eval Images Metrics/psnr"])
    ax.plot(s_tp, v_tp, color="#287d8e", lw=1.2, alpha=0.85, label="PSNR entraînement (lots de rayons)")
    ax.plot(s_ep, v_ep, color="#b91c1c", lw=1.6, marker="o", markersize=2.6, label="PSNR évaluation (vues tests périodiques)")
    ax.axhline(17.7616, color="#7b341e", ls=":", lw=1.3, label="Moyenne finale JSON (17,76 dB)")
    ax.set_title("PSNR en apprentissage contre évaluation", weight="bold", color="#164e63", fontsize=10.5)
    ax.set_xlabel("Itération d'entraînement")
    ax.set_ylabel("PSNR (dB)")
    ax.grid(True, alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.8, loc="lower right")

    fig.suptitle("Courbes d'optimisation réelles de Nerfacto sur Lego (journal TensorBoard)", fontsize=13,
                 weight="bold", color="#164e63", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "courbes_convergence_nerfacto.pdf", bbox_inches="tight")
    fig.savefig(OUT / "courbes_convergence_nerfacto.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def tb_eval_metrics_figure() -> None:
    tb_path = SCRIPTS_DIR / "nerfacto_tb_series.json"
    if not tb_path.is_file():
        return
    tb = json.loads(tb_path.read_text(encoding="utf-8"))

    specs = [
        ("Eval Images Metrics/psnr", "PSNR d'évaluation (dB) ↑", "#287d8e", 17.7616, "Moy. finale : 17,76 dB"),
        ("Eval Images Metrics/ssim", "SSIM d'évaluation (0–1) ↑", "#4c956c", 0.7696, "Moy. finale : 0,7696"),
        ("Eval Images Metrics/lpips", "LPIPS d'évaluation (≥ 0) ↓", "#d08c36", 0.1299, "Moy. finale : 0,1299"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6))
    for ax, (tag, title, color, ref, ref_lbl) in zip(axes, specs):
        steps, vals = zip(*tb[tag])
        ax.plot(steps, vals, color=color, lw=1.6, marker="o", markersize=2.5)
        ax.axhline(ref, color="#475569", ls="--", lw=1.1, label=ref_lbl)
        ax.set_title(title, weight="bold", color="#164e63", fontsize=10)
        ax.set_xlabel("Itération")
        ax.set_xticks([0, 10000, 20000, 30000], ["0", "10k", "20k", "30k"])
        ax.grid(True, alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7.5, loc="best")

    fig.suptitle("Évolution des métriques d'évaluation toutes les 500 itérations (vues périodiques)",
                 fontsize=12.5, weight="bold", color="#164e63", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT / "courbes_metriques_eval_nerfacto.pdf", bbox_inches="tight")
    fig.savefig(OUT / "courbes_metriques_eval_nerfacto.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def tb_resources_figure() -> None:
    tb_path = SCRIPTS_DIR / "nerfacto_tb_series.json"
    if not tb_path.is_file():
        return
    tb = json.loads(tb_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5))

    ax = axes[0]
    s, v = zip(*tb["GPU Memory (MB)"])
    ax.plot(s, [x / 1024.0 for x in v], color="#6366f1", lw=1.4)
    ax.set_title("Mémoire GPU utilisée (VRAM)", weight="bold", color="#164e63", fontsize=10)
    ax.set_xlabel("Itération")
    ax.set_xticks([0, 10000, 20000, 30000], ["0", "10k", "20k", "30k"])
    ax.set_ylabel("Mémoire (Go)")
    ax.grid(True, alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    s_tr, v_tr = zip(*tb["Train Rays / Sec"][::10])
    s_te, v_te = zip(*tb["Test Rays / Sec"])
    ax.plot(s_tr, v_tr, color="#0284c7", lw=1.0, alpha=0.8, label="Apprentissage")
    ax.plot(s_te, v_te, color="#059669", lw=1.5, label="Évaluation")
    ax.set_title("Débit de traitement (rayons/s)", weight="bold", color="#164e63", fontsize=10)
    ax.set_xlabel("Itération")
    ax.set_xticks([0, 10000, 20000, 30000], ["0", "10k", "20k", "30k"])
    ax.set_ylabel("Rayons / seconde")
    ax.grid(True, alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, loc="best")

    ax = axes[2]
    s_lr, v_lr = zip(*tb["learning_rate/fields"][::10])
    ax.plot(s_lr, v_lr, color="#d97706", lw=1.6)
    ax.set_title("Décroissance du taux d'apprentissage", weight="bold", color="#164e63", fontsize=10)
    ax.set_xlabel("Itération")
    ax.set_xticks([0, 10000, 20000, 30000], ["0", "10k", "20k", "30k"])
    ax.set_ylabel("Taux d'apprentissage (champs)")
    ax.grid(True, alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Suivi matériel et planification d'apprentissage Nerfacto (Tesla T4)",
                 fontsize=12.5, weight="bold", color="#164e63", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT / "ressources_gpu_nerfacto.pdf", bbox_inches="tight")
    fig.savefig(OUT / "ressources_gpu_nerfacto.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def nerfacto_progression_figure() -> None:
    milestones = [
        (500, "Itération 500\nPSNR : 12,03 dB"),
        (5000, "Itération 5 000\nPSNR : 23,11 dB"),
        (15000, "Itération 15 000\nPSNR : 21,02 dB"),
        (29500, "Itération 29 500\nPSNR : 19,07 dB"),
    ]
    files_ok = all((OUT / f"tb_lego_rgb_step_{s}.png").is_file() for s, _ in milestones)
    if not files_ok:
        return
    fig, axes = plt.subplots(2, 4, figsize=(10.8, 5.2))
    for col, (step, title) in enumerate(milestones):
        with Image.open(OUT / f"tb_lego_rgb_step_{step}.png") as im_rgb:
            w, h = im_rgb.size
            pred_crop = im_rgb.crop((w // 2, 0, w, h)).convert("RGB")
            axes[0, col].imshow(pred_crop)
        axes[0, col].set_title(title, fontsize=9, weight="bold", color="#164e63")
        axes[0, col].axis("off")

        with Image.open(OUT / f"tb_lego_depth_step_{step}.png") as im_d:
            axes[1, col].imshow(im_d.convert("RGB"))
        axes[1, col].set_title(f"Profondeur estimée ({step})", fontsize=8.5, color="#334155")
        axes[1, col].axis("off")

    fig.suptitle("Progression qualitative de Nerfacto (prédiction RVB et carte de profondeur)",
                 fontsize=12.8, weight="bold", color="#164e63", y=0.98)
    fig.text(.5, .01, "Images extraites directement du journal TensorBoard local (vues d'évaluation périodiques).",
             ha="center", fontsize=8, color="#7b341e")
    fig.tight_layout(rect=[0, .035, 1, .94])
    fig.savefig(OUT / "progression_rendus_nerfacto.pdf", bbox_inches="tight")
    fig.savefig(OUT / "progression_rendus_nerfacto.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def extract_stills() -> None:
    videos = {
        "nerfacto_lego_5000.png": ROOT / "results_renders/lego_5000_spiral_hd.mp4",
        "pixelnerf_vue_1.png": ROOT / "results_renders/pixelnerf_chair_1view.mp4",
        "triposr_orbite.png": ROOT / "results_renders/lrm_triposr_render.mp4",
    }
    for name, path in videos.items():
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Impossible de lire la vidéo source: {path}")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(n * .36)))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"Impossible d'extraire une image de {path}")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        Image.fromarray(rgb).save(OUT / name, quality=94)
    shutil.copy2(ROOT / "results_renders/pixelnerf_chair_1view_input.jpg", OUT / "pixelnerf_entree.jpg")
    shutil.copy2(ROOT / "pixelnerf_results/visuals/srn_chair/videot0002_v064_104_view.jpg",
                 OUT / "pixelnerf_deux_vues_reference.jpg")


def qualitative_montage() -> None:
    paths = [
        ("Nerfacto — aperçu intermédiaire\n5 000 itérations", OUT / "nerfacto_lego_5000.png"),
        ("pixelNeRF — vue synthétisée\nChaises SRN, source v064", OUT / "pixelnerf_vue_1.png"),
        ("LRM (TripoSR) — vue orbitale\nimage vers maillage / rendu", OUT / "triposr_orbite.png"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.1))
    for ax, (title, path) in zip(axes, paths):
        with Image.open(path) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(title, fontsize=9, weight="bold", color="#164e63")
        ax.axis("off")
    fig.suptitle("Exemples visuels archivés — protocoles et objets distincts",
                 fontsize=13, weight="bold", color="#164e63")
    fig.text(.5, .015, "Ces images illustrent les sorties disponibles ; elles ne constituent pas un test comparatif apparié.",
             ha="center", fontsize=8, color="#7b341e")
    fig.tight_layout(rect=[0, .05, 1, .88])
    fig.savefig(OUT / "rendus_qualitatifs.pdf", bbox_inches="tight")
    fig.savefig(OUT / "rendus_qualitatifs.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    extract_stills()
    architecture_figure()
    architectures_3_modeles_figure()
    software_architecture_figure()
    volume_rendering_figure()
    metrics_figure()
    tb_convergence_figure()
    tb_eval_metrics_figure()
    tb_resources_figure()
    nerfacto_progression_figure()
    qualitative_montage()
    pixelnerf_pair_figure()
    print(f"Figures créées dans {OUT}")
