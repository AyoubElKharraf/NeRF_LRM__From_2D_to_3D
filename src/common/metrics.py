"""Compute paired PSNR, SSIM and LPIPS for folders of rendered RGB images.

Files are paired by filename. Every pair must have identical dimensions so the
scores cannot silently compare different crops or resolutions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON output path")
    parser.add_argument("--no-lpips", action="store_true", help="Only compute PSNR and SSIM")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    truth_dir, pred_dir = args.ground_truth.resolve(), args.predictions.resolve()
    if not truth_dir.is_dir() or not pred_dir.is_dir():
        parser.error("ground-truth and predictions must both be existing directories")
    truth_files = {p.name: p for p in truth_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
    pred_files = {p.name: p for p in pred_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
    names = sorted(truth_files.keys() & pred_files.keys())
    if not names:
        parser.error("No image pairs share the same filename in the two folders")
    missing_predictions = sorted(truth_files.keys() - pred_files.keys())
    missing_truth = sorted(pred_files.keys() - truth_files.keys())

    lpips_model = None
    torch = None
    device = None
    if not args.no_lpips:
        try:
            import torch as torch_module
            import lpips
        except ImportError as exc:
            parser.error(f"LPIPS dependencies unavailable; install torch and lpips or pass --no-lpips. ({exc})")
        torch = torch_module
        device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        if device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA requested, but torch.cuda.is_available() is false")
        lpips_model = lpips.LPIPS(net="alex").to(device).eval()

    rows = []
    for name in names:
        target = load_rgb(truth_files[name])
        prediction = load_rgb(pred_files[name])
        if target.shape != prediction.shape:
            parser.error(f"Image shape mismatch for {name}: target {target.shape}, prediction {prediction.shape}")
        psnr = float(peak_signal_noise_ratio(target, prediction, data_range=255))
        row = {
            "filename": name,
            "width": int(target.shape[1]),
            "height": int(target.shape[0]),
            "psnr_db": psnr if np.isfinite(psnr) else "inf",
            "ssim": float(structural_similarity(target, prediction, channel_axis=-1, data_range=255)),
        }
        if lpips_model is not None:
            def as_tensor(array: np.ndarray):
                return torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 127.5 - 1.0
            with torch.inference_mode():
                row["lpips_alex"] = float(lpips_model(as_tensor(target), as_tensor(prediction)).item())
        rows.append(row)

    metric_names = ["psnr_db", "ssim"] + ([] if args.no_lpips else ["lpips_alex"])
    summary = {}
    for key in metric_names:
        values = [row[key] for row in rows]
        if key == "psnr_db" and any(value == "inf" for value in values):
            summary[key] = {"mean": None, "std": None,
                            "note": "At least one image pair is an exact pixel match."}
        else:
            summary[key] = {"mean": float(np.mean(values)),
                            "std": float(np.std(values, ddof=0))}
    result = {
        "ground_truth_dir": str(truth_dir),
        "predictions_dir": str(pred_dir),
        "pairing": "exact filename; RGB; identical dimensions required",
        "num_pairs": len(rows),
        "device": device,
        "unmatched_ground_truth": missing_predictions,
        "unmatched_predictions": missing_truth,
        "summary": summary,
        "per_image": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"num_pairs": len(rows), "summary": summary, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
