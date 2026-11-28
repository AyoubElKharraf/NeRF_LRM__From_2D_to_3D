"""Run real TripoSR inference and export an OBJ mesh and turntable video.

Install the upstream VAST-AI-Research/TripoSR repository and its dependencies
first. The model weights are downloaded by ``TSR.from_pretrained`` on first use.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


def run(input_path: Path, output_dir: Path, repo: Path, device_arg: str,
        views: int, fps: int, resolution: int, keep_background: bool) -> None:
    repo = repo.resolve()
    if not (repo / "tsr" / "system.py").is_file():
        raise FileNotFoundError(
            f"TripoSR source not found at {repo}. Clone VAST-AI-Research/TripoSR "
            "and pass its path with --repo."
        )
    if not input_path.is_file():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    sys.path.insert(0, str(repo))
    try:
        import torch
        import rembg
        from tsr.system import TSR
        from tsr.utils import remove_background, resize_foreground, save_video
    except ImportError as exc:
        raise RuntimeError(
            "TripoSR dependencies are missing. Install the requirements from "
            f"{repo} in the active Python environment. Missing import: {exc}"
        ) from exc

    device = ("cuda" if torch.cuda.is_available() else "cpu") if device_arg == "auto" else device_arg
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device.")

    output_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = output_dir / "model.obj"
    video_path = output_dir / "output.mp4"
    start = time.perf_counter()

    model = TSR.from_pretrained(
        "stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt"
    )
    model.renderer.set_chunk_size(8192)
    model.to(device)

    image = Image.open(input_path).convert("RGB")
    if not keep_background:
        image = remove_background(image, rembg.new_session())
        image = resize_foreground(image, 0.85)
        rgba = np.asarray(image).astype(np.float32) / 255.0
        rgb = rgba[:, :, :3] * rgba[:, :, 3:4] + (1.0 - rgba[:, :, 3:4]) * 0.5
        image = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8))

    with torch.inference_mode():
        scene_codes = model([image], device=device)
        frames = model.render(scene_codes, n_views=views, return_type="pil")
        save_video(frames[0], str(video_path), fps=fps)
        mesh = model.extract_mesh(scene_codes, True, resolution=resolution)[0]
        mesh.export(str(mesh_path))

    elapsed = time.perf_counter() - start
    metadata = {
        "model": "stabilityai/TripoSR",
        "input": str(input_path.resolve()),
        "device": device,
        "views": views,
        "fps": fps,
        "mesh_resolution": resolution,
        "background_removal": not keep_background,
        "elapsed_seconds_including_model_load": elapsed,
        "mesh": mesh_path.name,
        "video": video_path.name,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Mesh: {mesh_path}")
    print(f"Turntable video: {video_path}")
    print(f"Run metadata: {output_dir / 'run_metadata.json'}")
    print(f"Elapsed time, including model load: {elapsed:.2f} s")


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input RGB image")
    parser.add_argument("--output-dir", type=Path, default=project_root / "outputs/lrm_renders")
    parser.add_argument("--repo", type=Path, default=project_root / "repos_reference/TripoSR")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--views", type=int, default=30)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--keep-background", action="store_true")
    args = parser.parse_args()
    if args.views < 1 or args.fps < 1 or args.resolution < 16:
        parser.error("views/fps must be positive and resolution must be at least 16")
    run(args.input, args.output_dir, args.repo, args.device,
        args.views, args.fps, args.resolution, args.keep_background)


if __name__ == "__main__":
    main()
