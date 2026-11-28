"""Run the upstream pixelNeRF SRN-chair evaluation on a calibrated test view.

pixelNeRF's released evaluator consumes a dataset scene and camera pose; it does
not accept an arbitrary image by itself. Download the official SRN chairs data
and pretrained checkpoint before running this adapter.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=project_root / "repos_reference/pixel-nerf-master")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="SRN dataset root containing chairs_test/ (or split folders)")
    parser.add_argument("--output-dir", type=Path, default=project_root / "outputs/pixelnerf_renders")
    parser.add_argument("--scene-index", type=int, default=0, help="Index in the SRN test split")
    parser.add_argument("--source-view", type=int, default=64, help="Calibrated SRN source camera view")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--views", type=int, default=40)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    repo = args.repo.resolve()
    data_dir = args.data_dir.resolve()
    evaluator = repo / "eval/gen_video.py"
    if not evaluator.is_file():
        parser.error(f"Upstream pixelNeRF evaluator not found: {evaluator}")
    if not data_dir.is_dir():
        parser.error(f"SRN data directory not found: {data_dir}")
    if args.scene_index < 0 or args.source_view < 0 or args.views < 1 or args.fps < 1:
        parser.error("scene-index/source-view must be nonnegative; views/fps must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    command = [
        sys.executable, str(evaluator), "-n", "srn_chair",
        "--gpu_id", str(args.gpu_id), "--split", "test",
        "-P", str(args.source_view), "-D", str(data_dir),
        "-S", str(args.scene_index), "--num_views", str(args.views), "--fps", str(args.fps),
    ]
    print("Running upstream evaluator:", subprocess.list2cmdline(command))
    subprocess.run(command, cwd=repo, check=True)

    video_name = f"videot{args.scene_index:04d}_v{args.source_view:03d}.mp4"
    view_name = f"videot{args.scene_index:04d}_v{args.source_view:03d}_view.jpg"
    generated_video = repo / "visuals/srn_chair" / video_name
    generated_view = repo / "visuals/srn_chair" / view_name
    if not generated_video.is_file():
        raise FileNotFoundError(f"pixelNeRF completed but output was not found: {generated_video}")

    video_path = args.output_dir / "output.mp4"
    shutil.copy2(generated_video, video_path)
    if generated_view.is_file():
        shutil.copy2(generated_view, args.output_dir / "input_view.jpg")
    metadata = {
        "model": "pixelNeRF official SRN-chair checkpoint",
        "dataset": str(data_dir),
        "split": "test",
        "scene_index": args.scene_index,
        "source_camera_view": args.source_view,
        "rendered_views": args.views,
        "fps": args.fps,
        "elapsed_seconds_including_process_startup": time.perf_counter() - start,
        "video": video_path.name,
        "mesh_exported": False,
    }
    (args.output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Rendered video: {video_path}")
    print(f"Run metadata: {args.output_dir / 'run_metadata.json'}")
    print("The upstream pixelNeRF evaluator renders views; it does not export an OBJ mesh.")


if __name__ == "__main__":
    main()
