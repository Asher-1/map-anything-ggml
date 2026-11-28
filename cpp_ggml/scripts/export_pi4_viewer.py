#!/usr/bin/env python3
"""Export a mapggml (C++) Pi4 inference result into the OFFICIAL Pi4 viewer
format (pi4_scene_v1) by reusing pi4.visualization.save_visualization
verbatim — every display policy (geometry confidence with depth/normal edge
filtering, linspace sampling, the 40 MB viewer chunk budget, preview PLY
caps, scene.json schema) is the official code, not a reimplementation.

Usage:
  python3 scripts/export_pi4_viewer.py <out-prefix> <images...> [--viewer-dir d]

Inputs (written by vggt-cli for a pi4 GGUF):
  <out-prefix>.local_points.bin  (S,H,W,3) f32 — METRIC (translations and
                                 points were multiplied by metric_scale)
  <out-prefix>.conf.bin          (S,H,W)   f32 sigmoid probabilities
  <out-prefix>.pose.bin          (S,4,4)  f32 row-major c2w, METRIC
  <out-prefix>.scale.bin         (1)      f32 metric factor
  <out-prefix>.meta.json         geometry sidecar (H/W cross-check)

The official save_visualization expects NATIVE-scale predictions (it applies
metric_scale itself), so this script divides the metric outputs back out.
Tracking: when the CLI ran --tracking, the .tracks_3d/.tracks/.visibility/
.track_conf/.dynamic_mask bins are fed to the official viewer verbatim
(tracks.ply + has_motion_mask=true + motion-only trajectory filtering).
tracks_3d stays METRIC — the official lift_tracks already applies
metric_scale, and the viewer consumes world_xyz without rescaling.

Serve with: python3 cpp_ggml/third_party/pi4-src/viewer/serve.py <dir> --port 8080
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

CPP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CPP / "third_party" / "pi4-src"))

import torch  # noqa: E402  (CPU is enough; no flex_gemm on this import path)
from pi4.io import load_images  # noqa: E402
from pi4.visualization import save_visualization  # noqa: E402


def read_f32(p: Path) -> np.ndarray:
    return np.fromfile(p, dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("prefix", type=Path, help="vggt-cli --out-prefix")
    ap.add_argument("images", nargs="+", help="input images, in order")
    ap.add_argument("--viewer-dir", type=Path, default=None,
                    help="output directory (default: <prefix>_viewer)")
    ap.add_argument("--max-size", type=int, default=512,
                    help="official load_images max_size (default 512)")
    args = ap.parse_args()

    prefix = args.prefix
    for suffix in (".local_points.bin", ".conf.bin", ".pose.bin", ".scale.bin"):
        if not (prefix.parent / (prefix.name + suffix)).exists() and \
                not Path(str(prefix) + suffix).exists():
            sys.exit(f"missing cli output: {prefix}{suffix}")

    scale = float(read_f32(Path(str(prefix) + ".scale.bin"))[0])
    meta = json.loads(Path(str(prefix) + ".meta.json").read_text())
    S = int(meta["S"])
    H, W = int(meta["layout"]["depth"].split(",")[1]), int(meta["layout"]["depth"].split(",")[2])

    lp = read_f32(Path(str(prefix) + ".local_points.bin")).reshape(S, H, W, 3)
    conf = read_f32(Path(str(prefix) + ".conf.bin")).reshape(S, H, W)
    pose = read_f32(Path(str(prefix) + ".pose.bin")).reshape(S, 4, 4)

    # metric -> native (the official save_visualization applies metric_scale)
    prediction = dict(
        local_points=torch.from_numpy(lp / scale).unsqueeze(0),
        confidence=torch.from_numpy(conf).unsqueeze(0),
        camera_poses=torch.from_numpy(pose.copy()).unsqueeze(0),
        metric_scale=torch.tensor([scale]),
    )
    prediction["camera_poses"][0, :, :3, 3] /= scale

    # tracking (optional): the official viewer renders tracks.ply and the
    # motion-mask layers when these keys exist (query_frame=0 matches the
    # CLI --tracking contract)
    trk_files = {"tracks_3d": (".tracks_3d.bin", (S, H, W, 3)),
                 "tracks_2d": (".tracks.bin", (S, H, W, 2)),
                 "visibility": (".visibility.bin", (S, H, W)),
                 "tracking_confidence": (".track_conf.bin", (S, H, W)),
                 "dynamic_mask": (".dynamic_mask.bin", (S, H, W))}
    if all(Path(str(prefix) + suf).exists() for suf, _ in trk_files.values()):
        for key, (suf, shape) in trk_files.items():
            prediction[key] = torch.from_numpy(
                read_f32(Path(str(prefix) + suf)).reshape(shape)).unsqueeze(0)
        prediction["query_frame"] = torch.tensor([0])

    # images through the official loader (shared first-image aspect ratio,
    # patch-aligned LANCZOS resize) via a symlink staging directory
    with tempfile.TemporaryDirectory(prefix="pi4_export_") as tmp:
        tmpd = Path(tmp)
        for i, img in enumerate(args.images):
            src = Path(img).resolve()
            dst = tmpd / f"{i:06d}{src.suffix.lower()}"
            try:
                dst.symlink_to(src)
            except OSError:
                dst.write_bytes(src.read_bytes())
        frames, metadata = load_images(str(tmpd), max_size=args.max_size)

    fh, fw = frames.shape[1:3]
    if (fh, fw) != (H, W):
        sys.exit(f"viewer resize {fw}x{fh} != cli geometry {W}x{H} — pass "
                 "the SAME images and --max-size the CLI used")

    out = args.viewer_dir or Path(str(prefix) + "_viewer")
    if out.exists():
        sys.exit(f"refusing to overwrite existing export: {out}")
    scene = save_visualization(out, frames, prediction, metadata, viewer=True)
    print(f"exported pi4_scene_v1: {out}")
    print(f"  preview points {scene['preview']['points']}, "
          f"viewer chunks {len(scene['viewer']['chunks'])}, "
          f"metric_scale {scale:.6f}, has_motion_mask={scene['viewer']['has_motion_mask']}")
    print(f"serve: python3 {CPP / 'third_party/pi4-src/viewer/serve.py'} {out} --port 8080")


if __name__ == "__main__":
    main()
