#!/usr/bin/env python3
"""MoGe-2 (monocular) end-to-end reconstruction comparison.

Official PyTorch MoGe-2 vs the C++ ggml CLI across quantizations, on the SAME
image / protocol / metric code. Unlike the pi3 family there is NO pose: the
model is monocular, so the comparison is

  * depth   - camera-z from the recovered point map (+ shift), metric
  * mask    - binary validity (sigmoid > 0.5)
  * points  - camera-frame metric point map (force_projection rebuilds it from
              depth + the host-side intrinsics)

and the figures are

  benchmarks/charts/moge2/recon_depth_comparison.png
  benchmarks/charts/moge2/recon_mask_comparison.png
  benchmarks/charts/moge2/recon_pointcloud_comparison.png
  benchmarks/charts/moge2/recon_comparison.md

Usage (python = an env with torch; CUDA optional):
  python3 scripts/compare_reconstruction_moge.py \
      --image ../data/eval/NYUv2/00000/image.jpg --res 518

  # native aspect ratio + the official grid + the non-square --out-size path
  python3 scripts/compare_reconstruction_moge.py --native --tag nyuv2_640x480 \
      --image ../data/eval/NYUv2/00000/image.jpg

LAYOUTS (iron rule 4)
--------------------
* torch `infer()` returns `points` (H, W, 3), `depth` (H, W), `mask` (H, W),
  `intrinsics` (3, 3) at the ORIGINAL image size; C-order, channel axis fastest.
* the C++ `.local_points.bin` / `.depth.bin` / `.mask.bin` are written by
  `cli.cpp` as (S, Ho, Wo, C) float32, i.e. `np.fromfile(...).reshape(1, Ho,
  Wo, C)` reads them back in the same convention as the torch tensors above.
* `--native` mirrors `benchmarks/baselines/mapggml_cpp_moge2.py` exactly: the
  patch grid comes from the OFFICIAL formula
  `base_h = round((num_tokens/ar)**0.5)`, `base_w = round((num_tokens*ar)**0.5)`
  (the vendored reference truncates with `int()` instead, which only agrees at
  square aspect ratios), the encoder input is the antialias-bilinear resize to
  `(base_h*14, base_w*14)`, and the head output is resized back to the ORIGINAL
  `(H, W)` — that is the `--out-size` path, and it is the only way to exercise
  the non-square geometry on both sides identically.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

REPO = Path(__file__).resolve().parent.parent.parent
CPP = Path(__file__).resolve().parent.parent
MOGE_SRC = CPP / "third_party" / "moge-src"
sys.path.insert(0, str(MOGE_SRC))

QUANTS = ["f16", "q8_0"]


def load_image(path, res):
    """Square res x res in [0,1], torch (1,3,H,W)."""
    img = Image.open(path).convert("RGB").resize((res, res), Image.BICUBIC)
    x = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(x.transpose(2, 0, 1))[None]


def load_image(path, res):
    """Square res x res in [0,1], torch (1,3,H,W)."""
    img = Image.open(path).convert("RGB").resize((res, res), Image.BICUBIC)
    x = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(x.transpose(2, 0, 1))[None]


def load_image_native(path):
    """Native size in [0,1], torch (1,3,H,W) — no resize at all."""
    x = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(x.transpose(2, 0, 1))[None]


def official_grid(num_tokens, height, width):
    """The OFFICIAL `MoGeModel.forward` patch grid (round, not int())."""
    ar = width / height
    base_h = round((num_tokens / ar) ** 0.5)
    base_w = round((num_tokens * ar) ** 0.5)
    return base_h, base_w


def run_torch(image, num_tokens=None):
    from moge.model.v2 import MoGeModel
    ckpt = CPP / "models" / "pytorch" / "moge2" / "model.pt"
    m = MoGeModel.from_pretrained(str(ckpt)).eval().float()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = m.to(dev)
    if num_tokens is None:
        num_tokens = (image.shape[-2] // 14) * (image.shape[-1] // 14)
    with torch.no_grad():
        out = m.infer(image.to(dev),
                      num_tokens=num_tokens,
                      resolution_level=9, force_projection=True,
                      apply_mask=False, use_fp16=False)
    return (out["points"].float().cpu().numpy(),
            out["depth"].float().cpu().numpy(),
            out["mask"].cpu().numpy(),
            out["intrinsics"].float().cpu().numpy())


def run_cpp(cli, gguf, image, res, out_size=None):
    """`image` is the ENCODER input (1,3,enc_h,enc_w); `out_size` the head
    output size (defaults to the encoder size, i.e. no --out-size)."""
    with tempfile.TemporaryDirectory() as td:
        frames = Path(td) / "frames.bin"
        image.numpy().astype(np.float32).tofile(frames)
        prefix = str(Path(td) / "out")
        cmd = [cli, "--model", gguf, "--bin", str(frames),
               "--H", str(image.shape[-2]), "--W", str(image.shape[-1]),
               "--S", "1", "--out-prefix", prefix]
        if out_size is not None:
            cmd += ["--out-size", str(out_size[0]), str(out_size[1])]
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError("CLI failed:\n" + proc.stderr[-800:])
        oh, ow = out_size if out_size is not None else (res, res)
        pts = np.fromfile(prefix + ".local_points.bin",
                          dtype=np.float32).reshape(1, oh, ow, 3)
        dep = np.fromfile(prefix + ".depth.bin",
                          dtype=np.float32).reshape(1, oh, ow)
        msk = np.fromfile(prefix + ".mask.bin",
                          dtype=np.float32).reshape(1, oh, ow) > 0.5
        kn = np.fromfile(prefix + ".intrinsics.bin",
                         dtype=np.float32).reshape(1, 3, 3)
    return pts, dep, msk, kn


def rel(a, b):
    d = np.abs(a - b)
    return float(np.median(d / np.maximum(np.abs(b), 1e-6)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(REPO / "assets" / "teaser.png"))
    ap.add_argument("--res", type=int, default=518)
    ap.add_argument("--native", action="store_true",
                    help="use the image's NATIVE size + the official round() "
                         "patch grid and exercise the non-square --out-size "
                         "path (mirrors benchmarks/baselines/mapggml_cpp_moge2.py)")
    ap.add_argument("--num-tokens", type=int, default=0,
                    help="--native only; 0 = the official resolution_level=9 "
                         "mapping (3600 for moge-2-vitl)")
    ap.add_argument("--tag", default="",
                    help="suffix for the output files, so several aspect "
                         "ratios can share benchmarks/charts/moge2/")
    ap.add_argument("--cli",
                    default=str(CPP / "build-cuda" / "bin" / "vggt-cli"))
    ap.add_argument("--out-dir",
                    default=str(CPP / "benchmarks" / "charts" / "moge2"))
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sfx = ("_" + args.tag) if args.tag else ""

    if args.native:
        image = load_image_native(args.image)
        out_h, out_w = image.shape[-2:]
        nt = args.num_tokens or 3600
        base_h, base_w = official_grid(nt, out_h, out_w)
        enc_h, enc_w = base_h * 14, base_w * 14
        # official DINOv2Encoder.forward preprocessing (antialias on)
        enc = F.interpolate(image, (enc_h, enc_w), mode="bilinear",
                            align_corners=False, antialias=True)
        runs = {"torch": run_torch(image, num_tokens=nt)}
        cpp_in, cpp_res, cpp_out = enc, (enc_h, enc_w), (out_h, out_w)
        geometry = (f"native {out_h}x{out_w}, official grid {base_h}x{base_w} "
                    f"(num_tokens={nt}) -> encoder {enc_h}x{enc_w}, "
                    f"--out-size {out_h} {out_w}")
    else:
        image = load_image(args.image, args.res)
        runs = {"torch": run_torch(image)}
        cpp_in, cpp_res, cpp_out = image, (args.res, args.res), None
        geometry = f"square {args.res}x{args.res} (S=1)"

    for q in QUANTS:
        gguf = CPP / "models" / "gguf" / ("moge2-" + q + ".gguf")
        if not gguf.exists():
            print("skip " + q + ": " + str(gguf) + " missing")
            continue
        runs[q] = run_cpp(args.cli, str(gguf), cpp_in, cpp_res[0],
                          out_size=cpp_out)

    ref = runs["torch"]
    rows = []
    for name, (pts, dep, msk, kn) in runs.items():
        rows.append({
            "run": name,
            "depth_med_rel": rel(dep, ref[1]),
            "points_med_rel": rel(pts, ref[0]),
            "mask_disagree": float((msk != ref[2]).mean()),
            "fx": float(kn[0, 0, 0]),
            "fx_rel": abs(float(kn[0, 0, 0]) - float(ref[3][0, 0, 0]))
            / float(ref[3][0, 0, 0]),
            "mask_pos": int(msk.sum()),
        })

    n = len(runs)
    fig, axes = plt.subplots(1, n + 1, figsize=(4 * (n + 1), 4.2))
    axes[0].imshow(image[0].permute(1, 2, 0).numpy())
    axes[0].set_title("input")
    for ax, (name, (_, dep, _, _)) in zip(axes[1:], runs.items()):
        ax.imshow(dep[0], cmap="turbo")
        ax.set_title(name + " depth")
    for ax in axes:
        ax.axis("off")
    fig.suptitle("MoGe-2 depth - " + Path(args.image).name
                 + " @ " + (f"{image.shape[-2]}x{image.shape[-1]}"))
    fig.tight_layout()
    fig.savefig(out / f"recon_depth_comparison{sfx}.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.2))
    for ax, (name, (_, _, msk, _)) in zip(axes, runs.items()):
        ax.imshow(msk[0], cmap="gray")
        ax.set_title(name + " mask (" + str(int(msk.sum())) + " px)")
        ax.axis("off")
    fig.suptitle("MoGe-2 validity mask - " + Path(args.image).name)
    fig.tight_layout()
    fig.savefig(out / f"recon_mask_comparison{sfx}.png", dpi=130)
    plt.close(fig)

    fig = plt.figure(figsize=(5 * n, 5))
    rgb = image[0].permute(1, 2, 0).numpy()
    for i, (name, (pts, _, msk, _)) in enumerate(runs.items()):
        ax = fig.add_subplot(1, n, i + 1, projection="3d")
        p = pts[0][msk[0]]
        c = rgb[msk[0]]
        step = max(1, len(p) // 40000)
        ax.scatter(p[::step, 0], p[::step, 1], p[::step, 2], c=c[::step],
                   s=0.6, linewidths=0)
        ax.set_title(name)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.view_init(elev=-70, azim=-90)
    fig.suptitle("MoGe-2 camera-frame point cloud - " + Path(args.image).name)
    fig.tight_layout()
    fig.savefig(out / f"recon_pointcloud_comparison{sfx}.png", dpi=130)
    plt.close(fig)

    md = ["# MoGe-2 reconstruction comparison", "",
          "- image: `" + args.image + "`",
          "- geometry: " + geometry,
          "- cli: `" + args.cli + "`",
          "- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)",
          "- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)",
          "- all deltas are vs the torch reference", "",
          "| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        md.append("| " + r["run"] + " | %.5f | %.5f | %.6f | %.5f | %.5f | %d |"
                  % (r["depth_med_rel"], r["points_med_rel"],
                     r["mask_disagree"], r["fx"], r["fx_rel"], r["mask_pos"]))
    (out / f"recon_comparison{sfx}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("\nwrote " + str(out) + f"/recon_{{depth,mask,pointcloud}}_comparison{sfx}.png")


if __name__ == "__main__":
    main()
