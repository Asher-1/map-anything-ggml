#!/usr/bin/env python3
"""Per-sample root-cause probe for the MoGe-2 q8_0 reconstruction outlier.

`benchmarks/charts/moge2/recon_comparison_teaser_518.md` reports a q8_0 depth
med_rel of 0.0727 on `assets/teaser.png` at square 518x518, while every other
recon case stays <= 0.0065 and f16 on the SAME image is 0.0020 (a 36x
amplification). This script decomposes that number instead of guessing.

What the official `MoGeModel.infer(force_projection=True)` actually does
(moge/model/v2.py:290-320) fixes the decomposition — read it, do not assume:

    output          = forward(image, num_tokens)          # RAW affine point map
    focal, shift    = recover_focal_shift(points, mask>0.5)
    points[..., 2] += shift
    depth           = points[..., 2].clone()              # (z_raw + shift)
    points          = depth_map_to_point_map(depth, K)    # force_projection
    points *= metric_scale;  depth *= metric_scale        # CLS-token scale

so `depth` NEVER sees the recovered intrinsics: an fx error can only move
`points`, never `depth`. The depth error budget is therefore exactly three
terms — the raw z of the point map, `shift`, and `metric_scale` — plus the
mask boundary (the reported med_rel is computed over the FULL image, mask
included, because the harness runs `apply_mask=False`).

PROBES
  A  metric_scale: torch vs cpp `.scale.bin`            -> scale-head quant noise
  B  shift: torch `recover_focal_shift` vs the cpp      -> solver / point-map z
     residual implied by (depth/scale) - (z_raw+shift)
  C  depth med_rel: full image / mask intersection / outside the mask
  D  depth med_rel after dividing out each side's metric_scale
  E  additive vs multiplicative: remove a constant offset / a constant ratio
  F  spatial: the near-white background vs the rest of the image
  G  f16 next to q8_0 on every probe (the amplification factor)

LAYOUTS (iron rule 4)
--------------------
* torch `forward()` -> `points` (1,H,W,3) C-order (channel axis FASTEST),
  `mask` (1,H,W) sigmoid PROBABILITY, `metric_scale` (1,) already exp()'d.
* torch `infer()`  -> `points` (H,W,3) after force_projection, `depth` (H,W),
  `mask` (H,W) probability, `intrinsics` (3,3) NORMALIZED (cx=cy=0.5).
  With `apply_mask=False` there are NO inf entries in depth/points.
* cpp `<prefix>.local_points.bin` / `.depth.bin` / `.mask.bin` are written by
  `src/cli.cpp` as (S,Ho,Wo,C) float32, i.e. `np.fromfile(...).reshape(1,Ho,
  Wo,C)` reads them back in the SAME convention as the torch tensors above.
  `.intrinsics.bin` is (1,3,3) normalized, `.scale.bin` is a single float
  = exp(scale head).
* `num_tokens` for the square 518 path is (518//14)^2 = 1369 on BOTH sides
  (mirrors scripts/compare_reconstruction_moge.py::run_torch).
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
CPP = REPO / "cpp_ggml"
MOGE_SRC = CPP / "third_party" / "moge-src"
sys.path.insert(0, str(MOGE_SRC))


def load_image(path, res):
    """Square res x res in [0,1], torch (1,3,H,W) — same as the recon script."""
    img = Image.open(path).convert("RGB").resize((res, res), Image.BICUBIC)
    x = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(x.transpose(2, 0, 1))[None]


def run_cpp(cli, gguf, image, res):
    with tempfile.TemporaryDirectory() as td:
        frames = Path(td) / "frames.bin"
        image.numpy().astype(np.float32).tofile(frames)
        prefix = str(Path(td) / "out")
        cmd = [cli, "--model", gguf, "--bin", str(frames),
               "--H", str(image.shape[-2]), "--W", str(image.shape[-1]),
               "--S", "1", "--out-prefix", prefix]
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError("CLI failed:\n" + proc.stderr[-800:])
        pts = np.fromfile(prefix + ".local_points.bin",
                          dtype=np.float32).reshape(1, res, res, 3)
        dep = np.fromfile(prefix + ".depth.bin",
                          dtype=np.float32).reshape(1, res, res)
        msk = np.fromfile(prefix + ".mask.bin",
                          dtype=np.float32).reshape(1, res, res) > 0.5
        kn = np.fromfile(prefix + ".intrinsics.bin",
                         dtype=np.float32).reshape(1, 3, 3)
        sc = np.fromfile(prefix + ".scale.bin", dtype=np.float32)
    return pts, dep, msk, kn, float(sc[0])


def torch_side(image, num_tokens):
    """Returns (infer outputs) + the RAW forward outputs + (focal, shift)."""
    from moge.model.v2 import MoGeModel
    from moge.utils.geometry_torch import recover_focal_shift
    m = MoGeModel.from_pretrained(
        str(CPP / "models" / "pytorch" / "moge2" / "model.pt")).eval().float()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = m.to(dev)
    img = image.to(dev)
    with torch.no_grad():
        raw = m.forward(img, num_tokens=num_tokens)
        inf = m.infer(img, num_tokens=num_tokens, resolution_level=9,
                      force_projection=True, apply_mask=False, use_fp16=False)
        focal, shift = recover_focal_shift(raw["points"], raw["mask"] > 0.5)
    # The input is (1,3,H,W) so `infer()` does NOT omit the batch dim: every
    # returned tensor carries a leading 1 — drop it explicitly (the recon
    # script gets away without this because both sides keep the same shape).
    return {
        "depth": inf["depth"].float().cpu().numpy()[0],
        "points": inf["points"].float().cpu().numpy()[0],
        "mask": inf["mask"].cpu().numpy()[0] > 0.5,
        "intrinsics": inf["intrinsics"].float().cpu().numpy()[0],
        # `infer()`'s return_dict does NOT carry metric_scale (v2.py:328-332
        # returns points/intrinsics/depth/mask/normal only) — take it from the
        # RAW forward output, which is where the scale head is exp()'d.
        "metric_scale": float(raw["metric_scale"].reshape(-1)[0]),
        "z_raw": raw["points"][..., 2].float().cpu().numpy()[0],
        "focal": float(focal.reshape(-1)[0]),
        "shift": float(shift.reshape(-1)[0]),
    }


def rel(a, b, m=None):
    """median |a-b| / max(|b|,1e-6), optionally over a boolean mask."""
    if m is not None:
        a, b = a[m], b[m]
    return float(np.median(np.abs(a - b) / np.maximum(np.abs(b), 1e-6)))


def q(a, m=None):
    a = a[m] if m is not None else a
    return [float(x) for x in np.percentile(a, [10, 50, 90])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(REPO / "assets" / "teaser.png"))
    ap.add_argument("--res", type=int, default=518)
    ap.add_argument("--cli", default=str(CPP / "build-cuda" / "bin" / "vggt-cli"))
    ap.add_argument("--quants", default="f16,q8_0")
    ap.add_argument("--out", default=str(CPP / "benchmarks" / "results"
                                        / "moge2" / "teaser_diag.json"))
    args = ap.parse_args()

    image = load_image(args.image, args.res)
    num_tokens = (args.res // 14) * (args.res // 14)
    rgb = image[0].permute(1, 2, 0).numpy()
    white = rgb.min(-1) > 0.95           # near-white background
    black = rgb.max(-1) < 0.05

    t = torch_side(image, num_tokens)
    print(f"image {Path(args.image).name} {args.res}x{args.res} "
          f"num_tokens={num_tokens}")
    print(f"  near-white {white.mean():.4f}  near-black {black.mean():.4f}")
    print(f"  torch: focal={t['focal']:.6f} shift={t['shift']:.6f} "
          f"scale={t['metric_scale']:.6f} fx={t['intrinsics'][0,0]:.6f} "
          f"mask={int(t['mask'].sum())}px")

    report = {"image": args.image, "res": args.res,
              "num_tokens": num_tokens,
              "near_white_frac": float(white.mean()),
              "near_black_frac": float(black.mean()),
              "torch": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                        for k, v in t.items()
                        if k in ("focal", "shift", "metric_scale")},
              "runs": {}}

    for qn in args.quants.split(","):
        gguf = CPP / "models" / "gguf" / f"moge2-{qn}.gguf"
        if not gguf.exists():
            print("skip " + qn + ": " + str(gguf) + " missing")
            continue
        pts, dep, msk, kn, sc = run_cpp(args.cli, str(gguf), image, args.res)
        inter = msk[0] & t["mask"]
        d_t, d_c = t["depth"], dep[0]
        # depth / metric_scale removes the CLS-token scale head on both sides
        n_t, n_c = d_t / t["metric_scale"], d_c / sc
        diff = n_c - n_t
        ratio = float(np.median(n_c / np.maximum(n_t, 1e-6)))
        r = {
            "scale": sc,
            "scale_rel": abs(sc - t["metric_scale"]) / t["metric_scale"],
            "fx": float(kn[0, 0, 0]),
            "fx_rel": abs(float(kn[0, 0, 0]) - float(t["intrinsics"][0, 0]))
            / float(t["intrinsics"][0, 0]),
            "mask_px": int(msk.sum()),
            "mask_disagree": float((msk[0] != t["mask"]).mean()),
            # C — where the median is taken
            "rel_full": rel(d_c, d_t),
            "rel_mask_inter": rel(d_c, d_t, inter),
            "rel_mask_out": rel(d_c, d_t, ~inter),
            # D — scale head removed
            "rel_noscale_full": rel(n_c, n_t),
            "rel_noscale_inter": rel(n_c, n_t, inter),
            # E — additive vs multiplicative
            "offset_p10_p50_p90": q(diff, inter),
            "rel_noscale_minus_offset": rel(n_c - float(np.median(diff[inter])),
                                            n_t, inter),
            "ratio_p50": ratio,
            "rel_noscale_div_ratio": rel(n_c / ratio, n_t, inter),
            # F — spatial
            "rel_white": rel(d_c, d_t, white),
            "rel_nonwhite": rel(d_c, d_t, ~white & ~black),
            "depth_ref_p10_p50_p90": q(d_t, inter),
            "depth_cpp_p10_p50_p90": q(d_c, inter),
            "z_equals_depth": float(np.abs(pts[0][..., 2] - dep[0]).max()),
        }
        report["runs"][qn] = r
        print(f"\n== {qn} ==")
        print(f"  A scale   cpp {sc:.6f} vs torch {t['metric_scale']:.6f} "
              f"rel {r['scale_rel']:.5f}")
        print(f"    fx      cpp {r['fx']:.6f} vs torch "
              f"{t['intrinsics'][0,0]:.6f} rel {r['fx_rel']:.5f}")
        print(f"  C depth med_rel  full {r['rel_full']:.5f}  "
              f"mask-inter {r['rel_mask_inter']:.5f}  "
              f"mask-out {r['rel_mask_out']:.5f}")
        print(f"  D /scale         full {r['rel_noscale_full']:.5f}  "
              f"mask-inter {r['rel_noscale_inter']:.5f}")
        print(f"  E offset(n_c-n_t) p10/p50/p90 "
              f"{[round(x, 5) for x in r['offset_p10_p50_p90']]}  "
              f"-> minus-offset rel {r['rel_noscale_minus_offset']:.5f}")
        print(f"    ratio p50 {ratio:.5f} -> div-ratio rel "
              f"{r['rel_noscale_div_ratio']:.5f}")
        print(f"  F white {r['rel_white']:.5f}  non-white "
              f"{r['rel_nonwhite']:.5f}")
        print(f"    ref depth p10/p50/p90 "
              f"{[round(x, 4) for x in r['depth_ref_p10_p50_p90']]}")
        print(f"    cpp depth p10/p50/p90 "
              f"{[round(x, 4) for x in r['depth_cpp_p10_p50_p90']]}")
        print(f"    mask {r['mask_px']}px disagree {r['mask_disagree']:.6f}  "
              f"|z-depth| max {r['z_equals_depth']:.3e}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print("\nwrote " + args.out)


if __name__ == "__main__":
    main()
