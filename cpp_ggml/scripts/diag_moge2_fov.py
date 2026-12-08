#!/usr/bin/env python3
"""Per-sample `fov_x` root-cause probe for the MoGe-2 official-bench tail.

WHY THIS EXISTS
---------------
`scripts/bench_moge_official.py` reports 191 metric rows with median |delta|
8e-5, but 17 rows exceed 1e-2 and EVERY ONE of them is in the `fov_x` group
(`deviation` / `mae`). The official metric itself warns about this group:

    # FOV. NOTE: If there is no random augmentation applied to the input
    # images, all GT FOV are generally the same.
    # Fair evaluation of FOV requires random augmentation.
    -- moge/test/metrics.py

so this script does NOT try to "fix" the number; it establishes WHICH of the
three candidate causes actually moves `fov_x`:

  (a) SOLVER  - the official `solve_optimal_focal_shift` is
                `scipy.optimize.least_squares(..., x0=0, ftol=1e-3, method='lm')`
                i.e. MINPACK with a LOOSE ftol; the C++ `lm_shift()` is a damped
                LM that runs to `rel < 1e-12` + Newton polishing. On the SAME
                point map the two can therefore stop at different points of the
                same valley.
  (b) POINT MAP - the C++ point map differs from torch's by some relative eps;
                `fov_x` is an ill-conditioned function of the point map, so eps
                gets amplified.
  (c) K CONVENTION - fx/fy from `focal` differ between the two sides (this
                would be a REAL bug, so it is checked directly).

DECISIVE PROBES (all on the SAME sample, SAME protocol)
------------------------------------------------------
  P1  `fov_torch`  = official `infer()` (the baseline the bench used)
  P2  `fov_cpp`    = the C++ CLI through `benchmarks/baselines/mapggml_cpp_moge2.py`
                     (the exact baseline the bench used)
  P3  `fov_scipy`  = official `recover_focal_shift` on torch's RAW affine point
                     map  -> must reproduce P1 (reference-side sanity)
  P4  `fov_cpplm`  = a faithful Python port of the C++ `lm_shift()` + the same
                     closed-form focal, on the SAME torch point map
                     -> P3 vs P4 isolates (a) with the point map held fixed
  P5  `fov_tight`  = scipy `least_squares(method='lm')` with ftol/xtol/gtol=1e-15
                     -> P3 vs P5 is the pure "loose ftol" effect; the COST at
                     each solution says which one is the better optimum
  P6  perturbation: torch's raw point map * (1 + eps * N(0,1)) with eps taken
                     from the MEASURED cpp-vs-torch point-map relative error,
                     re-solved with both the loose and the tight solver
                     -> quantifies (b): how many degrees of fov_x a given eps buys

TENSOR LAYOUTS (iron rule 4 - written before any numeric comparison)
--------------------------------------------------------------------
* torch `forward()` output `points`: (B, H, W, 3), C-order, LAST axis fastest
  (x, y, z interleaved per pixel).
* torch `mask`: (B, H, W) sigmoid probabilities; `mask_binary = mask > 0.5`.
* `recover_focal_shift` works on (H, W, 3) per sample and internally permutes to
  (1, 3, H, W) for the nearest downsample, then back to (H, W, 3).
* the C++ `.local_points.bin` / `.depth.bin` / `.mask.bin` / `.intrinsics.bin`
  are written by `cli.cpp` as C-order (S, Ho, Wo, C) float32 with the CHANNEL
  axis fastest, i.e. `np.fromfile(...).reshape(S, Ho, Wo, C)` reads them back
  directly - the same convention as the torch side after `squeeze(0)`.
* `.intrinsics.bin` is (S, 3, 3) row-major NORMALIZED K (fx/fy relative to
  W/H, cx = cy = 0.5), so `fov_x = rad2deg(2 * atan(0.5 / K[0,0]))`.

Usage:
  MAPGGML_PYTHON=/home/asher/.venvs/moge-cuda/bin/python \
  python3 scripts/diag_moge2_fov.py --benchmark ETH3D --subset 20
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import least_squares

REPO = Path(__file__).resolve().parents[2]
CPP = REPO / "cpp_ggml"
MOGE_SRC = CPP / "third_party" / "moge-src"
DATA_ROOT = REPO / "data" / "eval"
for p in (str(MOGE_SRC), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _import_baseline(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------
# solver variants
# --------------------------------------------------------------------------
def _downsample_64(points, mask, uv):
    """Byte-for-byte the official `recover_focal_shift` preprocessing.

    `F.interpolate(..., mode='nearest')` picks `src = min(floor(dst*in/out),
    in-1)`; the C++ host loop uses exactly the same index arithmetic.
    """
    plr = F.interpolate(points.permute(0, 3, 1, 2), (64, 64),
                        mode="nearest").permute(0, 2, 3, 1)
    uvlr = F.interpolate(uv.unsqueeze(0).permute(0, 3, 1, 2), (64, 64),
                         mode="nearest").squeeze(0).permute(1, 2, 0)
    mlr = F.interpolate(mask.to(torch.float32).unsqueeze(1), (64, 64),
                        mode="nearest").squeeze(1) > 0
    return plr, mlr, uvlr


def _focal_closed(uv, xy, z, shift):
    d = z + shift
    xy_proj = xy / d[:, None]
    den = np.square(xy_proj).sum()
    return float((xy_proj * uv).sum() / den) if den > 0 else 0.0


def _cost(uv, xy, z, shift):
    d = z + shift
    xy_proj = xy / d[:, None]
    f = (xy_proj * uv).sum() / np.square(xy_proj).sum()
    return float(np.square(f * xy_proj - uv).sum())


def solve_scipy(uv, xyz, tol=1e-3):
    """The official `solve_optimal_focal_shift`; `tol=None` -> fully converged."""
    uv2, xy, z = uv.reshape(-1, 2), xyz[..., :2].reshape(-1, 2), xyz[..., 2].reshape(-1)

    def fn(shift):
        xy_proj = xy / (z + shift)[:, None]
        f = (xy_proj * uv2).sum() / np.square(xy_proj).sum()
        return (f * xy_proj - uv2).ravel()

    kw = {"ftol": tol} if tol is not None else {"ftol": 1e-15, "xtol": 1e-15,
                                                "gtol": 1e-15}
    sol = least_squares(fn, x0=0, method="lm", **kw)
    shift = float(np.asarray(sol["x"]).squeeze())
    return shift, _focal_closed(uv2, xy, z, shift)


def solve_cpplm(uv, xyz):
    """Faithful port of `VGGTRuntime::MoGe2Impl::lm_shift` (src/vggt_graph.cpp).

    Damped LM on the scalar `shift` with an ANALYTIC gradient and Gauss-Newton
    Hessian (J^T J >= 0 by construction), `lambda` starting at 1e-3, accepting
    only cost-decreasing steps, terminating on `|step| < 1e-14*(1+|sh|)` /
    `rel < 1e-14` / lambda > 1e12 / H <= 0.

    HISTORY (2026-12-07): the first version used a FINITE-DIFFERENCE Hessian of
    the scalar cost (h = 1e-6) floored with `max(..., 1e-12)`. That floor turned
    a noise-negative estimate into `step = -g/(1e-12*(1+lambda)) ~ 1e13`, every
    trial was rejected, lambda ran past 1e12 and the loop broke with `shift`
    still 0 -> cost ~1000x the optimum and fov_x off by 15-18 deg. Reproduced
    on torch's OWN point map (pipes/DSC_0639, terrains/DSC_0658), so it was the
    solver and not the point map; see benchmarks/results/moge2/fov_diag.json.

    DTYPE IS LOAD-BEARING even for the analytic form: the C++ side accumulates
    in `double`, and NumPy's weak scalar promotion keeps
    `float32_array + python_float` in float32, which costs ~7 digits of the
    cost and visibly perturbs the accepted/rejected trial steps.
    """
    uv = np.asarray(uv, dtype=np.float64)
    xyz = np.asarray(xyz, dtype=np.float64)
    u, v = uv.reshape(-1, 2)[:, 0], uv.reshape(-1, 2)[:, 1]
    x, y, z = xyz[..., 0].reshape(-1), xyz[..., 1].reshape(-1), xyz[..., 2].reshape(-1)
    n = z.size
    if n < 2:
        return 0.0, 0.0

    def cost(sh):
        d = z + sh
        px, py = x / d, y / d
        den = (px * px + py * py).sum()
        f = (px * u + py * v).sum() / den if den > 0 else 0.0
        ex, ey = f * x / d - u, f * y / d - v
        return 0.5 * float((ex * ex + ey * ey).sum())

    sh, c, lam = 0.0, cost(0.0), 1e-3
    for _ in range(200):
        d = z + sh
        px, py = x / d, y / d
        pu = px * u + py * v
        pp = px * px + py * py
        num, den = pu.sum(), pp.sum()
        if not (den > 0):
            break
        dnum = -(pu / d).sum()
        dden = -2.0 * (pp / d).sum()
        f = num / den
        fp = (dnum * den - num * dden) / (den * den)
        k = fp - f / d                       # dr/dsh = (px,py) * k
        rx, ry = f * px - u, f * py - v
        g = float((k * (px * rx + py * ry)).sum())
        H = float((pp * k * k).sum())
        if not (H > 0.0):
            break
        step = -g / (H + lam * H)
        if abs(step) < 1e-14 * (1.0 + abs(sh)):
            break
        cn = cost(sh + step)
        if cn < c:
            rel = (c - cn) / max(c, 1e-30)
            sh += step
            c = cn
            lam = max(lam * 0.1, 1e-12)
            if rel < 1e-14:
                break
        else:
            lam *= 10.0
            if lam > 1e12:
                break
    return sh, _focal_closed(np.stack([u, v], -1), np.stack([x, y], -1), z, sh)


def fov_x_from_focal(focal, aspect_ratio):
    """fx = focal/2 * sqrt(1+ar^2)/ar, then fov_x = 2*atan(0.5/fx) (radians)."""
    fx = focal / 2.0 * np.sqrt(1.0 + aspect_ratio ** 2) / aspect_ratio
    return float(np.rad2deg(2.0 * np.arctan(0.5 / fx)))


def fov_x_from_K(K):
    return float(np.rad2deg(2.0 * np.arctan(0.5 / float(K[0, 0]))))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="ETH3D")
    ap.add_argument("--subset", type=int, default=20,
                    help="keep every N-th sample (0 = all)")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after this many samples (0 = no limit)")
    ap.add_argument("--num-tokens", type=int, default=0,
                    help="0 = the official resolution_level mapping")
    ap.add_argument("--resolution-level", type=int, default=9)
    ap.add_argument("--ckpt", default=str(CPP / "models" / "pytorch" / "moge2" / "model.pt"))
    ap.add_argument("--cli", default=str(CPP / "build-cuda" / "bin" / "vggt-cli"))
    ap.add_argument("--gguf", default=str(CPP / "models" / "gguf" / "moge2-f16.gguf"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--work-dir", default="/tmp/mapggml_moge2_fovdiag")
    ap.add_argument("--out", default=str(CPP / "benchmarks" / "results" / "moge2" /
                                        "fov_diag.json"))
    ap.add_argument("--perturb-trials", type=int, default=8)
    args = ap.parse_args()

    from moge.test.dataloader import EvalDataLoaderPipeline
    from moge.utils.geometry_torch import (intrinsics_to_fov,
                                           normalized_view_plane_uv,
                                           recover_focal_shift)

    cfg = json.loads((MOGE_SRC / "configs" / "eval" / "moge2.json").read_text())
    if args.benchmark not in cfg:
        raise SystemExit(f"unknown benchmark {args.benchmark}; have {list(cfg)}")
    b = dict(cfg[args.benchmark])
    b["path"] = str((DATA_ROOT / args.benchmark).resolve())
    if args.subset:
        b["subset"] = args.subset

    # --- the two baselines the official bench actually used -----------------
    torch_bl = _import_baseline(MOGE_SRC / "baselines" / "moge.py",
                                "_moge_torch_baseline").Baseline(
        num_tokens=args.num_tokens or None,
        resolution_level=args.resolution_level,
        refine_steps=0,
        pretrained_model_name_or_path=args.ckpt,
        use_fp16=False,
        device=args.device,
        version="v2")
    model = torch_bl.model
    num_tokens = torch_bl.num_tokens
    if num_tokens is None:
        lo, hi = model.num_tokens_range
        num_tokens = int(lo + (args.resolution_level / 9) * (hi - lo))

    cpp_bl = _import_baseline(
        CPP / "benchmarks" / "baselines" / "mapggml_cpp_moge2.py",
        "_moge_cpp_baseline").Baseline(
        cli=args.cli, gguf=args.gguf,
        num_tokens=args.num_tokens or None,
        resolution_level=args.resolution_level,
        device=args.device, work_dir=args.work_dir,
        f32_accuracy=False,
        tokens_range=[int(x) for x in model.num_tokens_range])

    rng = np.random.default_rng(0)
    rows = []
    with EvalDataLoaderPipeline(**b) as pipe:
        total = len(pipe)
        print(f"{args.benchmark}: {total} samples, num_tokens={num_tokens}")
        for i in range(total):
            if args.limit and len(rows) >= args.limit:
                break
            sample = pipe.get()
            image = sample["image"].to(args.device)
            gt_K = sample["intrinsics"].to(args.device)
            gt_fov = float(np.rad2deg(intrinsics_to_fov(gt_K)[0].item()))
            H, W = image.shape[-2:]
            ar = W / H

            # P1 official torch baseline
            pred_t = torch_bl.infer_for_evaluation(image)
            fov_torch = fov_x_from_K(pred_t["intrinsics"].cpu().numpy())

            # P2 the C++ baseline (same protocol object as the bench)
            pred_c = cpp_bl.infer_for_evaluation(image)
            fov_cpp = fov_x_from_K(pred_c["intrinsics"].cpu().numpy())

            # raw affine point map (pre focal/shift/force_projection)
            with torch.inference_mode():
                fw = model.forward(image[None], num_tokens=num_tokens)
            pts = fw["points"].float()                     # (1,H,W,3)
            msk = fw["mask"].float() > 0.5                 # (1,H,W)

            # P3 official solver on torch's own point map
            f_off, s_off = recover_focal_shift(pts, msk)
            fov_scipy = fov_x_from_focal(float(f_off), ar)

            # P4 / P5 on the SAME downsampled inputs
            uv = normalized_view_plane_uv(W, H, dtype=pts.dtype, device=pts.device)
            plr, mlr, uvlr = _downsample_64(pts, msk, uv)
            uv_np = uvlr[mlr[0]].cpu().numpy().astype(np.float64)
            xy_np = plr[0][mlr[0]].cpu().numpy().astype(np.float64)
            s_loose, f_loose = solve_scipy(uv_np, xy_np, tol=1e-3)
            s_tight, f_tight = solve_scipy(uv_np, xy_np, tol=None)
            s_clm, f_clm = solve_cpplm(uv_np, xy_np)
            c_loose = _cost(uv_np, xy_np[..., :2].reshape(-1, 2),
                            xy_np[..., 2].reshape(-1), s_loose)
            c_tight = _cost(uv_np, xy_np[..., :2].reshape(-1, 2),
                            xy_np[..., 2].reshape(-1), s_tight)
            c_clm = _cost(uv_np, xy_np[..., :2].reshape(-1, 2),
                          xy_np[..., 2].reshape(-1), s_clm)
            fov_loose = fov_x_from_focal(f_loose, ar)
            fov_tight = fov_x_from_focal(f_tight, ar)
            fov_clm = fov_x_from_focal(f_clm, ar)

            # measured cpp-vs-torch point-map relative error (post metric scale)
            pt = pred_t["points_metric"].float().cpu().numpy()
            pc = pred_c["points_metric"].float().cpu().numpy()
            fin = np.isfinite(pt) & np.isfinite(pc)
            eps_meas = float(np.median(
                np.abs(pc[fin] - pt[fin]) / np.maximum(np.abs(pt[fin]), 1e-3)))

            # P6 perturbation at the measured eps
            pert = {"loose": [], "tight": [], "cpplm": []}
            for _ in range(args.perturb_trials):
                noise = torch.from_numpy(
                    rng.normal(0.0, 1.0, size=tuple(pts.shape)).astype(np.float32)
                ).to(pts.device)
                pp = pts * (1.0 + eps_meas * noise)
                plr2, mlr2, uvlr2 = _downsample_64(pp, msk, uv)
                uv2 = uvlr2[mlr2[0]].cpu().numpy().astype(np.float64)
                xy2 = plr2[0][mlr2[0]].cpu().numpy().astype(np.float64)
                _, fl = solve_scipy(uv2, xy2, tol=1e-3)
                _, ft = solve_scipy(uv2, xy2, tol=None)
                _, fc = solve_cpplm(uv2, xy2)
                pert["loose"].append(fov_x_from_focal(fl, ar))
                pert["tight"].append(fov_x_from_focal(ft, ar))
                pert["cpplm"].append(fov_x_from_focal(fc, ar))

            row = {
                "i": i,
                "filename": sample.get("filename", ""),
                "H": H, "W": W,
                "gt_fov_x": gt_fov,
                "fov_torch": fov_torch,
                "fov_cpp": fov_cpp,
                "fov_scipy_on_torch_pts": fov_scipy,
                "fov_loose": fov_loose,
                "fov_tight": fov_tight,
                "fov_cpplm_on_torch_pts": fov_clm,
                "shift_loose": s_loose, "shift_tight": s_tight, "shift_cpplm": s_clm,
                "cost_loose": c_loose, "cost_tight": c_tight, "cost_cpplm": c_clm,
                "eps_measured_points": eps_meas,
                "perturb_fov_loose": pert["loose"],
                "perturb_fov_tight": pert["tight"],
                "perturb_fov_cpplm": pert["cpplm"],
            }
            rows.append(row)
            print(f"[{i:4d}] {row['filename'][:38]:38s} gt {gt_fov:7.3f}  "
                  f"torch {fov_torch:7.3f}  cpp {fov_cpp:7.3f}  "
                  f"d(cpp-torch) {fov_cpp - fov_torch:+7.3f} | "
                  f"on torch pts: loose {fov_loose:7.3f} tight {fov_tight:7.3f} "
                  f"cpplm {fov_clm:7.3f} | eps {eps_meas:.2e} "
                  f"pert[loose] {np.ptp(pert['loose']):.3f} "
                  f"pert[tight] {np.ptp(pert['tight']):.3f}", flush=True)

    cpp_bl.close()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {args.out} ({len(rows)} samples)")

    if rows:
        d = np.array([r["fov_cpp"] - r["fov_torch"] for r in rows])
        dl = np.array([r["fov_loose"] - r["fov_tight"] for r in rows])
        dc = np.array([r["fov_cpplm_on_torch_pts"] - r["fov_tight"] for r in rows])
        pl = np.array([np.ptp(r["perturb_fov_loose"]) for r in rows])
        pt = np.array([np.ptp(r["perturb_fov_tight"]) for r in rows])
        print("\n--- summary (degrees) ---")
        print(f"cpp - torch                      : "
              f"mean {d.mean():+.4f}  absmax {np.abs(d).max():.4f}")
        print(f"loose(ftol=1e-3) - tight, SAME pts: "
              f"mean {dl.mean():+.4f}  absmax {np.abs(dl).max():.4f}")
        print(f"cppLM - tight,          SAME pts : "
              f"mean {dc.mean():+.4f}  absmax {np.abs(dc).max():.4f}")
        print(f"perturbation spread @ measured eps: "
              f"loose {pl.mean():.4f} (max {pl.max():.4f})  "
              f"tight {pt.mean():.4f} (max {pt.max():.4f})")
        better = sum(1 for r in rows if r["cost_tight"] < r["cost_loose"])
        print(f"tight cost < loose cost          : {better}/{len(rows)} samples")


if __name__ == "__main__":
    main()
