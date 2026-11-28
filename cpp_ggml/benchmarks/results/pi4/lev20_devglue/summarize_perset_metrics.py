#!/usr/bin/env python3
"""Summarise perset_metrics_probe csvs: torch vs cpp configs, GT-metric terms.

usage: python3 summarize_perset_metrics.py <torch+cuda_dg.csv> <variant.csv> [...]  (name = basename)
"""
import os
import sys
import numpy as np

METRICS = ("z_depth_abs_rel", "pointmaps_abs_rel", "metric_scale_abs_rel", "pose_ate_rmse")
files = sys.argv[1:]
A = {os.path.basename(f)[:-4]: np.loadtxt(f, delimiter=",", skiprows=1) for f in files}
base = files[0]
T = A[os.path.basename(base)[:-4]][:, 1:5]          # torch columns 1..4 of the with-torch run
names = ["torch"] + list(A)
print(f"{len(T)} sets | mean over sets (lower is better)")
print(f"{'metric':22s}" + "".join(f"{n[:14]:>15s}" for n in names) + "   | cpp-torch rel   sets cpp worse (dg)")
COLS = ((0, 5), (1, 6), (2, 7), (3, 8))   # 0-based (torch column, cpp column) in the with-torch csv
for m, (kt, kc) in enumerate(COLS):
    t = T[:, kt]
    vals = [t.mean()] + [A[n][:, kc].mean() for n in A]
    b = A[os.path.basename(base)[:-4]][:, kc]
    rel = (b.mean() - t.mean()) / t.mean()
    print(f"{METRICS[m]:22s}" + "".join(f"{v:15.6f}" for v in vals)
          + f"   | {rel:+.2%}       {(b > t).sum()}/{len(t)}")
print("max over sets of |variant - cuda_dg| / mean(cuda_dg)  -- backend/dg spread in GT-metric terms")
ref = A[os.path.basename(base)[:-4]]
for n in A:
    if n == os.path.basename(base)[:-4]:
        continue
    r = [np.abs(A[n][:, kc] - ref[:, kc]).max() / ref[:, kc].mean() for (_, kc) in COLS]
    print(f"  {n:12s} " + "  ".join(f"{METRICS[m]} {r[m]:.2e}" for m in range(4)))
