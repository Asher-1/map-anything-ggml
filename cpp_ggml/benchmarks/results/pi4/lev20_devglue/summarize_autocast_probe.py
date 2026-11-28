#!/usr/bin/env python3
"""Summarise autocast_probe csvs (ratios vs torch bf16, cpp vs torch fp32).

usage: python3 summarize_autocast_probe.py <csv> [...]   -> autocast_probe_summary.txt
"""
import sys
import numpy as np

for path in sys.argv[1:]:
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    # csv row layout: set, bf16(msf,mean,median,t), f16(...), off(...), cpp(...)
    C = {"bf16": 1, "f16": 5, "off": 9, "cpp": 13}
    print(f"== {path}: {len(a)} sets")
    print("  (msf = raw MetricHead msf; mean/median = native distance to camera0; t = native |t_view1|)")
    for name in ("f16", "off", "cpp"):
        c, r_ = C[name], C["bf16"]
        for k, lab in enumerate(("msf", "mean-dis", "median-dis", "t")):
            r = a[:, c + k] / a[:, r_ + k]
            print(f"  {name:4s} / bf16  {lab:10s} ratio mean {r.mean():+.5f}  median {np.median(r):+.5f}  "
                  f"std {r.std():.5f}  mean|d| {np.abs(r - 1).mean():.5f}")
    for k, lab in enumerate(("msf", "mean-dis", "median-dis", "t")):
        r = a[:, C["cpp"] + k] / a[:, C["off"] + k]
        print(f"  cpp / fp32   {lab:10s} ratio mean {r.mean():+.5f}  median {np.median(r):+.5f}  "
              f"std {r.std():.5f}  mean|d| {np.abs(r - 1).mean():.5f}")
    for name, c, ref in (("fp32/bf16 msf", C["off"], C["bf16"]), ("cpp/fp32  msf", C["cpp"], C["off"])):
        d = np.log(a[:, c] / a[:, ref])
        print(f"  {name}: log-offset mean {d.mean():+.5f}  sem {d.std(ddof=1) / np.sqrt(len(d)):.5f}  "
              f"positive sets {(d > 0).sum()}/{len(d)}  range {d.min():+.4f} .. {d.max():+.4f}")
    for k, lab in enumerate(("mean-dis", "median-dis")):
        r = a[:, C["cpp"] + k] / a[:, C["off"] + k]
        worst = np.argsort(-np.abs(r - 1))[:3]
        print(f"  cpp/fp32 {lab} worst sets: " + ", ".join(f"{int(a[i, 0])}:{r[i]:+.4f}" for i in worst))
