#!/usr/bin/env python3
"""Parse the p0008 same-load A/B (both arms --f16-act; ctrl = phead island
disabled). Reports inference p50 medians across 3 rounds + the per-stage
breakdown from samples[0].timing_ms (phead island targets stage2_point_head)."""
import json, glob, statistics as st

def load(pat):
    out = []
    for f in sorted(glob.glob(pat)):
        j = json.load(open(f))
        e = j["entries"]["f16"]
        t = e["samples"][0]["timing_ms"]
        out.append((f, e["inference_ms"]["p50"], t))
    return out

for be in ("CUDA", "Vulkan"):
    for mode, pat in (("geo", f"/tmp/ab_p0008/{be}0_{{v}}_r*.json"),
                      ("trk", f"/tmp/ab_p0008/trk_{be}0_{{v}}.json")):
        res = {}
        for v in ("ctrl", "new"):
            rows = load(pat.format(v=v))
            if not rows:
                print(f"{be} {mode} {v}: MISSING"); continue
            p50s = [r[1] for r in rows]
            res[v] = (st.median(p50s), p50s, rows[0][2])
        if len(res) != 2: continue
        c, n = res["ctrl"], res["new"]
        delta = (n[0] - c[0]) / c[0] * 100
        print(f"\n== {be} {mode}: ctrl p50-median {c[0]:.1f} ms {c[1]}")
        print(f"            new  p50-median {n[0]:.1f} ms {n[1]}  delta {delta:+.1f}%")
        keys = ["stage1_backbone", "stage2_point_head", "stage3_refiner",
                "refiner_host_idx", "refiner_upload"]
        for k in keys:
            cv, nv = c[2].get(k, 0), n[2].get(k, 0)
            print(f"   {k:22s} ctrl {cv:8.2f}  new {nv:8.2f}  ({nv-cv:+.2f})")