#!/usr/bin/env python3
"""Aggregate the per-model per-quant 130-set benches into a fleet table.

Reads benchmarks/results/<arch>/bench_official_eth3d_<arch>_<q>.md for the
q6_K/q8_0/q5_K tiers and prints, per model, the official-protocol metrics
side by side with a verdict line (q6_K vs q8_0 vs q5_K on depth/ATE/AUC5).
Used for the fleet-wide q6_K confirmation (2026-10-01). The tables it
reads stay on disk for retired tiers too (mapanything q6_K, vggt-1b q5_K:
retired 2026-11-28, GGUF removed local + HF) so the retirement decision
stays auditable; they are not shipped tiers.
"""
import re
from pathlib import Path

CPP = Path(__file__).resolve().parent.parent
KEYS = ["pointmaps_abs_rel", "z_depth_abs_rel", "pose_ate_rmse",
        "pose_auc_5", "rot_err_deg", "metric_scale_abs_rel"]
MODELS = [("pi3", "pi3"), ("pi3x", "pi3x"),
          ("mapanything", "mapanything"),
          ("vggt", "vggt-1b"), ("dust3r", "dust3r")]
# tiers each model SHIPS (2026-11-28), printed under its 10-01 table so a
# retired column is never read as a shipped tier (omega and pi4 are not in
# MODELS: omega's tables use another file naming, pi4 ships no K tier —
# its q6_K / q5_K negatives live in results/pi4 and gate_matrix.md)
SHIPPED = {"pi3": "f16/q8_0/q5_K", "pi3x": "f16/q8_0/q6_K",
           "mapanything": "f16/q8_0/q5_K (q6_K retired 11-28)",
           "vggt": "f16/q8_0 (q5_K retired 11-28)",
           "dust3r": "f16/q8_0/q6_K"}


def read_md(path):
    vals = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"\|\s*(\w+)\s*\|\s*([\d.]+)\s*\|", line)
        if m:
            try:
                vals[m.group(1)] = float(m.group(2))
            except ValueError:
                pass
    return vals


def main():
    print("# Fleet-wide q6_K confirmation — official ETH3D 130 sets, "
          "cpp-only, 2026-10-01\n")
    print("Same protocol as the two-sided benches (seed 777, 10 random walks "
          "per scene); gates 15/15 (gate_matrix_q6k_fleet.log).\n")
    for arch, stem in MODELS:
        rows = {}
        for q in ("q6_K", "q8_0", "q5_K"):
            p = CPP / f"benchmarks/results/{stem}/bench_official_eth3d_{arch}_{q}.md"
            rows[q] = read_md(p) if p.exists() else None
        print(f"\n===== {arch} =====")
        print(f"shipped 2026-11-28: {SHIPPED[arch]}; the columns below are the "
              "kept 2026-10-01 tables\n")
        print("| metric | " + " | ".join(rows) + " |")
        print("|---" * (len(rows) + 1) + "|")
        for k in KEYS:
            cells = []
            for q in rows:
                v = rows[q].get(k) if rows[q] else None
                cells.append(f"{v:.6f}" if v is not None else "-")
            print(f"| {k} | " + " | ".join(cells) + " |")
        missing = [q for q in rows if not rows[q]]
        if missing:
            # each model only ever measured ONE K tier (AGENTS.md step 6); a
            # missing column is a tier that was never measured, not a lost file
            print("never measured: " + ", ".join(missing))
        have = {q: r for q, r in rows.items() if r}
        if len(have) < 2:
            continue
        for k, better in (("z_depth_abs_rel", min), ("pose_ate_rmse", min),
                          ("pose_auc_5", max)):
            best = better(have, key=lambda q: have[q][k])
            print(f"{k:20s} best {best} ({have[best][k]:.6f}; "
                  f"{'lower' if better is min else 'higher'} is better)")


if __name__ == "__main__":
    main()
