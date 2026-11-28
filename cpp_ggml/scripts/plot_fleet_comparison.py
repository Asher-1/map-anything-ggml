"""Cross-model comparison charts — accuracy (official MapAnything ETH3D
protocol, 130 sets) vs speed (steady-state P50 latency) for the whole fleet.

  python3 scripts/plot_fleet_comparison.py            # charts/fleet/*
  python3 scripts/plot_fleet_comparison.py --no-plot # tables only

Inputs (all produced by this repo's own scripts, nothing hand-typed):
  results/<model>/bench_official_eth3d_*.md   official protocol tables
                                              (primary = torch f32 + cpp f16,
                                              per-quant = cpp only)
  results/<model>/latency_<stem>_<H>x<W>x2_<backend>.json   bench_latency.py
  results/<model>/bench_torch_*_cuda.json | pytorch_baseline_*.json  torch
  models/gguf/<stem>-<q>.gguf                 file sizes

Outputs: benchmarks/charts/fleet/{accuracy_vs_latency,speedup_vs_torch,
size_vs_accuracy}.png + fleet_summary.{md,json}
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CPP = Path(__file__).resolve().parent.parent
RES = CPP / "benchmarks/results"
GGUF = CPP / "models/gguf"
QUANT_ORDER = ["f32", "f16", "q8_0", "q6_K", "q5_K"]
QCOLOR = {"f32": "#8c564b", "f16": "#ff7f0e", "q8_0": "#2ca02c",
          "q6_K": "#9467bd", "q5_K": "#d62728"}
MCOLOR = {"vggt-omega": "#1f77b4", "pi3x": "#ff7f0e",
          "mapanything": "#2ca02c", "pi3": "#d62728",
          "vggt-1b": "#9467bd", "dust3r": "#8c564b", "pi4": "#17becf"}
# results-dir | gguf/latency stem | primary md | per-quant mds (SHIPPED
# tiers only; retired tiers are listed in RETIRED and stay out of every
# chart/table even though their measured mds/latency rows still exist)
# (the primary cpp column is the f16 GGUF for every model)
FLEET = [
    ("vggt-omega", "vggt-omega-1b-512", "bench_official_eth3d_130set.md",
     {"q8_0": "bench_official_eth3d_q8_0.md",
      "q6_K": "bench_official_eth3d_q6_K.md"}),
    ("pi4", "pi4", "bench_official_eth3d_pi4.md",
     {"q8_0": "bench_official_eth3d_pi4_q8_0.md"}),
    ("pi3x", "pi3x", "bench_official_eth3d_pi3x.md",
     {"q8_0": "bench_official_eth3d_pi3x_q8_0.md",
      "q6_K": "bench_official_eth3d_pi3x_q6_K.md"}),
    ("mapanything", "mapanything", "bench_official_eth3d_mapanything.md",
     {"q8_0": "bench_official_eth3d_mapanything_q8_0.md",
      "q5_K": "bench_official_eth3d_mapanything_q5_K.md"}),
    ("pi3", "pi3", "bench_official_eth3d_pi3.md",
     {"q8_0": "bench_official_eth3d_pi3_q8_0.md",
      "q5_K": "bench_official_eth3d_pi3_q5_K.md"}),
    ("vggt-1b", "vggt-1b", "bench_official_eth3d_vggt.md",
     {"q8_0": "bench_official_eth3d_vggt_q8_0.md"}),
    ("dust3r", "dust3r", "bench_official_eth3d_dust3r.md",
     {"q8_0": "bench_official_eth3d_dust3r_q8_0.md",
      "q6_K": "bench_official_eth3d_dust3r_q6_K.md"}),
]
METRICS = ["pointmaps_abs_rel", "z_depth_abs_rel", "pose_ate_rmse",
           "pose_auc_5", "rot_err_deg", "metric_scale_abs_rel"]
# the sub-f16 tier each model ships (one measured tier, FLEET_QUANT_CONFIRMATION.md)
KTIER = {"vggt-omega": "q6_K", "pi4": "q8_0", "pi3x": "q6_K",
         "mapanything": "q5_K", "pi3": "q5_K", "vggt-1b": "q8_0",
         "dust3r": "q6_K"}
# retired tiers (GGUF removed local + HF; measured tables/latency rows kept
# under results/<m>/ as retirement evidence, never plotted): the two
# models whose K tier stops at q8_0 (pi4, vggt-1b) carry it in the KTIER
# column instead
RETIRED = {
    # f32: every model (incl. pi4) — numeric tier retired 2026-11-28, f16 is
    # the accuracy tier (its weights are staged as F32 at load)
    "pi4": {"q6_K": "gate 0/3 (kart frames, scale rel 0.065-0.085, local_points med "
                          "0.069-0.083 vs thr 0.047, tracks_2d mean 25 vs 3.6), never "
                          "smaller than q8_0 (0.89 GB)",
            "q5_K": "measured 2026-11-28, never shipped: gate 0/3 (local_points med "
                     "0.126-0.153 vs thr 0.047, tracking 5/5 FAIL), worst tier on all "
                     "six headline metrics (130 sets); 0.85 GB = 95% of q8_0",
            "f32": "dev probe only (torch-autocast-off reference); regenerate on demand"},
    "mapanything": {"q6_K": "no headline best on the 11-27 bench; replaced the same day by "
                                "q5_K, a size tier (68% of q8_0) within 1.7% of f16 on depth / pointmaps"},
    "vggt-1b": {"q5_K": "best pointmaps/ATE, worst depth/AUC@5/rotation"},
}


def load_json(p):
    return json.loads(Path(p).read_text())


def parse_md(path):
    """official-protocol table -> {metric: {column: value}} (nan if absent)."""
    out = {}
    cols = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("| metric |"):
            cols = [c.strip() for c in line.strip("|").split("|")][1:]
        elif line.startswith("|") and cols and not line.startswith("|--"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            key = cells[0]
            if key in METRICS:
                for c, v in zip(cols, cells[1:]):
                    try:
                        out.setdefault(key, {})[c] = float(v)
                    except ValueError:
                        out.setdefault(key, {})[c] = np.nan
    return out


def collect():
    fleet = {}
    for name, stem, primary, perq in FLEET:
        d = RES / name
        row = {"name": name, "stem": stem, "acc": {}, "lat": {},
               "size": {}, "torch": {}, "res": None, "date": None}
        acc = parse_md(d / primary)
        row["acc"]["torch"] = {m: acc.get(m, {}).get("torch", np.nan)
                               for m in METRICS}
        row["acc"]["f16"] = {m: acc.get(m, {}).get("cpp", np.nan)
                             for m in METRICS}
        for q, fn in perq.items():
            if (d / fn).exists():
                a = parse_md(d / fn)
                row["acc"][q] = {m: a.get(m, {}).get("cpp", np.nan)
                                 for m in METRICS}
        for p in sorted(d.glob(f"latency_{stem}_*.json")):
            if "_tracking" in p.stem or "_f16act" in p.stem:
                continue  # pi4 optional tiers are not default latency rows
            r = load_json(p)
            if int(r.get("S", 2)) != 2 or r.get("tracking") or r.get("f16_act"):
                continue  # S-sweep throughput files
            row["res"] = f"{r['H']}x{r['W']}"
            for q, e in r["entries"].items():
                if q in RETIRED.get(name, {}):
                    continue  # measured 11-27, tier no longer shipped
                b = {"CUDA0": "CUDA", "Vulkan0": "Vulkan"}.get(
                    e["samples"][0]["backend"], e["samples"][0]["backend"])
                row["lat"].setdefault(b, {})[q] = e["inference_ms"]["p50"]
            mt = time.strftime("%Y-%m-%d", time.localtime(p.stat().st_mtime))
            if p.stem.endswith("_CPU"):
                row["cdate"] = max(row.get("cdate") or "", mt)  # CPU re-measure date
            else:
                row["date"] = max(row["date"] or "", mt)      # CUDA / Vulkan date
        for p in sorted(d.glob("bench_torch_*.json")):
            r = load_json(p)
            lbl = p.stem.replace("bench_torch_", "")
            if r.get("infer_ms_p50") and r.get("device") == "cuda" \
                    and "tf32" not in lbl and "tracking" not in lbl:
                row["torch"]["cuda"] = r["infer_ms_p50"]  # optional torch
        for p in sorted(d.glob("pytorch_baseline_*.json")):  # tiers skipped
            s = load_json(p).get("samples_ms") or []
            if s:
                row["torch"]["cuda"] = float(np.median(s))
        for q in QUANT_ORDER:
            g = GGUF / f"{stem}-{q}.gguf"
            if g.exists():
                row["size"][q] = g.stat().st_size / 1e9
        fleet[name] = row
    return fleet


# f16-point label offsets (points) where two models land on the same spot
# in a panel (pi4 / vggt-1b share AUC@5 ~63.7 at 171 / 180 ms)
LABEL_OFF = {("pi4", "pose_auc_5"): (-34, -14)}


def chart_accuracy_vs_latency(fleet, out):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    for ax, m in zip(axes.ravel(), METRICS):
        for name, r in fleet.items():
            l16 = r["lat"].get("CUDA", {}).get("f16")
            a16 = r["acc"].get("f16", {}).get(m, np.nan)
            if l16 is None or not np.isfinite(a16):
                continue
            kq = KTIER[name]
            lk = r["lat"].get("CUDA", {}).get(kq)
            ak = r["acc"].get(kq, {}).get(m, np.nan)
            c = MCOLOR[name]
            if lk is not None and np.isfinite(ak):
                ax.plot([l16, lk], [a16, ak], "-", color=c, lw=1, alpha=0.6)
            # the K-tier ring is drawn ON TOP of the f16 dot and larger: when the
            # two tiers coincide (pi4: q8_0 buys no latency, 171.5 -> 171.0 ms)
            # it shows as a ring around the dot instead of being hidden by it
            ax.scatter([l16], [a16], s=90, color=c, zorder=3)
            if lk is not None and np.isfinite(ak):
                ax.scatter([lk], [ak], s=170, facecolors="none",
                           edgecolors=c, linewidths=1.6, zorder=4)
            ax.annotate(name, (l16, a16), textcoords="offset points",
                        xytext=LABEL_OFF.get((name, m), (6, 4)), fontsize=9, color=c)
        ax.set_xlabel("CUDA latency, ms (P50, log)")
        ax.set_ylabel(f"{m} (lower is better)" if m != "pose_auc_5"
                      else "pose AUC@5 x100 (higher is better)")
        ax.grid(alpha=0.3)
        ax.set_xscale("log")
    fig.suptitle("Fleet: official ETH3D accuracy (130 sets, cpp) vs CUDA "
                 "latency (2 views, square inputs, RTX 4090)", fontsize=13)
    fig.supxlabel("filled = f16 (accuracy tier)   ring = the model's shipped K tier "
                  "(q8_0 for pi4 / vggt-1b; a ring AROUND the dot = both tiers equally fast)   "
                  "line joins the two tiers of one model",
                  fontsize=10)
    fig.tight_layout(rect=[0, 0.035, 1, 0.97])
    fig.savefig(out / "accuracy_vs_latency.png", dpi=130)
    plt.close(fig)


def chart_speedup(fleet, out):
    names = [n for n, r in fleet.items() if r["torch"].get("cuda")]
    bars = [("CUDA f16", "CUDA", "f16"), ("CUDA K tier (q8_0 if none)", "CUDA", None),
            ("Vulkan f16", "Vulkan", "f16"), ("Vulkan K tier (q8_0 if none)", "Vulkan", None)]
    colors = ["#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16, 5.5),
                                  gridspec_kw={"width_ratios": [1.4, 1]})
    x = np.arange(len(names))
    w = 0.2
    for i, (lbl, b, q) in enumerate(bars):
        vals = []
        for n in names:
            r = fleet[n]
            ms = r["lat"].get(b, {}).get(q or KTIER[n])
            vals.append(r["torch"]["cuda"] / ms if ms else np.nan)
        h = ax.bar(x + (i - 1.5) * w, vals, w, label=lbl, color=colors[i])
        # rotated: four bars per model with 3-digit labels collide when horizontal
        ax.bar_label(h, fmt="%.2f", fontsize=7, padding=2, rotation=90)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylabel("speedup = torch fp32 CUDA / cpp (x, log; >1 = cpp faster)")
    ax.set_yscale("log")
    ax.set_ylim(0.05, 5)
    ax.set_title("vs the official torch fp32 CUDA baseline (same shapes)")
    ax.legend(fontsize=8, ncol=4)
    ax.grid(alpha=0.3, axis="y")
    # CPU: absolute latency (seconds, log) — torch CPU baselines exist only
    # for some models, so absolute bars are the honest view
    for i, q in enumerate(("f16", "q8_0")):
        vals = [fleet[n]["lat"].get("CPU", {}).get(q, np.nan) / 1000.0
                for n in names]
        h = ax2.bar(x + (i - 0.5) * 0.4, vals, 0.4, label=q, color=QCOLOR[q])
        ax2.bar_label(h, fmt="%.1f", fontsize=7, padding=2, rotation=90)
    ax2.set_xticks(x, names, fontsize=9)
    ax2.set_yscale("log")
    ax2.set_ylabel("CPU latency, s (P50, log)")
    ax2.set_title("absolute CPU latency (torch CPU is not available for all)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3, axis="y")
    fig.suptitle("Fleet speed vs the official PyTorch baseline (RTX 4090, "
                 "2 views, square inputs)")
    fig.tight_layout()
    fig.savefig(out / "speedup_vs_torch.png", dpi=130)
    plt.close(fig)


# f16-point label offsets (points) for the size chart where two models sit on
# the same spot (vggt-omega / vggt-1b share metric_scale ~0.76-0.79)
SIZE_LABEL_OFF = {("vggt-omega", "metric_scale_abs_rel"): (-82, -14),
                  ("vggt-omega", "pose_ate_rmse"): (-82, -12)}


def chart_size_accuracy(fleet, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, m in zip(axes, ("z_depth_abs_rel", "pose_ate_rmse",
                           "metric_scale_abs_rel")):
        for name, r in fleet.items():
            c = MCOLOR[name]
            pts = []
            for q in QUANT_ORDER:
                a = r["acc"].get(q, {}).get(m, np.nan)
                s = r["size"].get(q, np.nan)
                if np.isfinite(a) and np.isfinite(s):
                    pts.append((s, a, q))
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=c,
                    label=name, ms=5)
            for s, a, q in pts:
                if q == "f16":
                    ax.annotate(name, (s, a), textcoords="offset points",
                                xytext=SIZE_LABEL_OFF.get((name, m), (5, 4)),
                                fontsize=8, color=c)
        ax.set_xlabel("GGUF size, GB")
        ax.set_ylabel(f"{m} (cpp, official 130 sets)")
        ax.set_title(m + (" (only pi4 / pi3x / mapanything are metric)"
                          if m == "metric_scale_abs_rel" else ""))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Fleet: quantization Pareto per model (shipped tiers: "
                 "f16/q8_0/K)")
    fig.tight_layout()
    fig.savefig(out / "size_vs_accuracy.png", dpi=130)
    plt.close(fig)


def write_tables(fleet, out):
    lines = ["# Fleet comparison — official ETH3D accuracy vs speed", "",
             "Accuracy = official MapAnything ETH3D protocol (130 sets, seed "
             "777, 2 views, cpp side; torch column = official fp32). Speed = "
             "steady-state P50 latency (square 2-view inputs, RTX 4090, "
             "desktop load present). Generated by "
             "`scripts/plot_fleet_comparison.py`.", "",
             "## Accuracy (cpp f16 / shipped K tier vs official torch f32)", "",
              "| Model | pointmaps torch | f16 | K tier | z_depth torch | "
              "f16 | K tier | ATE torch | f16 | K tier | AUC@5 torch | f16 "
              "| K tier |",]
    lines += ["|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in fleet.items():
        kq = KTIER[name]

        def cell(src, m, fmt):
            v = r["acc"].get(src, {}).get(m, np.nan)
            return f"{v:{fmt}}" if np.isfinite(v) else "—"
        row = [name]
        for m, fmt in (("pointmaps_abs_rel", ".4f"), ("z_depth_abs_rel", ".4f"),
                       ("pose_ate_rmse", ".4f"), ("pose_auc_5", ".1f")):
            row += [cell("torch", m, fmt), cell("f16", m, fmt),
                    cell(kq, m, fmt)]
        row[-1] += f" ({kq})"
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Speed (ms, P50; speedup = torch fp32 CUDA / cpp)", "",
              "| Model | shape | torch fp32 CUDA | CUDA f16 | CUDA K tier | "
              "Vulkan f16 | Vulkan K tier | CPU f16 | CPU q8_0 | CUDA f16 "
              "speedup | CUDA K speedup | Vulkan f16 speedup | CUDA/Vulkan latency | CPU latency |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in fleet.items():
        kq = KTIER[name]
        t = r["torch"].get("cuda")

        def lat(b, q):
            v = r["lat"].get(b, {}).get(q)
            return f"{v:.1f}" if v is not None else "—"

        def sp(b, q):
            v = r["lat"].get(b, {}).get(q)
            return f"{t / v:.2f}x" if (v and t) else "—"

        lines.append(
            f"| {name} | {r['res'] or '—'} | {t:.1f} | {lat('CUDA', 'f16')} | "
            f"{lat('CUDA', kq)} | {lat('Vulkan', 'f16')} | "
            f"{lat('Vulkan', kq)} | {lat('CPU', 'f16')} | "
            f"{lat('CPU', 'q8_0')} | {sp('CUDA', 'f16')} | {sp('CUDA', kq)} | "
            f"{sp('Vulkan', 'f16')} | {r['date'] or '—'} | {r.get('cdate') or '—'} |")
    lines += ["", "Notes: each model ships f16 + q8_0 plus at most ONE "
              "measured K tier (q6_K for omega/pi3x/dust3r, q5_K for "
              "pi3/mapanything; FLEET_QUANT_CONFIRMATION.md). pi4 and vggt-1b "
              "ship no K tier, so their K-tier column carries the shipped q8_0. "
              "The f32 GGUF of every model was retired on 2026-11-28 (f16 is "
              "the accuracy tier).", "",
              "Retired or never-shipped tiers (GGUF removed local + HF, or never "
              "uploaded; the measured tables stay under results/<m>/ as the "
              "evidence and no chart plots them):", ""]
    for n, tiers in RETIRED.items():
        for q, why in tiers.items():
            lines.append(f"- {n} {q}: {why}")
    lines += ["", "Latency dates: a model whose CUDA/Vulkan latency column is "
              "dated later than the others (mapanything: 2026-11-28, "
              "re-measured when q5_K was added) ran in a heavier shared-load "
              "session than the 2026-11-27 fleet pass — read its speedups within "
              "the model, not against the other rows. Latency JSONs come from "
              "`benchmarks/bench_latency.py`; torch baselines from the "
              "per-model `bench_torch_*.py` harnesses on their own dates.",
              "",
              "![accuracy vs latency](accuracy_vs_latency.png)", "",
              "![speedup vs torch](speedup_vs_torch.png)", "",
              "![size vs accuracy](size_vs_accuracy.png)"]
    (out / "fleet_summary.md").write_text("\n".join(lines) + "\n")
    slim = {n: {"res": r["res"], "date": r["date"], "cpu_date": r.get("cdate"),
                "torch_cuda_ms": r["torch"].get("cuda"),
                "latency_ms": r["lat"], "gguf_gb": r["size"], "acc": r["acc"]}
            for n, r in fleet.items()}
    (out / "fleet_summary.json").write_text(json.dumps(slim, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(CPP / "benchmarks/charts/fleet"))
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fleet = collect()
    missing = [n for n, r in fleet.items()
               if not r["lat"] or not r["acc"].get("f16")]
    if missing:
        raise SystemExit(f"missing latency/accuracy inputs for: {missing}")
    if not args.no_plot:
        chart_accuracy_vs_latency(fleet, out)
        chart_speedup(fleet, out)
        chart_size_accuracy(fleet, out)
    write_tables(fleet, out)
    print("wrote", out, "for", len(fleet), "models")


if __name__ == "__main__":
    main()
