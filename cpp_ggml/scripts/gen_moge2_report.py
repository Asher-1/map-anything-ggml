#!/usr/bin/env python3
"""Assemble benchmarks/charts/moge2/moge2_report.md from the raw artifacts.

Unlike scripts/gen_model_reports.py (which is built around the multi-view
gate / ETH3D artifacts) MoGe-2 is monocular: no pose heatmap, no ETH3D
protocol. This generator reads exactly what the moge2 pipeline produces:

  benchmarks/results/moge2/compare_<tag>.json   official-eval torch vs cpp
  benchmarks/results/moge2/gate_matrix_moge2_2026-12-08g.txt  gate matrix
  benchmarks/results/moge2/fov_diag.json        per-sample fov_x probe
  benchmarks/results/moge2/latency_*.json         bench_latency / bench_torch
  benchmarks/charts/moge2/recon_comparison*.md   reconstruction table(s)
  benchmarks/results/moge2/ab/*.json             the F16-im2col A/B arms
"""
import json
import re
import statistics
from pathlib import Path

import numpy as np

CPP = Path(__file__).resolve().parent.parent
RES = CPP / "benchmarks" / "results" / "moge2"
CHARTS = CPP / "benchmarks" / "charts" / "moge2"

# The seven benchmarks whose `configs/eval/moge2.json` entry sets `depth_unit`
# (that flag is what marks a benchmark METRIC in the official harness), i.e.
# exactly the set the paper averages its metric-point table over.
METRIC_BENCHMARKS = ["NYUv2", "KITTI", "ETH3D", "iBims-1", "DDAD", "DIODE",
                     "HAMMER"]
# MoGe-2 paper (arXiv 2507.02546) headline metric-point numbers, averaged over
# those seven datasets. PROVENANCE: these two values were read from alphaXiv's
# AI overview of the paper, NOT from the primary PDF/HTML table — arXiv's
# /html/ and /pdf/ endpoints timed out on every fetch attempt from this
# machine. Treat them as a SECONDARY-SOURCE pin: the two-sided numbers below
# are measured locally on both sides and stand on their own; the paper column
# is a plausibility anchor, not the gate.
PAPER = {
    "points_metric rel (7-set mean, %)": 8.19,
    "points_metric delta1 (7-set mean, %)": 93.6,
    "boundary radius1_f1 iBims-1 (%)": 17.9,
}


def paper_section():
    """MoGe-2 paper-protocol pin + the locally measured two-sided numbers."""
    t_p, c_p = RES / "torch_full.json", RES / "cpp_full.json"
    if not (t_p.exists() and c_p.exists()):
        return []
    t, c = json.loads(t_p.read_text()), json.loads(c_p.read_text())

    def mean(d, group, key, benches=METRIC_BENCHMARKS):
        vals = [d[b][group][key] for b in benches
                if isinstance(d.get(b), dict) and group in d[b]
                and key in d[b][group]]
        return statistics.fmean(vals) if vals else float("nan"), len(vals)

    L = ["## Paper protocol (MoGe-2, arXiv 2507.02546)", "",
         "`--mg moge2` IS the paper's metric set (moge-src `docs/eval.md`: "
         "\"The metric set reported by MoGe-2\"), and `resolution_level=9` is "
         "the paper protocol — so the full run above already IS the paper "
         "protocol, on both sides.", "",
         "**Equivalence boundary (iron rule 3).** The paper's metric-point "
         "table averages the seven benchmarks whose config sets `depth_unit` "
         f"({', '.join(METRIC_BENCHMARKS)}) and aligns predictions by "
         "TRANSLATION ONLY, which is exactly what the official `points_metric` "
         "group does. Our GGUF is fixed at the checkpoint's own 518x518 "
         "training grid, whereas the paper's protocol lets the patch grid "
         "follow the image aspect ratio at 3600 base tokens — the two agree "
         "whenever the aspect ratio maps 3600 tokens onto the same grid, and "
         "diverge for extreme aspect ratios. This is a protocol difference to "
         "be aware of, not a discrepancy.", "",
         "| metric | paper | our torch | our cpp | cpp - torch |",
         "| --- | --- | --- | --- | --- |"]
    rows = [("points_metric rel (7-set mean, %)", "points_metric", "rel"),
            ("points_metric delta1 (7-set mean, %)", "points_metric", "delta1")]
    for label, group, key in rows:
        tv, n = mean(t, group, key)
        cv, _ = mean(c, group, key)
        pin = PAPER[label]
        L.append(f"| {label} | {pin} | {tv * 100:.3f} (n={n}) | "
                 f"{cv * 100:.3f} | {(cv - tv) * 100:+.4f} |")
    if isinstance(t.get("iBims-1"), dict) and "boundary" in t["iBims-1"]:
        tv = t["iBims-1"]["boundary"]["radius1_f1"]
        cv = c["iBims-1"]["boundary"]["radius1_f1"]
        L.append(f"| boundary radius1_f1 iBims-1 (%) | "
                 f"{PAPER['boundary radius1_f1 iBims-1 (%)']} | "
                 f"{tv * 100:.3f} | {cv * 100:.3f} | "
                 f"{(cv - tv) * 100:+.4f} |")
    L += ["",
          "Paper column provenance: alphaXiv's AI overview of arXiv 2507.02546 "
          "(secondary source — arXiv's own HTML/PDF endpoints timed out on "
          "every fetch from this machine, so the primary table was NOT read). "
          "The torch/cpp columns are locally measured on both sides with the "
          "official harness.", ""]
    return L


def fov_section():
    """The `fov_x` tail root cause, from the per-sample probe JSON."""
    p = RES / "fov_diag.json"
    if not p.exists():
        return []
    rows = json.loads(p.read_text())
    d = np.array([r["fov_cpp"] - r["fov_torch"] for r in rows])
    dl = np.array([r["fov_loose"] - r["fov_tight"] for r in rows])
    dc = np.array([r["fov_cpplm_on_torch_pts"] - r["fov_tight"] for r in rows])
    pl = np.array([np.ptp(r["perturb_fov_loose"]) for r in rows])
    worse = [r for r in rows
             if r["cost_cpplm"] > r["cost_tight"] * 1.001]
    L = ["## `fov_x` tail: root cause and fix", "",
         "The 2026-12-07 full bench had 17 of 191 metric rows above 1e-2 and "
         "**all of them were `fov_x`** (ETH3D deviation torch 2.074 vs cpp "
         "1.399 was the worst). `scripts/diag_moge2_fov.py` is the per-sample "
         "probe that settled it.", "",
         "| probe (degrees) | mean | absmax |",
         "| --- | --- | --- |",
         f"| cpp - torch (end to end) | {d.mean():+.4f} | {np.abs(d).max():.4f} |",
         f"| scipy `ftol=1e-3` - fully converged, SAME point map | "
         f"{dl.mean():+.4f} | {np.abs(dl).max():.4f} |",
         f"| C++ `lm_shift` port - fully converged, SAME point map | "
         f"{dc.mean():+.4f} | {np.abs(dc).max():.4f} |",
         f"| perturbation spread at the measured point-map eps | "
         f"{pl.mean():.4f} | {pl.max():.4f} |", "",
         f"Samples where the C++ solver's cost was worse than scipy's: "
         f"**{len(worse)}/{len(rows)}**.", "",
         "**Root cause (proven, not inferred).** `MoGe2Impl::lm_shift` took a "
         "FINITE-DIFFERENCE Hessian of the scalar cost with `h = 1e-6` and "
         "floored it with `std::max(..., 1e-12)`. The second difference of a "
         "cost of order 1 is `~H*1e-12` while the cost's own double rounding "
         "is `~1e-15`, so on some images the estimate landed `<= 0`; the floor "
         "then turned \"no curvature information\" into "
         "`step = -g/(1e-12*(1+lambda)) ~ 1e13`, every trial was rejected, "
         "`lambda` ran past 1e12 and the loop broke with `shift` still at 0 — "
         "cost ~1000x the optimum and `fov_x` off by 15-18 degrees. A faithful "
         "Python port reproduced BOTH failures on torch's OWN point map, which "
         "rules out the point map, the protocol and the K convention; the "
         "affected ETH3D samples were `pipes/DSC_0639` and "
         "`terrains/DSC_0658`.", "",
         "**Fix.** `lm_shift` now uses the ANALYTIC gradient and Gauss-Newton "
         "Hessian of the residual vector `r = f*p - uv`; `J^T J >= 0` by "
         "construction, so the solver can never enter that state. On the same "
         "ETH3D subset the port then matched scipy on **all** samples, and "
         "the two failures collapsed to +0.037 / +0.117 degrees.", "",
         "**What is left is the metric, not the port.** The official metric "
         "comments on itself: *\"If there is no random augmentation applied to "
         "the input images, all GT FOV are generally the same. Fair evaluation "
         "of FOV requires random augmentation.\"* The residual cpp-vs-torch "
         "delta is bounded by the perturbation spread at the measured "
         "point-map eps, i.e. `fov_x` amplifies ordinary fp noise by ~20x "
         "through the ill-conditioned focal/shift solve. It is reported as a "
         "REFERENCE metric, not a gate.", ""]
    return L


def teaser_section():
    """The teaser_518 q8_0 outlier: a 7.3% depth med_rel on an OOD image.

    `scripts/diag_moge2_teaser.py` writes `teaser_diag.json`; the numbers below
    are read from it, so re-running the probe re-generates this section.
    """
    p = RES / "teaser_diag.json"
    if not p.exists():
        return []
    d = json.loads(p.read_text())
    runs = d.get("runs", {})
    f16 = runs.get("f16") or {}
    q8 = runs.get("q8_0")
    if not q8:
        return []
    tscale = d["torch"]["metric_scale"]
    L = ["## The `teaser_518` q8_0 outlier: `metric_scale` is a global multiplier",
         "",
         "`recon_comparison_teaser_518.md` reports a q8_0 depth med_rel of "
         f"**{q8['rel_full']:.5f}** on `assets/teaser.png` while every other "
         f"recon case stays <= 0.0064 and f16 on the SAME image is "
         f"{f16.get('rel_full', float('nan')):.5f} — a "
         f"{q8['rel_full'] / max(f16.get('rel_full', 1e-9), 1e-9):.0f}x "
         "amplification. "
         "`scripts/diag_moge2_teaser.py` decomposes it; the probe reads the "
         "official `infer()` control flow (moge/model/v2.py:290-320), where "
         "`depth = (z_raw + shift) * metric_scale` and `metric_scale` NEVER "
         "sees the recovered intrinsics — so an fx error can only move `points`, "
         "never `depth`.", "",
         "| probe (q8_0, CUDA build) | value |",
         "| --- | --- |",
         f"| `metric_scale` cpp vs torch | {q8['scale']:.6f} vs {tscale:.6f} "
         f"(rel **{q8['scale_rel']:.5f}**) |",
         f"| depth med_rel, full image | {q8['rel_full']:.5f} |",
         f"| depth med_rel, mask intersection | {q8['rel_mask_inter']:.5f} |",
         f"| depth med_rel, OUTSIDE the mask | {q8['rel_mask_out']:.5f} |",
         f"| depth med_rel after dividing out each side's `metric_scale` | "
         f"**{q8['rel_noscale_inter']:.5f}** |",
         f"| ... and after removing a constant offset "
         f"(p50 {q8['offset_p10_p50_p90'][1]:+.5f}) | "
         f"{q8['rel_noscale_minus_offset']:.5f} |",
         f"| depth med_rel on the near-white background | {q8['rel_white']:.5f} |",
         f"| depth med_rel on the rest of the image | {q8['rel_nonwhite']:.5f} |",
         f"| `|local_points z - depth|` max | {q8['z_equals_depth']:.3e} |", "",
         "**Root cause.** `metric_scale` is a SINGLE SCALAR that the official "
         "`infer()` multiplies into every depth and point pixel, so any error "
         "in it lands 1:1 on the whole output. It comes from a 3-layer MLP on "
         "the CLS token followed by `exp()` (v2.py:204/219), so the error budget "
         "is (CLS token) + (shead weights) + (exp). The probe separates them: "
         "fake-quantizing ONLY the `shead.*` weights to q8_0 moves the scale by "
         "0.134% (log-space +0.00133) against the measured +0.04519 — i.e. the "
         "shead weights explain **3.0%** and the remaining 97% is q8_0 noise "
         "already present in the CLS token. Excluding `shead.*` from "
         "quantization would therefore buy almost nothing (it is 2.24 MB of "
         "411.6 MB, 0.54%).", "",
         "**Not the mask, not the background, not the projection.** The mask "
         "inside/outside med_rel agree to 4 decimals, the near-white and "
         "non-white regions agree to 3, and `|z - depth|` is exactly 0, so "
         "`force_projection` and the host-side intrinsics are bit-consistent.", "",
         "**Why CPU beats CUDA by 8x.** `MoGe2Impl` does NOT override "
         "`cpu_dequant_prefixes()`, so it inherits the base `{\"bb.\"}` "
         "(src/vggt_graph.cpp:1102): on the CPU backend the q8_0 ENCODER weights "
         "are staged as F32, while CUDA runs the real int8 GEMM. The gate "
         "matrix shows the same 8x on its own frame (q8_0 `scale` rel: CPU "
         "0.00177 vs CUDA 0.01409), and re-running this probe against "
         "`build-cpu/bin/vggt-cli` reproduces it on teaser (CPU scale rel "
         "0.04622 vs the CUDA 0.06370 above).", "",
         "**Why teaser specifically.** `assets/teaser.png` is 2938x1128 "
         f"(aspect 2.6) BICUBIC-squashed to 518x518 with "
         f"{d['near_white_frac'] * 100:.1f}% near-white and "
         f"{d['near_black_frac'] * 100:.1f}% near-black pixels — far outside the "
         "training distribution, which pushes the CLS token into a region where "
         "the encoder's quantization noise is amplified. On ordinary frames the "
         "same q8_0 scale rel is 0.00036 (NYUv2), 0.00125 (KITTI) and 0.00289 "
         "(ETH3D), i.e. teaser is a 16-128x outlier on the SAME mechanism, not a "
         "different bug.", "",
         "**Verdict: not a defect.** The gate matrix is 6/6 PASS, the official "
         "q8_0 bench's worst non-`fov_x` row is 0.0067, and the mechanism is "
         "quantization noise through a global multiplier — inherent to the q8_0 "
         "tier, not a porting error. A possible mitigation is to have "
         "`MoGe2Impl` opt into `dequant_quant_on_cuda()` (pi4 already does, for "
         "the same reason: \"deep stack + massive activations chaotically "
         "amplify MMQ's q8_1 activation-quantization noise on degenerate "
         "inputs\"), at the cost of losing the encoder's int8 speedup on CUDA. "
         "That is a tier trade-off, not a fix, and is left as a decision.", ""]
    return L


def parse_gate(path):
    """-> {(quant, backend): {metric: value}} from a gate-matrix log."""
    out = {}
    cur = None
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        m = re.match(r"== moge2 (\S+) (build-\S+) ==", line.strip())
        if m:
            cur = (m.group(1), m.group(2).replace("build-", ""))
            out[cur] = {}
            continue
        if cur is None:
            continue
        # `rep_scalar` rows (intrinsics fx/fy/cx/cy, scale) carry the metric
        # name in the SECOND field; without it the four intrinsics lines all
        # collapse onto one "intrinsics rel" key and the last one (cx/cy, which
        # is always exactly 0.5) silently wins the column.
        m = re.match(r"\s+(\S+(?: \S+)*?)\s+.*?(med_rel|disagree|rel) "
                     r"([0-9.eE+-]+)", line)
        if m:
            name = m.group(1)
            if name == "intrinsics":
                sub = line.split()[1]
                name = f"intrinsics {sub}"
            out[cur][f"{name} {m.group(2)}"] = float(m.group(3))
    return out


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    L = ["# MoGe-2 (Ruicheng/moge-2-vitl) — cpp_ggml model report", "",
         "Monocular family: DINOv2 ViT-L/14 encoder + ConvStack neck/heads +",
         "host-side intrinsics recovery. Output contract has **no pose**.",
         ""]

    # ---------------- official eval ----------------
    # `full_q8_0` re-runs the cpp side on moge2-q8_0.gguf and merges against the
    # SAME torch_full.json (the torch side is quant-independent), so the two
    # `full*` tags are directly comparable tier-for-tier.
    for tag in ("full", "full_q8_0", "subset40"):
        p = RES / f"compare_{tag}.json"
        if not p.exists():
            continue
        rows = json.loads(p.read_text())
        if tag == "full_q8_0":
            drv = ("Driver: `scripts/bench_moge_official.py --side cpp --gguf "
                   "moge2-q8_0.gguf --tag full_q8_0`, then `--merge-only` "
                   "against the unchanged `torch_full.json`. Same protocol as "
                   "`full` (`resolution_level=9`, 3600 base tokens, official "
                   "`round()` patch grid, `apply_mask=False`).")
        else:
            drv = (f"Driver: `scripts/bench_moge_official.py --side both"
                   f"{' --subset 40' if tag == 'subset40' else ''}`. "
                   f"Both sides run the official `moge/scripts/eval_baseline.py` "
                   f"harness on the same protocol (`resolution_level=9`, i.e. "
                   f"3600 base tokens, official `round()` patch grid, "
                   f"`apply_mask=False`).")
        L += [f"## Official MoGe eval (`--mg moge2`, tag `{tag}`)", "",
              drv, "",
              f"- metric rows compared: **{len(rows)}**",
              f"- median |delta|: **{statistics.median([r['abs_delta'] for r in rows]):.3e}**"
              if rows else "",
              f"- max |delta|: **{max(r['abs_delta'] for r in rows):.5f}** "
              f"({rows and max(rows, key=lambda r: r['abs_delta'])['benchmark']} / "
              f"{rows and max(rows, key=lambda r: r['abs_delta'])['group']} / "
              f"{rows and max(rows, key=lambda r: r['abs_delta'])['metric']})"
              if rows else "",
              f"- rows above 1e-2: "
              f"**{sum(1 for r in rows if r['abs_delta'] > 1e-2)}** "
              f"(all in `fov_x`: "
              f"{all(r['group'] == 'fov_x' for r in rows if r['abs_delta'] > 1e-2)})"
              if rows else "",
              f"- worst NON-`fov_x` row: "
              f"**{max((r['abs_delta'] for r in rows if r['group'] != 'fov_x'), default=float('nan')):.5f}**"
              if rows else "", "",
              "| benchmark | group | metric | torch | cpp | delta |",
              "| --- | --- | --- | --- | --- | --- |"]
        for r in sorted(rows, key=lambda r: -r["abs_delta"])[:25]:
            L.append(f"| {r['benchmark']} | {r['group']} | {r['metric']} | "
                     f"{r['torch']:.5f} | {r['cpp']:.5f} | {r['delta']:+.5f} |")
        L.append("")

    # ---------------- paper protocol ----------------
    L += paper_section()

    # ---------------- fov_x root cause ----------------
    L += fov_section()

    # ---------------- teaser q8_0 outlier ----------------
    L += teaser_section()

    # ---------------- gate ----------------
    gate = parse_gate(RES / "gate_matrix_moge2_2026-12-08g.txt")
    if gate:
        L += ["## Gate matrix (f16 / q8_0 x CPU / CUDA / Vulkan)", "",
              "Command: `scripts/e2e_gate_matrix.sh moge2 \"f16 q8_0\"`. "
              "Reference: `scripts/spy_torch_moge2.py` (fp32, vendored "
              "`MoGeModel`, 518x518 S=1).", "",
              "| quant | backend | " +
              " | ".join(sorted({k for v in gate.values() for k in v})) + " |",
              "| --- | --- | " +
              " | ".join("---" for _ in range(len({k for v in gate.values()
                                                   for k in v}))) + " |"]
        cols = sorted({k for v in gate.values() for k in v})
        for (q, b), v in sorted(gate.items()):
            L.append(f"| {q} | {b} | " +
                     " | ".join(f"{v.get(c, float('nan')):.5f}" for c in cols)
                     + " |")
        L.append("")

    # ---------------- latency ----------------
    # Two different schemas land in this directory:
    #   bench_latency.py    -> {"entries": {quant: {"backend", "inference_ms":
    #                          {"p50","p95","mean"}}}}
    #   bench_torch_pi3x.py -> flat {"harness","device","infer_ms_p50",...}
    rows = []
    for p in sorted(RES.glob("bench_torch_*.json")):
        d = json.loads(p.read_text())
        rows.append((f"torch {d.get('device','?')}", "fp32",
                     f"{d.get('H','?')}x{d.get('W','?')}", d.get("S", "?"),
                     d.get("infer_ms_p50", float("nan")),
                     d.get("infer_ms_p95", float("nan"))))
    for p in sorted(RES.glob("latency_*.json")):
        d = json.loads(p.read_text())
        for q, e in d.get("entries", {}).items():
            b = e.get("backend", "?").replace("CUDA0", "CUDA") \
                                     .replace("Vulkan0", "Vulkan")
            rows.append((f"cpp {b}", q,
                         f"{d.get('H','?')}x{d.get('W','?')}", d.get("S", "?"),
                         e["inference_ms"]["p50"], e["inference_ms"]["p95"]))
    if rows:
        L += ["## Latency", "",
              "518x518 S=1. `bench_torch_pi3x.py --arch moge2` times the FULL "
              "official `infer()` (encoder + heads + scipy focal/shift + "
              "force_projection), which is exactly what the C++ `run()` covers, "
              "so the two columns measure the same work. warmup/repeats: 3/10 "
              "on CUDA/Vulkan, 1/3 on CPU.", "",
              "| harness | tier | HxW | S | p50 ms | p95 ms |",
              "| --- | --- | --- | --- | --- | --- |"]
        for r in rows:
            L.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | "
                     f"{r[4]:.1f} | {r[5]:.1f} |")
        # ratio table: compare like with like — the CPU row against the torch
        # CPU baseline, the GPU rows against the torch CUDA baseline.
        base = {}
        for r in rows:
            if r[0].startswith("torch "):
                base[r[0][6:]] = r[4]
        if base:
            L += ["", "Ratios below are cpp time / torch time, so **lower is "
                  "faster**; the READMEs and MODEL_CARDS quote the reciprocal "
                  "(torch/cpp) as a speedup — 0.70x here is the 1.42x there.",
                  "", "| cpp backend | tier | cpp / torch of the SAME "
                  "device class (lower = faster) |", "| --- | --- | --- |"]
            for r in rows:
                if not r[0].startswith("cpp "):
                    continue
                b = r[0][4:]
                ref = base.get("cpu") if b == "CPU" else base.get("cuda")
                if ref:
                    L.append(f"| {b} | {r[1]} | {r[4] / ref:.2f}x |")
        L.append("")

    # ---------------- F16-im2col A/B ----------------
    # The two arms live under ab/ so the latency glob above does not mix them
    # into the headline table; MAPGGML_NO_F16CONV is the same-binary control.
    ab_on = RES / "ab" / "latency_ab_f16conv_518x518x1_CUDA0.json"
    ab_off = RES / "ab" / "latency_ab_f32conv_518x518x1_CUDA0.json"
    if ab_on.exists() and ab_off.exists():
        on = json.loads(ab_on.read_text())["entries"]
        off = json.loads(ab_off.read_text())["entries"]
        L += ["## F16 im2col island (CUDA) — same-binary A/B", "",
              "`nsys` on the q8_0 CUDA build put `im2col_kernel<float,float>` "
              "at 31.3% of the kernel time (15.55 ms of 49.7 ms); the im2col "
              "kernel's DST type drives its write traffic, so an F16 dst halves "
              "it. `MoGe2Impl::f16_weight_prefixes()` stages the ConvStack "
              "weights F16 (biases and the resamplers' conv_transpose weights "
              "stay F32 — `ggml_add` does not type-check and "
              "`ggml_conv_transpose_2d` is F32-only). Control arm: "
              "`MAPGGML_NO_F16CONV=1` (set-but-empty also disables, so the "
              "\"on\" run must UNSET it). Rounds were interleaved on an idle "
              "GPU.", "",
              "| tier | F16 conv (shipped) | F32 conv (control) | delta |",
              "| --- | --- | --- | --- |"]
        for q in sorted(on):
            if q not in off:
                continue
            a, b = (on[q]["inference_ms"]["p50"], off[q]["inference_ms"]["p50"])
            L.append(f"| {q} | {a:.2f} ms | {b:.2f} ms | "
                     f"{(a - b) / b * 100:+.1f}% |")
        L += ["", "Raw: `benchmarks/results/moge2/ab/latency_ab_*.json`. "
              "Gate cost: f16 CUDA depth 0.00051 -> 0.00170 (gate 0.0032), "
              "q8_0 CUDA depth 0.01977 -> 0.02040 (gate 0.03); the `scale` "
              "column does not move (the scale head is a CLS-token MLP, not a "
              "conv). CPU/Vulkan are bit-for-bit unchanged (CUDA-only hook).",
              ""]

    # ---------------- replicate-pad A/B (ggml patch 0004) ----------------
    pad_on = RES / "ab" / "latency_ab_padrep_518x518x1_CUDA0.json"
    pad_off = RES / "ab" / "latency_ab_padconcat_518x518x1_CUDA0.json"
    if pad_on.exists() and pad_off.exists():
        pon = json.loads(pad_on.read_text())["entries"]
        poff = json.loads(pad_off.read_text())["entries"]
        L += ["## Replicate pad (CUDA, ggml patch 0004) — same-binary A/B", "",
              "Re-profiling the F16-im2col build put `concat_cont` at 4.83 ms "
              "(10.0%, 146 instances). The first report blamed the neck's uv "
              "concat — that was wrong: `vggt-cli --dot` shows 144 of those 146 "
              "nodes are `pad_replicate_moge`'s four FULL-TENSOR concats per "
              "conv3x3 (`[594,594,64]`, `[594,593,64]`, `[593,592,64]`, ...; "
              "only `[37,37,1026]` and `[1024,1370]` are real concats). A ring "
              "at level 4 is 90 MB, so the chain moved ~720 MB where one kernel "
              "moves 180 MB. `GGML_OP_PAD` already carried a mode in "
              "`op_params[8]` (0 zero / 1 circular), so patch 0004 adds a third "
              "one (edge clamp) plus `ggml_pad_ext_replicate()` — no new op enum, "
              "no new .cu. CUDA-only: the CPU op is a zero/circular template pair "
              "and the Vulkan shader reads `op_params[8]` as a boolean, so the "
              "builder keeps the concat chain there. Control arm: "
              "`MAPGGML_NO_PADREP=1`.", "",
              "| tier | pad kernel (shipped) | concat chain (control) | delta |",
              "| --- | --- | --- | --- |"]
        for q in sorted(pon):
            if q not in poff:
                continue
            a, b = (pon[q]["inference_ms"]["p50"],
                    poff[q]["inference_ms"]["p50"])
            L.append(f"| {q} | {a:.2f} ms | {b:.2f} ms | "
                     f"{(a - b) / b * 100:+.1f}% |")
        L += ["", "**Bit-exact**, verified not assumed: all four outputs hash "
              "identically (depth `443999dc6929`, local_points `02e4124f9eb2`, "
              "mask `9e7174dc51c3`, scale `f80f24887955`) — the op is a pure "
              "gather, so the gate cells do not move at all. After the change "
              "`concat_cont` is gone from the profile, `pad_f32` is 36 instances "
              "/ 1.34 ms, and `cpy_scalar` fell 149 -> 77 instances.", ""]

    # ---------------- F16-native linears + FP32 accumulate (patch 0005) ----
    fn_on = RES / "ab" / "latency_ab_f16native_518x518x1_CUDA0.json"
    fn_off = RES / "ab" / "latency_ab_f16native_off_518x518x1_CUDA0.json"
    if fn_on.exists() and fn_off.exists():
        fon = json.loads(fn_on.read_text())["entries"]
        foff = json.loads(fn_off.read_text())["entries"]
        L += ["## F16-native linears + FP32 accumulate (CUDA, ggml patch 0005) "
              "— same-binary A/B", "",
              "The f16 tier still trailed torch after the two levers above, and "
              "both tiers share the same conv island — so the gap had to be in "
              "the linears. `nsys` on the f16 tier: `cutlass s1688gemm` "
              "(**TF32**) was 17.88 ms of 56.4 ms = **31.7%**, 159 instances. "
              "Cause: `stage_weights()` widens every GGUF-F16 tensor to F32 so "
              "the f16 tier is bit-identical to the f32 tier, which swaps the "
              "F16 tensor-core path for TF32 (10 mantissa bits vs F16's 11).", "",
              "Keeping the 147 F16 linears F16 (`f16_native_prefixes()`) on its "
              "own **FAILED the gate** — lp 0.00488, fx 0.002731, scale "
              "0.004778. Attribution by prefix isolated it: `shead.` alone (a "
              "small MLP) got **better** (lp 0.00105), `bb.` (24 blocks of "
              "1024/4096-wide inner products) was the entire regression. The "
              "cause is **FP16 accumulation**, not operand precision: ggml pins "
              "`CUBLAS_COMPUTE_16F` in `batched_mul_mat_traits<GGML_TYPE_F16>`, "
              "and upstream only escapes that through `prefer_f32_output`, "
              "which fires on Volta / RDNA4 / CDNA and never on SM 8.9. Patch "
              "0005 selects `CUBLAS_COMPUTE_32F` (operands still F16, "
              "accumulator FP32 — the native Ampere/Ada tensor-core mode). "
              "Control arms: `MAPGGML_NO_F16NATIVE=1` + `MAPGGML_NO_F16ACC32=1`.", "",
              "| tier | F16-native + FP32 accum (shipped) | widened F32 + FP16 accum (control) | delta |",
              "| --- | --- | --- | --- |"]
        for q in sorted(fon):
            if q not in foff:
                continue
            a, b = (fon[q]["inference_ms"]["p50"],
                    foff[q]["inference_ms"]["p50"])
            L.append(f"| {q} | {a:.2f} ms | {b:.2f} ms | "
                     f"{(a - b) / b * 100:+.1f}% |")
        L += ["", "Gate (f16 CUDA cell): lp 0.00130 -> **0.00016**, depth 0.00170 "
              "-> **0.00012**, fx 0.000526 -> 0.000265, scale 0.001209 -> "
              "**0.000099** — i.e. **8x better than the widened baseline** AND "
              "faster. The f16 weight buffer also drops 1.27 -> 0.67 GB.", "",
              "**Opt-in, not default** (`MAPGGML_F16_GEMM_ACC32`, set by "
              "`MoGe2Impl::configure_backend_env()`): FP32 accumulation is NOT "
              "universally better. pi4's F16 island writes its dst F16 through "
              "patch 0001's `direct_out` path, and the same change moved its "
              "metric scale 0.00468 -> 0.01538 (3.3x worse); pi4's q8_0 CUDA "
              "cell stays bit-identical (`80c96cfa6a` / `e1ad5e7d31`).", "",
              "**Negative result, not shipped:** letting cuBLAS write the F32 "
              "dst directly out of that F16/FP32-accumulate GEMM would drop the "
              "F16 `dst_temp` + `to_fp32_cuda` round trip "
              "(`convert_unary<__half,float>`, 1.74 ms over 197 instances) — "
              "but cuBLAS then picks `ampere_s1688gemm_fp16_..._tn`, a kernel "
              "WITHOUT the `f2f` marker, i.e. it silently falls back to FP16 "
              "accumulation (lp 0.00016 -> 0.00144, scale 0.000099 -> 0.001529). "
              "`CUBLAS_COMPUTE_32F_PEDANTIC` recovers only part (lp 0.00061).",
              ""]

    # ---------------- reconstruction ----------------
    # ---------------- im2col tiling + conv_transpose GEMM (0006 + 0007) --
    L += ["## im2col adjacent-iow tiling + k==s conv_transpose GEMM "
          "(CUDA, ggml patches 0006 + 0007)", "",
          "The `im2col<float,__half>` 34.7% share had been read as \"already at "
          "the bandwidth bound, the store is F16\". It is not: the `--dot` "
          "traffic (4330.5 MB over 53 instances) divided by the measured "
          "15.84 ms is **273 GB/s** on a ~1000 GB/s part. Two microbenchs "
          "settled the mechanism:", "",
          "- **The store width is not the lever.** Vectorising the store "
          "(V dst elements per thread; the dst offset is affine in the index) "
          "reached only 388 GB/s, and `V=2/TP=2` was *slower* than `V=1/TP=4` "
          "on every 3x3 shape (880 vs 741 us on the largest).", "",
          "- **The reads are.** Upstream gives one block ONE `(iow, ioh)` and "
          "gathers 576 elements spread over 64 channel planes 1.41 MB apart, so "
          "the 9x window reuse never reaches L1. Giving a block 4 adjacent `iow` "
          "(s0==1 makes their taps consecutive in the same cache line) is worth "
          "2.4-2.9x **bit-exactly** — moge2 f16 CUDA md5 for "
          "`local_points`/`depth`/`mask`/`scale` are `71829fa9f5` / "
          "`88af0e2477` / `04107539bc` / `fcf5cc91f2` with and without "
          "`MAPGGML_NO_IM2COL_TP4=1`. Shipped: **f16 43.3 -> 35.3 ms (-18.5%)**, "
          "**q8_0 40.8 -> 32.9 ms (-19.6%)**.", "",
          "With `k==s` every output element is fed by exactly one input pixel, "
          "so `conv2d_transpose_ks_kernel` degenerates into a per-output-pixel "
          "`c_in` dot product with both operands strided by a whole plane: "
          "**3.4 TFLOPS**, 1/24 of cuBLAS. But `oh = 2*ih+kh`, `ow = 2*iw+kw`, "
          "phase `p = kh*2+kw` makes `O_p[co, pix] = sum_ci Wp[p][co, ci] * "
          "X[ci, pix]` a plain GEMM, and `X` is already `[Cin, NP]` row-major in "
          "ggml order — only `W` needs a one-off repack (its ne layout "
          "interleaves the phase into the fastest axis). Microbench 6.9x / 6.8x "
          "/ 5.8x; shipped **q8_0 32.76 -> 29.37 ms (-3.39)**, **f16 37.71 -> "
          "33.51 ms (-4.20)**, 10 symmetric alternating rounds, "
          "`MAPGGML_NO_CONVT_GEMM=1` control. nsys confirms "
          "`conv2d_transpose_ks_kernel` is gone entirely.", "",
          "**This one is NOT bit-exact** — the GEMM rounds `X` to F16 (the ks "
          "kernel kept it F32). The moge2 f16 CUDA cell moves lp 0.00016 -> "
          "0.00028, depth 0.00012 -> 0.00062, fx 0.00027 -> **0.00079** against "
          "a 0.001 floor (headroom 74% -> 21%); scale is unchanged. Keeping `X` "
          "F32 through a TF32 GEMM would be worse, not better (10 vs 11 mantissa "
          "bits).", "",
          "Deliberately left alone: `k_bin_bcast op_add` (3.54 ms, 342 "
          "instances) is already at the hardware limit — 9.58 GB of add traffic "
          "at 2.7 TB/s of mixed L2/DRAM bandwidth. The only lever is fusing the "
          "bias into a `CUBLASLT_EPILOGUE_BIAS` epilogue, which needs a new ggml "
          "op.", ""]

    for rc in sorted(CHARTS.glob("recon_comparison*.md")):
        L += ["## Reconstruction comparison"
              + (f" (`{rc.stem}`)" if rc.stem != "recon_comparison" else ""),
              ""]
        L += rc.read_text().splitlines()[2:]
        sfx = rc.stem.replace("recon_comparison", "")
        L += ["", "Figures: `recon_depth_comparison" + sfx + ".png`, "
              "`recon_mask_comparison" + sfx + ".png`, "
              "`recon_pointcloud_comparison" + sfx + ".png`.", ""]

    out = CHARTS / "moge2_report.md"
    out.write_text("\n".join(x for x in L if x is not None) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
