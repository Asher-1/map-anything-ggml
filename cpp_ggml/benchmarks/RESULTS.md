# cpp_ggml Benchmark Results

> Updated: 2026-09-19 · full re-measure after the uv-bug fix, official-protocol
> reproduction, and the four-step speed optimization · RTX 4090

## 1. End-to-end accuracy (vs official PyTorch f32, random frames 512x512x2; gate: pose<0.005, depth_med<0.005 — tightened 2026-09-19 from 0.05/0.08)

> After the DPT position-encoding fix (see §4.4) depth parity dropped from
> ~4% to 0.1-0.4% and the quantization ladder is clearly visible. The table
> below is the FINAL binary (convT k==s fast path + single-graph merge); the
> convT fast path's different summation order moved f16 depth parity from
> 0.04% to 0.11% (still far below the gate).

| quant | pose max_abs | depth median_rel | gate |
|-------|--------------|------------------|------|
| f16   | 0.0010 | **0.11%** | PASS |
| q8_0  | 0.0022 | 0.33% | PASS |
| q5_K  | 0.0177 | 0.37% | PASS |

All three backends PASS with f16: CUDA 0.0010/0.11%, CPU 0.0007/0.20%,
Vulkan 0.0018/0.29% (pose max_abs / depth median_rel).

## 2. vs the PyTorch-CUDA baseline (torch 2.6.0+cu124, same GPU, same input)

### 2.1 Speed optimization history (2026-09-18/19, four steps)

| Stage | CUDA f16 inference P50 | Delta |
|------|-------------------|------|
| Baseline (3 graphs + per-call F16 weight cast) | 255.7 ms | — |
| (1) Native F16-weight mul_mat on GPU (removes ~350 per-call casts) | 202.8 ms | -21% |
| (2) aggregator+heads merged into one graph (removes 68 MB D2H->H2D bridge + sync) | 176 ms | -13% |
| (3) F16 activation path (tensor core) | measured SLOWER (189 ms), reverted | — |
| (4) convT k==s fast kernel + 1x1 conv→GEMM (§4.5) | 141 ms | -35 ms |
| (5) CUDA graph replay actually engaged + 3-graph→1-graph merge + static inputs uploaded once | **~90 ms** | see §4.5 |

> (3) negative result: the per-call activation cast cost exceeds the matmul
> gain (this shape family misses ggml's f16xf16 tensor-core fast path).
> Recorded in code comments.

### 2.2 Current comparison (2026-09-19, after CUDA graph replay + single-graph merge, same-session steady state)

| Item | PyTorch-CUDA | ggml CUDA | ggml Vulkan | ggml CPU |
|----|--------------|-----------|-------------|----------|
| Pure inference P50 (f16) | **80.7 ms** | 93.0 ms | 128.8 ms | 17.8 s |
| Pure inference P50 (best quant) | — | **87.0 ms** (q8_0, **1.08x**) | 128.8 ms (f16) | **12.3 s** (q8_0) |
| Peak VRAM | 13.9-22.4 GB | ~3 GB | ~3 GB | — |

- **VRAM: ggml is ~4.6x better**; CUDA f16 speed gap is **1.15x**, q8_0 only
  **1.08x** (quantized weights read less bandwidth, so they run faster than f16).
- Measurement protocol: same session, idle system, `--warmup 10~20
  --repeats 5~30` in-process steady state (GPU boost clocks swing +-10%; the
  76 ms short-run value and the old 65 ms torch baseline are both boost-clock
  artifacts and must not be used as the protocol); see
  `charts/vggt-omega/e2e_latency_bar.png` (log scale).
- **CUDA f32 (132 ms) positioning**: nsys shows its GEMMs already run on TF32
  tensor cores (cutlass s1688tensorop, ~67 ms); the rest is the same
  elementwise/FA overhead as f16. f32 is the accuracy reference format, not a
  performance target — use f16/q8_0/q5_K for speed.
- **Vulkan f16 (129 ms) gap root cause**: the ggml Vulkan backend has **no
  CUDA-graph-equivalent replay mechanism** (per-node dispatch + barrier
  submission overhead persists, ~36 ms — same magnitude as pre-fix CUDA);
  this closes naturally if upstream ggml-vulkan adds graph replay.
- **Official demo output-surface parity**: `scripts/compare_official_demo.py`
  (official run_model keys vs the cpp trio, including extrinsic/intrinsic/
  world_points derived with the official formulas) — all 6 tensors
  float-equal on real photos (median 0.3-0.9%, caused by the +-1/255
  stbir-vs-PIL preprocessing difference; 0.1% through the same-frame --bin
  path).
- Remaining optimization paths (TODO P2): LayerNorm affine/bias fused kernels
  (~1800 elementwise kernels, est. -8~12 ms), implicit-GEMM im2col, more views.
- Reproduce: `PYTHONPATH=. python3 benchmarks/bench_pytorch_baseline.py ...`
  (python = a CUDA-torch env, e.g. `~/anaconda3/envs/python3.13/bin/python`;
  the 2026-11-27 re-measure ran torch 2.7.1+cu126, see §9)

## 3. ETH3D official-protocol evaluation (dual-runtime, one metric implementation)

Data: official `facebook/map-anything-benchmarking` ETH3D test split
(13 scenes); window = top-covisibility 2 views per scene; resolution =
official `512_1_52_ar` (512x336); metrics = official
`mapanything.utils.metrics` + extension columns in this script; **official
scale protocol** (pred/gt each normalized by their own avg_dis) + view0-frame
pose comparison.

> Full re-measure after the 2026-09-19 uv-bug fix: depth and cloud families
> agree across runtimes (the previous ~4% systematic cpp depth bias was the
> DPT position-encoding bug, see §4.4).

| Metric family | PyTorch-CUDA (official model) | C++ CLI (f16) | Dual-runtime rel diff |
|--------|------------------------|----------------|-----------|
| Depth AbsRel | 0.0112 | 0.0111 | ~0% |
| Depth d1 | 0.988 | 0.988 | ~0% |
| Pose rot_err (deg) | 0.556 | 0.621 | +11% |
| Camera center err | 0.0156 | 0.0171 | +9% |
| ATE | 0.011 | 0.011 | ~0% |
| Point cloud Chamfer/F-score | 0.067/0.921 | 0.068/0.848 | close (same GT-border divergence source) |

(Full 13-window matrix in eval_eth3d_matrix.md.)

### 3.1 Official-protocol reproduction (130 sets, official sampling + official metric set)

**The pathological values in the first §3 revision (rot_err ~45°, ATE ~0.86)
were root-caused and fixed** — two stacked causes: (1) the homemade
top-covisibility window differs from the official random-walk covisibility
sampling (far-baseline pairs); (2) pose_enc semantics were used inverted (the
official `encoding_to_camera` → extrinsics is w2c and must be inverted to
c2w; the homemade script treated it as c2w directly). After switching to the
**official path** (official `ETH3DWAI` dataset + `ResizedDataset` ("130 @",
seed 777, covisibility_thres 0.025) + official `VGGTOmegaWrapper` + official
`get_all_info_for_metric_computation` metric functions), torch and cpp all
align with the official reproduction values (scripts/bench_official_eth3d.py):

| Official metric (130 sets) | PyTorch f32 | C++ f16 | C++ q8_0 | C++ q5_K | Official ref* |
|---------------------|-------------|---------|----------|----------|----------|
| metric_scale AbsRel down | 0.762 | 0.762 | 0.762 | 0.760 | — |
| pointmaps AbsRel down | 0.0302 | 0.0302 | 0.0305 | 0.0328 | 0.0263 |
| pointmaps inlier@1.03 up | 0.888 | 0.885 | 0.882 | 0.852 | — |
| z_depth AbsRel down | 0.0208 | 0.0209 | 0.0210 | 0.0221 | 0.0204 |
| z_depth inlier@1.03 up | 0.854 | 0.838 | 0.828 | 0.791 | — |
| ray_dirs err (deg) down | 0.814 | 0.820 | 0.825 | 0.858 | — |
| pose ATE RMSE down | 0.00655 | 0.00662 | 0.00648 | 0.00712 | 0.00999 |
| pose AUC@5 up (x100) | 79.23 | 79.08 | 77.08 | 71.69 | 79.53 |
| rot_err (deg), extension | 0.556 | 0.621 | 0.73 | 0.88 | — |
| center_err, extension | 0.016 | 0.017 | 0.019 | 0.021 | — |
| rot AUC@30 up (x100), extension | 95.69 | 95.67 | 95.5 | 94.9 | — |

\* Official reproduction.md (MapAnything ETH3D protocol, retrained ckpt).
Torch vs cpp differences are all within float noise / quantization ladder;
both reproduce the official values.

## 4. Root-cause records (fixed bugs, in discovery order)

### 4.1 S>=2 cross-frame misalignment

The backbone output patch-slice view was read via
`ggml_backend_tensor_get` (linear memcpy): frame >= 1 was misaligned by 5
tokens for S>=2. Fix: materialize with `ggml_cont`. f16 pose parity 0.0141 →
0.0001. Lesson: **any host read of a strided view must be materialized
first**.

### 4.2 CUDA non-contiguous unary/concat + K-quant cpy

CUDA unary/concat kernels require contiguous inputs (camera-head tq/fov
views need ggml_cont); CUDA cpy does not support K-quant→f32 casts, so the
lin() cast path must only apply to F16 weights — K-quant weights go through
mul_mat's native vec_dot path.

### 4.3 S>=3 concat crash

The cam/reg token first/other slices must concatenate along the frame axis
(dim=2); dim=1 only worked by coincidence at S=2.

### 4.4 DPT position-encoding implementation errors (2026-09-19, depth AbsRel 0.0496 → 0.0112)

Triggered by the user's observation "C++ error is clearly larger".
Attribution path: erosion scan + low-pass discrimination (not border noise,
not high-frequency misalignment), f32==f16 (not quantization), token-perturbation
probe (not trunk-feature conduction), cross-feed test (cpp tokens into the
torch head → output ≈ torch depth; the gap is inside the cpp dense head),
then per-stage dumps. **Three implementation errors** in
`build_dpt_uv_embed` vs torch `create_uv_grid`/`position_grid_to_embed`:
(1) `sin_x+sin_y` summed instead of `[sin_x|cos_x|sin_y|cos_y]`
concatenated; (2) make_sincos given the full channel count so all cos
channels were dropped; (3) UV span missing the (N-1)/N factor. Fixing all
three brought the uv embed to rel=0 and depth parity to torch level.
The earlier "GT-border divergence" explanation in §3 was a misdiagnosis —
it was this bug.

**Lesson: position-encoding-style "pure functions" must be parity-checked
numerically level by level via dumps; similar magnitude (gate medians cannot
expose it) does not mean semantically correct.**

### 4.5 DPT conv performance optimization (2026-09-19, CUDA f16 pure inference 171 → 141 → 97 → ~90 ms)

User asked to locate and fix the latency gap vs PyTorch one by one (no cuDNN
— ggml already uses its own CUDA kernels, so none is needed).

1. **conv_transpose_2d_p0 k==s fast path** (ggml patch
   ggml patch 0001, now `third_party/ggml-patches/0001-ggml-generic-kernels.patch`; was `0001-cuda-conv-transpose-ks-fast-path.patch`, archived under `archive-2026-11-27_per-lever/`):
   the generic kernel loops `c_in×kh×kw` per output element with a per-step
   `in % stride` alignment check (3/4 iterations discarded when k==s); the
   math of k==s non-overlapping upsampling is exactly one contributing input
   pixel per output element (direct gather + c_in dot product). The
   dedicated kernel maps thread→(co,oh,ow) directly, no modulo backtracking,
   co-contiguous kernel reads. (-21 ms)
2. **projects[i] 1x1 conv → mul_mat**: a 1x1 conv is a per-pixel linear
   layer, and the post-ln token layout {D2,P,S} is already (C_in, N) — a
   zero-copy `mul_mat` (the direct-conv kernel was also a per-output-thread
   scalar loop). Note mul_mat output has oc on ne[0], bias needs {oc,1,1,1};
   reshaping {oc,P,S} directly to {oc,Hp,Wp,S} swaps h/w — route via
   {P,oc,S}. (-9 ms)
3. **CUDA graph replay never engaged**: nsys showed 4347 cudaLaunchKernel
   per inference (~62 ms API-side) and zero cudaGraphLaunch — ggml's CUDA
   graph replay requires two consecutive computes with unchanged properties
   **in the same process**, while bench_latency spawned a cold CLI process
   per repeat (2 computes per process, first one being warmup), so replay
   could never activate. Fix: the CLI gained `--warmup/--repeats` (in-process
   repeated inference) and bench_latency became a single-process steady-state
   measurement. Steady state 139 → 97 ms: the remaining ~60 ms was
   per-kernel launch gaps.
4. **3 graphs → 1 graph**: backbone + aggregator+heads merged into one ggml
   graph (single context, single gallocr, single `ggml_backend_graph_compute`),
   removing the inter-graph host bridge (tensor_get + tensor_set + two full
   syncs); static inputs (normalization, RoPE tables, uv embeddings) are
   uploaded once at build time (only images per run). Dump-only reads moved
   under `MAPGGML_ENABLE_DUMP` (the production path was still pointlessly
   reading back ~51 MB of intermediates every run). 97 → **~90 ms**.

**Lesson: direct-conv per-output-thread scalar loops are hugely wasteful for
1x1/non-overlapping convolutions; ops whose math is a GEMM must run as GEMMs
(tensor cores), and C-order assumptions in layout transforms must be verified
dimension by dimension. Also, benchmark protocols must match deployment: only
in-process repeated inference exposes ggml CUDA graph replay's real benefit;
cold-start-per-iteration measures launch overhead, not steady state.**

## 5. Throughput (CUDA f16, 512x512, re-measured 2026-09-19)

| S | 2 | 4 | 8 |
|---|---|---|---|
| Inference P50 (ms) | 93.0 | 198.2 | 463.0 |
| Per view (ms) | 46.5 | 49.6 | 57.9 |
| Throughput (views/s) | 21.5 | 20.2 | 17.3 |

(The old binary's S=3/6 sweep is obsolete; per-view cost is lowest at S=2;
steady-state in-process protocol.)

## 6. Quantization positioning and the q4_K/q5_K root cause

### 6.1 Root-cause experiment (weight relative RMS error vs f32, measured)

| Quant weight group | q4_K relRMS | q5_K relRMS | ratio |
|------------|-------------|-------------|-------|
| backbone blocks | 0.0763 | 0.0387 | 1.97 |
| aggregator blocks | 0.0727 | 0.0368 | 1.98 |
| overall | 0.0751 | 0.0387 | 1.94 |

q4_K's weight error is a factor 1.94 worse, and its pose error (0.0179) was a
factor ~1.90 worse than q5_K (0.0094) — quantization SNR is the mechanism,
confirmed end to end.

### 6.2 Decision table

| Format | Size | pose err | GPU speed | Positioning |
|------|------|-----------|----------|------|
| f16  | 2.18 GB | 0.0010 | fastest | **accuracy-first default** |
| q8_0 | 1.25 GB | 0.0022 | fast | near-f16 accuracy |
| q5_K | 858 MB | 0.0170 | fast | **recommended value tier** |
| f32  | 4.36 GB | — | — | reference baseline |

**Decision (2026-09-18): q4_K removed.** It is not a valid Pareto point —
only 13% smaller (0.76 vs 0.90 GB), same speed as q5_K, half the accuracy
(inherent quantization SNR); q5_K covers every reasonable use case. Extreme-
VRAM devices can fetch it from git history or use q8_0. Cleanup: converter
outtypes, GGUF files, gate/test_matrix/chart lists.

## 7. Unit tests

- `tests/test_s2_independence.cpp` (C++, zero-deps): S=2 cross-frame
  structural properties + torch-reference parity (f16/q8_0/q5_K all PASS).
- `tests/test_matrix.py`: (backend x model x quant) regression matrix.

## 8. Chart list (benchmarks/charts/ — now organized per model; vggt-omega charts under charts/vggt-omega/, pi3x under charts/pi3x/ with its illustrated report charts/pi3x/pi3x_report.md)

- `e2e_latency_bar.png` — PyTorch vs backends x quantizations (log scale)
- `quant_pareto_3d.png` — accuracy vs pose err vs file size
- `pose_error_heatmap.png` — quant x backend pose max_abs
- `parity_scatter.png` — C++ vs PyTorch pose/depth scatter
- `recon_depth_comparison.png` / `recon_pointcloud_comparison.png` /
  `recon_metrics_comparison.png` — real-data ETH3D reconstruction comparisons

Per-model illustrated reports (gate + official protocol + recon + latency,
one per family, same spec; the six fleet reports are generated from the raw
artifacts by a report generator, see §9):

- [charts/vggt-omega/omega_report.md](charts/vggt-omega/omega_report.md)
- [charts/vggt-1b/vggt1b_report.md](charts/vggt-1b/vggt1b_report.md)
- [charts/pi3/pi3_report.md](charts/pi3/pi3_report.md)
- [charts/pi3x/pi3x_report.md](charts/pi3x/pi3x_report.md)
- [charts/mapanything/mapanything_report.md](charts/mapanything/mapanything_report.md)
- [charts/dust3r/dust3r_report.md](charts/dust3r/dust3r_report.md)
- [charts/pi4/pi4_report.md](charts/pi4/pi4_report.md) (per-lever history)
- [charts/fleet/fleet_summary.md](charts/fleet/fleet_summary.md) + three fleet
  charts (accuracy / speedup / size, all seven models)

Recon comparison (real scene, courtyard window [5,0]):

- `recon_depth_comparison.png` / `recon_pointcloud_comparison.png` /
  `recon_metrics_comparison.png` (from scripts/compare_reconstruction*.py)
- `recon_comparison.md` — the window-level numeric table

Results tree index: [results/README.md](results/README.md); cross-model gate
matrix: [results/gate_matrix.md](results/gate_matrix.md).

Obsolete charts were removed 2026-09-19 (stage_breakdown_stacked after the
single-graph merge, orphaned throughput/memory charts, and the misdiagnosis
border-distance chart).

## 2026-09-30 — full vggt-omega re-verification on the unified pipeline

No code regression: a worktree build at 36e621b (pre "opt vggt") reproduces
the current outputs bit-exactly; the 09-25 commits changed no numerics.
The omega gate moved into the unified e2e_gate_matrix.sh (12/12 PASS,
thresholds recalibrated to the canonical frames512 floors — the q5_K depth
floor is frame-dependent, 0.27% benign vs ~10% on the LCG parity frames;
real-data AbsRel regression stays <= 9% relative). cmp_gate_matrix.py /
plot_charts_model.py / e2e_gate_matrix.sh gained the vggt_omega arch;
charts/vggt-omega/ gained gate_summary.json. Fresh 13-set ETH3D evals are
byte-identical to the committed ones (12/12 configs); the refreshed
130-set two-sided table matches to 4-5 decimals.
Also added the q6_K tier for omega (1.05 GB, converter + drift guard):
15/15 gate PASS, and on the official 130 sets depth AbsRel 0.020748 vs
torch f32 0.020752 with ATE 0.006436 beating torch — the accuracy gap at
the ~1 GB size point is closed (AUC5 76.5 vs q5_K 71.7 / q8_0 77.1).
q6_K verified on the other two omega variants as well (same seed-7 frames,
CUDA): depth med_rel 0.47% (416) / 0.58% (256-text) vs q5_K 1.63% / 1.75%;
13-set AbsRel also better (416 0.016992 vs 0.017253; text 0.025635 vs
0.026028). Omega q5_K removed 2026-09-30 (GGUFs + result mds; dominated
by q6_K, the 4.5-bit loss being inherent to the tier); q5_K stays for the
other five models where it is healthy.

### 2026-10-01 — fleet-wide q6_K confirmation (all five other models)

All five remaining models: q6_K GGUFs converted, gated 15/15 each
(gate_matrix_q6k_fleet.log), and measured on the official ETH3D 130 sets
cpp-only at each model's own resolution
(results/FLEET_QUANT_CONFIRMATION.md, via benchmarks/aggregate_fleet_quant.py).
Verdicts (z_depth AbsRel / ATE / AUC5, q6_K vs q8_0 vs q5_K):

- **pi3x / mapanything / dust3r**: q6_K depth best of the three tiers;
  AUC5 between q8_0 and q5_K — q6_K is the sub-1.1 GB sweet spot and
  dominates q5_K for pi3x/dust3r (removal optional, files kept);
- **pi3**: q5_K is genuinely the best depth/rot tier (0.046483 / 1.086°)
  and q8_0 the best AUC5 — real-data quantization response is NOT
  monotonic in bit width; keep all three tiers;
- **vggt-1b**: q6_K is the WORST of the three (0.052635/0.024855/62.92 vs
  q8_0 0.051085/0.022965/63.08) — this backbone responds badly to the
  6-bit grid; keep q8_0/q5_K, do not adopt q6_K.

Lesson: quant-tier verdicts must be measured per model — the omega result
(q6_K matches f32) does not transfer (pi3 prefers q5_K, vggt-1b rejects
q6_K on real data).

Follow-up 2026-10-01: pi3x and dust3r q5_K removed (GGUFs + per-quant
130-set mds locally, and deleted from the HF repo on the user's explicit
instruction) — the fleet table above already showed q6_K winning AUC5 by
+3.7 points on pi3x and sweeping every official metric on dust3r.
Same day, later: the remaining pi3/mapanything/vggt-1b q5_K GGUFs and
per-quant mds were initially retired locally as well — then, on the
user's correction, restored for pi3 and vggt-1b (GGUFs re-pulled
byte-identically from HF, mds from the git index): q5_K is the best
depth/rot/ATE/pointmaps tier for pi3 and the best AUC5 tier for
vggt-1b, so removing it there was over-reach. Final state: q5_K kept
locally for pi3/vggt-1b (34 GGUFs total), retired locally for
omega/pi3x/dust3r/mapanything; all six HF q5_K files remain
downloadable. Gate counts: pi3 15/15, vggt-1b 15/15, mapanything 9/9.
Final correction (same day): pi3 and vggt-1b q6_K removed (locally + HF,
user instruction backed by the fleet table) — pi3's q6_K had no best
metric on the 130 sets, and vggt-1b's was the weakest tier on 5 of 7.
Final rule: ONE measured K tier per model — q6_K for omega/pi3x/
mapanything/dust3r, q5_K for pi3/vggt-1b; 32 GGUFs in the local zoo.
Gate counts: pi3 12/12, vggt-1b 12/12, mapanything 9/9.
Same day, evening: per-model gate matrices re-run with the shipped K
tiers (57/57 PASS) and logged to results/<model>/gate_matrix_log.txt —
all six charts/ dirs now carry gate_summary.json + a q6_K/q5_K row in
pose_error_heatmap and quant_pareto (previously omega-only). Latency
refresh scripted as benchmarks/refresh_latency_charts.sh (hard-fails
unless the GPU is exclusive); it still awaits an idle card for the q6_K
latency bars and the omega re-measurement.
Same day, night: courtyard recon comparisons regenerated for the three
q6_K models (pi3x/mapanything/dust3r — their old PNGs/mds still had q5_K
rows; pi3/vggt-1b/omega were already current). pi3x's q6_K is the recon
star: AbsRel 0.015737 (better than f16/q8_0, ~at torch f32 0.015779)
with pose rot 0.190°/trans 0.011 m vs the old q5_K's 0.905°/0.053 m;
mapanything q6_K 0.077505 (old q5_K 0.078042); dust3r q6_K edges every
tier on AbsRel/chamfer. compare_reconstruction_pi3x.py now derives the
K tier from --arch (q5_K for pi3, q6_K otherwise). Omega's recon was
also caught stale (its 09-30 re-run predated q6_K) and regenerated:
q6_K chamfer 0.010381 / fscore 0.983513 vs torch 0.010370/0.983555.
Same night: latency rows closed. CUDA+Vulkan re-measured for the four
q6_K models (10 repeats) with torch baselines re-run in the SAME session
(pi3x 290.3 / mapanything 244.0 / dust3r 148.2 — all matching the
09-24 exclusive values, validating the shared-threshold methodology);
omega torch came in at 65.0 (vs 80.7 on 09-19 — the official side also
got faster), giving omega CUDA f16 0.85x / q8_0 0.92x, consistent with
the 09-19 ratio. q6_K costs ~0 latency vs f16 everywhere (e.g. omega
75.5 vs 76.2; pi3x 202.1 vs 202.5). Vulkan: dust3r f16 64.1 = 2.31x vs
torch-CUDA; mapanything f16 137.8 = 1.77x. Guard upgraded:
refresh_latency_charts.sh --allow-shared accepts a ≤5%-util card with
≥8 GB free (idle viewer holding VRAM only) and repeats=10; the 09-30
contamination is impossible under the new thresholds. All six latency
bars redrawn with q6_K; charts refreshed from their own gate logs.
Same day, late night: end-to-end dual-runtime courtyard rebuild for human
inspection — official demo path (window [5,0] = DSC_0291+DSC_0286) on
torch f32 vs cpp f16/q6_K, three colored 519k-point PLYs exported
(scripts/export_recon_ply.py). Per-point 3D deviation vs torch: f16
median 0.0028 (0.28% of scene extent), q6_K 0.0126 (1.27%); all six
COMPARISON tensors float-equal. (The 2-frame e2e_courtyard/ dir was
removed 2026-10-06 as a superseded intermediate — fully replaced by the
38-frame e2e_courtyard_full/; the numbers above are the retained record.)
compare_official_demo.py gained --device cpu (a 15 GB co-tenant left
<100 MiB VRAM; CPU f32 is numerically equivalent) and now also saves the
cpp-side world_points_from_depth.npy for PLY export.
Same day, full scene: scripts/e2e_full_scene.py — ALL 38 frames of
courtyard through both runtimes (sliding chunks K=8/overlap=2 — the
family's global attention cannot fit 38 views in one forward — Horn Sim3
chain alignment on the 2 shared frames per boundary, conf>=3.0 filter,
0.02 voxel merge). Fused colored clouds:
results/vggt-omega/e2e_courtyard_full/{torch_f32,cpp_f16}_global_38f.ply
(9.57 M-point correspondence, 220k points after voxel merge per side);
cross-runtime per-point deviation median 0.00108 / p95 0.00324 — the
two full-scene reconstructions are the same building to sub-0.2% of
scene extent. Chunk-boundary Sim3 scales 1.05-1.56 (per-chunk scale
drift absorbed); ALIGNMENT.md carries the full fit table.
CORRECTION (2026-10-06, user-reported): the v1 chain-aligned full-scene
clouds were WRONG — walls visibly split in CloudViewer. Root cause: the
model's cross-chunk scale drift is LARGE (re-measured 6.45 → 14.12,
a 2.2x span across the 6 chunks) and the 2-shared-frame boundary Sim3
absorbs it with scales up to 1.56 whose residuals (median 0.004-0.008,
p95 up to 0.041) then ACCUMULATE along the chain; the sub-0.001
cross-runtime agreement was an artifact of both sides sharing the same
flawed alignment code. Fix: e2e_full_scene.py --align gt (now default)
anchors each chunk INDEPENDENTLY into the metric GT world frame (WAI
scene_meta transform_matrix) with one robust Horn Sim3 on the 8
model-vs-GT camera centers — no chain, no accumulation. Re-run:
6.65 M-point clouds, anchor residuals 0.005-0.045 m median (torch and
cpp agree per chunk to <2 mm; the residual is the model's own pose
error, largest on chunks 3-5), cross-runtime deviation median 0.016 m,
preview renders show walls closing into one coherent building
(results/vggt-omega/e2e_courtyard_full/). Chunk dirs and other
intermediate bins/meta removed after the merge (~100 MB reclaimed).
scripts/preview_ply.py added for 3-axis visual QA of any fused PLY.
FINAL ANSWER to "does the official repo have a fusion scheme?" (user
question, same day): NO — demo_gradio/visual_util run ONE forward over
all frames (global attention IS the consistency mechanism) and then just
concatenate filtered clouds; chunking was purely our CPU workaround.
e2e_full_scene.py gained `--chunk 0` (official single-pass semantics; 38
frames in 56 s on the 4090, torch fp32 + cpp CUDA both fine) plus the
official visual_util quality stack (depth_edge rtol 0.03 + confidence
percentile p20, floor conf >= 14.1) and a conf-PRIORITY voxel merge (per
voxel keep the highest-confidence view — fixes the blurry multi-view
noise band that plain concatenation leaves). v3 single-pass clouds:
median cross-runtime deviation 0.015 m, NO chunk seams, windows sharp
(results/vggt-omega/e2e_courtyard_full/*f16single*); the v2 chunked
clouds were removed. Best practice recorded: single pass when the GPU
fits, chunked + per-chunk GT anchor otherwise.
VRAM post-mortem (user challenged "why chunk at all on 24 GB"): measured
torch.cuda.max_memory_allocated for the 38-frame single forward = 8.75
GiB (4.26 weights + ~118 MiB/frame; SDPA memory O(N)) — 100+ frames fit
on 24 GB. "38 frames cannot fit" was an unverified assumption from the
time a 17 GB co-tenant held the card. e2e_full_scene.py defaults flipped
to the best pipeline (chunk 0 / align gt / conf-percentile 20 with the
official max(2.0, p) floor) and a default-args re-run reproduced the
delivered clouds byte-identically (ALIGNMENT diff empty, PLY md5s equal).

## 9. 2026-11-27 — fleet re-measurement on the consolidated patch stack

After the pi4 levers landed in the shared ggml kernels (the generic kernels
of patch `0001` sit on conv / NORM / GET_ROWS paths every model executes)
and the per-lever patches were consolidated into the three-patch stack
`0001`-`0003`, every number the fleet documents cite was re-measured on the
current binary: one session, RTX 4090 under shared desktop load, torch
2.7.1+cu126. Canonical numbers: `models/MODEL_CARDS.md`.

### 9.1 Official-protocol tables (six models, both sides)

- 18 tables rewritten (`results/<model>/bench_official_eth3d*.md`: torch +
  f16, q8_0 and the K tier cpp-only). cpp f16 vs torch on pointmaps /
  z-depth / ATE (largest of the three): omega 0.49%, vggt-1b 0.67%, pi3
  3.89% (cpp the better side), pi3x 0.22%, mapanything 0.19%, dust3r 0.07%.
- torch columns against the 2026-10-06 tables: mapanything bit-exact, pi3x
  to 1e-6; omega moved (AUC@5 79.23 -> 78.15, rotation 0.556 -> 0.682 deg)
  on an unchanged dataset — cause not isolated.
- Protocol unification: pi3 now at 518x336 (was 518x392); vggt-1b's f16
  table now at 518x336 (its 2026-09-20 table was 512x336, the script's
  default of that day). Torch and cpp moved together with the resolution.
- A masked failure: the first pass's vggt-1b f16 step died with
  `ModuleNotFoundError: No module named 'vggt'` (the script's default
  `--vggt-src` pointed at a `/tmp` checkout wiped on 11-05) while the
  wrapper still printed `exit=0`. Found by grepping every phase log for
  `Traceback`; the default now points at `third_party/vggt-src`, the step
  was re-run (rc=0) and its dependents re-drawn (fleet charts, recon).
  Lesson: the wrapper's `exit=` line is not the exit status of the command —
  grep the log for `Traceback` before trusting a table.

### 9.2 omega 13-set matrix

- 12 tables (512 / 416-reproduce / 256-text x torch/f16/q8_0/q6_K) re-run by
  `scripts/rerun_eval_matrix.sh`; `results/eval_eth3d_matrix.md` is now
  generated by `scripts/build_matrix_md.py` (the old header cited a
  generator that did not exist in the repo).
- torch vs f16: 512 pose family 0.0066%, FOV 1.21%, fx/fy 1.31%; q8_0 / q6_K
  vs torch: depth AbsRel 1.05% / 0.93%, RMSE 1.22% / 3.71%, ATE 0.05% /
  0.09%, chamfer 0.62% / 1.62%, F-score 0.08% / 0.15%.
- Against the 2026-09-30 tables: continuous columns within 3.15% for
  torch/f16/q8_0 (SqRel excluded), the discrete AUC columns move in at most
  1 of 13 windows.

### 9.3 Gate x backend

54 cells (6 models x f16/q8_0/K tier x CPU/CUDA/Vulkan), 51 PASS; the three
CPU FAILs and their same-frames A/B attribution are in `results/gate_matrix.md`
(2026-11-27 section). No threshold was changed. The candidate re-calibration
listed there was NOT adopted: the FAILs were closed on 2026-11-28 by fixing the
root cause — see §10.

### 9.4 Latency

21 latency rows + torch baselines, same session. A paired old/new-binary A/B
(2026-10-06 tree vs current, two alternating rounds) attributes the moved
numbers: CUDA f16 +14% (dust3r) to +40-47% (omega, pi3) = the 2026-10-17
F32 staging of F16 weights, q8_0/K tiers within +-5% in the first round except
vggt-1b at +5-8% in both orders (a small real regression not pinned to a
lever); Vulkan round-to-round spread 5-13%, sign-consistent means -1 to
-10% for omega/pi3 and +2-13% for the other four. Table:
`results/latency_ab_2026-11-27.md`.

### 9.5 Reconstruction, reports, clean-up

- Courtyard recon comparisons re-run for all seven models.
- The six fleet reports (`charts/<model>/*_report.md`) are generated from
  the raw artifacts by `scripts/gen_model_reports.py` (every number in the
  prose is computed; re-run after re-measuring). `results/pi3x/speed_pi3x.md`
  and `results/dust3r/speed_dust3r.md` were deleted — 09-22/23 speed notes
  with q5_K columns, superseded by the reports (the thread-default lesson
  they carried lives in AGENTS.md §6).

## 10. 2026-11-28 — gate root-cause fix, quant-tier trim, CPU latency re-measure

### 10.1 Gate x backend: 57/57 PASS, thresholds unchanged

The three 2026-11-27 CPU FAILs (omega q8_0, pi3 q5_K, pi3x q6_K) were closed
at the root, not by touching a threshold: ggml-cpu's `mul_mat` also
quantizes the ACTIVATIONS whenever a weight is quantized, and the ViT
encoder's outlier channels turn that rounding into the dominant error. The
builder now dequantizes the encoder weights to F32 at load on the CPU
backend (`cpu_dequant_prefixes()` in `src/vggt_graph.cpp`, no ggml patch).
Full root-cause record, the pi4 prefix A/B, the per-cell table with the
11-27 -> 11-28 CPU columns and the RAM cost: `results/gate_matrix.md`
(2026-11-28 section). Raw log `results/gate_matrix_fleet_2026-11-28.log`.

Two thinnest margins after the fix, both CPU cells, both now within their
pre-existing thresholds: pi3 q5_K local_points 0.05739 vs 0.06 (4%; the
Vulkan cell of the same tier sits at 0.05847) and vggt-1b q8_0 depth 0.01852
vs 0.022 (16%). Two CPU cells moved AWAY from their 11-27 native-quant
values and now sit above the CUDA/Vulkan floors of their tier: mapanything
q8_0 depth 0.00128 -> 0.00778 (CUDA 0.00390 / Vulkan 0.00546, thr 0.03) and
omega q6_K depth 0.01555 -> 0.02623 (CUDA 0.01930 / Vulkan 0.02418, thr
0.035). Both pass, both are reported here rather than hidden.

### 10.2 Quant tiers trimmed (HF `Asher-1/multi_view_recon`: 41 -> 27 files)

- mapanything q6_K and vggt-1b q5_K retired (local + HF). On the 130-set
  protocol mapanything q6_K was the best cpp tier on none of the six
  headline metrics; vggt-1b q5_K was best on pointmaps / ATE but worst on
  z-depth / AUC@5 / rotation / metric scale. Measured tables kept as the
  evidence (`bench_official_eth3d_mapanything_q6_K.md`,
  `bench_official_eth3d_vggt_q5_K.md`).
- omega f32 x3 (512, 416-reproduce, 256-text) and the f32 GGUFs of the six
  older models (8 files) deleted: f16 weights are staged as F32 at load
  since 2026-10-17, so they were numeric duplicates at 2x size. pi4's f32
  followed later the same day (§10.5). Deleted files stay recoverable from
  the HF commit history.
- pi4's local `models/gguf/pi4-q6_K.gguf` (0.89 GB, never uploaded, a
  measured negative: metric-scale rel 0.12) deleted. Shipped K tiers after that step:
  q6_K for omega / pi3x / dust3r, q5_K for pi3; pi4 / mapanything / vggt-1b
  stop at q8_0 (mapanything got q5_K back later the same day, §10.5).

### 10.3 CPU latency re-measured (shared desktop load)

CPU rows of all seven models re-run on the rebuilt CPU binary (3 repeats /
1 warm-up, 2026-11-28). The f16 column differs from the 2026-11-27 run only
by session noise (dust3r -12%, pi3 -7%, pi4 -5%, the rest within 3%); the
CUDA/Vulkan columns were NOT re-measured and keep their 2026-11-27 values.
An omega run at 13:39 showed q8_0 10.1 s / q6_K 21.2 s; a two-round
alternating staged-vs-native A/B (`omega_ab.log`, both arms 7.0-7.5 s)
showed it was a load-time trend, not a fix regression, and the omega CPU
row was re-measured alone (f16 7087 / q8_0 7371 / q6_K 7265 ms). The A/B
log lives in the session scratch, not committed. mapanything's CPU row of
that pass (f16 11084 / q8_0 10950 ms) was superseded later that day by the
all-backend re-measure of §10.5.

### 10.4 Reconstruction and reports

- Courtyard recon comparisons re-run for the two models whose tier list
  changed (mapanything, vggt-1b: torch + f16 + q8_0 columns); the values
  reproduce the 2026-11-27 run (mapanything f16 AbsRel 0.077146 / q8_0
  0.077233, vggt-1b f16 0.021101 / q8_0 0.021614). Data root
  `~/cloudViewer_data/extract/map_anything_test_data` (the repo's
  `data/map-anything-benchmarking/eth3d` holds zips only).
- All seven per-model chart sets + the fleet charts redrawn
  (`refresh_latency_charts.sh --plots-only`); `plot_fleet_comparison.py`
  now prints the CUDA/Vulkan and CPU latency dates separately.
- The six fleet reports regenerated by `scripts/gen_model_reports.py`
  (bug fixes: the K-tier column is taken from the shipped tier list, not
  the file name; a retired K tier renders as a note built from its kept
  table; the gate-cell count scales with the tier list; accuracy and
  CUDA/Vulkan latency dates are pinned to 2026-11-27 while gate + CPU are
  read from the log name). `charts/pi4/pi4_report.md` updated by hand for
  the 2026-11-28 gate and CPU rows (it is hand-maintained: the per-lever
  history in its §5.x is not script-generated).
- `models/MODEL_CARDS.md`, `AGENTS.md` §8, `CHANGELOG.md` and the HF README
  synced to the same numbers.

### 10.5 Later the same day: pi4 f32 retired, mapanything q5_K shipped

- pi4's f32 GGUF (2.00 GB) deleted local + HF (27 -> 26 files): the official
  forward runs under bf16 autocast and the f16 tier's weight rounding is
  below that reference noise, so the file was a dev probe; it is regenerated
  on demand with `convert_pi4_to_gguf.py --outtype f32`. No model ships an
  f32 GGUF any more; the three f32 cells stay in the 11-28 gate log as the
  record of the retired tier.
- mapanything q5_K (0.90 GB = 68% of q8_0, 31% of f16) shipped in its place
  (26 -> 27 files = 25 GGUFs), verified with the full chain on 2026-11-28:
  - gate: 3/3 PASS in a separate run after the 57-cell fleet pass (raw log
    `results/mapanything/gate_matrix_log_mapanything_q5_K_2026-11-28.txt`,
    appended to `gate_matrix_log_2026-11-28.txt`) — med_rel CPU pose_raw
    0.00746 / rays 0.00091 / depth 0.05029 / conf 0.00033 / pts3d 0.04564, CUDA
    0.00093 / 0.00017 / 0.02594 / 0.00022 / 0.02522, Vulkan 0.00117 / 0.00055 /
    0.04216 / 0.00019 / 0.03957 (thresholds 0.06 / 0.06 / 0.06 / 0.06 / 0.12);
    the CPU depth margin is 16% (vggt-1b q8_0: 16%, pi3 q5_K: 4%).
  - official protocol, 130 sets, 518x336, 2 views (CUDA, cpp-only; torch and
    f16 from the two-sided table, q6_K = the retired tier's kept table):

| metric | torch | f16 | q8_0 | q5_K | q6_K (retired) |
|---|---|---|---|---|---|
| pointmaps_abs_rel | 0.055262 | 0.055238 | 0.055478 | 0.055900 | 0.055577 |
| z_depth_abs_rel | 0.046921 | 0.046931 | 0.047178 | 0.047707 | 0.047057 |
| pose_ate_rmse | 0.012431 | 0.012407 | 0.012420 | 0.012575 | 0.012565 |
| pose_auc_5 | 57.384615 | 57.538462 | 57.846154 | 55.692308 | 56.153846 |
| rot_err_deg | 0.921459 | 0.915415 | 0.889797 | 0.894434 | 0.931204 |
| metric_scale_abs_rel | 0.161961 | 0.161426 | 0.161538 | 0.162103 | 0.163732 |

    q5_K is the weakest shipped tier on five of the six headline metrics
    (+1.2% pointmaps, +1.65% depth, +1.35% ATE, −3.2% AUC@5 and +0.42% metric
    scale vs f16; its rotation 0.894 sits between q8_0 and f16) and 2-4%
    slower than q8_0 on all three backends — a download-size tier, the same
    positioning as pi3's q5_K. It had been removed on 2026-10-01 because q6_K
    was better on all six metrics then.
  - real scene (courtyard, window [5,0], 518x336): AbsRel 0.077955 (+1.1% vs torch),
    F-score 0.585815 (torch 0.587795), pose diff vs torch 0.0967 deg / 35.5 mm
    (`charts/mapanything/recon_comparison.md`, torch/f16/q8_0 reproduce the
    10.4 values).
  - latency: all three backends re-measured (10 repeats / 3 warm-up on
    CUDA/Vulkan, 3 / 1 on CPU, shared desktop load). The first pass of the
    session overlapped a CPU-heavy load (CPU f16 14.6 s) and was discarded; the
    two following passes agreed within 7% and the last was written:

| Backend | torch fp32 | f16 | q8_0 | q5_K |
|---|---|---|---|---|
| CUDA | 247.8 | 206.8 (1.20x) | 130.1 (1.91x) | 133.7 (1.85x) |
| Vulkan | — | 195.9 (1.26x) | 191.2 (1.30x) | 198.2 (1.25x) |
| CPU | 12814 | 11473 (1.12x) | 11535 (1.11x) | 11805 (1.09x) |

    The f16 control sits above the fleet rows (CUDA 206.8 vs 184.0 = +12%,
    Vulkan 195.9 vs 159.3 = +23%, CPU 11473 vs 11084 = +4%): the session was
    heavier, so the q8_0 speedup reads 1.91x CUDA / 1.30x Vulkan / 1.11x CPU
    here against 2.12x / 1.60x / 1.17x on 11-27/28.
    The 11-27 mapanything latency JSONs were overwritten by these runs.
- Scripts moved to the shipped tier list f16/q8_0/q5_K: `refresh_latency_charts.sh`,
  `e2e_gate_matrix.sh`, `run_mapggml.sh --quants`, `gen_model_reports.py`,
  `plot_charts_model.py`, `plot_fleet_comparison.py`,
  `compare_reconstruction_pi3x.py`; the six fleet reports, the mapanything
  charts (recon, latency, heatmap, pareto) and `fleet_summary` regenerated.
- pi4 K tiers re-measured, none shipped: q6_K re-converted and re-gated,
  q5_K converted and measured for the first time (q4_K stays removed since
  2026-09-18, §6). Gate 0/3 each on the matrix's kart frames (q8_0 control
  3/3, digit-identical to the 11-28 log; raw
  `results/pi4/gate_matrix_pi4_k_tiers_2026-11-28.log`, table in
  `results/gate_matrix.md`), and on the official 130 sets (cpp-only, CUDA)
  both are the worst tiers:

  | metric | torch | f16 | q8_0 | q6_K | q5_K |
  |---|---|---|---|---|---|
  | pointmaps_abs_rel | 0.048321 | 0.048071 | 0.047853 | 0.049953 | 0.052849 |
  | z_depth_abs_rel | 0.037086 | 0.036774 | 0.036651 | 0.037540 | 0.039752 |
  | pose_ate_rmse | 0.011890 | 0.011814 | 0.011751 | 0.012421 | 0.013025 |
  | pose_auc_5 | 63.846154 | 63.692308 | 63.846154 | 61.384615 | 57.230769 |
  | rot_err_deg | 1.347133 | 1.349867 | 1.301892 | 1.409470 | 1.538630 |
  | metric_scale_abs_rel | 0.197143 | 0.207679 | 0.208470 | 0.207448 | 0.169854 |

    q5_K vs f16: pointmaps +9.9%, depth +8.1%, ATE +10.3%, AUC@5 -6.46 points, rotation +14.0%; it is worse than q6_K on all five
    geometry / pose metrics (q6_K vs f16: pointmaps +3.9%, depth +2.1%, ATE +5.1%, AUC@5 -2.31 points, rotation +4.4%); the vs-GT
    metric scale is the only number it improves (0.169854 vs
    f16 0.207679) — an error that happens to shift
    toward GT. Neither file buys size: q6_K 0.89 GB (+0.3% vs q8_0), q5_K 0.85 GB (-4.9%): 122.2M of pi4's 498.9M parameters are non-Linear tensors (conv / refiner / norm) that stay F32 in every quant tier, and 29.5M Linear parameters in 98 tensors have a row width that is not a multiple of 256, so the 256-block K-quants reach 347.2M parameters where q8_0's 32-block reaches all 376.7M.
    pi4 keeps f16/q8_0.
- Chart audit of the same state: the pi4 heatmap / quant pareto / latency
  bar had still carried the retired f32 row (drawn at 14:08, before the
  f32 retirement) — all seven per-model chart sets and the fleet charts
  redrawn; `fleet_summary.md` notes restructured (`plot_fleet_comparison.py`:
  "at most ONE K tier" — pi4 / vggt-1b ship none — and the retired-tier
  list is no longer glued to the latency-date sentence).

## 11. 2026-11-28 — fleet comparison: charts, rank tables and reading

The fleet charts (`charts/fleet/`, generated by `scripts/plot_fleet_comparison.py`
from the per-model artifacts) are embedded with a reading guide and rank tables
in `models/MODEL_CARDS.md` §1.2-1.3, the root `README.md`, `cpp_ggml/README.md`
and `benchmarks/README.md`. Chart fixes of the same pass: the six-panel
accuracy-vs-latency figure's per-axis x label overflowed into the neighbouring
panels (replaced by one figure-level legend line), pi4 / vggt-1b shared one
AUC@5 spot (label offset), the speedup bar labels collided (rotated), the
size-vs-accuracy figure now names the non-metric models in its title.

![fleet accuracy vs latency](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/fleet/accuracy_vs_latency.png)

![fleet speedup vs torch](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/fleet/speedup_vs_torch.png)

![fleet size vs accuracy](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/fleet/size_vs_accuracy.png)

Accuracy ranking (cpp f16; bold = best; metric scale ranks the three metric
models only):

| Model | pointmaps↓ | depth↓ | ATE↓ | AUC@5↑ | rot°↓ | metric scale↓ | K tier | K vs f16: pointmaps / ATE / AUC@5 |
|---|---|---|---|---|---|---|---|---|
| vggt-omega | **0.0301** | **0.0209** | **0.0066** | **78.3** | **0.66** | n/a | q6_K | +0.6% / -0.8% / -0.92 pt |
| pi4 | 0.0481 | 0.0368 | 0.0118 | 63.7 | 1.35 | 0.208 | q8_0 | -0.5% / -0.5% / +0.15 pt |
| pi3x | 0.0535 | 0.0369 | 0.0163 | 66.5 | 2.16 | 0.251 | q6_K | +0.3% / -0.4% / -0.62 pt |
| mapanything | 0.0552 | 0.0469 | 0.0124 | 57.5 | 0.92 | **0.161** | q5_K | +1.2% / +1.4% / -1.85 pt |
| pi3 | 0.0695 | 0.0507 | 0.0184 | 52.5 | 1.34 | n/a | q5_K | -5.1% / -15.4% / -2.00 pt |
| vggt-1b | 0.0716 | 0.0509 | 0.0234 | 63.7 | 2.24 | n/a | q8_0 | +1.7% / +2.9% / -0.62 pt |
| dust3r | 0.1009 | 0.1033 | 0.0510 | 7.4 | 2.75 | n/a | q6_K | +0.3% / -0.5% / +0.62 pt |

Speed and size (CUDA/Vulkan 2026-11-27 — mapanything 2026-11-28 —, CPU
2026-11-28; shared desktop load):

| Model | shape | torch fp32 CUDA | CUDA f16 → K tier | Vulkan f16 → K tier | CPU f16 → q8_0 (s) | CUDA speedup f16 / K | Vulkan speedup f16 / K | GGUF f16 / q8_0 / K (GB) |
|---|---|---|---|---|---|---|---|---|
| vggt-omega | 512x512 | 64.9 ms | 111.5 → 78.6 ms | 96.2 → 96.0 ms | 7.1 → 7.3 s | 0.58x / 0.82x | 0.67x / 0.68x | 2.29 / 1.32 / 1.05 |
| pi4 | 512x512 | 183.7 ms | 171.5 → 171.0 ms | 189.9 → 187.7 ms | 14.6 → 14.8 s | 1.07x / 1.07x | 0.97x / 0.98x | 1.24 / 0.89 / 0.89 |
| pi3x | 518x518 | 290.9 ms | 265.5 → 216.4 ms | 255.3 → 256.3 ms | 13.1 → 12.8 s | 1.10x / 1.34x | 1.14x / 1.13x | 2.04 / 1.13 / 0.89 |
| mapanything | 518x518 | 247.8 ms | 206.8 → 133.7 ms | 195.9 → 198.2 ms | 11.5 → 11.8 s | 1.20x / 1.85x | 1.26x / 1.25x | 2.95 / 1.32 / 0.90 |
| pi3 | 518x518 | 238.4 ms | 175.6 → 119.4 ms | 122.9 → 123.4 ms | 9.1 → 10.3 s | 1.36x / 2.00x | 1.94x / 1.93x | 1.92 / 1.03 / 0.67 |
| vggt-1b | 518x518 | 293.6 ms | 235.9 → 179.6 ms | 207.1 → 200.5 ms | 12.7 → 13.3 s | 1.24x / 1.64x | 1.42x / 1.46x | 2.54 / 1.50 / 1.50 |
| dust3r | 512x512 | 132.9 ms | 89.7 → 79.5 ms | 78.5 → 81.1 ms | 4.2 → 4.2 s | 1.48x / 1.67x | 1.69x / 1.64x | 1.23 / 0.73 / 0.60 |

- vs torch (CUDA, K tier): pi3 2.00x, mapanything 1.85x, dust3r 1.67x,
  vggt-1b 1.64x, pi3x 1.34x, pi4 1.07x, omega 0.82x (the only sub-parity model).
- q8_0 vs f16 on CUDA: 37% (mapanything) .. 0.3% (pi4); on CPU -3.6%..+5.9% (no gain).
- f16 vs torch pointmaps: within 3.6% absolute (pi3's sign is protocol noise); K vs f16 pointmaps
  -5.1%..+1.2%, AUC@5 -2.00..+0.62 pt.
- size: q8_0 45%-72% of f16 (28%-55% smaller); K tier 17%-35% below q8_0.

## 12. 2026-12-07 — MoGe-2: the first monocular model, and a real solver bug the official bench caught

MoGe-2 (`Ruicheng/moge-2-vitl`) is the repo's eighth architecture and its first
MONOCULAR one, so it gets its own gate, its own official-protocol harness and
its own output contract. Full illustrated report:
[`benchmarks/charts/moge2/moge2_report.md`](charts/moge2/moge2_report.md).

### 12.1 Gate — 6/6 for moge2, 63/63 fleet, zero new ggml patches

`bash scripts/e2e_gate_matrix.sh` → **63/63 PASS** with moge2's six cells added
(`results/gate_matrix_fleet_2026-12-07.log`); `scripts/verify_ggml_patch_stack.sh`
→ RESULT: PASS, the stack is still 0001/0002/0003. moge2's cells
(`results/moge2/gate_matrix_moge2_2026-12-07.txt`):

| quant | backend | local_points med_rel | depth med_rel | mask disagree | intrinsics fx rel | scale rel |
|---|---|---|---|---|---|---|
| f16 | CPU | 0.00046 | 0.00039 | 0.00006 | 0.00008 | 0.00043 |
| f16 | CUDA | 0.00109 | 0.00051 | 0.00045 | 0.00065 | 0.00121 |
| f16 | Vulkan | 0.00190 | 0.00206 | 0.00222 | 0.00023 | 0.00261 |
| q8_0 | CPU | 0.00192 | 0.00441 | 0.00079 | 0.00281 | 0.00177 |
| q8_0 | CUDA | 0.01520 | 0.01977 | 0.00124 | 0.00471 | 0.01409 |
| q8_0 | Vulkan | 0.00189 | 0.00104 | 0.00244 | 0.00326 | 0.00309 |

Thresholds are per-quant, calibrated to this model's own noise floor x1.5
(written into `cmp_gate_matrix.py`'s moge2 comment). q8_0 does NOT follow the
global 3x scale constant: CUDA's q8_0 point floor is 8x the f16 one, while the
mask floor is quant-independent.

### 12.2 Official MoGe harness (`--mg moge2`, 10 benchmarks, 7500 images, two-sided)

`scripts/bench_moge_official.py` drives the OFFICIAL
`moge/scripts/eval_baseline.py` on both sides (torch rc=0; cpp rc=0 in 2225 s).
191 metric rows, **median |delta| 6.7e-5**, **max |delta| 0.047**.

The first full run had 17 rows above 1e-2, **all of them `fov_x`**, worst ETH3D
deviation torch 2.074 vs cpp 1.399. That turned out to be a genuine C++ bug —
see §12.4. After the fix the same 191 rows give max |delta| 0.047 (14x better)
and the non-fov maxima improved too (`rel` 0.00421 → 0.00093, `delta1`
0.00987 → 0.00384). The 15 rows still above 1e-2 are all `fov_x` and all sit
inside the metric's own noise band (§12.4).

**Both quant tiers, same protocol** (2026-12-08). The f16 row above is the
default `--gguf`; the q8_0 row re-runs ONLY the cpp side on
`moge2-q8_0.gguf` and merges against the unchanged `torch_full.json`
(the torch side is quant-independent):

| tier | rows | median \|delta\| | max \|delta\| | rows > 1e-2 | worst NON-`fov_x` |
|---|---|---|---|---|---|
| f16 | 191 | 6.682e-5 | 0.04695 (Sintel / fov_x / deviation) | 15 (all `fov_x`) | 0.00384 |
| q8_0 | 191 | 1.396e-4 | 0.12514 (iBims-1 / fov_x / deviation) | 19 (all `fov_x`) | 0.00673 |

Every metric group degrades by 1.3-2.7x from f16 to q8_0 (`fov_x` 2.67x,
`depth_metric` 1.75x, `points_metric` 1.73x, `depth_affine_invariant` 1.88x,
`boundary` 1.35x), and **no non-`fov_x` row exceeds 0.0067**. `fov_x` remains
the tail on both tiers for the reason §12.4 establishes: the metric amplifies
ordinary fp noise ~20x through the ill-conditioned focal/shift solve and is
reported as a REFERENCE, not a gate.

### 12.3 Paper protocol (arXiv 2507.02546)

`--mg moge2` IS the paper's metric set (moge-src `docs/eval.md`) and
`resolution_level=9` its protocol, so §12.2 is already the paper protocol.
Seven-metric-dataset means (the benchmarks whose config sets `depth_unit`):

| metric | paper | our torch | our cpp | cpp - torch |
|---|---|---|---|---|
| points_metric rel (7-set mean, %) | 8.19 | 8.163 | 8.161 | -0.0015 |
| points_metric delta1 (7-set mean, %) | 93.6 | 93.598 | 93.569 | -0.0296 |
| boundary radius1_f1 iBims-1 (%) | 17.9 | 18.493 | 18.489 | -0.0038 |

Paper column provenance: alphaXiv's AI overview of arXiv 2507.02546 — a
**secondary source**; arXiv's own `/html/` and `/pdf/` endpoints timed out on
every fetch from this machine, so the primary table was NOT read. The
torch/cpp columns are locally measured on both sides.

### 12.4 The `fov_x` tail: a finite-difference Hessian that solved nothing

`scripts/diag_moge2_fov.py` is the per-sample probe (it runs BOTH production
baselines, then re-solves torch's OWN point map with three solvers). On the
ETH3D subset:

| probe (degrees) | mean | absmax |
|---|---|---|
| cpp - torch (end to end), BEFORE the fix | -1.4065 | 18.0072 |
| cpp - torch (end to end), AFTER the fix | +0.0460 | 0.4735 |
| scipy `ftol=1e-3` - fully converged, SAME point map | +0.0000 | 0.0001 |
| C++ `lm_shift` port - fully converged, SAME point map | +0.0000 | 0.0000 |
| perturbation spread at the measured point-map eps | 0.0544 | 0.7704 |

`MoGe2Impl::lm_shift` took a finite-difference Hessian of the scalar cost with
`h = 1e-6` and floored it with `std::max(..., 1e-12)`. The second difference of
a cost of order 1 is `~H*1e-12` while the cost's own double rounding is
`~1e-15`, so on some images the estimate landed `<= 0`; the floor then turned
"no curvature information" into `step = -g/(1e-12*(1+lambda)) ~ 1e13`, every
trial was rejected, `lambda` ran past 1e12 and the loop broke with `shift`
still at 0 — cost ~1000x the optimum and `fov_x` off by 15-18 degrees
(`pipes/DSC_0639`, `terrains/DSC_0658`).

The decisive evidence that this was the SOLVER and not the point map, the
protocol or the K convention: a faithful Python port reproduced BOTH failures on
**torch's own** point map, and the perturbation study showed the measured
point-map eps only buys ~0.05 degrees. Two porting traps worth recording:
(1) the port must accumulate in float64 — NumPy's weak scalar promotion keeps
`float32_array + python_float` in float32, which silently cost ~9 degrees
before the cast was added; (2) `float32` -> `float64` is load-bearing even for
the analytic form, because it decides which trial steps are accepted.

Fix: `lm_shift` now uses the ANALYTIC gradient and Gauss-Newton Hessian of the
residual vector `r = f*p - uv`. `J^T J >= 0` by construction, so the failure
state is unreachable. The port then matched scipy on 23/23 samples.

**What is left is the metric, not the port.** The official metric comments on
itself: *"If there is no random augmentation applied to the input images, all GT
FOV are generally the same. Fair evaluation of FOV requires random
augmentation."* `fov_x` amplifies ordinary fp noise ~20x through the
ill-conditioned focal/shift solve, so it is reported as a REFERENCE metric, not
a gate.

### 12.5 Speed (518x518 S=1, P50)

`bench_torch_pi3x.py --arch moge2` times the FULL official `infer()` (encoder +
heads + scipy focal/shift + force_projection) — exactly what the C++ `run()`
covers. warmup/repeats 3/10 on CUDA/Vulkan, 1/3 on CPU.

| Backend | torch fp32 | f16 | q8_0 |
|---|---|---|---|
| CUDA | 45.7 ms | 67.2 (1.47x) | **58.1 (1.27x)** |
| Vulkan | — | 58.7 (1.29x) | **57.8 (1.27x)** |
| CPU | 2167.9 ms | **2635.8 (1.22x)** | 2693.9 (1.24x) |

This is the **pre-F16-im2col** measurement. The shipped build is faster — see
§13.3 for the clean A/B and the same-session numbers (q8_0 CUDA 43.65 ms vs
torch 45.2 ms = **1.04x**).

### 12.6 Reconstruction across four aspect ratios (CUDA)

`scripts/compare_reconstruction_moge.py` — the three `--native` rows go through
the official `round()` patch grid AND the non-square `--out-size` path, i.e. the
exact protocol the official baseline uses:

| case | f16 depth med_rel | f16 points med_rel | f16 mask disagree | f16 fx rel | q8_0 depth med_rel |
|---|---|---|---|---|---|
| NYUv2/00000 square 518 | 0.00018 | 0.00011 | 0.000000 | 0.00025 | 0.00178 |
| NYUv2/00000 native 464x624 (grid 52x70) | 0.00167 | 0.00474 | 0.000000 | 0.00362 | 0.00631 |
| KITTI native 375x1242 (grid 33x109) | 0.00071 | 0.00138 | 0.000021 | 0.00149 | 0.00096 |
| ETH3D/courtyard native 1365x2048 (grid 49x73) | 0.00551 | 0.00432 | 0.000000 | 0.00169 | 0.00580 |
| assets/teaser.png square 518 | 0.00487 | 0.00306 | 0.000559 | 0.00190 | 0.07458 |

Re-run on 2026-12-08 on the final build (patch stack 0001-0007). The f16 depth
column across the day's builds: 12-07 `0.00021 / 0.00186 / 0.00066 / 0.00565 /
0.00199`, F16 im2col (§13.3) `0.00016 / 0.00194 / 0.00085 / 0.00564 / 0.00331`,
replicate pad (§13.5, bit-exact) unchanged from that, patch 0005 (§13.6)
`0.00012 / 0.00157 / 0.00068 / 0.00541 / 0.00452`, patches 0006+0007 (§13.7)
`0.00018 / 0.00167 / 0.00071 / 0.00551 / 0.00487`. 0006 is bit-exact and moves
nothing; 0007's F16 rounding of the conv_transpose input costs +0.00006..+0.00035
on this column, i.e. the same order as the 0005 step and nowhere near the gate
floors. q8_0 is unchanged to three decimals except ETH3D (0.00464 -> 0.00580).
The teaser row is the OOD stress case: q8_0 0.0746 against 0.0063 on the
next-worst case. §12.7 proves the mechanism.

### 12.7 The teaser q8_0 outlier: `metric_scale` is a global multiplier

The teaser row's q8_0 depth med_rel 0.07400 is 12x the next-worst case.
`scripts/diag_moge2_teaser.py` decomposes it against the official `infer()`
control flow (`moge/model/v2.py:290-320`), where
`depth = (z_raw + shift) * metric_scale` and `metric_scale` **never** sees the
recovered intrinsics — so an fx error can only move `points`, never `depth`.
(Re-run 2026-12-08 on the F16-im2col build; the `metric_scale` value is
bit-identical to the 12-07 run, only the conv-side depth moved.)

| probe (q8_0, CUDA build) | value |
|---|---|
| `metric_scale` cpp vs torch | 5.510338 vs 5.180341 (rel **0.06370**) |
| depth med_rel, full image | 0.07400 |
| depth med_rel, mask intersection / OUTSIDE the mask | 0.07395 / 0.07415 |
| depth med_rel on near-white / non-white regions | 0.07359 / 0.07428 |
| depth med_rel after dividing out each side's `metric_scale` | **0.00968** |
| ... and after removing a constant offset (p50 +0.01362) | 0.00049 |
| `\|local_points z - depth\|` max | 0.000e+00 |

`metric_scale` is a SINGLE SCALAR multiplied into every depth and point pixel,
so its error lands 1:1 on the whole output. It comes from a 3-layer MLP on the
CLS token followed by `exp()` (`v2.py:204/219`), so the budget is
(CLS token) + (shead weights) + (exp). Fake-quantizing **only** the `shead.*`
weights to q8_0 moves the scale by 0.134% (log-space +0.00133) against the
measured +0.04519: the shead weights explain **3.0%**, the remaining 97% is
q8_0 noise already in the CLS token. Excluding `shead.*` from quantization
would therefore buy almost nothing — it is 2.24 MB of 411.6 MB (0.54%).

The mask inside/outside, the near-white/non-white split and `|z - depth| = 0`
rule out the mask boundary, the background and `force_projection`
respectively.

**CPU beats CUDA by 8x on the same mechanism.** `MoGe2Impl` does not override
`cpu_dequant_prefixes()`, so it inherits the base `{"bb."}`
(`src/vggt_graph.cpp:1102`): the CPU backend stages the q8_0 ENCODER weights as
F32 while CUDA runs the real int8 GEMM. The gate matrix shows the same 8x on
its own frame (q8_0 `scale` rel CPU 0.00177 vs CUDA 0.01409) and the teaser
probe reproduces it (CPU 0.04622 vs CUDA 0.06370).

**Why teaser specifically.** `assets/teaser.png` is 2938x1128 (aspect 2.6)
BICUBIC-squashed to 518x518 with 45.6% near-white and 1.1% near-black pixels.
On ordinary frames the same q8_0 scale rel is 0.00036 (NYUv2), 0.00125 (KITTI)
and 0.00289 (ETH3D): teaser is a 16-128x outlier on the SAME mechanism, not a
different bug.

**Verdict: not a defect.** Gate 6/6 PASS, the official q8_0 bench's worst
non-`fov_x` row is 0.0067, and the mechanism is quantization noise through a
global multiplier — inherent to the q8_0 tier. A possible mitigation is to have
`MoGe2Impl` opt into `dequant_quant_on_cuda()` (pi4 already does, for the same
reason: *"deep stack + massive activations chaotically amplify MMQ's q8_1
activation-quantization noise on degenerate inputs"*), at the cost of losing
the encoder's int8 speedup on CUDA. That is a tier trade-off, not a fix, and is
left as a decision.

### 12.8 A second bug the regression sweep caught

`make_predictions_npz.py` crashed for **every** family: it parsed `meta.json`'s
`layout.depth` as three integers, but `cli.cpp` writes the literal
`"S,<oH>,<oW>"` (the leading `S` is a label for the view axis), so every
invocation raised `ValueError: invalid literal for int() with base 10: 'S'`.
Fixed and regression-tested on all four families (vggt / pi3 / dust3r / moge2)
plus the `--out-size` path. Lesson: a family-detection branch added for one
model must be regression-run on the OTHER families before it is called done —
the failure was in the shared geometry-parsing preamble, not in the new
monocular branch.

## 13. 2026-12-08 — two CUDA staging levers: pi4's scale floor, moge2's F16 im2col

Both landed through two new **prefix hooks** in `VGGTRuntime::stage_weights()`
— `cuda_dequant_prefixes()` (quantized weights -> F32, finer-grained than the
all-or-nothing `dequant_quant_on_cuda()`) and `f16_weight_prefixes()` (F32
weights -> F16, to reach the F16 im2col path) — plus the
`MAPGGML_CUDA_DEQUANT_PREFIXES` and `MAPGGML_NO_F16CONV` A/B knobs. Both hooks
default to **empty**, so every arch that does not override them keeps its
behaviour byte-for-byte; the 12-08 fleet gate shows zero CUDA staging lines for
the six older arches and identical cells for moge2's CPU/Vulkan.

### 13.1 pi4: 326 of the 366 quantized tensors are numerically INERT

pi4's q8_0 CUDA cell used to stage ALL 366 quantized tensors as F32, because
CUDA's MMQ kernels quantize the ACTIVATION to q8_1 online. Per-prefix
attribution on the gate frames (kart, 512x512 S=2, `--tracking`, ref
`/tmp/mapggml/ref/pi4_kart_trk`, torch scale 4.978844) splits them in two:

| prefix staged | tensors | scale rel | local_points med_rel | output vs `none` |
|---|---|---|---|---|
| `none` (native int8 MMQ) | 0 | 0.00497 | 0.00907 | — |
| `enc.blocks` | 108 | 0.00497 | 0.00907 | **bit-identical** |
| `trk.head` | 108 | 0.00497 | 0.00907 | **bit-identical** |
| `mmask.encoder` | 64 | 0.00497 | 0.00907 | **bit-identical** |
| `mhead.` | 23 | 0.00497 | 0.00907 | **bit-identical** |
| `mdec.` | 22 | 0.00497 | 0.00907 | **bit-identical** |
| `enc.projection` | 1 | 0.00497 | 0.00907 | **bit-identical** |
| `ref.network` | 11 | 0.00497 | 0.00907 | geometry differs, scale identical |
| `gdec.` | 22 | **0.00468** | 0.00944 | differs |
| `shead.` | 7 | **0.00765** | 0.01036 | differs (the only regression) |
| **ALLBUT** (all but `shead.`) | 359 | **0.00468** | 0.00945 | differs |
| ALL (the old default) | 366 | 0.00682 | 0.01042 | differs |
| `--f32-accuracy`, any staging | — | **0.00894** | 0.01199 | differs |

Two mechanisms, and only the second one is about accuracy:

1. **The inert 326 are a pure performance lever.** Every weight consumed
   through `w16()`/`w16s()` ends up as `f16(dequant(q8_0))` either way: staged
   F32 it is retyped at load (`finalize_f16_weights`), left quantized it is
   dequantized + cast by an in-graph node. Same values, different place — the
   island grows from 245 weights / 1 MB to 371 / 529 MB at load and the
   per-inference graph casts disappear. That is why `none` is the **slowest**
   variant (163.98 ms) while being bit-identical to `enc.blocks` (155.28 ms).
2. **Only `ref.network` / `gdec.` / `shead.` are numerically active**, and the
   scale is fully determined by `{gdec., shead.}` — ALLBUT's scale equals the
   `gdec.`-only value exactly.

**The floor is the q8_0 WEIGHT error, not the arithmetic.** `--f32-accuracy`
dequantizes every Q8_0-family weight per call and turns TF32 off, i.e. it is
the exact-F32 evaluation of the q8_0 model — and it is the **worst** variant on
these frames (scale 0.00894), while the f32 weight tier reaches 0.00041. So the
0.005-0.009 band is the q8_0 weights themselves and the staging variants only
shuffle it; `shead.` staged being worse than `shead.` in int8 is not a precision
effect that can be reasoned about, which is why the choice is empirical and not
derived. (This supersedes the pre-12-08 hook comment, which blamed MMQ's q8_1
activation noise.)

### 13.2 pi4: what shipped — ALLBUT

`Pi4Impl::cuda_dequant_prefixes()` returns the eight prefixes above (359 of 366
tensors); `shead.` is the only one left in native int8.

| variant | kart scale | kart lp | teaser-pair scale | p50 (12-08) | weight buffer |
|---|---|---|---|---|---|
| ALL (old default) | 0.00682 | 0.01042 | **0.00912** | — | 2.00 GB |
| **ALLBUT (shipped)** | **0.00468** | 0.00945 | 0.01586 | **152.57 ms** | 1.96 GB |
| `enc.blocks` only | 0.00497 | 0.00907 | 0.01328 | 155.28 ms | 1.55 GB |
| `none` | 0.00497 | 0.00907 | 0.01328 | 163.98 ms | 0.89 GB |
| `--f32-accuracy` | 0.00894 | 0.01199 | 0.01402 | — | — |
| CPU cell (reference) | 0.00501 | 0.00665 | 0.02225 | — | — |

Acceptance on the shipped state:

- **Gate 63/63 PASS, 0 FAIL** — twice: `results/gate_matrix_fleet_2026-12-08b.log`
  (the F16-im2col build) and `results/gate_matrix_fleet_2026-12-08c.log` (the
  final build, which only adds the default-off `MAPGGML_NO_F16CONV` knob; its
  moge2 cells are digit-identical to 12-08b and the pi4 q8_0 CUDA cell reproduces
  md5 `80c96cfa6a` / `e1ad5e7d31` bit-for-bit). pi4's six cells are in
  `results/pi4/gate_matrix_pi4_cuda_prefix_2026-12-08.txt`.
  The q8_0 CUDA cell moves scale 0.00682 -> **0.00468** (CPU 0.00501),
  local_points 0.01042 -> 0.00945, pose16 0.00216 -> 0.00214; the five other
  cells are unchanged.
- **Official protocol, 130 sets** (`results/pi4/bench_official_eth3d_pi4_q8_0_cudaprefix.md`):
  `metric_scale_abs_rel` 0.208470 -> **0.208358**, `pointmaps_abs_rel`
  0.047853 -> 0.047852, `pointmaps_inlier_thres_103` 0.692205 -> 0.692197,
  `center_err` 3.283158 -> 3.283223; every other row identical to the 6th
  decimal. No regression.
- **Speed, same session** (12-08, GPU otherwise idle): torch fp32 179.3 ms,
  cpp q8_0 **152.57 ms = 1.18x**, f16 152.39 ms. The 11-27 table's 171.0 ms was
  a heavier session. The ALL-vs-ALLBUT pair (160.83 vs 161.53 ms) was measured
  while the fleet gate was occupying the GPU, so it is only good to ~1%: the
  staging choice costs nothing measurable, and the 11.4 ms (7.5%) win over
  `none` comes from the inert-326 cast move, not from the scale.

**The teaser identical-frame pair moves the other way** (all-staged 0.00912 ->
ALLBUT 0.01586), still better than that pair's CPU cell (0.02225). Both
directions are inside the 0.005-0.016 band that §13.1 shows is weight-bound, so
the honest reading is: ALLBUT sits at the low end on the gate frames, and the
ordering is input-dependent. A genuinely lower scale needs a better weight
tier (the retired f32 GGUF, 0.00041), not a different staging.

### 13.3 moge2: the F16 im2col island

`nsys` on the q8_0 CUDA build (518x518 S=1, single inference 49.7 ms):

| share | time | instances | kernel |
|---|---|---|---|
| **31.3%** | 15.55 ms | 58 | `im2col_kernel<float,float>` |
| 15.4% | 7.68 ms | 29 | cutlass `s1688gemm` |
| 9.6% | 4.79 ms | 145 | `concat_cont` |
| 9.3% | 4.62 ms | 144 | `mul_mat_q` |
| 8.6% | 4.29 ms | 9 | `conv2d_transpose` |

The `concat_cont` row was left unattributed here and later misread as the neck's
uv concat; it is in fact `pad_replicate_moge`, and §13.5 replaces it with a
single pad kernel.

The im2col kernel's **dst type** drives its write traffic, so an F16 dst halves
it and drops the f16->f32->f16 round trip. `MoGe2Impl` therefore stages the
ConvStack weights F16 (`f16_weight_prefixes()` = `neck.` / `phead.` / `mhead.`)
and routes them through `conv_2d_p16_moge`, whose `ggml_mul_mat` dst stays F32
on purpose (`ggml_mul_mat` always returns F32; retyping it would need the CUDA
cuBLAS F16-dst patch 0022, pi4's lever — this path stays independent of it).
Biases and the resamplers' conv_transpose weights stay F32: `ggml_add` does not
type-check (an F16 bias under an F32 activation asserts in binbcast) and
`ggml_conv_transpose_2d` is F32-only. Range is safe — dumped `neck_in0` absmax
21.5, encoder taps 71, three orders below the f16 max 65504 (unlike pi4's
encoder stream, max 129739, which needed the scaled-highway treatment).

**The first attempt measured nothing** (52.4 -> 52.5 ms): the exclusion rule
`name.find(".resamplers.")` also caught the resamplers' `.1.weight`, an ordinary
3x3 conv that is the **largest** im2col in the graph (592x592 at ConvStack
level 4), leaving 17 F32 im2cols worth 10.4 ms. Narrowing the rule to
`.resamplers.` + `.0.weight` took the staged set from 41 to 62 weights.

Clean same-binary A/B (`MAPGGML_NO_F16CONV`, interleaved rounds, GPU idle):

| tier | F16 conv (shipped) | F32 conv (control) | delta | torch fp32 |
|---|---|---|---|---|
| q8_0 | **43.65 ms** | 48.42 ms | **-9.9%** | 45.2 ms |
| f16 | **51.87 ms** | 56.62 ms | **-8.4%** | 45.2 ms |

Both rounds of the interleaved A/B agreed to 0.05 ms. Against the official
torch `infer()` the shipped q8_0 tier is now **1.04x faster** (43.65 vs 45.2 ms)
where the 12-07 build was 1.27x slower (58.1 ms) — §12.5's table is the
pre-island measurement. (§13.5 later took the same build to 40.16 ms by
replacing the replicate pad's concat chain; the two levers are independent.)

Accuracy cost, gate cells (CPU/Vulkan bit-for-bit unchanged):

| cell | local_points | depth | mask | fx | scale |
|---|---|---|---|---|---|
| f16 CUDA (12-07 -> 12-08) | 0.00109 -> 0.00130 | 0.00051 -> 0.00170 | 0.00045 -> 0.00053 | 0.00065 -> 0.00053 | 0.00121 -> 0.00121 |
| q8_0 CUDA (12-07 -> 12-08) | 0.01520 -> 0.01524 | 0.01977 -> 0.02040 | 0.00124 -> 0.00126 | 0.00471 -> 0.00531 | 0.01409 -> 0.01409 |

6/6 PASS, both tiers still far inside their thresholds (f16 depth gate 0.0032,
q8_0 depth 0.03). The `scale` column does not move at all: the scale head is a
CLS-token MLP, not a conv.

### 13.4 moge2: what was measured and NOT shipped

Staging the encoder as F32 as well (`bb.` on CUDA, the same lever pi4 uses)
buys 7.7x on the scale (0.014087 -> 0.001837, depth 0.02040 -> 0.00467,
local_points 0.01524 -> 0.00195) but costs 22.8% latency — 43.65 -> **53.62 ms**
on an idle GPU, i.e. back to 1.19x SLOWER than torch's 45.2 ms. Since the task
is speed parity with upstream, it is **not** shipped; the mechanism is unchanged
from §12.7 (97% of the scale error is q8_0 noise already in the CLS token, the
`shead.*` weights explain 3.0%). `MAPGGML_CUDA_DEQUANT_PREFIXES=bb.` reproduces
it on demand (raw: `results/moge2/ab/latency_ab_bb_staging_518x518x1_CUDA0.json`).

### 13.5 moge2: the replicate pad was 144 of the graph's 146 concat nodes

Re-profiling the §13.3 build put `concat_cont` at 4.83 ms (10.0%, **146**
instances) and `cpy_scalar` at 1.78 ms (149 instances). The first report blamed
the neck's uv concat — that was **wrong**. `--dot` on the graph settles it:

```
$ grep -c 'concat(x, y)' m2.dot        -> 146
$ # shape histogram of those 146:
  44 x [76,76,256]  [76,75,256]  [76,74,256]  [75,74,256]   # level 1
  44 x [150,150,128] [150,149,128] [150,148,128] [149,148,128]  # level 2
  44 x [298,298,64] [298,297,64] [298,296,64] [297,296,64]   # level 3
  12 x [594,594,64] [594,593,64] [594,592,64] [593,592,64]   # level 4
   1 x [37,37,1026]   # the neck uv concat
   1 x [1024,1370]    # the encoder cls concat
```

Every group of four is one `pad_replicate_moge` call: ggml's conv2d zero-pads,
so the REPLICATE ring was materialised as `concat(concat(left,x,0),right,0)`
then `concat(concat(top,mid,1),bot,1)` — four **full-tensor** concats plus four
edge conts per conv3x3. A single ring at level 4 is 594x594x64 = 90 MB, so the
chain moves ~720 MB where one kernel moves 180 MB.

ggml already had the right vehicle: `GGML_OP_PAD` carries a mode in
`op_params[8]` (0 = zero, 1 = circular, `pad_f32` wraps with `wrap_around`).
Patch **0004** adds a third mode, replicate = edge clamp, and
`ggml_pad_ext_replicate()` on top of `ggml_pad_ext()` — no new op enum, no new
file. It is **CUDA-only by design**: the CPU op is a zero/circular template pair
and the Vulkan shader reads `op_params[8]` as a circular flag, so the builder
keeps the concat chain on both and their output stays byte-for-byte unchanged.
`MAPGGML_NO_PADREP` is the same-binary control arm.

Equivalence is bit-exact by construction (pure gather, no arithmetic) and was
verified, not assumed — all four outputs hash identically:

| output | pad kernel | concat chain |
|---|---|---|
| depth | `443999dc6929` | `443999dc6929` |
| local_points | `02e4124f9eb2` | `02e4124f9eb2` |
| mask | `9e7174dc51c3` | `9e7174dc51c3` |
| scale | `f80f24887955` | `f80f24887955` |

Clean same-binary A/B (interleaved rounds, GPU idle):

| tier | pad kernel (shipped) | concat chain (control) | delta | torch fp32 |
|---|---|---|---|---|
| q8_0 | **40.16 ms** | 43.66 ms | **-8.0%** | 45.2 ms |
| f16 | **48.45 ms** | 51.97 ms | **-6.8%** | 45.2 ms |

Re-profiled after: `concat_cont` is **gone**, `pad_f32` is 36 instances /
1.34 ms (3.2%), and `cpy_scalar` fell from 149 to 77 instances (1.78 -> 1.06
ms). Net 4.21 ms. `verify_ggml_patch_stack.sh` replays 0001-0004 from HEAD
byte-identically (`RESULT: PASS`).

Cumulative against the official torch `infer()` (45.2 ms), q8_0 CUDA:
58.1 ms (12-07, 1.27x slower) -> 43.65 (F16 im2col, 1.04x) -> **40.16 ms
(pad, 0.89x — 11% faster)**. The gate cells are untouched (the op is
bit-exact), so 6/6 stays PASS with the same numbers.

**What is left** (same profile, post-pad): `im2col_kernel<float,__half>` is
38.3% (15.78 ms, 53 instances), `mul_mat_q` 11.2%, `conv2d_transpose_ks` 10.3%
(4.22 ms, 9 instances). Note 0001 already carries **im2col F16 src** and the
**conv_transpose k==s fast path**, so the cheapest next lever is making the
replicate pad emit F16: im2col would then read half the bytes for free. The
cost is precision — the conv input would stop being F32 — so it is a
speed/accuracy trade that needs its own gate, not a free win like this one.

**That pad-F16 idea was costed and dropped** (re-derived, not just dropped):
ggml's `GGML_OP_PAD` is src-type-preserving, so an F32 conv input cannot pad
to an F16 output without an extra cast kernel in front of it. At level 4 that
cast moves 90 MB read + 45 MB write = 135 MB, while the im2col read saving is
only 45 MB (the 3x3 window already amortises the read through cache, and the
*write* — 9x the input, already F16 — dominates). Net loss, so the profile's
im2col row stays as it is.

### 13.6 moge2 f16 tier: the F16 weights were widened to F32, and that is the whole gap

After §13.5 the f16 tier was still **1.07x slower** than torch (48.45 vs 45.2
ms) even though the q8_0 tier was at 0.89x. Both tiers share the same conv
island, so the gap had to be in the linears. Profiling the f16 tier directly:

| share | time | instances | kernel |
|---|---|---|---|
| 34.8% | 19.63 ms | 53 | `im2col_kernel<float,__half>` |
| **31.7%** | **17.88 ms** | **159** | **`cutlass s1688gemm` — TF32** |
| 9.0% | 5.09 ms | 9 | `conv2d_transpose_ks<__half>` |
| 6.2% | 3.49 ms | 342 | `k_bin_bcast op_add` |

`s1688gemm` is the **TF32** tensor-core GEMM. The cause is one line in
`stage_weights()`: every GGUF-F16 tensor is widened to F32 so the f16 tier is
bit-identical to the f32 tier. That trades the F16 tensor-core path for TF32
— and the operand precision with it, since TF32 carries 10 mantissa bits
against F16's 11.

**First attempt — keep the F16 weights F16** (`f16_native_prefixes()`, CUDA
only, 147 tensors = `bb.`'s 144 encoder linears + `shead.`'s 3). It **failed
the gate**: lp 0.00488, fx 0.002731, scale 0.004778. Attribution by prefix
isolated it: `shead.` alone (a small MLP) got **better** (lp 0.00105), `bb.`
alone (24 blocks of 1024/4096-wide linears) was the entire regression.

**Root cause — FP16 accumulation, not operand precision.** ggml pins
`CUBLAS_COMPUTE_16F` in `batched_mul_mat_traits<GGML_TYPE_F16>`: an F16 x F16
GEMM accumulates in **FP16**. Upstream only escapes that through
`prefer_f32_output`, which fires on Volta / RDNA4 / CDNA and therefore never
on this SM 8.9 part. **ggml patch 0005** selects `CUBLAS_COMPUTE_32F` (FP32
accumulator, operands still F16 — the native Ampere/Ada tensor-core mode, no
throughput cost), plus a uniform `get_compute_type()` accessor on all three
traits, since a dependent `traits::compute_type()` cannot be parsed while one
specialisation exposes it as a variable.

| arm (moge2 f16 CUDA) | lp | depth | fx | scale | gate |
|---|---|---|---|---|---|
| F16 weights, FP16 accum (upstream) | 0.00488 | 0.00225 | 0.002731 | 0.004778 | **FAIL** |
| F16 weights, **FP32 accum (shipped)** | **0.00016** | **0.00012** | 0.000265 | **0.000099** | PASS |
| widened F32 weights, FP32 accum | 0.00117 | 0.00115 | 0.000024 | 0.001209 | PASS |

The shipped arm is **8x better than the widened baseline** (lp 0.00130 ->
0.00016, scale 0.001209 -> 0.000099) *and* faster. So the F16 operand was
never the problem — the accumulator was, and fixing it makes the F16 weights
strictly better than the TF32 path they replace.

**Speed, same session as the torch baseline** (three-way, GPU idle):

| | p50 | vs torch |
|---|---|---|
| torch fp32 `infer()` | 45.70 ms | — |
| **cpp f16** | **45.63 ms** | **0.998x** |
| cpp q8_0 | 42.93 ms | 0.939x |

A/B on the lever itself (interleaved rounds): f16 46.21 vs 52.12 ms
(**-11.3%**); q8_0 44.26 vs 45.58 ms (-2.9%, its conv island shares the same
traits). The f16 buffer also drops 1.27 GB -> 0.67 GB, because the encoder
linears are no longer duplicated at F32.

**Why the patch is opt-in (`MAPGGML_F16_GEMM_ACC32`, set by
`MoGe2Impl::configure_backend_env`)** — FP32 accumulation is *not* universally
better. pi4's F16 activation island writes its dst F16 through 0001's
`direct_out` path, and switching that to FP32 accumulate moved the recovered
metric scale **0.00468 -> 0.01538 (3.3x worse)** and lp 0.00945 -> 0.01332.
pi4's floor is calibrated against the FP16 accumulator, and the §13.2 scale
target is a CPU match, so the default stays upstream and pi4's q8_0 CUDA cell
reproduces md5 `80c96cfa6a` / `e1ad5e7d31` bit-for-bit.

Two traps worth recording for the next person:

- **`setenv` from the builder does not reach an `inline static` data member.**
  The first version read the env in a `static inline const ... = []{ getenv }()`,
  which is dynamically initialised *before* `main()` — the opt-in could never
  turn on and the tier silently stayed on FP16 accumulation (identical to a
  FAIL). It has to be a function with a function-local `static`.
- **cuBLAS silently downgrades the accumulator when C is F32.** Letting cuBLAS
  write the F32 dst directly out of an F16-operand / FP32-accumulate GEMM
  removes the F16 `dst_temp` + `to_fp32_cuda` round trip
  (`convert_unary<__half,float>`, 1.74 ms over 197 instances) — but cuBLAS
  then selects `ampere_s1688gemm_fp16_..._tn`, a kernel **without** the `f2f`
  marker, i.e. FP16 accumulation again: lp 0.00016 -> 0.00144, scale
  0.000099 -> 0.001529. `CUBLAS_COMPUTE_32F_PEDANTIC` recovers only part of it
  (lp 0.00061, fx 0.000826). The "free" 1.74 ms is an FP16-accumulate
  regression in disguise, so it is **not** shipped.

`verify_ggml_patch_stack.sh` replays 0001-0005 from HEAD byte-identically
(`RESULT: PASS`).


### 13.7 moge2: im2col was never bandwidth bound, and the k==s conv_transpose is a GEMM

The §13.6 build left three named bottlenecks on the f16 tier: `im2col<float,
__half>` 34.7%, `conv2d_transpose_ks<__half>` 9.3%, `k_bin_bcast op_add` 6.2%.
The im2col share had been read as "already at the bandwidth bound, the store is
F16". **It is not.** Dividing the dot-traced traffic (4330.5 MB: 1013.3 MB of
src reads + 3317.2 MB of F16 dst writes) by the measured 15.84 ms gives
**273 GB/s** on a part with ~1000 GB/s — 27% of peak. Two patches follow, both
generic and CUDA-only; the `op_add` share is left alone (see below).

#### 13.7.1 patch 0006 — adjacent-iow tiling: the reads, not the store

`im2col_kernel` gives one block exactly ONE `(iow, ioh)`. Its 576 threads
(64 input channels x 9 taps on the 3x3 moge2 shapes) gather 576 src elements
spread over 64 channel planes 1.41 MB apart, so the 9x window reuse never
reaches L1 and every tap misses to L2.

The first hypothesis was the store: with `T=half` a warp writes 64 B = 2 L2
sectors, half the bytes per transaction of the `T=float` path. Vectorising the
store (V dst elements per thread, the dst offset being affine in the index)
falsified it — `V=2` reached only 388 GB/s, and `V=2/TP=2` was **slower** than
`V=1/TP=4` on every 3x3 shape (880 vs 741 us on the largest). What actually
moves it is giving a block 4 adjacent `iow`: with `s0==1` the taps of those
`iow` land on consecutive src elements of the SAME cache line, so the 9x reuse
becomes real.

| shape (518x518 S=1) | baseline | V=1 TP=4 | speedup |
|---|---|---|---|
| 3x3 src{594,594,64} -> dst[576,592,592] x3 | 1826 us (271 GB/s) | **741 us (667 GB/s)** | 2.46x |
| 3x3 src{298,298,64} -> dst[576,296,296] x11 | 459 us (269 GB/s) | **188 us (658 GB/s)** | 2.44x |
| 3x3 src{150,150,128} -> dst[1152,148,148] x11 | 206 us (301 GB/s) | **81 us (767 GB/s)** | 2.55x |
| 3x3 src{76,76,256} -> dst[2304,74,74] x11 | 103 us (304 GB/s) | **42 us (738 GB/s)** | 2.43x |
| 1x1 src{592,592,32} -> dst[32,592,592] x4 | 176 us (381 GB/s) | **61 us (1110 GB/s)** | 2.91x |

**Bit-exact** — the same elements are read per dst slot and stored
individually, no arithmetic is reordered or fused. Verified end to end: moge2
f16 CUDA md5 for `local_points` / `depth` / `mask` / `scale` are
`71829fa9f5…` / `88af0e2477…` / `04107539bc…` / `fcf5cc91f2…` **with and
without** the patch (`MAPGGML_NO_IM2COL_TP4=1` is the control arm). Only
`s0==1` is routed through it. Fleet gate **63/63 PASS** with the patch on
(`results/gate_matrix_fleet_2026-12-08f.log`).

Shipped end-to-end, same session, GPU idle: **f16 43.3 -> 35.3 ms (-18.5%)**,
**q8_0 40.8 -> 32.9 ms (-19.6%)**.

#### 13.7.2 patch 0007 — k==s conv_transpose IS four GEMMs

With `k==s` every output element is fed by exactly one input pixel, so the
`conv2d_transpose_ks_kernel` degenerates into a per-output-pixel `c_in`-long dot
product: 1 thread per output element, 1024/256/128 serial iterations, both
operands strided by a whole plane. Measured 4.24 ms over 9 instances =
**3.4 TFLOPS**, 1/24 of what the same shapes reach through cuBLAS.

But with `oh = 2*ih+kh`, `ow = 2*iw+kw`, phase `p = kh*2+kw`:

```
O[co, oh, ow] = sum_ci X[ci, ih, iw] * W[co, ci, kh, kw]
O_p[co, pix]  = sum_ci Wp[p][co, ci] * X[ci, pix]          pix = (n, ih, iw)
```

`X` is ALREADY `[Cin, NP]` row-major (ggml ne0=iw, then ih, then ci, then n);
`W` needs a one-off repack to `[p, Cout, Cin]` because its ne layout
`{kw, kh, Cout, Cin}` interleaves the phase into the fastest axis. cuBLAS then
sees three row-major operands as column-major transposes:
`O_p^T[NP,Cout] = X^T[NP,Cin] . Wp[p]^T[Cin,Cout]`, all `CUBLAS_OP_N`, `lda=NP`,
`ldb=Cin`, `ldc=NP`. A scatter interleaves the four phase planes into the
output layout.

| shape | shipped ks kernel | 4x cuBLAS GEMM | speedup |
|---|---|---|---|
| x{37,37,1024} -> {74,74,256} | 629.1 us | **91.2 us** (31.5 TFLOPS) | 6.90x |
| x{74,74,256} -> {148,148,128} | 341.8 us | **50.5 us** | 6.76x |
| x{148,148,128} -> {296,296,64} | 386.6 us | **66.4 us** | 5.82x |

Shipped end-to-end (10 symmetric alternating runs, `MAPGGML_NO_CONVT_GEMM=1`
control, min of the p50s): **q8_0 32.76 -> 29.37 ms (-3.39 ms)**, **f16 37.71 ->
33.51 ms (-4.20 ms)**. nsys confirms `conv2d_transpose_ks_kernel` is gone
entirely and the helpers cost 0.157 ms (scatter) + 0.064 ms (cast) + 0.059 ms
(repack) over 9 instances.

**NOT bit-exact, and this is the one precision cost of the two patches.** `X`
is rounded to F16 before the GEMM (the ks kernel keeps it F32); accumulation
stays FP32 via `CUBLAS_COMPUTE_32F`. The microbench measured mean rel
1.7e-3..3.2e-3 against the ks kernel. moge2 f16 CUDA moves

| | patch 0006 | patch 0006+0007 | gate |
|---|---|---|---|
| local_points | 0.00016 | 0.00028 | < 0.003 |
| depth | 0.00012 | 0.00062 | < 0.0032 |
| intrinsics fx | 0.000265 | **0.000789** | < 0.001 |
| scale | 0.000099 | 0.000099 | < 0.004 |

— still 6/6 PASS, but the fx headroom drops from 74% to 21%. The F16 operand
is the right choice anyway: TF32 (the F32-operand alternative) has 10 mantissa
bits to F16's 11, so keeping `X` F32 through a TF32 GEMM would be *less*
accurate, not more.

#### 13.7.3 what is deliberately left alone

`k_bin_bcast op_add` (3.54 ms, 342 instances) is **already at the hardware
limit**: the dot graph carries 9.58 GB of add traffic (221 x `[1024,1370]`
encoder bias/residual adds alone are 3.7 GB), i.e. 2.7 TB/s of L2/DRAM mixed
bandwidth. Nothing here is a kernel problem; the only lever is deleting the
traffic by fusing the bias into a cuBLASLt `CUBLASLT_EPILOGUE_BIAS` epilogue,
which needs a new ggml op and is not attempted in this round.

`verify_ggml_patch_stack.sh` replays 0001-0007 from HEAD byte-identically
(`RESULT: PASS`), and neither 0006 nor 0007 changes any earlier patch's
per-patch reverse-check status (measured before/after on a temp worktree).
