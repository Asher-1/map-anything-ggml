# pi4 evaluation report — C++ ggml vs official PyTorch

> Official torch fp32 forward (`example.py` path, ImageNet norm inside the
> forward) vs cpp `pi4-{f16,q8_0}.gguf` · RTX 4090 · every number measured
> by this repo's own scripts, no hand-copied figures.
>
> **Current state: 2026-11-28** (ggml patch stack 0001-0003). §1, §2.2, §3, §4
> and §5.0 were re-measured on the current binary; the gate matrix and the CPU
> latency row were re-run on 2026-11-28 after the CPU quant path was fixed at
> the root (see §5.0); the f32 GGUF was retired the same day (local + HF) —
> its measured columns below are kept as the record, and the f32 probe is
> regenerated on demand with `convert_pi4_to_gguf.py --outtype f32`. §5-§5.20 are the per-lever
> history of phase 2 (2026-11-21..25): their verdicts stand, their absolute
> latencies are superseded by §5.0. The 2026-11-26/27 levers (lev15-lev24) are
> archived under [results/pi4/](../../results/pi4/) — one directory per lever
> with the raw A/B jsons, the gate log and a README stating the verdict — and
> listed in §5.0.
>
> pi4 = π⁴ (yyfz233/Pi4): 4D scene geometry with METRIC scale recovery —
> custom ViT encoder (18 blocks, periodic 2D rotary, dual-scale projection)
> + 16-step gated geometry decoder + camera/metric/point heads + a FlexGEMM
> **sparse 3D-conv UNet depth refiner** (3 iterations, data-dependent
> active sets).

## 1. Summary

| Dimension | Result |
|---|---|
| Gate matrix (f16/q8_0 x CPU/CUDA/Vulkan; the same log carries three f32 cells of the tier retired that day) | **6/6 shipped cells PASS, re-gated 2026-11-28** (q8_0: pose16 med_rel 0.00750 / local_points 0.00665 / conf 0.00531 / scale 0.00501 on CPU, 0.01042 / 0.00366 / 0.00682 on CUDA, 0.02317 / 0.00616 / 0.02980 on Vulkan; log [results/pi4/gate_matrix_log_2026-11-28.txt](../../results/pi4/gate_matrix_log_2026-11-28.txt); thresholds unchanged since the 2026-11-21 calibration to the measured floors, see §5.2; **K tier stops at q8_0** — q6_K / q5_K fail the gate 0/3 each, §2.2) **+ tracking gate 9/9 in the same log** (tracks/visibility/conf/dynamic_mask/tracks_3d, §4.1) |
| Weights | **all 1559 official tensors converted AND consumed** (699 geometry + 860 tracking: motion_decoder/tracker/motion_mask, ~135M params); the tracking C++ graphs are complete (§4.1) — the geometry path is bit-exact unchanged with `--tracking` on/off (7/7 outputs) |
| Official ETH3D 130 sets (MapAnything protocol, two-sided) | cpp f16 vs torch: pointmaps 0.048321/0.048071 (-0.5%), depth 0.037086/0.036774 (-0.8%), ATE 0.011890/0.011814 (-0.6%), AUC@5 63.85/63.69, rotation 1.347/1.350; metric_scale 0.197143/0.207679 (+5.3%, §3) — re-measured 2026-11-27 |
| Layer-by-layer parity | encoder rel 0.54% (bf16-autocast floor); refiner graph B vs torch **1e-3** with identical inputs (REFDIR isolation) |
| Viewer export | `pi4_scene_v1` **structurally identical** to the official `example.py` scene.json; served viewer renders 299.5k points, 0 console errors; **tracking verified in-browser** (tracks.ply + motion-mask layers, §6) |
| Speed (512x512 S=2 P50, 2026-11-27; CPU row 2026-11-28) | geometry: **CUDA f16 171.5 ms / q8_0 171.0 ms vs torch 183.7 ms (1.07x)**, Vulkan 189.9 / 187.7 ms, CPU f16 14.6 s; with tracking: **CUDA f16 628.3 ms vs torch 593.1 ms (0.94x)**, Vulkan 667.0 ms. The first port took 2416.7 ms on CUDA (2026-11-21) — 14.1x to date; the largest remaining stage is the refiner (81 ms), now compute-bound (§5.0) |

## 2. End-to-end accuracy

### 2.1 Quantization x backend heatmap (pose16 max_abs, all PASS)

![pose error heatmap](pose_error_heatmap.png)

### 2.2 Quantization Pareto (file size vs local_points med_rel vs pose16 max)

![quant pareto](quant_pareto_3d.png)

- f16 1.24 GB / q8_0 0.89 GB (f32 2.00 GB retired 2026-11-28: the official
  weights are F32 but the official forward runs bf16 autocast, and the f16
  tier's weight rounding sits below that noise); the metric head is
  quant-sensitive: scale rel grows 0.9% (f32 probe) -> 1.6% (q8_0) -> **12% (q6_K)**
  — a 12% metric-scale error defeats the point of a metric model, so the K
  tier stops at q8_0 (the measured q6_K file is not smaller either: 0.89 GB).
- **q6_K re-gated and q5_K measured for the first time (2026-11-28)**, on
  the gate matrix's own kart S=2 512 frames with the shipped thresholds
  (q8_0 control 3/3, digit-identical to the 11-28 log). Both 0/3, CPU /
  CUDA / Vulkan: q6_K pose16 med 0.123 / 0.133 / 0.124, local_points 0.069 / 0.069 / 0.083
  (thr 0.047), scale rel 0.080 / 0.085 / 0.065 (thr 0.045), tracks_2d mean 24.7 / 25.4 / 25.2 (thr 3.6);
  q5_K pose16 0.038 / 0.065 / 0.058, local_points 0.126 / 0.153 / 0.140,
  tracks_2d mean 17.7 / 19.4 / 19.2, tracks_3d mean 0.345 / 0.411 / 0.402 (thr 0.15) — raw log
  [results/pi4/gate_matrix_pi4_k_tiers_2026-11-28.log](../../results/pi4/gate_matrix_pi4_k_tiers_2026-11-28.log).
  Not monotonic in bit width (q5_K: better pose / scale / tracking, 2x
  worse local_points), both far outside the gate. Size is no argument
  either: q6_K 0.89 GB (+0.3% vs q8_0), q5_K 0.85 GB (-4.9%): 122.2M of pi4's 498.9M parameters are non-Linear tensors (conv / refiner / norm) that stay F32 in every quant tier, and 29.5M Linear parameters in 98 tensors have a row width that is not a multiple of 256, so the 256-block K-quants reach 347.2M parameters where q8_0's 32-block reaches all 376.7M. 130-set table in §3.
- **q8_0 is the recommended quant** (0.89 GB; within 1.2% of the torch
  reference on pointmaps / depth / ATE, §3).

### 2.3 Parity scatter (cpp f16 vs torch f32, sampled points)

![parity scatter](parity_scatter.png)

Full gate numbers in [results/pi4/](../../results/pi4/) and
[gate_matrix.md](../../results/gate_matrix.md).

## 3. Official ETH3D protocol (130 sets, 512x336, two-sided)

| Metric | torch f32 | cpp f32 (retired) | cpp f16 | cpp q8_0 |
|---|---|---|---|---|
| pointmaps_abs_rel | 0.048321 | 0.048481 | 0.048071 | 0.047853 |
| z_depth_abs_rel | 0.037086 | 0.037015 | 0.036774 | 0.036651 |
| pose_ate_rmse | 0.011890 | 0.011859 | 0.011814 | 0.011751 |
| pose_auc_5 | 63.846 | 63.846 | 63.692 | 63.846 |
| rot_err_deg | 1.347 | 1.299 | 1.350 | 1.302 |
| metric_scale_abs_rel | 0.197143 | 0.202741 | 0.207679 | 0.208470 |

Re-measured 2026-11-27 on the current binary (ggml patch stack 0001-0003).
Raw tables: [f32, retired](../../results/pi4/bench_official_eth3d_pi4_f32.md),
[f16 with the torch column](../../results/pi4/bench_official_eth3d_pi4.md),
[q8_0](../../results/pi4/bench_official_eth3d_pi4_q8_0.md); q6_K and q5_K are
measured negatives kept for the record and not shipped (§2.2; 130 sets,
cpp-only, 2026-11-27 / 2026-11-28):

| metric | torch | f16 | q8_0 | q6_K | q5_K |
|---|---|---|---|---|---|
| pointmaps_abs_rel | 0.048321 | 0.048071 | 0.047853 | 0.049953 | 0.052849 |
| z_depth_abs_rel | 0.037086 | 0.036774 | 0.036651 | 0.037540 | 0.039752 |
| pose_ate_rmse | 0.011890 | 0.011814 | 0.011751 | 0.012421 | 0.013025 |
| pose_auc_5 | 63.846154 | 63.692308 | 63.846154 | 61.384615 | 57.230769 |
| rot_err_deg | 1.347133 | 1.349867 | 1.301892 | 1.409470 | 1.538630 |
| metric_scale_abs_rel | 0.197143 | 0.207679 | 0.208470 | 0.207448 | 0.169854 |

q5_K vs f16: pointmaps +9.9%, depth +8.1%, ATE +10.3%, AUC@5 -6.46 points, rotation +14.0%; it is worse than q6_K on
all five geometry / pose metrics (q6_K vs f16: pointmaps +3.9%, depth +2.1%, ATE +5.1%, AUC@5 -2.31 points, rotation +4.4%). The
vs-GT metric scale is the only number q5_K improves — an error that
happens to shift toward GT, not a property of the tier.

- cpp f16 vs torch: pointmaps -0.5%, depth -0.8%, ATE -0.6%, rotation +0.2%.
  The sub-1% differences on both sides of torch are quantization noise, not
  a cpp gain.
- Pi4's own metric-scale error vs GT (~0.20 on ETH3D indoor/outdoor mix) is
  a MODEL property — torch and cpp agree on it to 5.3% (0.1971/0.2077); the
  split of that offset between the torch side and cpp's own f32 -> f16 step
  is in `models/MODEL_CARDS.md` §3.9.
- Paper protocol: Pi4 defines none for this repo's ETH3D setup — "—
  (official protocol)" (vggt-omega precedent).

![official metrics](recon_metrics_comparison.png)

## 4. Real-scene reconstruction (courtyard, 2 views)

Re-measured 2026-11-27; raw table (all 12 metrics):
[recon_comparison.md](recon_comparison.md). avg_dis scale-aligned, repo
protocol — the alignment is NOT skipped for this metric model.

| Metric | torch | f16 | q8_0 |
|---|---|---|---|
| depth AbsRel | 0.020717 | 0.021404 | 0.021457 |
| depth RMSE | 0.020211 | 0.021022 | 0.021059 |
| chamfer | 0.013396 | 0.014202 | 0.014346 |
| F-score | 0.982510 | 0.982944 | 0.982723 |
| pose diff vs torch (deg / m) | — | 0.0000 / 0.114 | 0.1146 / 0.198 |

f16 vs torch: AbsRel +3.3%, RMSE +4.0%, chamfer +6.0%, F-score +0.04%.
Rotation agrees to 0.11 deg; the translation differs by 0.11-0.20 m in
metric frames — the depth metrics above are scale-aligned and do not carry
that offset.

![recon depth](recon_depth_comparison.png)

![recon pointcloud](recon_pointcloud_comparison.png)

## 4.1 Tracking parity and gate (phase 2, 2026-11-22)

All three tracking heads are ported and gated; `--tracking` writes
`.tracks/.visibility/.track_conf/.dynamic_mask/.tracks_3d/.motion`.

| Head | f32-vs-f32 probe parity | decisive evidence |
|---|---|---|
| MotionDecoder (8 steps + modulation) | med 0.004 / cos 0.99999 | per-step dumps vs official hooks |
| Tracker (4-step corr + convex upsample) | tracks cos 0.999998, vis/conf cos 0.99999 | official-formula numpy replay of cpp inputs == cpp upflow/upinfo BIT-EXACT; residual = upstream conv fp noise x unfold*2 |
| MotionMask (16-block Hiera + FPN + upscaling) | dynamic_mask cos 0.99996, mean 8.1e-5 | 16 blocks + FPN + upscaling all cos 0.9995+ after 3 bug fixes |
| lift_tracks (host bilinear) | tracks_3d(valid) cos 0.99839, NaN-mask agree 0.99954 | out-of-frame NaN contract matches official grid_sample |

MotionMask bugs found by the replay chain (AGENTS pitfalls #13-15):
1. **C++ negative modulo**: `-64 % 14 = -8` (Python floors to 6) shrank the
   win-14/7 window grids 25→16 windows (blk4-15 cos 0.65); the dump SIZE
   (3136 vs 4900 rows) was the decisive clue. Fix: `(win - H % win) % win`.
2. **FPN merge condition**: official top-down merge fires ONLY at index 2
   (index 3 has previous=None); merging at index 1 too polluted middle
   (cos 0.156) while fine stayed perfect.
3. **Upscaling operator order**: official adds the skip BEFORE the
   norm/activation (`up[1](up[0](x) + s1)`); LN(up0)+s1 gave cos 0.9914
   with every weight correct — exposed by feeding the spy's OWN up0+s1
   through the official ChannelLayerNorm (bit-exact match).

Tracking gate (2026-11-22 matrix): 9/9 PASS (f32/f16/q8_0 x cpu/cuda/vulkan, kart S=2 512, vs
the bf16-autocast spy ref). Thresholds = worst measured floor x >= 1.4,
**flat across quants** — the floor is dominated by the bf16 reference
trajectory divergence through the tracker's unfold*2, not weight quant
(q8_0 tracks mean 1.32-1.81 sits BETWEEN f32's 1.28-2.50 and f16's
1.30-2.49; a geometry-style 3x quant multiplier would be dishonest).
Worst floors: tracks_2d mean 2.50/max 87.3 (vulkan f32), visibility mean
0.0104, track_conf 0.0079, dynamic_mask 0.0066, tracks_3d mean 0.102 /
NaN-agree 0.9975. Full derivation in cmp_gate_matrix.py's pi4 comment.
Geometry regression: tracking on/off outputs BIT-EXACT 7/7 (pose/pose_raw/
depth/conf/local_points/points/scale), repeated runs bit-exact.

## 5.0 Current speed (512x512 S=2, P50 latency, 2026-11-27; CPU row 2026-11-28)

Same session as the fleet latency table (`models/MODEL_CARDS.md` §1.1):
`benchmarks/bench_latency.py` in-process, 10 repeats / 3 warm-up on CUDA and
Vulkan, 3 / 1 on CPU, on the shared desktop RTX 4090 (desktop load present —
not exclusive). torch = the official `example.py` fp32 path (baseline
2026-11-21, `bench_torch_pi4_*.json`).

| Backend | torch fp32 | cpp f32 (retired) | cpp f16 | cpp q8_0 | f16 vs torch |
|---|---|---|---|---|---|
| CUDA | 183.7 ms | 246.1 ms | **171.5 ms** | 171.0 ms | **1.07x** |
| Vulkan | — | 219.0 ms | 189.9 ms | 187.7 ms | — |
| CPU (32t) | — | 14751.5 ms | 14632.5 ms | 14827.4 ms | — |

![pi4 latency](e2e_latency_bar.png)

Stage breakdown of one CUDA f16 run: backbone 45.2 + point head 40.7 +
refiner 81.1 ms (7.6 ms of it host index build) + output write 10.2 ms;
one-off per process: load_model 828 ms + build_graphs 632 ms. Vulkan f16:
51.7 + 40.5 + 90.9 (host index 2.9) + 8.9 ms; load 953 ms + build 652 ms.

Tracking tier (`--tracking`, same session):

| Backend | torch fp32 + tracking | cpp f32 (retired) | cpp f16 | cpp q8_0 | f16 vs torch |
|---|---|---|---|---|---|
| CUDA | 593.1 ms | 702.0 ms | **628.3 ms** | 631.7 ms | **0.94x** |
| Vulkan | — | 784.5 ms | 667.0 ms | 669.2 ms | — |

Tracking-only delta (tracking minus geometry, f16): torch 409.4 ms vs cpp
456.8 ms (CUDA) — the heads are dense conv/attention graphs, close to
official; the geometry path's refiner is what keeps the total at 0.94x.

The opt-in `--f16-act` encoder-island tier is gated (6/6) but slower than
the default path on the current binary (CUDA 228.9 ms, Vulkan 235.4 ms: the
refiner runs 138 / 129 ms instead of 81 / 91 ms), so it stays opt-in.

Raw JSONs in [results/pi4/](../../results/pi4/):
`latency_pi4_512x512x2_{CUDA0,Vulkan0,CPU}.json`, `*_tracking_{CUDA0,Vulkan0}.json`,
`*_f16act_{CUDA0,Vulkan0}.json`, `bench_torch_pi4_cuda{,_tracking}.json`.

**How the 2416.7 ms of the first port became 171 ms.** Every lever was gated
before it shipped. The phase-2 levers (2026-11-21..25) are in §5-§5.20 below;
the 2026-11-26/27 series, one directory per lever under `results/pi4/`:

| Lever | What | Same-binary interleaved A/B | Directory |
|---|---|---|---|
| lev15 | Vulkan fused gather+GEMM submconv on coopmat2 | verdict and A/B in its README | `lev15_vk_fused_submconv/` |
| lev16 | Vulkan flash attention with F16 K/V (src only) | stage1 66.1 -> 52.5 ms, P50 -12.8..-15.8 ms | `lev16_vk_flash_f16kv/` |
| lev17 | pi4 lean rope: strided views instead of `cont` copies, 28 -> 7 nodes per call, bit-identical | main graph 6844 -> 5888 nodes (Vulkan), 7743 -> 6681 (CUDA) | `lev17_lean_rope/` |
| lev18 / lev19 | host glue: zero-copy readbacks, OpenMP elementwise loops, merged readbacks, per-view index upload; bit-identical | verdict and A/B in the README | `lev18_host_glue/` |
| lev20 | device-side geometry glue (log-depth never leaves the device), capacity alignment, two allocator bugs; gate-verified | verdict and A/B in its README | `lev20_devglue/` |
| lev21 | graph D folded into graph B's tail, writing the `local_points` / `conf` layout directly; bit-identical | glue 5.77 -> 1.48 ms/frame (Vulkan), 2.18 -> 0.94 (CUDA) | `lev21_fastpath/` |
| patch 0021 (now 0002) | Vulkan refiner: the two sync points around the index bins merged | host_idx 3.98 -> 2.04 ms | `lev21_fastpath/` |
| lev22 | staged F16 for the island weights at load (CUDA) + cuBLAS writes the F16 dst directly (patch 0022, now 0001); bit-identical | CUDA stage1 -2.9 (a) / -9.9 (b) ms, stage2 -4.0 ms; e2e 165.6 -> 150.7 ms | `lev21_fastpath/` |
| lev23 | sentinel-padded gather source = one `cpy` into a persistent buffer (CUDA); bit-identical | stage3 -2.7 ms (-4.1%), e2e -1.9% | `lev21_fastpath/` |
| lev24 | CUDA fused pool gather (8x `get_rows` + 7x `add` -> one kernel) + tensor-core bias epilogue (patch 0003); bit-identical | stage3 68.6 -> 63.3 ms, e2e 162.0 -> 156.3 ms | `lev24_pool_fuse/` |

The A/B deltas were measured in each lever's own interleaved session; those
absolute values are not comparable to the table above — compare deltas, not
absolutes. Old patch ids (0020-0022) map to the consolidated stack in
`third_party/ggml-patches/README.md`.

## 5. Speed history — phase 2 (512x512 S=2, P50 latency, 2026-11-22 fused-kernel remeasure; superseded by §5.0)

> The "exclusive-window remeasure pending" notes inside the lever entries
> below are historical (2026-11-22..25 state); the current numbers are the
> §5.0 table, measured on the shared desktop. No open item remains.

| Backend | torch official fp32 | cpp f16 | cpp q8_0 | vs torch | phase-1 cpp f16 |
|---|---|---|---|---|---|
| CUDA | 183.7 ms | **565.7 ms** | 642.0 ms (pre-fused) | 0.33x | 2416.7 ms (4.27x faster now) |
| Vulkan | — | **791.1 ms** | 789.4 ms | 0.23x | 2939.5 ms (3.72x) |
| CPU (32t) | — | 13488.2 ms | 13296.1 ms | 0.014x | 18739.0 ms (1.39x) |

Phase-2 optimizations (all gate-verified bit-exact or within the noise floor):
1. **im2col submconv**: host index reorder + one GEMM per conv instead of
   ~27 get_rows+mul_mat pairs (82→4 nodes per conv);
2. **fixed-capacity static graph B**: sentinel indices address the capacity
   zero row, no per-iteration graph rebuild/reallocation;
3. **direct-address slot tables** with generation stamps replace the
   per-level unordered_maps: `refiner_host_idx` 250→58 ms (the z domain is
   bounded at 1024 bins, so a 680 MB host table covers every possible
   (row,col,bin) cell; first-touch slot order preserved — the gate matrix
   outputs are bit-identical before/after);
4. **f16 gather + tensor-core GEMM (CUDA-only)**: submconv casts the
   activations and weights to F16 before the im2col get_rows — halves the
   dominant gather traffic (7.2→3.6 GB per level-0 conv) and runs the
   f16xf16 mul_mat on tensor cores with f32 accumulation. Refiner GPU
   compute 560→379 ms, CUDA P50 825→641 ms. Both frame sets 9/9 PASS
   (kart lp med_rel 0.013, teaser points med_rel 0.186 — within the
   recalibrated floors); CPU/Vulkan outputs verified BIT-IDENTICAL
   before/after (the branch is CUDA-only), so their latencies stand.
5. **fused gather+GEMM submconv kernel (CUDA-only, ggml patch 0003)**:
   the im2col path materializes 27x the activation traffic per conv; the
   fused kernel gathers inside the K loop with a block-resident f16 weight
   tile and k-outer/row-batch-inner register reuse (microbench v1→v7
   iteration in tests/submconv_bench.cu). Hybrid dispatch by bottleneck:
   levels 0/1 (Co<=64, gather-bound, 12 of 22 convs/pass) run the fused
   kernel — measured **5.67x** (lvl0: 1.23 vs 6.95 ms) and **1.56x** (lvl1:
   1.54 vs 2.40 ms) vs im2col; levels 2-4 are compute-bound (identical
   14.5 GFLOP/conv at every level, shrinking im2col) and keep cuBLAS f16,
   where tensor cores beat any CUDA-core FMA path. Implemented as a
   GGML_OP_CUSTOM node tagged with ggml_cuda_submconv_fun, dispatched
   natively by the CUDA backend (stream + CUDA-graph capture safe); the
   sentinel zero row is handled in-kernel (no concat node). Refiner GPU
   compute **379→253 ms**, CUDA geometry P50 **641→566 ms**, tracking P50
   1201→1168 ms. Gate 9/9 PASS on the kart two-frame set with --tracking
   (gate_matrix_pi4_fused.log); CUDA f16 local_points med_rel vs torch
   0.0094→0.0074 (same f16 rounding floor, different accumulation order);
   CPU/Vulkan paths untouched (fused branch is CUDA-only). Artifact:
   results/pi4/gate_matrix_pi4_fused.log (the per-lever latency JSONs of
   this pre-lev12 round were superseded by the loaded_day_* series archived
   in results/pi4/pre_lev12_raw/ and are no longer kept).

CUDA stage breakdown (f16, 566 ms): backbone 93 + point head 76 + refiner
GPU compute 253 + host index rebuild 75 + index upload 54 ms (host-side
numbers carry ~15 ms measurement-day variance vs the 2026-11-21 run; the
kernel does not touch those CPU paths). ~~The refiner's remaining 253 ms is
the pool/upsample gathers~~ — **superseded by the nsys kernel-level profile
in §5.4**: pool/up gathers cost only ~3.6 ms/pass (~22 ms/run), NOT the
main gap; the real culprits were the deep im2col's lossless f16→f32→f16
round trip and get_rows' narrow-row block-dispatch bound, both fixed in
§5.4 (refiner 253→167 ms, geometry P50 566→432 ms).

## 5.4 getrows typed-f16 + grid-stride + dead-row skip (2026-11-22, patches 0003/0004)

**nsys stage attribution first** (`nsys profile -t cuda
--cuda-graph-trace=node`, sqlite kernel trace segmented at >3 ms host
gaps — zero code instrumentation): per geometry run, backbone 77 ms busy
(TF32 GEMM 49.7 dominates), point head 34.6 ms x2 frames (f32 GroupNorm
12.5 + f32 im2col 10.8), refiner **3 iterations x2 frames = 6 passes** at
38 ms each: fused submconv 15.4 + convert_unary 6.9 + deep gather 5.9 +
cuBLAS 3.2 + **pool/up gather only 2.8** + add 1.3. The pool/up
"same gather-fusion" hypothesis is therefore OVERTURNED by measurement
(~22 ms/run total, not the 93+76 ms-class gap).

**Fix 1 — ggml patch 0004 (additive, 3 files)**: the deep-level im2col ran
get_rows(f16 aug)→F32 dst (the ggml_get_rows API hardwires F32) → mul_mat
internally cast it BACK to f16: a bit-exact lossless f16→f32→f16 round
trip burning 6.9 ms/pass of convert_unary. Added `ggml_get_rows_typed()`
(the CUDA get_rows kernels already support f16 dst; ggml_get_rows becomes
a wrapper, zero behavior change) and switched pi4's deep gather to F16 dst
on CUDA only. Two follow-up fixes in getrows.cu after the f16 gather
measured SLOWER (52 ms/run): (a) wide_rows guard — the int4 vectorized
kernel wastes 240/256 lanes on C=128 f16 rows; (b) the REAL culprit was
**block-dispatch bound**: cap x27 ≈ 1M blocks at ~0.6 ns/block GigaThread
rate — added an i10 grid-stride loop with grid.x capped at 8192 (numerically
identity: one loop pass when ne10<=8192). Result: refiner GPU **253→167 ms**,
geometry P50 **566→432 ms** (exclusive measurement).

**Fix 2 — dead-row early exit (patch 0003 regenerated)**: graph B runs at
fixed capacity (first-iteration active set +10%); later iterations shrink,
leaving a sentinel-padded suffix. Invariant: slot t is dead iff
idx[t*27+13]==N (k=13 is the (0,0,0) self-offset; live slots always find
themselves). The fused kernel scans the row batch back to the last live
row, skips gather/FMA for the dead suffix, and chunk 0 writes exact zeros
(gallocr may recycle dirty buffers). Verification chain:
- outputs **BIT-IDENTICAL**: same-binary double run md5 matches the
  pre-change baseline exactly (local_points ad3c2687..., pose/conf too);
- same-load A/B (desktop GPU load 39-80%, pre-dead binary rebuilt from the
  patch 0003 blob 52baea9): pre-dead P50 498.0 / refiner 185.8 vs dead-row
  493.1 / 183.9 and 487.7 / 182.1 — mildly faster, NO regression. The
  earlier "487 vs 432 slowdown" scare was pure load contamination (432 was
  measured exclusive); loaded-day numbers are archived separately under
  names that do NOT match the chart glob
  (loaded_day_pi4_512x512x2_CUDA0_{deadrow,predead}.json, condition noted
  inside).

**Gates**: pi4 matrix **9/9 PASS** (gate_matrix_pi4_deadrow.log, all three
builds rebuilt). pi3x shared-component recheck **8/9**
(gate_matrix_pi3x_getrows0004_deadrow.log): the single FAIL is q6_K CPU
local_points med_rel 0.08182 — proven FRAME-SENSITIVE, not a patch
regression: an A/B with ggml.c/h reverted and the typed call removed
reproduces 0.08182 bit-identically; the historical pass (0.05517, margin
only 1.09x) used different frames (torch scale 0.279608 vs the regenerated
teaser frames' 0.284635). CUDA q6_K on the same frames passes (0.0145).

**Remaining roadmap** (honest accounting at 432 ms = 0.43x): fused kernel
92 ms/run (58 KB smem → 1 block/SM occupancy bottleneck; k-half staging
idea untested), backbone 77 + point head 69 (f16 end-to-end needs f16
norm/GroupNorm kernels — ggml CUDA asserts F32-only today — plus pi4-only
block variants and gate recalibration), host idx ~60 + upload ~45 ms.

## 5.5 fused kernel v8: k-half staging occupancy split (2026-11-23, patch 0003 regenerated)

The §5.4 occupancy hypothesis CONFIRMED for the gather-bound levels:
v7's 27-k f16 weight tile (54 KB) + 4 KB activations = 58 KB smem fits
only ONE block per sm_89 SM (100 KB) → 8 warps/SM, poor gather-latency
hiding. v8 stages the k range in TWO halves (14+13): smem 32 KB →
**3 blocks/SM (24 warps)**. Numerical contract: the k sequence per output
element is UNCHANGED — half 1 stores its f32 partial to dst (exact) and
half 2 loads it back as the acc seed (ASSIGN, not += — the seed already
contains the partial), so every fp add keeps its order.

Microbench evidence chain (tests/submconv_bench.cu v8, v8-vs-v7 memcmp):
- lvl0 (N=262144, C=32): **BIT-EXACT** (0/8388608 diff), 1.06→0.81 ms
  (**1.31x**);
- lvl1 (N=65536, C=64): 1.36→0.97 ms (**1.40x**), 89% of elements differ
  by <=1-2 ulp (maxabs 7.2e-6) — nvcc FMA-contraction choices shift with
  the restructured loop, NOT an accumulation-order change (the 1-chunk
  C=32 path is bit-exact; the diff appears only on the multi-ci-chunk
  RMW path);
- lvl2-4: v8 REGRESSES (0.7x — extra staging + out RMW outweighs the
  occupancy gain once rows shrink); they keep the unsplit template and
  dispatch to cuBLAS in production anyway.

Production port: `submconv_fused<CI, SPLIT>` — SPLIT=true for Ci<=64
(levels 0/1, the fused dispatch), false for deeper Ci. Dead-row early
exit carried over unchanged (dead rows: half-0 chunk-0 writes the exact
zero, half 1 skips).

**Gates**: pi4 matrix **9/9 PASS** on all three rebuilt builds
(gate_matrix_pi4_v8.log). local_points med_rel drifts only at the ulp
level (CUDA f16 0.00741→0.00727, max 1.34→0.89 — the outlier pixel
flipped favorably); pose/conf/scale/tracking metrics unchanged. pi3x
recheck 5/6 (gate_matrix_pi3x_v8.log): the single FAIL is the SAME
frame-sensitive q6_K CPU cell, bit-identical 0.08182/max 2.92479.

**Latency (same-day loaded A/B, desktop util 2-69%)**: dead-row v7
487.7-493.1 ms / refiner 182-184 ms → **v8 387.1/387.6 ms / refiner
126.4-126.6 ms** (−21% P50, −31% refiner; double-run stable). The
exclusive-window remeasure is pending (432 ms pre-v8 exclusive baseline
suggests ~340 ms exclusive v8); loaded-day JSON archived as
loaded_day_pi4_512x512x2_CUDA0_v8.json with the condition noted.

**Remaining gap** (387 ms loaded ≈ 0.47x): backbone ~86 + point head ~68
(f16 end-to-end still needs f16 norm/GN kernel patches), host idx ~60 +
upload ~45 (zero numeric risk), refiner 126 (fused ~60 + deep cuBLAS +
pool/up + norms). The fused-kernel occupancy lever is now largely spent;
the next big levers are backbone/phead f16 and host-side compression.

## 5.6 host/upload compression: bit-exact, upload −34% (2026-11-23, loaded-day A/B)

Four host-side changes, ALL bit-exact vs true v8 (7/7 outputs md5
`e0a4e5a1…`, gate f16 CUDA metrics identical to the v8 archive at 5
decimals):
1. **b_cond split** (`upload_cond()`): the condition is frame-invariant
   across the 3 refiner iterations → transpose+upload only at iter 0 or
   after a graph-B rebuild (saves 4/6 × 2 MB per run, ~2 ms).
2. **Single tensor_set per input**: host buffers pre-padded to capacity,
   so upload drops from ~90 cudaMemcpyAsync+streamSynchronize round trips
   to ~48 (every ggml CUDA set_tensor is a full sync).
3. **PinnedHost** (`cudaHostRegister`, MAP_CUDA_HOSTPIN + shared
   CUDA::cudart): page-lock the 28 MB conv0 + 3 MB feat upload sources in
   place; pageable async copies otherwise stage through a bounce buffer
   at ~half DMA bandwidth. Re-registration follows vector realloc.
4. **Tail-only sentinel fill** (the fix that made it net-positive): the
   first version `assign(cap, sentinel)` over the FULL capacity added
   ~8 ms/iter of memset (idx 64→76 ms) and ate the upload gain (A/B round
   1: p50 flat). Final version fills only `[n_alive, capacity)` — the
   real prefix is fully overwritten by the OMP loop anyway.

**Pitfall closed (watermark segfault)**: an incremental "fill only the
newly exposed tail" watermark assumed n_alive shrinks monotonically
within a frame — FALSE (probe: frame-1 level-1 grew 106170→113423
between iterations). The whole tail is refilled every iteration; still
~10x cheaper than full-capacity assign.

**Control-identity trap closed**: the earlier "v8 baseline drifts with
iteration history / md5 mismatch" alarm was a FALSE baseline — the git
INDEX held the pre-fused old source, so every `git checkout --` A/B
control was the OLD binary (refiner 392 ms, no `ggml_cuda_submconv_fun`
in strings). True v8 control rebuilt by stripping the hostup hunks from
v8+hostup (residual diff = exactly the 34-line v8 fused body); true v8
double-run is deterministic and bit-identical to hostup. Staging area
updated (`git add`) so the trap cannot recur.

**Same-load A/B** (desktop util 23-97%, repeats 7 warmup 2, 3 alternating
rounds each, loaded_day_*_v8true_r{1,2,3} / _hostup2_r{1,2,3}.json):

| metric (median of rounds) | true v8 | hostup2 |
|---|---|---|
| P50 end-to-end | 431.2 ms | **421.3 ms** |
| refiner_upload | 43.7 ms | **28.9 ms (−34%)** |
| refiner_host_idx | 68.6 ms | 65.4 ms |
| refiner_upload_cond | (in upload) | 2.1 ms |

Gate: pi4 matrix **9/9 PASS** on all four rebuilt builds
(gate_matrix_pi4_hostup2.log). Exclusive-window numbers still pending
(p7excl); the upload lever now leaves ~29 ms (further compression needs
async/batched set_tensor in ggml itself), host idx ~65 ms remains the
biggest host hotspot (serial 512 MB da_table first-touch + random
find_slot in fill_convp).

## 5.7 da_table z-domain shrink: bit-exact, host idx −3 ms + 512 MB RSS cut (2026-11-23, loaded-day A/B)

The §5.6 host hotspot was DRAM/TLB-bound: the direct-address table used
a fixed 1024-wide z domain (level 1 = 256×256×1024×8 B = **512 MB**),
while the ACTUAL z span is data-bounded — level-l z = level-0 bin >> l,
so `zdom[l] = (bmax−bmin >> l) + 1` covers every reachable cell. The
shrink keeps slot numbering and every lookup bit-identical (cells beyond
the span were never addressable: same bounds check, same −1):

1. **Runtime z domain, hard-cap allocation**: the table is allocated
   ONCE at Hl×Wl×1024 and only the Hl×Wl×zdom[l] prefix is addressed
   (address formula uses the runtime zdom). First attempt re-assigned
   the table whenever the span changed → full zeroing of hundreds of MB
   per iteration (gen stamps defeated): idx_lvl0 1.7→61.8 ms. Fixed by
   decoupling allocation size from the addressed domain.
2. **zdom[0] must keep the old hard-cap semantics** — the pool fill
   calls find_slot(0, …); an uninitialized zdom[0]=0 made its bounds
   check always reject, silently sentinel-ing every level-0 pool member
   (md5 changed on depth/points only — caught by the 7/7 md5 check).

**Parallel first-touch: measured NEGATIVE, reverted.** An ordering-
preserving parallel version (atomicMin earliest-parent with CAS retry,
per-thread touched lists, sort by first-touch parent, gen-stamp dedup,
parallel counting pass) was verified bit-identical (4 runs, 7/7 outputs)
but SLOWER: idx_pool 53.4 vs 19.6 ms — the ft-prefix reset (100+ MB),
CAS random-write traffic, touched-sort (comparator random-reads the big
ft array) and the second counting pass cost more than the serial loop
saves. After the shrink the serial loop is a dependent chain of
L3-resident probes; keep it serial (note left in the code).

**Same-load A/B** (3 alternating rounds, repeats 7 warmup 2,
loaded_day_*_ab6_r{1,2,3}.json; zpar negative result archived as
loaded_day_*_zpar_negresult_r*.json):

| metric (median of rounds) | hostup2 | zserial |
|---|---|---|
| P50 end-to-end | 380.9 ms | **375.5 ms** |
| refiner_host_idx | 62.5 ms | **59.2 ms** |
| refiner_idx_pool | 19.2 ms | 17.8 ms |
| refiner_fill_convp | 16.6 ms | 15.1 ms |

Modest on the loaded day (the fill-phase gains fluctuate with desktop
load), but the touched working set drops from 512 MB to L3-scale and
the change is bit-exact: 7/7 outputs md5 `e0a4e5a1…` (double-run
deterministic), gate **9/9 PASS** on all four rebuilt builds
(gate_matrix_pi4_zserial.log), f16 CUDA metrics identical to the v8
archive at 5 decimals. Patch: zdom_shrink.patch (37 insertions vs the
hostup2 staged base).

**Remaining host levers**: idx_pool ~18 ms serial first-touch (parallel
attempt negative, see above), upload ~28 ms (needs ggml async/batched
set_tensor), then backbone/phead f16 (§5.5 remaining gap).

## 5.8 encoder F16-activation island: patch 0005 + highway scale (2026-11-23, loaded-day A/B)

The §5.5 remaining gap's biggest head was the F32 encoder (~86 ms
stage1). Two pieces landed:

**p9a — patch 0005 (norm/group_norm CUDA f16).** norm_t/group_norm_t
templated on dst type (f32 accumulation + ggml_cuda_cast on store),
strides in element units; rms_norm untouched; CPU norm stays f32-only
(ops.cpp aborts on f16), so the microbench reference is
`norm_f32(round_f16(x))` with half-grid ulp tolerances (norm 2 ulp, GN
3 ulp for its 3-pass intermediate rounding): tests/norm_f16_bench.cu
**7/7 PASS** (max |d| 1.9e-3 norm / 2.7e-3 GN, bad=0; C=1024 norm
54.2→44.1 us, launch-bound). Default path untouched: gate 9/9 with f16
CUDA metrics identical to the zserial archive at 5 decimals
(gate_matrix_pi4_p0005.log, norm_f16_microbench_p0005.log).

**p9b — `--f16-act` encoder island (CUDA-only, opt-in).** The 18 enc
blocks run F16 activations end-to-end (Pi4Impl-private helpers, shared
base untouched except rope_apply's offset now scales by type size —
f32-identical). Key ggml type rules learned: mul_mat ALWAYS returns
F32 (cast the OUTPUT back to f16 — output-sized, unlike the failed
per-call input-cast experiment §5.5), flash_attn_ext requires F32 Q
(K/V stay f16 native), ggml_add does NOT type-check (f32+f16 mixes
crash in binbcast), CUDA scale.cu is F32-only.

**Overflow root cause + highway scale.** Raw f16 activations went
all-NaN at block 1: a CPU f32 probe measured the DINOv2-style outlier
channels at per-channel max p50 1.3 / p99 4030 / **max 129739** — 2x
the f16 max 65504. Fix: only the residual HIGHWAY runs scaled (x/4,
power-of-two exact, 2x headroom); every branch starts with LayerNorm
(exactly scale-invariant) so ALL branch math stays in the true domain;
the branch-final linear (attn.proj / mlp.fc2) folds 1/4 into its F16
weight AND bias (w16s cache — exact, and cheaper than a scale kernel
since CUDA scale is f32-only anyway). The enc.norm taps leave the
scaled domain through LN, so enc.projection needs no exit rescale.
Small weights cast once per build (w16/w16s caches, cleared at
build_main entry — gctx is recreated every iteration).

**Parity evidence.** Island vs same-process f32 baseline: local_points
med_rel 0.0087 / cos 0.9996, pose cos 0.9999, NaN agree 1.0 — f16
noise level. Probe removal left 7/7 outputs bit-identical; default
path md5 `e0a4e5a1…` preserved. f16act tier calibrated on BOTH gate
entry points (kart + teaser chaos amplifier) x f32/f16/q8_0 = 6/6;
5 thresholds needed their own tier (worst floor x >= 1.4, recorded in
cmp_gate_matrix.py): pose16 0.058/0.36, tracks_2d mean 4.3,
visibility 0.020/0.33, track_conf 0.014/0.31, tracks_3d mean 0.16.
Gates: default **9/9** (f16 CUDA identical to archive at 5 decimals),
f16act **3/3** (`MAPGGML_F16ACT=1 scripts/e2e_gate_matrix.sh pi4
"f16 f32 q8_0"`, CUDA-only by design; the f32 tier was retired 11-28), full-fleet regression in
gate_matrix_pi4_f16act.log.

**Same-load A/B** (2 alternating rounds, repeats 7 warmup 2,
loaded_day_pi4_512x512x2_CUDA0_f16act_ab_r{1,2}_{off,on}.json):

| metric | off r1/r2 | on r1/r2 |
|---|---|---|
| stage1_backbone P50 | 84.2 / 84.9 ms | **78.1 / 80.0 ms** |
| end-to-end P50 | 420.1 / 411.9 ms | 407.9 / 412.1 ms |

stage1 −6 ms (−7%) is consistent across rounds; the end-to-end delta
is inside loaded-day noise — formal numbers wait for the exclusive
window (p7excl). The island's gain is bounded by the remaining F32
ops inside it (flash Q cast, mul_mat F32 outputs, rope) — the phead
(GN f16 ready via patch 0005) and decoder are the next f16 targets.

## 5.9 vk16: Vulkan refiner im2col-f16 + conv im2col-F16-dst — BIT-EXACT, Vulkan −18% (2026-11-23, loaded-day A/B)

Two builder-only changes (zero new ggml patches; both backends' kernels
already support the type combinations — verified in ggml-vulkan.cpp's
get_rows pipeline selection / im2col supports_op and im2col.cu's f16 dst
branch before writing any code):

1. **submconv `f16path` extended to Vulkan**: the CUDA-only guard kept
   Vulkan on the full-F32 im2col path (7.2 GB gather traffic per level-0
   conv). Vulkan now runs the same proven im2col-f16 branch (typed-f16
   get_rows + f16xf16 mul_mat); the fused kernel stays CUDA-only.
2. **Pi4-private `conv_2d_p16`** (conv3x3_rep/conv1x1_p call sites, so
   phead + feature_projector + tracking conv pyramids all covered): with
   F16 weights on CUDA/Vulkan the im2col dst is F16 instead of F32.
   Numerical contract: the f16-weight mul_mat ALREADY casts the F32
   im2col to f16 internally, so the GEMM input values are unchanged —
   the f32→f16 rounding just moves into the gather store (both backends'
   im2col kernels round float→half exactly like the mul_mat cast).
   Halves the im2col write traffic and deletes the round trip. F32
   weights (f32 tier / CUDA q8_0 dequant staging) and CPU keep the base
   path; the shared base conv_2d_f32 is untouched (other models
   unaffected — no fleet re-gate needed).

**Bit-exact evidence chain (triple)**:
- control binaries rebuilt from the git-STAGED pre-change source
  (identity verified: `git show :0:… | grep -c conv_2d_p16` = 0 vs 3);
  f16 kart outputs **7/7 md5-identical on BOTH CUDA and Vulkan**;
- gate f16 metrics identical to the zserial archive at 5 decimals on
  every cell (kart + teaser);
- regenerated teaser frames probe: new CPU teaser outputs md5-identical
  to the 11-22 archive (frames + untouched CPU path confirmed).

**Gates**: kart **9/9 PASS** (with tracking, gate_matrix_pi4_vk16.log),
teaser **9/9 PASS** (gate_matrix_pi4_vk16_teaser.log), f16act tier
**3/3 PASS** (gate_matrix_pi4_vk16_f16act.log). Graph-B node count
323→383 on Vulkan confirms the f16 branch engages.

**Same-load A/B** (desktop util ~2-70%, 3 alternating rounds, repeats 7
warmup 2; loaded_day_*_vk16_r{1,2,3}_{ctrl,new}.json, condition noted
inside; the 791 ms Vulkan archive in §5 predates the host-side
improvements and was a different load day — the same-day ctrl is 533):

| metric (median of rounds) | CUDA ctrl | CUDA new | Vulkan ctrl | Vulkan new |
|---|---|---|---|---|
| geometry P50 | 394.1 ms | 392.8 ms (flat) | 533.4 ms | **439.0 ms (−17.7%)** |
| stage3_refiner | 124.8 | 123.2 | 251.2 | **158.1 (−37%)** |
| stage2_point_head | 83.0 | 83.4 (flat) | 106.7 | 106.7 (flat) |
| tracking P50 | 730.1 | 730.5 (flat) | 1056.7 | **966.6 (−8.5%)** |

**Honest negative result**: the phead im2col-f16 lever measured FLAT on
both backends — phead's cost is NOT the im2col round trip (nsys §5.4:
f32 GroupNorm + the pad_replicate concat/view chains + pixel_shuffle
dominate; the GEMMs are a minority). The change is kept (bit-exact,
halves im2col traffic, zero downside) but no phead speedup is claimed.
Next phead levers: f16 GN island (CUDA patch 0005 ready) and pad-chain
fusion. Vulkan tracking stage4 is flat as expected — its RAFT convs call
the base conv_2d_f32 directly, not the Pi4 helpers.

**Remaining gap** (loaded-day): CUDA 393 / Vulkan 439 vs torch 183.7
(0.47x / 0.42x). Levers left: Vulkan backbone f16 (needs a Vulkan norm
f16 shader patch — Vulkan NORM is f32-only today), Vulkan fused-submconv
compute shader (refiner 158 vs CUDA 123), phead GN/pad chains, host idx
~46-59 + upload ~28-39 ms (backend-independent). Exclusive-window
remeasure pending.

## 5.10 The four remaining levers, measured (2026-11-23, loaded-day A/Bs)

All four levers listed at the end of §5.9 were implemented and measured
this round. Two honest negatives, two weak positives kept. Every change
is gate-green (kart 9/9 + 6/6 f16act, teaser 9/9 + 6/6 f16act per stage);
the ggml patch set is now 0001-0006 + 0008 (full-set reverse verified).

### Lever 1 — Vulkan backbone f16 island (patch 0006): NEUTRAL, kept opt-in
Vulkan NORM/LAYER_NORM were f32-only; patch 0006 adds the f16 shader
variants (norm.comp generic, f32 accumulation) and the builder's f16a()
island was extended to Vulkan. Same-load A/B (3 rounds, --f16-act vs
default, loaded_day_pi4_512x512x2_Vulkan0_{def,act}_r{1,2,3}.json):
geometry P50 499.9 -> 498.2 ms (flat), tracking 1096.0 -> 1094.0 (flat);
stage1_backbone 73.2 -> 80.2 ms (+7 ms — the island's casts cost more
than the f16 norm saves on Vulkan's already-fast f32 norm path).
Kept (gate-green, opt-in, no default-path change) but NO Vulkan speedup
is claimed. Gates: gate_matrix_pi4_vk16act{,_default,_teaser}.log.

### Lever 2 — Vulkan fused-submconv compute shader (patch 0007): NEGATIVE, reverted
A fused gather+GEMM shader (CUDA submconv.cu contract) was prototyped:
numerically gate-green (kart/teaser 9/9 + 6/6 both paths) but same-load
A/B geometry 495.9 -> 688.1 ms (+38.8%), tracking +18.5%. GGML_VK_PERF_LOGGER
per-op evidence: CUSTOM 5.7 ms/conv vs the im2col-f16 coopmat mul_mat
1.8 ms/conv; a loop-reorder v2 did not help — the bottleneck is scalar
FMA throughput (~1.3 vs ~21 TFLOPS tensor-core). CUDA's fused kernel wins
because its im2col BASELINE pays 7.2 GB/conv gather traffic; vk16 already
removed that on Vulkan, leaving nothing to fuse. Honestly reverted:
builder branch deleted, patch 0007 reversed, default path bit-exact
(depth md5 4113f3f6128aa27afa21a9cc356d82e3), post-revert gates green.
Full evidence chain + archived patch: results/pi4/p0007_negative/.

### Lever 3 — phead GN/pad chain f16 island (patch 0008): WEAK POSITIVE, kept
Patch 0008 adds the Vulkan group_norm_f16 pipeline (group_norm.comp was
already A_TYPE/D_TYPE-generic; CUDA GN f16 = patch 0005). Under --f16-act
the conv_residual GN->affine->ReLU->pad chain runs F16 and exits at the
im2col boundary (both backends' im2col is F32-input-only). Default path
bit-exact. Control identity: the P8-PROBE disable flag lived in a comment
(strings cannot verify it) — behavioral probe instead: ctrl depth md5
9eaf27cd (Vulkan) / ba159d67 (CUDA) != new ed4e60a8, ctrl-vs-new mean_rel
8.8e-3 (f16 rounding scale). Same-load A/B, BOTH arms --f16-act
(results/pi4/p0008_ab/): CUDA geo 387.5 -> 383.8 (-0.9%), trk 867.9 ->
858.0 (-1.1%); Vulkan geo 504.1 -> 500.4 (-0.7%), trk 1100.3 -> 1091.2
(-0.8%). CUDA stage2_point_head -4.7 ms geo / -7.9 ms trk (the target
stage); end-to-end deltas sit near the loaded-day noise floor.

### Lever 4 — host idx/upload compression: upload WEAK POSITIVE, idx at floor
Repo-side only (no ggml patch): upload_refiner_indices batches all 45
index copies async on cudaStreamPerThread (the stream every ggml CUDA
buffer op uses) with ONE tail sync instead of 45 sync round trips, and
MAP_CUDA_HOSTPIN page-locking now covers ALL index sources.
MAPGGML_SYNC_UPLOAD=1 restores the legacy path (same-binary A/B ctrl).
Bit-exact (kart depth md5 cd55776996a1fac7ac63124e0e32b296 both arms).
A/B (results/pi4/lev4_upload_ab/): refiner_upload 21.3 -> 19.1 ms (-2.2),
geo P50 385.1 -> 381.8 (-0.9%), trk flat. Honest finding: the upload is
DMA-VOLUME-bound (~45 MB int32 indices/iter x 6 iters), NOT sync-bound.
The host idx phase (~50-58 ms: serial first-touch slot numbering + OMP
fill) is already at its measured floor (§5.6/§5.7: parallel first-touch
slower, z-domain shrunk, tail-only sentinel fill); further compression
needs an index-dtype change (get_rows requires I32) or GPU-side slot
construction — out of scope.

**State after this round** (loaded-day, teaser frames): CUDA geo ~382 ms
/ trk ~858 ms (f16act), Vulkan geo ~500 ms / trk ~1091 ms (f16act) vs
torch 183.7 / 593.1. The remaining CUDA gap is the refiner's fused
sparse-conv vs FlexGEMM Triton plus the host phases; the Vulkan gap is
coopmat GEMM throughput on the deep levels. Exclusive-window remeasure
pending.

## 5.11 Gap decomposition + lev5 phead conv16 (2026-11-23, loaded-day)

### Per-stage gap (torch fp32-faithful vs cpp f16act, 512×512 S=2)

torch per-stage measured with CUDA-event hooks (`/tmp/torch_pi4_stage_timing.py`,
10 repeats median, allow_tf32=False, bf16 autocast backbone):

| stage | torch | cpp CUDA | Δ CUDA | cpp Vulkan | Δ Vulkan |
|---|---|---|---|---|---|
| backbone (enc+dec) | 44.7 | 78.9 | +34.2 | 80.8 | +36.1 |
| phead (point head) | 43.7 | 80.7 | +37.0 | 109.5 | +65.8 |
| refiner GPU | 78.2 | 121.7 | +43.5 | 186.8 | +108.6 |
| refiner host idx | ~0 (GPU) | ~86 | +86 | ~100 | +100 |
| **wall** | **174.2** | **383.8** | | **500.4** | |

(torch refiner 78.2 = 3 iter × S=2 cumulative; torch builds indices on
GPU via FlexGEMM hash.cu + neighbor_map.cu, no host phase.)

### Remaining levers — feasibility ranking

1. **Host floor (CUDA +86 / Vulkan +100 ms)**: the cpp refiner rebuilds
   bins → coordinates → slot indices on CPU each iteration (6 serial
   host→upload→GPU→get→ld+=res rounds). torch does this entirely on GPU
   (FlexGEMM: hash.cu 452 lines + subm_neighbor_map.cu 165 +
   sparse_neighbor_map.cu 596 + migemm_neighmap_pp.cu 365). Closing this
   gap = porting the full GPU-side hashmap + neighbor construction
   (thousands of lines, multi-session engineering). **Not actionable in
   a single round.**

2. **CUDA deep refiner fused gather+GEMM (+43.5 ms GPU)**: the current
   submconv.cu (254 lines) is scalar FMA (no wmma/mma), template CI=32/64.
   It wins on shallow gather-bound levels (lvl0 5.67×, lvl1 1.56×) but
   deep levels are compute-bound — extending scalar fused would lose to
   cuBLAS tensor cores (~1.3 vs 60+ TFLOPS). FlexGEMM uses Triton
   masked_implicit_gemm (C≥128) fusing the 27-neighbor gather into the
   K-loop (no materialized im2col), tl.dot = tensor cores. Matching this
   needs a tensor-core fused gather+GEMM CUDA kernel. **Major engineering.**

3. **Vulkan GET_ROWS bandwidth (+108.6 ms GPU)**: per-op profiling
   (GGML_VK_PERF_LOGGER) shows GET_ROWS ~12.9 ms/iter ≈ 77 ms total
   (41% of refiner GPU time) — **bandwidth-bound** (im2col 27× expansion
   ~11 GB/iter @1 TB/s), NOT dispatch (already cap 65535 workgroup,
   grid-stride). The coopmat MUL_MAT is already effective at 25–65 TFLOPS
   across levels. Reducing gather traffic needs a coopmat fused
   gather+GEMM shader (the p0007 scalar version was NEGATIVE, reverted).
   **Major engineering.** (Corrects the earlier "coopmat GEMM throughput"
   hypothesis — the GEMM is fine; the gather is the bottleneck.)

4. **lev5 — phead conv3x3_rep F16 weight: POSITIVE, shipped** (see below).
   The only actionable lever this round: pure builder, no ggml patch.

### lev5: phead conv3x3_rep F16 weight (im2col-F16-output + tensor-core GEMM)

Under `--f16-act`, `conv3x3_rep` casts its weight to F16 (`w16()`), so
`conv_2d_p16` takes its existing F16 branch: `ggml_im2col(..., F16)`
(F32 input → F16 output) + f16×f16 `mul_mat` (tensor cores). The 3×3
im2col expands the activation 9×; writing F16 halves that gather write
traffic (nsys: `im2col_kernel<float>` ~22 ms/run was the phead's biggest
single kernel). Both backends' im2col is F32-input-only, so the
activation stays F32 — no island type rules, **no ggml patch needed**.
`MAPGGML_NO_CONV16=1` disables (same-binary A/B ctrl).

**Vulkan bit-identical paradox**: Vulkan f16act new == ctrl bit-identical
(kart `ed4e60`, teaser `630257`, all outputs 0 diff including conf), yet
the perf logger confirms different kernels (f16 GEMM ~5× faster) and
graph A Total time NEW 53.0 vs CTRL 65.9 ms. Mechanism not fully
understood; gate is the arbiter (iron rule #2). CUDA changes output as
expected (new `4307e4da` vs ctrl `cd557769`).

**Gate**: kart 9/9 + 6/6, teaser 9/9 + 6/6 = **30/30 PASS**.

**A/B** (loaded-day, teaser 512×512 S=2, f16, --tracking --f16-act,
3 rounds alternating, repeats 7 warmup 2; `results/pi4/lev5_conv16_ab/`):

| backend | ctrl total | new total | Δtotal | ctrl phead | new phead | Δphead |
|---|---|---|---|---|---|---|
| CUDA | 828.1 | 811.7 | **−16.4** | 78.0 | 66.4 | **−11.6** |
| Vulkan | 1074.0 | 1042.2 | **−31.8** | 112.6 | 96.2 | **−16.5** |

Every round new < ctrl on both backends. Absolute values inflated by
desktop load (~17%); deltas valid (same-load A/B).

**State after lev5** (loaded-day): CUDA total ~812 ms / Vulkan ~1042 ms
(f16act, tracking). The phead gap narrows by ~12/16 ms; the dominant
remaining gaps are the host floor and the refiner's fused sparse-conv
(both major engineering, ranked above). Exclusive-window remeasure pending.

## 5.12 lev6: GPU-side refiner index build — host floor eliminated (2026-11-24, patch 0009)

The host refiner loop (build_refiner_slots + fill_refiner_indices +
upload_refiner_indices) rebuilt every level's active set and the 27-way
submconv / 8-way pool / nearest-upsample neighbour indices on the CPU each
iteration, then uploaded ~30 MB of indices to the GPU. lev6 moves the
WHOLE index build onto the GPU (new `refiner_idx.cu` + public header
`ggml-cuda-refiner.h`, patch 0009): kernels write the graph-B input
tensors directly — no host fill, no index upload. The host path stays
intact as the A/B control (`MAPGGML_NO_GPU_IDX=1`, same binary).

**Algorithm** (replicates the host's load-bearing quirks, not FlexGEMM):
- bins: `nearbyint(ld*256)` + atomicMin/Max {bmin,bmax}; host reads the
  span to set the per-level z domain (zdom), then bins -= bmin on device.
- pool, per level, deterministic FIRST-TOUCH numbering (the host keeps a
  SINGLE shared pool_cnt vector that deeper levels overwrite at the same
  slot index — that overwrite maps slot k to a fixed coordinate ONLY
  under first-touch numbering): (A) claim each cell with **unsigned**
  atomicMin(da_min[cell], t), the winner appends the cell to ft[l];
  (B) gather keys/values + CUB DeviceRadixSort by t; (C) number in sorted
  order (rank == slot), write coords + da_slot + pool_cnt[slot]=0;
  (D) every parent atomicAdd(pool_cnt[da_slot[cell]]). The host reads
  ft_count[l] between levels to size the next parent grid.
- fill: 27-way conv (level 0 dense bin probe, levels 1-4 direct-address
  lookup), 8-way pool members + 1/shared-count, nearest upsample,
  bottleneck cond gather, interleaved [rx,ry,ld] feature matrix.

**Four root causes found and fixed** (each with decisive numeric evidence):
1. `cudaMemsetAsync` is BYTE-wise: `0x7F` fills `0x7F7F7F7F` = 2139062143,
   NOT INT_MAX (2147483647). The claim's `prev == INT_MAX` empty check
   never fired → n_claimed=0 → grid-0 invalid launch. Fix: empty marker
   **-1** (memset 0xFF is byte-correct). Evidence: probe prev0=2139062143.
2. **signed** `atomicMin(-1, t) = -1` forever (-1 is the smallest signed
   int) — the empty marker is never replaced, every thread claims
   (n_claimed == n_parents == 262144). Fix: **unsigned** atomicMin
   (0xFFFFFFFF = UINT_MAX > any t >= 0); prev reinterpreted as int == -1
   still detects empty. Evidence: t0/t1 both map cell 33, both prev=-1.
3. pool_cnt double-count: number set 1 then count added ALL parents
   (incl. the first toucher) → every slot +1 vs host (host sets 1 at
   claim, bumps only on subsequent hits). Fix: number sets **0**, count
   adds all parents (0+n == 1+(n-1)). Evidence: gpu pc [5,5,6,8...] vs
   host [4,4,5,7...] — exactly +1 everywhere.
4. `k_fill_up` for lt==0 read `slot_r[0]/slot_c[0]` which are IMPLICIT on
   the GPU (only slot_z[0] materialized) → uninitialized memory → up3
   fully wrong while all 36 other dumped index buffers were bit-exact.
   Fix: special-case lt==0 (r=t/W, c=t%W, z=bins[t]). Evidence: up3
   262140/262144 diff, gpu=0/sentinel vs host=1,2,3...

**Parity** (kart 512×512 S=2, f16act, GPU vs host same binary): all 13
output files md5-MATCH (depth/local_points/points/pose/pose_raw/scale/
conf/motion/tracks/tracks_3d/track_conf/visibility/dynamic_mask) and all
6 per-iteration residuals bit-exact. n_alive per level identical
(262144,90698,26267,7061,1808 first iter). Every index buffer verified
bit-exact during diagnosis (conv0-4, pool0-3 k0-7, pinv0-3, up0-3, cond,
feat, bins, da_slot, slot coords, pool_cnt).

**Gate**: kart 9/9 (f16/f32/q8_0 × CPU/CUDA/Vulkan, --tracking) + F16ACT
6/6 (CUDA/Vulkan × 3 quants) = **15/15 PASS**
(`results/pi4/pre_lev12_raw/gate_matrix_pi4_lev6{,_f16act}.log`).

**A/B** (same binary, desktop idle util 0% but compositors present —
same-load A/B per §6; kart 512×512 S=2, f16act, warmup 3 repeats 10;
`results/pi4/lev6_ab_*.json`):

| mode | host idx p50 | GPU idx p50 | Δ | speedup |
|---|---|---|---|---|
| geometry r1 | 349.57 | 275.30 | **−74.27** | 1.270× |
| geometry r2 | 346.02 | 274.92 | **−71.10** | 1.259× |
| tracking r1 | 752.04 | 678.45 | **−73.59** | 1.108× |

Breakdown (tracking r1): refiner_host_idx 60.19→5.78 ms (residual =
kernel launches + 4 level syncs + count readback), refiner_upload
20.94→**0.00** (upload eliminated), all host fill phases →0. stage3
graph compute unchanged (122.13→121.86, as expected — same graph).

**State after lev6**: CUDA geometry-only p50 ~275 ms (f16act, kart) vs
official torch 183.7 ms ≈ 0.67× (was 0.29× at 641 ms before the lev4-6
chain). The host floor (~74 ms) is gone; the remaining gap is the
refiner's fused sparse-conv GEMM (stage3 122 ms, scalar-FMA submconv vs
FlexGEMM Triton) and the encoder. Vulkan GET_ROWS fused gather+GEMM
(lever 2, p0007 negative) and CUDA tensor-core submconv remain the next
levers (lev7). The 5.78 ms GPU-idx residual could shrink by fusing the
4 level syncs (device-side count propagation), marginal.

## 5.13 lev7: tensor-core fused gather+GEMM — refiner convs on mma (2026-11-24, patch 0010)

The scalar-FMA fused submconv (patch 0003) beat im2col on the gather-bound
levels but left lvl2 on cuBLAS and ran its FMA loop at a fraction of the
4090's tensor-core throughput. lev7 replaces it with a warp-autonomous
mma.sync.m16n8k16 f16 kernel pair (new `submconv_tc.cu`/`.cuh`, patch
0010; `submconv.cu`/0003 untouched, kept as the A/B control via
`MAPGGML_NO_SUBMCONV_TC=1`, same binary):

- **tc_v11 (Co<=32, lvl0)**: each warp owns 16 rows, pipelines its OWN
  27-way gather with cp.async 16B chunks (double-buffered, 20KB
  smem/block, NO `__syncthreads`) against its mma stream; B fragments
  direct from L2-resident f16 weights. ntiles-outer.
- **tc_v13 (32<Co<=128, lvl1/2)**: K-outer/co-inner (A gathered ONCE per
  BK step, acc[NT][4][4] persists across the K loop) + split-K across
  grid.y with f32 atomicAdd reduction (dst memset before launch).
  The NOGATHER probe proved the deep-level loss is PARALLELISM, not
  gather latency — split-K is the fix.
- **Co>=256 (lvl3/4) stays on im2col-f16 cuBLAS**: tc measured 0.87x /
  0.43x there (acc register pressure NT*16 + shrinking row grid vs
  cuBLAS deep tiling). Honest negative, recorded.

**The half-zero saga (root cause + lesson)**: the first tc versions
showed rel mean exactly 0.5 on every Co>=64 shape — the upper half of
the output unwritten. Six hypotheses were falsified with experiments
(buf-parity race, register spill, guard hoisting, 3D-acc miscompile,
atomicAdd, B-load form; full SASS audit clean) before the arithmetic
was checked against the mma shape: **mma m16n8k16 yields EIGHT columns;
4 ntt tiles = 32 cols per nt, NOT 64**. The tile count `(Co+63)/64`
with a 64-stride was wrong; `(Co+31)/32` with a 32-stride is right.
Co=32 (lvl0) "worked", which masked the bug, and the half-work faked
 deep "wins" (v13 lvl3 1.65x / lvl4 1.25x evaporated after the fix).
Lesson: when exactly half the output is zero, check the tile arithmetic
against the instruction shape BEFORE suspecting races or the compiler.
A second masking layer: the bench only printed v13's rel — v11/v12's
computed rel means were never shown; now all three print.

**Microbench** (tests/submconv_bench.cu, kart 512x512 S=2 shapes, RTX
4090, same-load desktop, vs the ggml im2col-f16 path, all rel ~1e-3
noise floor after the fix):

| level | N | C | ggml ms | tc ms | speedup |
|---|---|---|---|---|---|
| lvl0 | 262144 | 32 | 3.288 | 0.255 (v11) | **12.9x** |
| lvl1 | 65536 | 64 | 1.055 | 0.264 (v13) | **4.0x** |
| lvl2 | 16384 | 128 | 0.349 | 0.208 (v13) | **1.68x** |
| lvl3 | 4096 | 256 | 0.175 | 0.202 (v13) | 0.87x (cuBLAS keeps) |
| lvl4 | 1024 | 512 | 0.149 | 0.343 (v13) | 0.43x (cuBLAS keeps) |

**End-to-end A/B** (same binary, env switch, same-load desktop day —
the off control reads 316-317 ms vs lev6's 275 ms archived number,
consistent with the §6 compositor-load inflation; the DELTA is the
load-independent quantity):

| tier | off (scalar/im2col) | on (tc) | delta |
|---|---|---|---|
| geometry f16 p50 | 317.3 ms | 266.9 ms | **-50.3 ms (1.19x)** |
| geometry q8_0 p50 | 316.0 ms | 265.2 ms | **-50.8 ms (1.19x)** |
| geometry f16+--f16-act p50 | 315.8 ms | 269.8 ms | -46.0 ms (1.17x) |
| tracking f16 p50 | 761.5 ms | 716.1 ms | **-45.5 ms (1.06x)** |

The e2e gain (-50 ms) exceeds the microbench conv-sum prediction
(~31 ms): lvl2 leaving im2col also removes its 27x materialization
traffic, and the fused path drops the concat/cast graph nodes.

**Identity probe**: on/off depth+points md5 DIFFER (tc active),
pose+conf md5 IDENTICAL (encoder untouched); on-vs-off depth rel mean
1e-2 / med 3e-3 — f16 summation-order noise, gate-verified vs torch.

**f16act tier keeps the scalar path** (`!f16a()` guard): the tc
summation order's ~1e-2 depth perturbation flips 105/515k tracks at
depth discontinuities (tracks_3d max 1.77 -> 3.74 > 2.6 gate; 8052
pixels show >0.1 depth rel flips). Outputs are run-to-run
deterministic (md5-identical repeats) — chaotic-track sensitivity to
summation order, not a kernel bug. The default tier's floor absorbs
the same perturbation (tracks_3d max 1.76, PASS). The precision tier's
gate floor was calibrated to the scalar order; it keeps it.

**Gates**: default tier 9/9 (f32/f16/q8_0 x CPU/CUDA/Vulkan, geometry
+ tracking), f16act tier 6/6 — logs
`results/pi4/pre_lev12_raw/gate_matrix_pi4_lev7{,_f16act}.log`; A/B jsons
`results/pi4/lev7_tc/`. Patch set: 0003 regenerated with final-state
hunk context (its old context lines were displaced by 0010's adjacent
insertions — the per-patch `git apply --check --reverse` iron rule
caught it); all 9 patches reverse-check OK, forward chain from clean
HEAD verified byte-identical in a temp worktree, apply script
idempotent. All 4 builds rebuilt (new .cu needs a re-configure: the
CMake GLOB is evaluated at configure time — the first incremental
build linked without submconv_tc and failed on undefined symbols).

**State after lev7**: CUDA geometry-only p50 ~267 ms (default tier,
loaded-day) vs official torch 183.7 ms ≈ 0.69x on the same-load
control ratio (317 -> 267). Remaining gap: the encoder (~82 ms
stage1), the deep-level cuBLAS convs + refiner graph overhead, and
the tracking heads. Next levers: encoder f16 island extension /
flash-attn tuning, deep-level tc with co-split grid.z (acc register
relief), Vulkan GET_ROWS coopmat (still open).

## 5.14 lev8: geometry-decoder F16 island — s=1, tier-guarded (2026-11-24, builder-only)

The lev7 post-mortem re-measured the per-stage gap (fresh --timing,
kart 512x512 S=2): backbone 95.4 / phead 82.2 / refiner 95.0 / host ~9 ms
vs torch 44.7 / 43.7 / 78.2 / ~0 (§5.11 hooks). lev6+lev7 had already
harvested the refiner (+43.5 -> +16.8) and host (+86 -> +9) gaps — the
backbone (+51 ms) was now the biggest single item, and the 16-step
geometry decoder (33 block4 calls: frame+global per step + readout)
was still FULL F32 even under --f16-act (the §5.8 island covers the
encoder only). lev8 extends the island recipe to the decoder.

**Outlier probe FIRST (AGENTS #25)**: temporary all-16-step dumps in
build-dump (reverted after the probe), kart f32-activation path:
per-channel max p50 <= 0.99, p99 <= 2.9, **global max 5.74** across all
32 frame/global taps — four orders of magnitude below the encoder's
129739. The time gates (~1) and residual_scales bound the stream, so
the decoder needs **NO highway scale (s=1)**: plain w16/lin16, entry
cast F32->F16, exit cast F16->F32, no w16s folding, no rescale.

**Implementation** (pure builder, NO ggml patch): block4_16 /
attention4_16 (Pi4Impl-private) gained defaulted qk_norm (LN(dh) eps
1e-5 on q/k via ln16), grid-rope flavor (rope_grid; its h2 view offset
was hardcoded `32*sizeof(float)` — now `32*ggml_type_size(x->type)`,
F32-value-identical), F16-cast TimeGates (dimensionless ~1 factors:
attention/feedforward/output scales commute with the highway domain),
and a `highway` flag. The F32 concat stays `initial` for the motion
decoder; the geometry loop runs on its own F16 copy; the readout exit
casts back to F32 for out_geom / camera head / spatial_condition.
`dec16()` = CUDA && dtype != "f32" && !MAPGGML_NO_DEC16 (same-binary
A/B toggle). Encoder call sites unchanged (defaulted params).

**Two bugs caught by the numeric probe, not the gate**:
1. The first version reused attention4_16's `highway=true` proj/fc2
   folding (1/kF16ActScale = 1/4) with the decoder's s=1 — every
   residual branch silently attenuated 4x. depth med_rel 0.29 (not the
   ~1e-2 f16 floor) exposed it BEFORE any gate run; the "-31.8 ms" of
   that version was partly wrong-numerics work. Fix: highway flag,
   decoder passes false. Lesson: an island's scale domain is a
   parameter, not a constant — reusing a scaled-highway helper at s=1
   must flip EVERY folded weight/bias, not just the entry/exit casts.
2. The first default-on gate run was 8/9: **CUDA f32 tier tracks_3d
   max 3.49 > 2.6** (f16/q8_0 + CPU/Vulkan all PASS) — the same
   chaotic-track sensitivity as lev7's f16act case, landing on the
   tier with the tightest floor. Fix: the f32 WEIGHT tier keeps the
   F32 decoder (it is the fp32-faithful precision tier); f16/q8_0
   floors absorb the perturbation. -> 9/9.

**Gate**: kart default matrix **9/9** (gate_matrix_pi4_lev8.log; the 8/9
pre-guard run archived as gate_matrix_pi4_lev8_pref32guard.log) +
kart f16act matrix **6/6** (gate_matrix_pi4_lev8_f16act.log) + teaser
9/9 + 6/6 (gate_matrix_pi4_lev8_teaser{,_f16act}.log) = **30/30**.
CPU/Vulkan untouched (dec16 is CUDA-only; the rope_grid offset change
is F32-value-identical). Control identity: MAPGGML_NO_DEC16=1
reproduces the pre-lev8 output md5 on depth/local_points/pose/conf
(4/4 SAME); on-vs-off med_rel depth 1.03e-2 / pose 1.3e-4 / conf 2.1e-3
= the f16 island noise floor.

**Same-load A/B** (3 rounds alternating geo + 2 rounds tracking, f16
tier, repeats 7 warmup 2, results/pi4/lev8_dec16/; light-load day —
the off control 244.8 ms is BELOW the lev7 archived 267/317, deltas
are the load-independent quantity):

| tier | off | on | delta |
|---|---|---|---|
| geometry p50 | 244.8 ms | **228.8 ms** | **-16.0 ms (1.07x)** |
| stage1_backbone | 81.0 ms | 67.8 ms | -13.2 ms |
| tracking p50 | 649.1 ms | **634.6 ms** | **-14.5 ms (1.02x)** |

Every round on < off on both paths. stage2/stage3 flat (65.1/80.1)
— the gain is exactly the decoder GEMMs moving to f16 tensor cores.

**A/B harness pitfalls this round** (both cost a full re-run):
(a) `MAPGGML_NO_DEC16=""` still DISABLES the island — getenv != nullptr
treats an empty-but-set variable as on; the "on" arm must UNSET the
variable (env -u / unset), not set it empty. (b) `pkill -f
bench_latency.py` kills only the current python child — the parent
bash loop survives and keeps launching the next iteration, silently
overlapping the "clean" re-run (on-arm p50 inflated to ~500 ms).
Kill the whole process group or wait for the loop to drain; verify
exclusivity with ps before trusting any A/B.

**State after lev8**: CUDA geometry p50 ~229 ms (light-load day;
loaded-day ratio 1.07x) vs torch 183.7 ms. Remaining gap: phead
(+38 ms, pad/shuffle/cont f32 traffic), encoder F32 remainder, deep
cuBLAS convs (+17 ms), tracking heads. The f16act tier is still net
negative vs default (its scalar-refiner guard costs +50 ms); dec16
applies there too but does not close that hole.

## 5.15 lev9: phead F16 island (ph16) — scoped, s=1 (2026-11-24, builder-only)

**Fresh nsys attribution, graphNodeId-grouped** (post-lev6 the host gaps
are <2 ms, so gap segmentation no longer works; group kernels by
`graphNodeId >> 32` — graph8=backbone FA signature, graph2=refiner SUBM,
graph5=phead GN signature). lev8-state phead = **31.55 ms/frame**:
group_norm_t 11.31 (36%) + im2col_kernel<float> 9.62 (30%) + F32 cutlass
GEMM 5.8 + concat_cont<uint> 2.72 + cpy 0.65 + add 0.90. The pyramid
head was still FULL F32 on the default tier: `stage_weights` stages F16
GGUF weights as F32 on CUDA and dequantizes q8_0 to F32 (§5.1), so
every phead GEMM was SGEMM and every pad/shuffle/cont moved F32 bytes.

**Outlier probe FIRST (AGENTS #25)**: 17 temporary pyramid taps
(pts_l0..l4, pts_res1..4, conf_l0..3, conf_res0..3), kart 512x512 S=2,
both frames: per-channel max p50 <= 3.75, **global max 11.55** (encoder
129739, decoder 5.74) -> **s=1, no highway scale**, plain w16 casts.

**Two latent dump-build bugs exposed by the probe** (lev8 leftovers,
fixed permanently): both dbg-node read loops in run() (post-stage1 and
the late re-dump) blindly read `nelements*4` bytes — under dec16 an F16
tap trips the ggml-backend nbytes assert ("tensor read out of bounds").
lev8's probe ran with MAPGGML_NO_DEC16=1 so it never surfaced. Fix:
type-aware reads (F16 -> ne*2 bytes + ggml_fp16_to_fp32). Two crashes,
two sites — fixing one instance of a duplicated pattern is not enough.

**Implementation** (pure builder, NO ggml patch): `ph16()` =
`a_ph16 && !MAPGGML_NO_PH16 && CUDA && dtype != "f32"` (same tier guard
as dec16 — the fp32-faithful tier has the tightest tracks floor).
**Scope flag `a_ph16`**: the tracking graphs t0/t1 REUSE the same
conv1x1_p / conv_residual / conv3x3_rep helpers on F32 streams — the
flag is set only while build_graph_a constructs its graph and cleared
before abuf alloc, otherwise F16 outputs leak into F32 downstream and
ggml_add asserts on the type mix (rule #24b). conv_2d_p16 gained an
`out_type` param: im2col.cu asserts F32 input (two sites), so each
im2col entry casts F16->F32; the mul_mat F32 output is cast back to F16
after reshape (output-sized casts are cheap, #24a) before
permute+cont. conv3x3_rep/conv1x1_p use w16 weights + type-following
bias; conv_residual keeps the highway F16 under ph16 (no exit cast).
build_graph_a: entry cast on a_tok BEFORE permute+cont (halves the
copy), a_uv tables via w16, the three outputs (rays_ld/conf/cond) cast
back to F32. pixel_shuffle2/pad_replicate are type-generic — F16 input
halves their traffic for free.

**Control identity trap**: the off arm first ran warmup1/repeats3 and
its depth/local_points DIFFed the lev8 archive (pose/conf SAME) — the
refiner capacity history depends on the repeat configuration, so md5
identity checks must MATCH warmup/repeats. With warmup2/repeats7:
MAPGGML_NO_PH16=1 reproduces the lev8 md5 **4/4 SAME**. On-vs-off
med_rel: depth 4.3e-3 / local_points 4.6e-3 / conf 1.15e-3 (f16 floor);
pose EXACTLY 0 (camera head outside the island).

**Gate**: kart default **9/9** + kart f16act **6/6** + teaser **9/9** +
teaser f16act **6/6** = **30/30** (gate_matrix_pi4_lev9_{kart,kart_f16act,
teaser,teaser_f16act}.log). All 4 builds rebuilt; patch set
`git apply --check --reverse` OK (ggml submodule untouched). CPU/Vulkan
and the f32 weight tier untouched.

**Same-load A/B** (light-load day, serial queue, unset-vs-set env arms,
f16 tier, repeats 7 warmup 2, 3 rounds each, results/pi4/lev9_ph16_ab/):

| tier | off | on | delta |
|---|---|---|---|
| geometry p50 | 229.2 ms | **223.3 ms** | **-5.9 ms (1.027x)** |
| stage2_phead | 65.2 ms | 59.1 ms | -6.1 ms |
| tracking p50 | 633.8 ms | **628.2 ms** | **-5.6 ms** |

Every round on < off on both paths; the gain is exactly stage2.

**nsys re-check**: phead **31.55 -> 26.05 ms/frame**: GN 8.77 +
im2col_kernel<__half> 8.46 + concat<u16> 2.38 + f16 GEMM ~2.0 +
boundary casts ~2.7 (cpy<float,__half> 1.37 + cpy<__half,float> 0.91 +
convert_unary 0.46). The residual GN/im2col cost is INSIDE ggml CUDA
kernels — closing it needs patches, not builder work.

**State after lev9**: CUDA geometry p50 **~223 ms** light-load vs torch
183.7 ms. Remaining gap: backbone ~+23, phead ~+15 (GN 8.77 + im2col
8.46 dominate), refiner ~+2, host ~+9. Next levers: im2col F16-INPUT
patch (kills the ~1.8 ms/frame boundary casts + halves im2col read
traffic; needs a full-fleet re-gate), GN f16 kernel efficiency (8.77 vs
~2.5 theoretical), encoder F32 remainder, Vulkan GET_ROWS coopmat
(+108 ms still open), f16act-tier net-negative fix.

## 5.16 lev10: GN multi-block f16 + im2col F16-src (2026-11-25, patch 0011)

**Root cause pinned by microbench (norm_f16_bench.cu)**: the patch-0005
`group_norm_t<half>` launches ONE block per group. pi4 phead
`conv_residual`'s first GN is groups=1 -> the whole {512,512,32}
tensor (8.4 M elements) runs on a SINGLE block: **1824 us** f16 vs a
~50 us bandwidth bound. groups=2 on the same shape = 930 us (exact
halving = linear occupancy proof). The 3-pass structure also walks
memory 5x (read x twice + write dst + read dst + write dst) with an
intermediate half rounding. Real phead GN shapes (gguf reader): five
pyramid levels C=512/256/128/64/32; the two finest first-GNs are
groups=1 ({512,512,32} 8.4 M + {256,256,64} 4.2 M), points+conf dual
stream = 4 single-block giants; the second GN is groups=C/32 (also 1
at the finest level).

**GN multi-block kernel (f16-only; f32 legacy UNTOUCHED -> no other
model re-gate)**: two deterministic kernels —
`group_norm_mb_partials_h<256>` (float2 single-pass E[x^2]-mean^2, f32
accumulation, block_reduce) + `group_norm_mb_norm_h<256>` (thread0
serial-sums the partials -> mean/scale, __syncthreads, normalize).
Workspace via `ggml_cuda_pool_alloc<float2>`;
`chunks = min(ceil(group_size/8192), max(1024/ngroups,1))`, chunks==1
falls back to legacy. NO atomics -> run-to-run deterministic; 3
traversals replace 5 and there is no intermediate half rounding
(precision IMPROVES: max 1.03 -> 0.54 ulp). var<0 cancellation guard.
`MAPGGML_NO_GNMB=1` forces legacy (A/B knob). Microbench:
{512,512,32} g1 **1824 -> 62.8 us (29x)**, {256,256,64} g1 919 ->
23.7 us. f16 GN is pi4-ONLY (verified: all 5 ggml_group_norm sites =
pi3x res_block_conv F32 x2 + pi4 conv_residual island x2 + pi4 mmask
F32).

**im2col F16-src (im2col_f16_bench.cu, 5/5 BIT-EXACT)**: the kernel was
templated on dst ONLY (`im2col_kernel(const float* x, T* dst)`), src
hardcoded + two asserts; ggml.c `ggml_im2col` and the CUDA supports_op
both impose NO src-type restriction -> a pure im2col.cu change.
`template<S,T>`, es=ggml_type_size(src1->type), nb/es, 4-combo
dispatch; **2D only** (im2col_3d keeps its F32 contract). f16->f16 is
a pure half copy = BIT-EXACT vs cast+im2col (both casts lossless). The
kernel is write-bound (f16/f32 src time identically, 736 us) -> the
gain is deleting the boundary cast kernels (~1.8 ms/frame) + halving
read traffic, NOT the gather itself.

**Patch-stack overlay verification (NEW lesson, AGENTS iron rule #1
updated)**: 0011 edits lines introduced by 0005 (the op_group_norm F16
branch) -> a per-patch independent `git apply --check --reverse` FAILS
for 0005; `--check` over multiple files compares each against the
worktree independently, it does NOT simulate sequential application.
Authoritative verification = a temp worktree from HEAD, full-stack
`--3way` replay (plain `git apply` fails at 0010 context drift; --3way
is what the canonical applier uses) + byte-for-byte `cmp` of every
touched file. apply_ggml_patches.sh idempotency fix: reverse-check
fail AND forward-check fail -> "applied, superseded by later patches"
skip (prevents --3way mis-reapplication).

**Builder i2c16()**: `!getenv("MAPGGML_NO_I2C16") && CUDA`; the two
F16->F32 im2col-entry casts in conv_2d_p16 / conv3x3_rep become
`&& !i2c16()`. Vulkan im2col is still F32-only so its cast stays
(f16a() INCLUDES Vulkan — the cast removal must be CUDA-only). All 4
builds rebuilt + symbol-verified.

**Control-identity trap**: /tmp/p4_ph16_off7.* is the PH16-OFF (lev8
behavior) archive, NOT lev9-default. The correct control = new binary
+ NO_PH16 + NO_GNMB + NO_I2C16 (three knobs) reproduces the lev8 md5
**4/4 SAME** at warmup2/repeats7. On-vs-off med_rel: depth 6.2e-3 /
local_points 6.4e-3 / conf 8.2e-4; pose EXACTLY 0.

**Gate**: pi4 kart 9/9 + f16act 6/6 + teaser 9/9 + 6/6 = **30/30**
(gate_matrix_pi4_lev10_*.log). pi3x shared-component re-gate **8/9** —
the only FAIL is q6_K CPU local_points med_rel 0.08182, bit-identical
to the §5.4 proven frame-sensitive case (the CPU backend does not
compile norm.cu/im2col.cu at all); pi3x CUDA f16 metrics are
bit-identical to the archived gate log (pose16 max 0.01374/med
0.00210, local_points max 0.77202/med 0.00465, scale 0.284590) -> the
shared f32 path is proven unchanged.

**Same-load A/B** (LOADED day — off 260.5 vs lev9's light-load 229;
serial queue, unset-vs-set env arms, f16 tier, repeats 7 warmup 2,
3 rounds each, results/pi4/lev10_gnmb_i2c16_ab/):

| tier | off | on | delta |
|---|---|---|---|
| geometry p50 | 260.5 ms | **247.6 ms** | **-12.9 ms (1.052x)** |
| stage2_phead | 65.4 ms | 41.3 ms | -24.1 ms |
| tracking p50 | 742.4 ms | **729.4 ms** | **-13.0 ms (1.018x)** |

Every round on < off on both paths.

**nsys re-check** (graphNodeId>>32, graph5=phead, nexec=6): phead
**26.05 -> 17.70 ms/frame**: GN 8.77 -> **0.27** (mb_norm 0.23 +
partials 0.04), boundary casts 2.7 -> 0.45, **im2col<half,half> 9.22
is the new dominant hotspot** (write-bound, the 9x expansion is
inherent), concat 2.5, f16 GEMM ~2.2.

**State after lev10**: CUDA geometry p50 **~247.6 ms loaded-day**
(light-load estimate ~210) vs torch 183.7 ms. Remaining gap: backbone
~+23, phead im2col write traffic (9.22 ms/frame, 9x expansion
inherent), encoder F32 remainder, Vulkan GET_ROWS coopmat (+108 ms
still open), f16act-tier net-negative fix.

## 5.17 lev11: encoder F16 island default-on — NET NEGATIVE, reverted (2026-11-25)

**Hypothesis.** nsys (lev10 profile, graphNodeId>>32, graph8=main graph)
showed the F32 encoder GEMM — cutlass `s1688gemm` "Kernel2" — at
**6.58 ms/frame, the main graph's biggest single kernel** (the f16
decoder GEMMs are only 3.6 ms). The §5.8 encoder F16 island already
exists (block4_16, highway scale s=4, outlier max 129739) but is OPT-IN
(`enc16 = f16a()`) because f16a() ALSO forces the scalar-refiner guard
(+50 ms, §5.13/§5.14). Decoupling it should harvest the encoder GEMM
on the default tier while KEEPING the tc refiner.

**Implementation.** One guard: `enc16_on() = f16a() || (CUDA &&
dtype != "f32" && !MAPGGML_NO_ENC16)` (dec16/ph16 pattern), swap
`const bool enc16 = f16a()` -> `enc16_on()`. Pure Pi4Impl builder, no
ggml patch, no shared component (pi3x unaffected, no re-gate).

**Correctness: PASS.** Control MAPGGML_NO_ENC16=1 reproduces the lev10
md5 **5/5 SAME**. Gate **30/30** (kart 9/9 + f16act 6/6 + teaser 9/9 +
6/6, gate_matrix_pi4_lev11_*.log). CPU/all-Vulkan/CUDA-f32 metrics
bit-identical to lev10 (change isolated to CUDA f16/q8_0). CUDA f16
pose16 max 0.103 / med 0.0146 (floor 0.33/0.053); visibility mean
0.01434 is tight against the 0.015 default floor but passes; CUDA q8_0
pose16 actually IMPROVES (0.0698 -> 0.0106).

**Perf: NET NEGATIVE.** Same-load ALTERNATING A/B (loaded day, 3 rounds
each, repeats 7 warmup 2, results/pi4/lev11_enc16_ab/):

| tier | off (NO_ENC16) | on (enc16) | delta |
|---|---|---|---|
| geometry p50 | 244.87 ms | 304.66 ms | **+59.79 ms (0.80x)** |
| stage1_backbone | 71.50 ms | 66.96 ms | -4.54 ms (gain real) |
| stage3_refiner | 110.76 ms | 188.67 ms | **+77.9 ms** |
| tracking p50 | 707.59 ms | 761.34 ms | **+53.75 ms (0.93x)** |

Every round on > off on both paths (alternating rules out load drift).
A quiet warmup1/repeats3 run confirms it without load: stage1 -4.86,
stage3 +17.9, net **+9.5 ms**.

**Mechanism (the smoking gun).** `refiner_build_b` 0.54 -> 9.31 ms —
graph B is REBUILT EVERY iteration (n_alive exceeds the persistent
gb_caps), while refiner_host_idx is flat (8.03 -> 7.95). The f16 depth
perturbation (med_rel ~1e-2, points cos 0.997 vs the usual 0.9996)
spreads points into MORE unique voxels -> bigger sparse submconv +
capacity churn (pitfall #21's non-monotonic n_alive). The data-dependent
refiner cost (+18..78 ms) dwarfs the encoder GEMM saving (-5 ms).

**Why dec16/ph16 were positive but enc16 is not.** Their perturbation
is smaller (decoder global max 5.74, phead 11.55) AND they sit
DOWNSTREAM of the encoder; the encoder's outlier-driven s=4 highway
rounding propagates through the decoder into the voxel grid the
refiner sparse-convolves. This ALSO unifies the f16act net-negative
explanation: it is not ONLY the scalar-refiner guard — the encoder f16
voxel spread contributes even with the tc refiner active.

**Decision: REVERTED** (`enc16 = f16a()` restored, enc16_on() removed);
the reverted default md5 is 5/5 SAME as lev10. The encoder island stays
OPT-IN (--f16-act). Lesson: a backbone F16 island's gain must be
measured END-TO-END, not per-stage — pi4's sparse refiner is
data-dependent, so an upstream precision change that spreads the point
cloud can cost far more than the GEMM savings. The remaining CUDA
geometry gap (backbone ~+23 ms) is NOT harvestable by encoder f16
alone; it needs a refiner-cost-stabilizing co-design or a different
backbone lever (flash-attn tuning, deep tc co-split).

> **Superseded by §5.18 (lev12-D)**: the churn mechanism was a property
> of the then-current capacity policy; under the monotonic gb_caps it no
> longer reproduces and the island is net POSITIVE — now default-on.

## 5.18 lev12: four-lever comparison — B and D shipped, A and C honest negatives (2026-11-24)

User directive: try ALL four candidate levers from the post-lev11 gap
analysis and compare confirmed gains. Same-load alternating A/B on a
loaded desktop day throughout (§6 discipline); every verdict backed by
microbench/gate/md5 evidence. Archives: `results/pi4/lev12_*/`.

| lever | hypothesis | verdict | evidence | production |
|---|---|---|---|---|
| A: deep tc co-split grid.z | acc[NT*16] register pressure + tiny row grid -> co-split fills SMs | **NEGATIVE** | v14 microbench 0.50x/0.86x vs v13; NOGATHER probe proves NT× A-reuse loss dominates | none (bench-only) |
| B: Vulkan GET_ROWS vec | narrow rows (C=32..128) leave 94% of 512 lanes idle — §5.11 "bandwidth-bound" only checked workgroup COUNT | **POSITIVE** | wide-ctrl 2.08x discriminator; vec microbench 2.26x/1.67x/1.63x bit-exact; perf logger 116.2→77.6 ms | patch 0012, default-on, `MAPGGML_NO_GET_ROWS_VEC` ctrl |
| C: phead fused implicit-gemm | 9x im2col write traffic is the finest-conv cost | **NEGATIVE** | finest conv is COMPUTE-bound (write 0.15 of 1.1 ms); fused scalar-FMA 0.35x loses to cuBLAS; CPU golden proves correctness | none (bench-only) |
| D: refiner stabilization + enc16 co-design | lev11 churn blocks the encoder island | **POSITIVE (verdict reversal)** | GB_TRACE: ONE rebuild both scenes, on/off n_alive <0.2%; churn premise falsified | enc16 default-on CUDA non-f32, `MAPGGML_NO_ENC16` ctrl |

### B — Vulkan GET_ROWS vec (patch 0012)

`get_rows.comp` maps 512 lanes to ne00 columns; pi4's refiner gathers
have C=32..128 -> lvl0 runs 32/512 lanes (2 B/lane). The §5.11
"bandwidth-bound, NOT dispatch" conclusion had only checked the
workgroup-count cap, never per-workgroup lane utilization (the
"coopmat" lever name was a misnomer — gather is not GEMM).
`get_rows_vec.comp`: flat 16 B-chunk mapping (uvec4 per lane, aliased
buffer views), selection gate = same-type F16/F32 + contiguous +
row-bytes%16==0 + 16B-aligned + 2D idx; everything else keeps the
scalar path bit-identical. Microbench (bit-exact): f16 lvl0
1.378→0.611 ms (**2.26x**), lvl1 1.67x, lvl2 1.63x; f32 already near
peak (4 B/lane). Gate: Vulkan fleet 16/19 — the 3 FAILs are bit-identical
under the ctrl knob (pre-existing threshold drift, ZERO 0012 effect);
pi4 f16act 6/6. A/B (teaser 512 S=2 f16 --f16-act, 3 rounds): geo
495.5→460.4 (**−35.2 ms**), trk 1078.7→1037.1 (**−41.6 ms**), vec wins
every round. Full archive: `lev12_vk_getrows/README.md`.

### D — encoder island default-on: the lev11 verdict REVERSED

Telemetry knobs added (builder-only): `MAPGGML_GB_TRACE=1` (per-iter
n_alive/caps/rebuild trace) + `MAPGGML_GB_HEADROOM=<f>` (capacity growth
factor override, default 1.1). Re-running the lev11 experiment
(`MAPGGML_ENC16=1` opt-in on the default tier) showed the churn DOES
NOT REPRODUCE: kart AND teaser rebuild graph B exactly ONCE (f0 it0),
encoder-island on/off n_alive within 0.2%, active sets shrink inside
the 10% headroom. The lev11 per-iter rebuilds were a property of the
then-current capacity policy — the monotonic
`gb_caps = max(old, alive*1.1+1)` policy (shipped with the lev10/11
refiner work) already stabilizes the refiner; GB_HEADROOM has nothing
to fix. With the penalty gone the island's stage1 gain is harvestable:

- A/B geo (teaser 512 S=2 f16, 5 rounds alternating): p50 med
  214.9→203.0 ms (**−11.9 ms, 0.945x**, on wins 4/5); stage1 −6.0 ms
  stable every round; stage3 FLAT (69.3→70.0); build_b ~1 ms both.
- trk 3 rounds: stage1 −7 ms, stage3 flat; p50 medians load-contaminated
  (stage4 swings 387–606 ms), not used as the verdict.
- ctrl identity: `MAPGGML_NO_ENC16=1` reproduces pre-change md5 5/5
  SAME; final default == experiment-on md5 5/5 SAME.
- Gate **30/30** (kart 9/9 + f16act 6/6 + teaser 9/9 + f16act 6/6);
  tight-but-passing CUDA f16 margins: visibility 0.01434<0.015,
  tracks_2d 3.20<3.6, tracks_3d 0.123<0.15.

Shipped: `enc16 = f16a() || (!NO_ENC16 && CUDA && dtype != "f32")`
(dec16/ph16 pattern; f32 tier/CPU/Vulkan unchanged). Archive:
`lev12_enc16_stab/README.md`.

**Methodology lesson (new pitfall candidate):** a NEGATIVE verdict whose
mechanism lives in another subsystem (capacity churn) must be RE-PROBED
when that subsystem changes — the lev11 rejection silently expired and
left −12 ms on the table. Telemetry-first (GB_TRACE) falsified the
premise in two runs before any optimization was written.

### Net position after lev12

CUDA geometry (teaser 512 S=2 f16, loaded day): ~215 → ~203 ms
(−11.9 ms enc16; B is Vulkan-only). Vulkan geometry: ~495 → ~460 ms
(−35.2 ms GET_ROWS vec). Remaining gap vs torch 183.7 ms: host index
floor (~86 ms, GPU-side hashmap port = multi-session) + deep fused
tc gather+GEMM (A/C negatives show scalar fusion loses; needs a real
tensor-core implicit-gemm kernel) — unchanged feasibility ranking
from §5.11.

## 5.19 lev13: Vulkan series — vk-1/vk-2/vk-4 shipped, vk-3 flat (2026-11-25)

User directive: close the Vulkan gap comprehensively. Gap survey
(teaser 512 S=2 f16, perf logger): GN single-workgroup 32 ms, phead F32
stream, host idx + upload ~122 ms, backbone F32 GEMMs. Four levers, each
microbench/probe → implement → gate 30/30 → same-load alternating A/B
(loaded day throughout). Archives: `results/pi4/lev13_*/`.

| lever | mechanism | Δmed geo | Δmed trk | status |
|---|---|---|---|---|
| vk-1 GN tree | Vulkan `group_norm.comp` = ONE workgroup/group; groups=1 finest taps reduce 262144 elems on one block (18 calls x 1787 us = 32.2 ms). Builder-side `gn_vk`: pow2 halving-ADD trees over {B,R,S} views, single-pass var, repeat-broadcast normalize | **−55.4** | **−70.0** | shipped (builder-only, `MAPGGML_NO_GNVK` ctrl) |
| vk-2 phead F16 island | patch **0013** im2col-f16-src (f16→f16 / f16→f32 variants; `float val` local — float16_t locals need explicit_arithmetic_types); ph16/i2c16 extended to Vulkan; gn_vk accepts F16 (F32 accum) | **−22.6** | **−20.3** | shipped (f16act tier BIT-EXACT vs ctrl) |
| vk-3 encoder island re-probe | pitfall #34 re-probe of lev11 under the monotonic gb_caps policy | −0.3 (flat) | — | NOT shipped; Vulkan GEMMs stay F32, activation bytes don't translate (contrast CUDA −11.9 ms, §5.18-D) |
| vk-4 conv0 device idx | patch **0014** `ggml_vk_refiner_conv0()` — see below | **−23.0** | **−23.2** | shipped (7/7 bit-exact, `MAPGGML_NO_VKCONV0` ctrl) |

### vk-4 — upload microbench falsification, then bytes

Production `refiner_upload` 43.96 ms for ~53 MB (~1.2 GB/s) looked like
per-call fence overhead (47 `tensor_set`, each doing temporary-context +
staging + submit + waitForFences). `tests/upload_vk_bench.cpp` (47
production-shaped tensors, 5 arms: 47/1-set x pageable/pinned + prefix):
**ALL arms ~4.9 ms @ 10.8 GB/s** — per-call cost is MICROseconds; upload
is bandwidth-bound at the PCIe ceiling. The 43.96 ms = 6 uploads (S=2 x
3 iters). **The lever is BYTES, not call count.**

Byte audit: `b_idx[0]` = N0*27 ints = 28.3 MB = 53% of traffic, and level
0 is the DENSE pixel grid — its 27-way probe is a pure integer function
of the 1 MB z-bin array, NO hashmap. Patch 0014 (4 files, Vulkan-only,
CUDA-refiner.h twin style): `refiner_conv0.comp` (one thread per
(pixel,k) probe) + gen variant + pipeline + exported
`ggml_vk_refiner_conv0()` (sync compute submit, same fence protocol as
buffer_write, `ggml_vk_sync_buffers` barrier). Builder: `b_zbin0` {N0}
I32 input, host conv0 fill skipped, upload = 1 MB + kernel call instead
of 28 MB; `b_idx[0]` stays an input leaf written before each compute
(one-compute-per-write, pitfall #16 safe).

Evidence: 7/7 outputs byte-identical on/off; gate 30/30; A/B 3/3 rounds
win both paths (geo ctrl 344.8/341.2/343.0 vs vk 315.9/320.0/320.1);
perf logger refiner_upload 43.96→27.24 ms, fill_conv0 9.12→0.01 ms.
Patch replay-cmp 21/21 byte-identical (iron rule #1).

### Net position after lev13

Vulkan geometry P50 (teaser 512 S=2 f16, loaded day): **472.6 → ~320 ms**
(cumulative −101 ms from the three shipped levers; loaded-day absolutes
drift — the alternating deltas are the evidence). Remaining gap vs
torch 183.7 ms:

1. host idx ~43 + upload ~27 = ~70 ms floor — pooled levels 1-4 still
   build bins/slots on the host; the full CUDA-0009-style Vulkan port
   (bins kernels + readbacks, 4x pool_level with first-touch order
   contract, da_table/hashmap, fill kernels) is multi-session engineering;
2. backbone F32 coopmat GEMMs — an F16 coopmat path is the prerequisite
   for any Vulkan encoder-island win (vk-3);
3. phead finest conv is compute-bound (§5.18-C) — needs a real
   tensor-core implicit-gemm kernel, unchanged from §5.11.

**Methodology lessons (pitfall candidates):** (a) a per-call-overhead
hypothesis for N small uploads must pass a same-bytes 1-call microbench
before any batching/pinning work — here all five arms were equal and two
planned levers died in one 20-minute bench; (b) shell `basename` carries
the source prefix — an A/B cmp loop built `off.<on-prefix>.<name>` paths
and reported 7/7 false DIFFs on identical files; strip with `${f#prefix}`
and confirm with a value-level probe before believing a DIFF.

## 5.20 lev14: survey + Gap2 falsification + vk-5 subgroup NORM (2026-11-25, patch 0015)

Full evidence: `benchmarks/results/pi4/lev14_survey_gap2/`,
`lev14_gap1_plan/`, `lev14_vk5_norm_sg/`.

**Survey (per-op profile, GGML_VK_PERF_LOGGER)**: GPU 248.1 ms =
MUL_MAT 104.45 (refiner im2col GEMM 62.8 + backbone ~31 + phead 2.83) /
GET_ROWS 33.32 / NORM 25.38 (refiner LN 16.1) / ADD 25.12 / IM2COL 13.26 /
small-op tax ~49. Total 248 GPU + 43 host + 27 upload ≈ 318 ≈ wall 320.
The "backbone 60%+" premise was FALSIFIED — the MUL_MAT bulk is the
refiner im2col GEMM.

**Gap 2 (F16 coopmat) CLOSED, premise falsified**: the device reports
`matrix cores: NV_coopmat2`; upstream ggml-vulkan already creates and
selects the f16 coopmat matmul pipelines (matmul_f16_f32 cm1/cm2,
ggml_vk_get_mul_mat_mat_f16acc). Measured backbone GEMMs 72-122 TFLOPS
= f16 tensor-core throughput. This also explains vk-3's flat verdict:
the GEMMs were ALREADY f16 — activation-byte cuts don't translate.
**§5.19 remaining-gap item 2 ("backbone F32 coopmat") is superseded.**
GET_ROWS audit (vk-6): lvl0 gather 1077 GB/s ≈ bandwidth-saturated;
the residual is small-gather dispatch tax — demoted to candidate.

**vk-5 (patch 0015, shipped default-on, MAPGGML_NO_NORM_SG ctrl)**:
subgroup-per-row LayerNorm for narrow rows (ne00<=64 && <=2*sg_size,
contiguous): per-lane strided partial sums + subgroupShuffleDown tree +
lane0 broadcast — the SAME operation order as the legacy shared-memory
tree, hence bit-exact by construction; no barriers, 16 rows/workgroup.

The bit-exact hunt exposed a new driver behavior (AGENTS pitfall #38):
**NV FMA contraction is context-sensitive** — `s2 += v*v` contracted in
the subgroup shader but not in norm.comp's shared-vec2 loop (1 ulp at
C=64), and `var = s2/N - mean*mean` contracted in legacy but not in the
precise subgroup version (inv_std 8 ulp on large-mean rows). Benign
[-1,1] microbench data hid the var-form difference through every shape
probe; only adversarial data (mean=1000/std=0.006, mean=1e4) reproduced
it. Fix: GLSL `precise` on BOTH shaders (double pin) — IEEE semantics
pinned, no reliance on driver behavior.

Evidence: microbench 16/16 + adversarial/benign probes 18/18 = 34/34
byte-identical; production teaser 7/7 + kart tracking 13/13
byte-identical; f16 lvl0 0.964→0.071 ms (13.6x, 1423 GB/s), lvl1
0.512→0.039 (13.1x), qk_norm enc 7.0x; wide rows (C>=128) fall back to
legacy, on/off flat. pi4 gate 30/30. Fleet Vulkan gate 18/18 after
honest threshold recalibration: the precise pin moved vggt-1b's Vulkan
f16 depth floor 0.00440→0.00791 (CPU 0.00027 / CUDA 0.00207 unchanged —
IEEE vs contracted rounding, expected semantic change, not a porting
bug); omega q6_K / vggt q5_K borderline FAILs proved frame-dependent on
ALL backends (LCG gate frames; canonical frames pass) via a
temporary-revert A/B whose no-precise numbers matched the lev12
historical baseline digit-for-digit. Thresholds recalibrated to measured
floors x >=1.4 margin (cmp_gate_matrix.py comments); precise IMPROVED
omega (q6_K 0.02718→0.02418, f16 0.00576→0.00416).

Same-load A/B (stable-load rounds r4-r6, loaded day): geo 313.6/313.0/
314.8 → 292.9/293.7/291.6 (**−20.7/−19.3/−23.3 ms, 3/3**); trk
828.5/831.6/826.8 → 813.0/803.9/801.6 (**−15.5/−27.7/−25.2 ms, 3/3**).
Rounds r1-r3 archived as load-drift (ctrl geo 358-535). Patch
replay-cmp 23/23 identical; four builds rebuilt.

### Net position after lev14

Vulkan geometry P50 ~320 → **~293 ms** (stable loaded day). Remaining
gap vs torch 183.7 ms, re-ranked by the survey:

1. host idx ~43 + upload ~27 ≈ 70 ms — Gap1 GPU hashmap port, planned
   as S1-S5 sessions in `lev14_gap1_plan/` (first-touch order + shared
   pool_cnt are load-bearing; sort-free equivalent must be microbenched
   first, pitfall #23);
2. refiner im2col GEMM 62.8 ms at 22-60 TFLOPS — lev12-C falsified
   fused implicit-gemm (0.35x); deeper kernel engineering only;
3. small-op dispatch tax ~49 ms (ADD/CONT/CONCAT/CPY) — graph-level
   fusion candidate.

## 5.1 q8_0 CUDA scale drift: root cause and fix (2026-11-21)

Symptom: teaser q8_0/q6_K CUDA metric scale drifted **21%** (kart passed).
Evidence chain (all probes in-session, no hand-waving):
- converter dequant round-trip: the GGUF weights are CORRECT (corr 0.99998
  = normal q8_0 floor) — the earlier "mis-quantized converter" hypothesis
  was falsified and its `.T` "fix" rolled back (it was the real bug);
- single-op probes (2D/3D/real activations/dirty pool): clean;
- module-bisect mixed GGUFs: encoder seeds the drift, decoder amplifies;
- per-node dumps: enc_out deviation identical on CUDA and CPU (0.0286),
  the fork is inside the 16 decoder steps (readout 0.235 CUDA vs 0.039 CPU);
- **decisive**: a numpy q8_1 activation-quantization simulation matches the
  CUDA MMQ kernel output to med 1.1e-6 — the kernel is correct; the noise
  is ALGORITHMIC: MMQ quantizes activations to q8_1 online (block scale
  max/127), med rel 0.0054 / p99 0.39 = **33x the weight-quant noise**.
  pi4's 18+16-block stack with massive activations (enc blk0 absmax 115k)
  amplifies it chaotically on the degenerate teaser identical-frame pair.

Fix: `Pi4Impl` opts into **CUDA dequant staging** (virtual hook, pi4-only):
quantized weights are dequantized to F32 at load (ggml type traits
`to_float`, same math as the CPU backend), so CUDA q8_0 no longer quantizes
activations. Teaser scale rel 21.35%→**1.55%**, lp med_rel vs f16
0.316→0.013; kart gate stays PASS; CPU/Vulkan keep native quantized GEMM.
Cost: CUDA q8_0 VRAM grows to the f32 tier (~1.5 GB weights) and GEMMs run
f32 cuBLAS — acceptable because pi4's bottleneck is refiner gather
bandwidth, not GEMM throughput (q8_0 latency ≈ f16: 642.0 vs 641.3 ms).
The `--f32-accuracy` CLI flag (exact-F32 attention + no TF32) remains as a
parity diagnostic.

## 5.2 Gate threshold recalibration (2026-11-21)

The teaser copy-pair (identical frames) is a chaos amplifier: the ref's
official bf16-autocast trajectory diverges from any f32 trajectory through
the deep stack + the refiner's discrete z-bin active sets. Decisive probe:
pure-f32 torch (autocast disabled) on teaser gives points med **0.020** vs
cpp f32 (vs 0.184 against the bf16 ref); torch's own f32-vs-bf16 scale
differs 0.74% there; cpp f32 CUDA-vs-CPU agree at 0.006. Thresholds were
recalibrated to the measured floors x1.4 across BOTH frame sets x 3 quants
x 3 backends (full derivation in cmp_gate_matrix.py's pi4 comment). The
The 130-set ETH3D bench (real frames) remains the authoritative accuracy
evidence: two-sided deltas <= 0.9% on pointmaps / depth / ATE (§3,
re-measured 2026-11-27).

## 5.3 Tracking latency (2026-11-22, kart S=2 512, steady-state P50)

| Backend | torch fp32 +tracking | cpp f16 | cpp q8_0 | vs torch |
|---|---|---|---|---|
| CUDA | 593.1 ms | **1201.0 ms** | 1295.6 ms | 0.49x |
| Vulkan | — | **1240.5 ms** | 1224.0 ms | — |
| CPU (32t) | — (FlexGEMM CUDA-only) | 31409.5 ms | 33075.3 ms | — |

Tracking-only delta: torch 593.1-183.7 = 409.4 ms vs cpp CUDA
1201.0-641.3 = 559.7 ms (**0.73x**) — the tracking heads themselves are
much closer to official than the geometry path (0.29x), because they are
dense conv/attention graphs with no sparse-refiner gather bottleneck.
The overall 0.49x is still dominated by the refiner inversion (§5);
closing it needs the fused sparse-conv CUDA kernel. Measured with
`bench_latency.py --tracking` (CLI in-process warmup+repeats) and
`bench_torch_pi3x.py --arch pi4 --tracking` (official query_frame=0 path,
cuda.synchronize wrapped); JSONs in results/pi4/*_tracking*.

## 6. Viewer export (pi4_scene_v1)

`scripts/export_pi4_viewer.py` divides the METRIC cli outputs back to
native scale and calls the OFFICIAL `pi4.visualization.save_visualization`
— every display policy (geometry-confidence + depth/normal edge filtering,
linspace budget, 40 MB chunk cap, preview PLY) is the official code.

- scene.json **structurally identical** to `example.py`'s output
  (camera_convention/coordinates/format/frames/image_size/metric_scale/
  preview/source/tracks/viewer all match; format = pi4_scene_v1);
- served with the official `viewer/serve.py` (stdlib + vendored three.js):
  299,545 points rendered, camera stream + render budget + scene layers +
  point size / opacity controls all live, 0 console errors.
- **tracking export (2026-11-22)**: when the CLI ran `--tracking`, the
  exporter feeds tracks_3d/tracks_2d/visibility/tracking_confidence/
  dynamic_mask + query_frame=0 to the official save_visualization
  (tracks_3d stays METRIC — official lift_tracks semantics). Browser
  verification of the kart scene: `has_motion_mask=true`, Point
  trajectories layer live (256 tracks selected / 24 valid / 24 trail
  segments, track-count/trail-duration/confidence filters), Motion
  visibility dropdown (current motion + background / motion only / all
  frames / static background), 2/2 frames, **0 console errors**.

![viewer](../../results/pi4/viewer_initial.png)

![viewer tracking default](../../results/pi4/viewer_tracking_default.png)

![viewer tracking tracks+motion](../../results/pi4/viewer_tracking_tracks.png)

## 7. Reproduce

```bash
# weights + submodule (one-time)
python3 scripts/download_pytorch_ckpts.py --only pi4

# converter (shipped f16 / q8_0; --outtype f32 regenerates the dev probe)
python3 scripts/convert_pi4_to_gguf.py models/pytorch/pi4/model.safetensors \
    models/gguf/pi4-f16.gguf --outtype f16

# gate matrix (6/6 geometry + tracking in the same cells)
./scripts/e2e_gate_matrix.sh pi4

# tracking inference + latency (both sides)
./run_mapggml.sh infer --models pi4 --tracking --images f0.jpg f40.jpg
build-cuda/bin/vggt-cli --model models/gguf/pi4-f16.gguf --bin frames.bin \
    --H 512 --W 512 --S 2 --tracking --out-prefix /tmp/pi4_trk
python3 benchmarks/bench_latency.py --cli build-cuda/bin/vggt-cli \
    --models-dir models/gguf --model pi4 --quants "f16 q8_0" \
    --frames frames.bin --H 512 --W 512 --S 2 --tracking
python3 scripts/bench_torch_pi3x.py --arch pi4 --tracking \
    --frames frames.bin --H 512 --W 512 --S 2

# official bench (130 sets, two-sided)
PYTHONPATH=.:.. python3 scripts/bench_official_eth3d.py --arch pi4 \
    --gguf models/gguf/pi4-f16.gguf --num-sets 130 \
    --data-root <eth3d> --metadata-dir <metadata>

# recon comparison + charts
python3 scripts/compare_reconstruction_pi3x.py --arch pi4 \
    --data-root <eth3d> --metadata-dir <metadata>
python3 scripts/plot_charts_model.py --arch pi4 \
    --gate-log benchmarks/results/pi4/gate_matrix_pi4.log \
    --torch-prefix /tmp/mapggml/ref/pi4 --cpp-prefix <f16 cli prefix>

# viewer export + serve
./run_mapggml.sh pi4-viewer --images frame0.jpg frame40.jpg
python3 third_party/pi4-src/viewer/serve.py <out>_viewer --port 8080
```
