# Github: https://github.com/Asher-1/map-anything-ggml

# MODEL CARDS — all eight supported models (ckpts, GGUF, accuracy, speed)

> This directory (`cpp_ggml/models/`) holds the official torch checkpoints
> (`pytorch/<model>/`, conversion-only) and the GGUF files the C++ runtime
> loads (`gguf/`): 8 architectures / 10 GGUF stems, 27 shipped files — each stem in
> f16 + q8_0 plus ONE measured K-quant (q6_K for omega/pi3x/dust3r, q5_K for
> pi3/mapanything); pi4/vggt-1b/moge2 stop at q8_0. Since 2026-10-17 the runtime
> stages F16 weights as F32, so f16 is the accuracy tier everywhere and every
> f32 GGUF (the six older models' and pi4's) was retired on 2026-11-28
> (numeric duplicates at 2x size), together with the mapanything q6_K /
> vggt-1b q5_K tiers; mapanything ships q5_K since the same day (a size tier,
> §3.7) — local and on HuggingFace `Asher-1/multi_view_recon` (27 files:
> 25 GGUFs, README, .gitattributes).
>
> **Data dates: accuracy 2026-11-27 (mapanything q5_K 2026-11-28), gate matrix
> 2026-11-28 (57/57 fleet PASS + 3/3 for the mapanything q5_K tier added later
> that day), CUDA / Vulkan latency 2026-11-27 (mapanything 2026-11-28), CPU
> latency 2026-11-28.** Every accuracy number was re-measured with the
> official protocol on the current binary (ggml patch stack 0001-0007; 0004 is
> the CUDA-only REPLICATE-pad mode, 0005 the opt-in FP32 accumulator for F16
> GEMMs, 0006 the bit-exact im2col adjacent-iow tiling and 0007 the k==s
> conv_transpose GEMM rewrite — all five used by moge2 alone); the
> gate and the CPU latency were re-run after the CPU encoder dequant-staging
> fix of 2026-11-28 (§4). What moved against the
> 2026-10-06 edition of this document is listed in §8.
>
> All figures (raw links) and all referenced documents (blob links) use
> **absolute GitHub URLs** (branch `main`), so the document renders anywhere
> — no checkout required:
> `https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/...`

## 1. The eight models at a glance

Accuracy = official MapAnything ETH3D protocol (130 sets, seed 777, 2 views,
Wx336, two-sided vs the official PyTorch; lower is better except AUC@5).
Speed = steady-state CUDA P50 latency vs the official torch fp32 baseline
(RTX 4090, square 2-view inputs, desktop load present — not exclusive).

**MoGe-2 (§3.10) is NOT in this table**: it is MONOCULAR, so the 2-view
ETH3D protocol does not apply to it. It is gated on its own (6/6) and
evaluated on the OFFICIAL MoGe harness (`--mg moge2`, 10 benchmarks / 7500
images); its numbers, the paper-protocol pin and its speed table are in §3.10.

| Model | Family / paradigm | pointmaps↓ | depth↓ | ATE↓ | AUC@5↑ | rot°↓ | metric scale↓ | CUDA q8_0 | vs torch | gate |
|---|---|---|---|---|---|---|---|---|---|---|
| **vggt-omega** (default) | vggt (N-view) | **0.0301** | **0.0209** | **0.0066** | **78.3** | **0.66** | 0.762 | 74.1 ms | 0.88x | 9/9 |
| pi4 | pi3-family + metric + sparse refiner | 0.0481 | 0.0368 | 0.0118 | 63.7 | 1.35 | 0.208 | 171.0 ms | 1.07x | 6/6 (f16/q8_0) |
| pi3x | pi3 + metric scale | 0.0535 | 0.0369 | 0.0163 | 66.5 | 2.16 | 0.251 | 209.1 ms | 1.39x | 9/9 |
| mapanything | unified (N-view, AAT) | 0.0552 | 0.0469 | 0.0124 | 57.5 | 0.92 | **0.161** | 130.1 ms | 1.91x | 9/9 |
| pi3 | pi3 (N-view) | 0.0695 | 0.0507 | 0.0184 | 52.5 | 1.34 | 0.733 | 115.5 ms | 2.06x | 9/9 |
| vggt-1b | vggt (N-view) | 0.0716 | 0.0509 | 0.0234 | 63.7 | 2.24 | 0.788 | 179.6 ms | 1.63x | 6/6 (f16/q8_0) |
| dust3r | pair-wise ancestor | 0.1009 | 0.1033 | 0.0510 | 7.4 | 2.75 | 0.898 | 77.8 ms | 1.71x | 9/9 |

Accuracy columns are cpp f16 (the accuracy tier) — torch f32 columns are in
every card. The gate column is the 2026-11-28 matrix (every shipped tier x
CPU/CUDA/Vulkan, **57/57 PASS**): the three CPU cells that failed on
2026-11-27 (omega q8_0 depth, pi3 q5_K and pi3x q6_K local_points) were
fixed at the root — ggml-cpu quantizes the ACTIVATIONS under quantized
weights, the CPU backend now stages the encoder's quantized weights as F32 —
with the thresholds unchanged; the mapanything q5_K tier added later that day
passed 3/3 in a separate run (60 shipped cells in total); see §4 and
[benchmarks/results/gate_matrix.md](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/results/gate_matrix.md).
The CUDA latency cell of mapanything is its 2026-11-28 re-measure (§1.1), the
other six are from the 2026-11-27 session.

How to read the figures embedded in every card below:

- `e2e_latency_bar` — steady-state P50 latency (log axis): official torch
  fp32 vs cpp f16/q8_0/K tier, per backend;
- `quant_pareto_3d` — file size vs pose error vs depth error per quant;
- `parity_scatter` — cpp f16 vs torch f32 per-point parity (fixed frames);
- `pose_error_heatmap` — gate-matrix error heatmap (quants x backends);
- `recon_depth/pointcloud/metrics_comparison` — real-scene ETH3D courtyard
  reconstruction (GT / PyTorch / cpp quants side by side, avg_dis scale
  alignment, view0-frame point clouds).

Cross-model charts (all seven, one protocol; source table [fleet_summary.md](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/charts/fleet/fleet_summary.md), reading guide and full ranking in §1.2-1.3):

![fleet accuracy vs latency](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/fleet/accuracy_vs_latency.png)

*Accuracy vs CUDA latency — one panel per metric; filled = f16, ring = the shipped K tier, line = one model. omega leads every panel; dust3r is the least accurate and the second-fastest on CUDA; pi4 trades latency for metric scale (its ring sits on the dot: q8_0 buys no latency there).*

![fleet speedup vs torch](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/fleet/speedup_vs_torch.png)

*Speedup vs the official torch fp32 CUDA baseline (left, log; >1 = cpp faster) and absolute CPU latency (right). pi3 leads (2.06x on q8_0, 2.00x on q5_K), omega (0.88x / 0.82x) is the only sub-parity model; on CPU dust3r and omega are fastest.*

![fleet size vs accuracy](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/fleet/size_vs_accuracy.png)

*Quantization Pareto: GGUF size vs depth / ATE / metric scale per shipped tier. Flat lines = quantization-robust; the metric-scale panel is meaningful only for pi4 / pi3x / mapanything.*

### 1.1 Same-session latency (CUDA / Vulkan 2026-11-27 — mapanything 2026-11-28 —, CPU 2026-11-28; P50 ms, 2 views)

| Model | input | torch fp32 CUDA | CUDA f16 / q8_0 / K | Vulkan f16 / q8_0 / K | CPU f16 / q8_0 / K | torch fp32 CPU |
|---|---|---|---|---|---|---|
| vggt-omega | 512² | 64.9 | 111.5 / 74.1 / 78.6 | 96.2 / 92.0 / 96.0 | 7087 / 7371 / 7265 | — |
| pi4 | 512² | 183.7 | 171.5 / 171.0 / — | 189.9 / 187.7 / — | 14633 / 14827 / — | — |
| pi3x | 518² | 290.9 | 265.5 / 209.1 / 216.4 | 255.3 / 249.8 / 256.3 | 13090 / 12618 / 12752 | 17526 (09-22) |
| mapanything | 518² | 247.8 | 206.8 / 130.1 / 133.7 | 195.9 / 191.2 / 198.2 | 11473 / 11535 / 11805 | 12814 (09-22) |
| pi3 | 518² | 238.4 | 175.6 / 115.5 / 119.4 | 122.9 / 119.2 / 123.4 | 9145 / 9683 / 10328 | 13744 (09-22) |
| vggt-1b | 518² | 293.6 | 235.9 / 179.6 / 182.5 | 207.1 / 200.5 / 203.9 | 12726 / 13341 / — | 12738 (09-22) |
| dust3r | 512² | 132.9 | 89.7 / 77.8 / 79.5 | 78.5 / 76.8 / 81.1 | 4186 / 4117 / 4170 | 5559 (09-23) |

CUDA/Vulkan: 10 repeats, 3 warm-up (2026-11-27; mapanything 2026-11-28). CPU: 3
repeats, 1 warm-up, re-measured 2026-11-28 on the dequant-staged binary under
shared desktop load (f16 weights are unchanged by the fix, so its column only
shows the session noise: dust3r −12%, pi3 −7%, pi4 −5%, the rest within 3%).
mapanything was re-measured on all three backends on 2026-11-28 when its q5_K
tier was added: its f16 control reads CUDA 206.8 ms vs 184.0 (+12%), Vulkan
195.9 vs 159.3 (+23%) and CPU 11473 vs 11084 (+4%) — a heavier shared-load
session than the fleet rows, so compare its tiers with each other
(q5_K is +2.8% / +3.7% / +2.3% slower than q8_0 on CUDA / Vulkan / CPU),
not with the other models' rows. vggt-1b keeps its CUDA/Vulkan K column as
the record of its retired q5_K tier; its CPU K cell was not re-run. The torch
CPU column keeps the 2026-09-22/23 exclusive measurements. Raw JSONs: the
`latency_<stem>_*.json` / `bench_torch_*.json` files in each
`benchmarks/results/<model>/`.

How to read the three fleet charts:

- **Accuracy vs CUDA latency** (six panels, one per metric; x = CUDA P50 latency on a log axis). A filled dot is the f16 tier (the accuracy tier; its weights are staged as F32 at load), the ring of the same colour is the model's shipped K tier (q8_0 for pi4 and vggt-1b), and the line joins the two tiers of one model. A short line = a quantization-robust model; the line always points right or stays flat because q8_0/K runs quantized GEMM while f16 runs F32 math. When the ring sits around the dot the two tiers are equally fast — that is pi4 (171.5 -> 171.0 ms: its sparse refiner is dtype-independent, so quantization only shrinks the file), and it is why pi4 looks like a single point at first glance. Left-and-down (left-and-up for AUC@5) is better.
- **Speedup vs torch** (left: official torch fp32 CUDA P50 divided by the cpp tier, log axis, dashed line = parity; right: absolute CPU P50 in seconds). Above 1.0 the cpp runtime is faster than the official implementation on the same shape and GPU. The right panel has no torch bars because the torch CPU baseline was measured only for some models.
- **Size vs accuracy** (GGUF size vs depth / ATE / metric scale). Every model's f16 -> q8_0 -> K tier is one polyline (two points for pi4 and vggt-1b: their q6_K / q5_K tiers were measured and retired, see the notes in `fleet_summary.md`); a flat line is a quantization-robust model, the horizontal extent is what quantization buys in download size. The metric-scale panel is meaningful only for pi4 / pi3x / mapanything; the other four have no metric head, so their scale is arbitrary.

### 1.2 Cross-model ranking (cpp f16, official 130 sets, 2026-11-27)

Bold = best in the column. The metric-scale column excludes the four non-metric models (omega, pi3, vggt-1b, dust3r: no metric head, scale arbitrary).

| Model | pointmaps↓ | depth↓ | ATE↓ | AUC@5↑ | rot°↓ | metric scale↓ | K tier | K vs f16: pointmaps / ATE / AUC@5 |
|---|---|---|---|---|---|---|---|---|
| vggt-omega | **0.0301** | **0.0209** | **0.0066** | **78.3** | **0.66** | n/a | q6_K | +0.6% / -0.8% / -0.92 pt |
| pi4 | 0.0481 | 0.0368 | 0.0118 | 63.7 | 1.35 | 0.208 | q8_0 | -0.5% / -0.5% / +0.15 pt |
| pi3x | 0.0535 | 0.0369 | 0.0163 | 66.5 | 2.16 | 0.251 | q6_K | +0.3% / -0.4% / -0.62 pt |
| mapanything | 0.0552 | 0.0469 | 0.0124 | 57.5 | 0.92 | **0.161** | q5_K | +1.2% / +1.4% / -1.85 pt |
| pi3 | 0.0695 | 0.0507 | 0.0184 | 52.5 | 1.34 | n/a | q5_K | -5.1% / -15.4% / -2.00 pt |
| vggt-1b | 0.0716 | 0.0509 | 0.0234 | 63.7 | 2.24 | n/a | q8_0 | +1.7% / +2.9% / -0.62 pt |
| dust3r | 0.1009 | 0.1033 | 0.0510 | 7.4 | 2.75 | n/a | q6_K | +0.3% / -0.5% / +0.62 pt |

Reading of the accuracy table:

- **vggt-omega leads every accuracy metric** — the second-best (pi4) is 37% higher on pointmaps and 43% higher on depth, its ATE is 0.0066 vs the fleet's next 0.0118, and its AUC@5 (78.3) is 66.5 -> 78.3 against the runner-up pi3x.
- **pi4 is second on geometry** (pointmaps 0.0481, depth 0.0368 — a hair under pi3x's 0.0369 — and ATE 0.0118) and **second on metric scale** (0.208), at 2.3x omega's CUDA latency; the gap to omega is the price of the sparse refiner + tracking path, not of accuracy.
- **mapanything owns metric scale** (0.161, 22% below pi4) and is the second-best on rotation (0.92 deg) with a top-3 ATE (0.0124); its depth (0.0469) sits behind pi3x / pi4.
- **pi3x** is the balanced non-metric choice (pointmaps 0.0535, AUC@5 66.5 = second-best); **pi3** is the lineage baseline with the weakest AUC@5 among the N-view models (52.5); **vggt-1b** trails pi3x / pi4 on every geometry column (its AUC@5 63.7 ties pi4); **dust3r** is last everywhere — pair-wise, no pose head (ATE recovered by Procrustes), AUC@5 7.4.
- **cpp f16 vs official torch f32**: pointmaps within 0.0%..3.6% (absolute) for all seven (pi3's cpp column is 3.6% *better* than its torch column — trajectory noise of the protocol, not a porting gain; both sides are inside the bench's own run-to-run band). The fleet comparison therefore ranks the *models*, not the runtime.
- **K tier vs f16**: pointmaps move -5.1%..+1.2% (largest magnitude outside pi3: +1.2% on mapanything); AUC@5 moves -2.00..+0.62 points. pi3's q5_K reads *better* than its f16 on pointmaps (-5.1%) and ATE (0.0156 vs 0.0184) but worse on depth (+2.0%) and AUC@5 (-2.0 pt) — the sign flips across metrics, i.e. it is the same protocol noise, so no K tier is an accuracy upgrade; they buy size and CUDA speed.

### 1.3 Cross-model speed and size (same sessions as §1.1)

| Model | shape | torch fp32 CUDA | CUDA f16 → K tier | Vulkan f16 → K tier | CPU f16 → K tier (q8_0 if none) | CUDA speedup f16 / K | Vulkan speedup f16 / K | GGUF f16 / q8_0 / K (GB) |
|---|---|---|---|---|---|---|---|---|
| vggt-omega | 512x512 | 64.9 ms | 111.5 → 78.6 ms | 96.2 → 96.0 ms | 7.1 → 7.3 s | 0.58x / 0.82x | 0.67x / 0.68x | 2.29 / 1.32 / 1.05 |
| pi4 | 512x512 | 183.7 ms | 171.5 → 171.0 ms | 189.9 → 187.7 ms | 14.6 → 14.8 s | 1.07x / 1.07x | 0.97x / 0.98x | 1.24 / 0.89 / 0.89 |
| pi3x | 518x518 | 290.9 ms | 265.5 → 216.4 ms | 255.3 → 256.3 ms | 13.1 → 12.8 s | 1.10x / 1.34x | 1.14x / 1.13x | 2.04 / 1.13 / 0.89 |
| mapanything | 518x518 | 247.8 ms | 206.8 → 133.7 ms | 195.9 → 198.2 ms | 11.5 → 11.8 s | 1.20x / 1.85x | 1.26x / 1.25x | 2.95 / 1.32 / 0.90 |
| pi3 | 518x518 | 238.4 ms | 175.6 → 119.4 ms | 122.9 → 123.4 ms | 9.1 → 10.3 s | 1.36x / 2.00x | 1.94x / 1.93x | 1.92 / 1.03 / 0.67 |
| vggt-1b | 518x518 | 293.6 ms | 235.9 → 179.6 ms | 207.1 → 200.5 ms | 12.7 → 13.3 s | 1.24x / 1.64x | 1.42x / 1.46x | 2.54 / 1.50 / 1.50 |
| dust3r | 512x512 | 132.9 ms | 89.7 → 79.5 ms | 78.5 → 81.1 ms | 4.2 → 4.2 s | 1.48x / 1.67x | 1.69x / 1.64x | 1.23 / 0.73 / 0.60 |

Reading of the speed table (shared desktop load present; mapanything's CUDA/Vulkan row is its heavier 2026-11-28 session):

- **CUDA, q8_0 / K vs f16**: quantized GEMM cuts latency by 37% (mapanything: 207 -> 130 ms) down to 0.3% (pi4 — its sparse refiner is dtype-independent); the K tier adds +0.0%..+6.2% over q8_0 on CUDA, so q8_0 stays the fastest tier and K is the size tier.
- **vs the official torch fp32 CUDA baseline**: pi3 leads (2.00x CUDA / 1.93x Vulkan), then mapanything (1.85x), dust3r (1.67x), vggt-1b (1.64x), pi3x (1.34x), pi4 (1.07x). **vggt-omega is the only model slower than its own baseline** (0.82x on q6_K, 0.88x on q8_0; 0.58x on f16) because the official VGGT-Omega kernel is already heavily tuned; it is still the fastest row of the fleet in absolute CUDA ms (q8_0 74 ms, q6_K 79 ms — 0.88x of a 65 ms baseline; the ratio, not the latency, is what trails), with dust3r second (78 ms q8_0).
- **Vulkan**: pi3 still leads (1.93x) and omega still trails (0.68x) — range 0.68x-1.93x — but the middle reorders: dust3r 1.64x and vggt-1b 1.46x overtake mapanything (1.25x, its heavier 11-28 session) and pi3x (1.13x), which were ahead of them on CUDA; pi4 (0.98x) sits at parity, omega is the only model clearly below it.
- **CPU is a different league and a different order**: dust3r 4.1 s and omega 7.4 s lead, pi4 is last (14.8 s). Quantization does **not** buy CPU speed on this machine — q8_0 vs f16 ranges -3.6%..+5.9% (ggml-cpu dequantizes on the fly); on CPU the quant tiers are a download-size choice only.
- **Size**: q8_0 is 45%-72% of the f16 file (28%-55% smaller; pi4 the least: its 122M non-Linear parameters stay F32 in every tier); the K tier trims a further 17%-35% off q8_0 for the five models that ship one.

## 2. Quick selection

| Your scenario | Pick | Why |
|---|---|---|
| Accuracy first, any GPU | **omega-512-f16** | best accuracy in the fleet on every metric; 2.29 GB |
| Best value / accuracy near f16 at half the size | **512-q8_0** | 1.32 GB, fastest omega tier (74 ms CUDA) |
| ~1 GB, accuracy tier below q8_0 | **512-q6_K** | 1.05 GB; official depth AbsRel 0.02084 vs torch 0.02087, ATE 0.00655 vs 0.00657 |
| Smallest metric-scale model | **pi4-q8_0** | 0.89 GB, metric scale 0.208, 171 ms CUDA (1.07x torch) |
| Best metric scale + camera poses | **mapanything-q8_0** | metric_scale 0.162 (torch 0.162); 130 ms CUDA (1.91x torch) |
| mapanything at two-thirds of q8_0 | **mapanything-q5_K** | 0.90 GB (68% of q8_0); depth 0.04771 vs q8_0 0.04718, AUC@5 55.69 vs 57.85; 2%-4% slower than q8_0 |
| Smallest GGUF / fastest CPU | **dust3r-q6_K** | 0.60 GB; 4.17 s on CPU (the fleet's fastest CPU tier) |
| Fastest absolute CUDA latency | **omega-q8_0** (74.1 ms, and the most accurate model) then **dust3r-q8_0** (77.8 ms) / **pi3-q8_0** (115.5 ms, fastest N-view after omega) | see §1.3 |
| Reproduce the paper's 416 numbers | **416-reproduce-f16** | official reproduction ckpt |
| Low-res inputs / text-alignment research | **256-text-f16** | 256-resolution ckpt (C++ builds the TextAlignmentHead branch and emits `.text_embedding.bin`) |
| Two-view pointmaps / family-ancestor research | **dust3r-f16** | pair-wise (S=2), no pose head, most quant-robust |
| No GPU | dust3r-q6_K, then q8_0 | smallest model; CPU P50 4.17 s / 4.12 s |

## 3. The model cards

### 3.1 vggt-omega-1b-512 (flagship, default)

- **ckpt**: `pytorch/vggt-omega/vggt_omega_1b_512.pt` (official
  facebook/VGGT-Omega release)
- **Default inference resolution**: 512 (balanced mode adapts the token
  budget to each input's aspect ratio)
- **Outputs**: camera pose_enc (`.pose.bin`, Sx9 trans|quat|fov), depth,
  depth_conf
- **Use cases**: general scene reconstruction (indoor/outdoor, 2-100 views),
  depth estimation, camera pose estimation
- **GGUF** (measured file sizes): f16 2.29 GB / q8_0 1.32 GB / q6_K 1.05 GB
- **Official protocol accuracy** (ETH3D, 130 sets, 512x336, 2 views):

| Metric | PyTorch f32 | f16 | q8_0 | q6_K | Official ref* |
|---|---|---|---|---|---|
| Pose AUC@5 up (x100) | 78.15 | **78.31** | 77.54 | 77.38 | 79.53 |
| Pose ATE RMSE down | 0.00657 | 0.00661 | 0.00661 | **0.00655** | 0.00999 |
| Depth AbsRel down | 0.02087 | 0.02088 | 0.02109 | **0.02084** | 0.0204 |
| Point AbsRel down | 0.03018 | **0.03014** | 0.03055 | 0.03031 | 0.0263 |
| Rotation error (deg) | 0.682 | **0.660** | 0.693 | 0.766 | — |
| Metric scale AbsRel | 0.7616 | 0.7617 | 0.7618 | 0.7613 | — |

\* Official reproduction.md (retrained ckpt, 2-100 views); slightly wider
protocol, order-of-magnitude reference only.

Per-backend f16 (cpp-only): CPU
[`_cpu.md`](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/results/vggt-omega/bench_official_eth3d_cpu.md),
Vulkan
[`_vulkan.md`](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/results/vggt-omega/bench_official_eth3d_vulkan.md):
AUC@5 78.46 (CPU) / 78.77 (Vulkan), ATE 0.006619 / 0.006612, depth AbsRel
0.020847 / 0.020843, point AbsRel 0.030139 / 0.030093, rotation
0.682 / 0.654 deg — tracking the CUDA f16 column (78.31 / 0.00661 /
0.02088 / 0.03014 / 0.660).
The 416-reproduce and 256-text variants:
[`eval_eth3d_matrix.md`](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/results/eval_eth3d_matrix.md)
(13-set matrix, re-run 2026-11-27).

- **Gate** (2026-11-28, 9/9 PASS): f16 pose_enc med_rel 0.00012 (CPU) /
  0.00042 (CUDA) / 0.00154 (Vulkan), depth 0.00069 / 0.00314 / 0.00416;
  q8_0 CPU depth 0.00544 (threshold 0.015 — the same cell read 0.01707 and
  FAILed on 2026-11-27 before the CPU encoder dequant-staging fix, §4);
  q6_K CPU depth 0.02623 (threshold 0.035).
- **Speed** (512x512x2, steady-state pure inference, RTX 4090, 2026-11-27
  same session, desktop load present; CPU column re-measured 2026-11-28 under
  shared desktop load):

| Format | torch fp32 | f16 | q8_0 | q6_K |
|---|---|---|---|---|
| CUDA | 64.9ms | 111.5 (0.58x) | **74.1 (0.88x)** | 78.6 (0.83x) |
| Vulkan | — | **96.2** | 92.0 | 96.0 |
| CPU | — | **7087** | 7371 | 7265 |

omega is the one model whose official torch baseline is still faster than
the port (its 24-block backbone with 1029 tokens/frame is a strong
baseline); optimization history 255.7 -> ~90 ms:
[`benchmarks/RESULTS.md`](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/RESULTS.md) §2.1/§4.5.

![omega latency](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-omega/e2e_latency_bar.png)

![omega quant pareto](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-omega/quant_pareto_3d.png)

![omega parity](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-omega/parity_scatter.png)

![omega pose heatmap](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-omega/pose_error_heatmap.png)

- **Real-scene reconstruction** (courtyard, window [5,0], 512x336):

| metric | torch | f16 | q8_0 | q6_K |
|---|---|---|---|---|
| depth AbsRel | 0.009374 | 0.009167 | 0.009153 | 0.009284 |
| depth RMSE | 0.015645 | 0.015525 | 0.015481 | 0.015493 |
| chamfer | 0.010293 | 0.010348 | 0.009704 | 0.010437 |
| F-score | 0.983494 | 0.983562 | 0.983536 | 0.983585 |

Depth scale-aligned to GT (avg_dis protocol). f16 is within 2.2% of torch on
the largest relative gap (AbsRel); q8_0 / q6_K stay within 7.1% / 3.6% of
torch on all nine depth / cloud metrics (largest gap: q8_0 completeness
0.014087 vs 0.015151) ([full table](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/charts/vggt-omega/recon_comparison.md)).

![omega recon depth](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-omega/recon_depth_comparison.png)

![omega recon pointcloud](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-omega/recon_pointcloud_comparison.png)

![omega recon metrics](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-omega/recon_metrics_comparison.png)

### 3.2 vggt-omega-1b-416-reproduce (paper reproduction)

- **ckpt**: `pytorch/vggt-omega/vggt_omega_1b_416_reproduce.pt`
- **Default resolution**: 416
- **Use case**: reproducing the official paper/tech-report evaluation numbers
  (this is the ckpt behind reproduction.md)
- **GGUF**: f16 2.29 GB / q8_0 1.32 GB / q6_K 1.05 GB
- **Official protocol** (13-set matrix, 2026-11-27):
  [`eval_eth3d_matrix.md`](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/results/eval_eth3d_matrix.md);
  accuracy families match PyTorch.

### 3.3 vggt-omega-1b-256-text (low-res + alignment head)

- **ckpt**: `pytorch/vggt-omega/vggt_omega_1b_256_text.pt`
- **Default resolution**: 256
- **Use cases**: low-resolution inputs, VRAM-constrained devices,
  text-alignment research
- **Note**: since 2026-09-24 the C++ graph implements the official
  TextAlignmentHead (enabled by the GGUF `vggt.enable_text_alignment`
  flag): the language-aligned embedding is emitted as
  `.text_embedding.bin` (2048-dim, L2-normalized). Gate: 256-text f16
  PASS with **text cosine = 1.000000** vs the official torch head
  (see [`benchmarks/results/gate_matrix.md`](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/results/gate_matrix.md))
- **GGUF**: f16 2.70 GB / q8_0 1.54 GB / q6_K 1.22 GB (the text head adds
  ~0.4 GB of f32 extras over the 512 variant)
- **Official protocol** (13-set matrix, 2026-11-27):
  [`eval_eth3d_matrix.md`](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/results/eval_eth3d_matrix.md)

### 3.4 vggt-1b (official VGGT-1B)

- **ckpt**: `pytorch/vggt1b/model.pt` (official facebook/VGGT-1B)
- **Default resolution**: 518 (patch 14)
- **Outputs**: camera pose, depth, depth_conf and a dedicated **world
  pointmap + conf** (`.points.bin` / `.points_conf.bin`)
- **Use cases**: N-view reconstruction with the classic VGGT heads
- **GGUF**: f16 2.54 GB / q8_0 1.50 GB (q5_K 1.09 GB retired 2026-11-28 —
  see below)
- **Gate** (2026-11-28, 6/6 PASS on f16/q8_0): f16 pose_enc med_rel
  0.00001-0.00026, depth 0.00027-0.00791 across the three backends; q8_0
  pose_enc 0.00026-0.00083, depth 0.01852 (CPU, threshold 0.022 — the tightest
  margin in the fleet) / 0.01561 / 0.01458.
- **Official protocol** (130 sets, 518x336, 2 views; re-run 2026-11-27,
  see the resolution note below):

| Metric | PyTorch f32 | f16 | q8_0 | q5_K (retired) |
|---|---|---|---|---|
| Point AbsRel down | 0.07176 | 0.07160 | 0.07285 | **0.07159** |
| Depth AbsRel down | 0.05097 | **0.05092** | 0.05124 | 0.05271 |
| Pose ATE RMSE down | 0.02351 | 0.02335 | 0.02403 | **0.02195** |
| Pose AUC@5 up (x100) | 62.92 | **63.69** | 63.08 | 62.31 |
| Rotation error (deg) | 2.300 | **2.237** | 2.320 | 2.409 |
| Metric scale AbsRel | **0.7884** | **0.7884** | **0.7884** | 0.7886 |

**q5_K was retired on 2026-11-28** (local + HuggingFace). It had been kept on
2026-10-01 for the best AUC@5 (63.7 vs q8_0 63.1); on the 2026-11-27 re-measure
its two wins are marginal — pointmaps AbsRel 0.07159, 0.02% ahead of f16, and
ATE 0.02195 — while it is the worst tier on z-depth (0.05271), AUC@5 (62.31 vs
q8_0 63.08) and rotation (2.409 vs 2.320 deg, 6% behind q8_0). A tier that is
last on three headline metrics is not shipped; the column below is the record.

Resolution note: this table uses 518x336 (vggt's native patch-14 width — the
resolution of its q8_0/q5_K tables since 2026-10-06 and of the latency bench).
The 2026-09-20 f16 table was measured at 512x336 (the bench script's default
of that day), so its torch column (point 0.06744 / depth 0.05408 / ATE
0.02076 / AUC@5 64.00) is not comparable with this edition; torch and cpp
moved together with the resolution.

- **Real-scene reconstruction** (courtyard, window [5,0], 518x336):

| metric | torch | f16 | q8_0 |
|---|---|---|---|
| depth AbsRel | 0.021174 | 0.021101 | 0.021614 |
| depth RMSE | 0.023148 | 0.023115 | 0.023571 |
| chamfer | 0.013477 | 0.013439 | 0.013609 |
| F-score | 0.974106 | 0.974197 | 0.974182 |
| pose diff vs torch (deg / mm) | — | 0.0018 / 0.2 | 0.0244 / 0.5 |

Depth = the dedicated depth head, scale-aligned to GT (avg_dis protocol);
re-run 2026-11-28 on the shipped tiers only (f16 is within 0.3% of torch on
every depth / cloud metric; the torch/f16/q8_0 cells reproduce the 2026-11-27
run to 1e-6). The retired q5_K had landed closer to GT on this one window
(AbsRel 0.01523) — a window-specific effect of its quantization noise, not a
general gain: on the 130-set protocol it ranks last of the three cpp tiers on
z-depth (table above). [Full table](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/charts/vggt-1b/recon_comparison.md).

- **Speed** (518x518x2, P50; CUDA/Vulkan cpp 2026-11-27, CPU cpp 2026-11-28
  under shared desktop load, torch CPU 09-22 exclusive):

| Backend | torch fp32 | f16 | q8_0 | q5_K (retired) |
|---|---|---|---|---|
| CUDA | 293.6ms | 235.9 (1.24x) | **179.6 (1.63x)** | 182.5 (1.61x) |
| Vulkan | — | 207.1 (1.42x) | **200.5 (1.46x)** | 203.9 (1.44x) |
| CPU | 12738ms | **12726 (1.00x)** | 13341 (0.95x) | — |

![vggt1b latency](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-1b/e2e_latency_bar.png)

![vggt1b quant pareto](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-1b/quant_pareto_3d.png)

![vggt1b parity](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-1b/parity_scatter.png)

![vggt1b pose heatmap](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-1b/pose_error_heatmap.png)

![vggt1b recon depth](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-1b/recon_depth_comparison.png)

![vggt1b recon pointcloud](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-1b/recon_pointcloud_comparison.png)

![vggt1b recon metrics](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-1b/recon_metrics_comparison.png)

### 3.5 pi3

- **ckpt**: `pytorch/pi3/` (official yyfz233/Pi3, `model.safetensors`)
- **Default resolution**: 518 (patch 14)
- **Outputs**: row-major c2w 4x4 poses (`.pose.bin`), local pointmaps,
  conf, depth = local_points camera-z
- **Use cases**: N-view reconstruction with the simplified pi3 head set
- **GGUF**: f16 1.92 GB / q8_0 1.03 GB / q5_K 0.67 GB
- **Gate** (2026-11-28, 9/9 PASS): f16 pose16 0.00003-0.00034, local_points
  0.00113-0.00338; q8_0 all PASS (lp 0.00558-0.01162); q5_K pose16
  0.00429-0.00579, local_points 0.05739 (CPU) / 0.04780 / 0.05847 — the CPU
  cell passed at 0.07286 FAIL on 2026-11-27; thresholds unchanged, the root
  cause was fixed (§4). The q5_K CPU floor sits 4% under its 0.06 threshold, the
  thinnest K-tier margin in the fleet.
- **Official protocol** (130 sets, 518x336, 2 views):

| Metric | PyTorch f32 | f16 | q8_0 | q5_K |
|---|---|---|---|---|
| Point AbsRel down | 0.07215 | 0.06952 | 0.06968 | **0.06600** |
| Depth AbsRel down | 0.05110 | **0.05067** | 0.05178 | 0.05169 |
| Pose ATE RMSE down | 0.01916 | 0.01842 | 0.01809 | **0.01558** |
| Pose AUC@5 up (x100) | 52.46 | 52.46 | **52.77** | 50.46 |
| Rotation error (deg) | 2.020 | 1.340 | 1.273 | **1.118** |
| Metric scale AbsRel | 0.7332 | 0.7333 | 0.7335 | 0.7338 |

  Note: the 09-20 two-sided table for pi3 was measured at 518x392 while
  every other model used Wx336; the 2026-11-27 re-run uses 518x336 for the
  whole fleet, so pi3's numbers are now comparable with the rest for the
  first time (the old 392-height values: pointmaps 0.0650 / depth 0.0485 /
  ATE 0.0172).
- **Paper protocol** (13 scenes, Acc/Comp/NC + Umeyama/ICP): torch/cpp
  deltas <= 0.01 on every metric; comp_med 0.1251/0.1236 pinned to the
  paper's 0.128 —
  [`benchmarks/results/pi3/eval_pi3_paper_eth3d.md`](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/results/pi3/eval_pi3_paper_eth3d.md)
- **Real-scene reconstruction** (courtyard, window [5,0], 518x336):

| metric | torch | f16 | q8_0 | q5_K |
|---|---|---|---|---|
| depth AbsRel | 0.013733 | 0.013639 | 0.013930 | 0.014454 |
| depth RMSE | 0.018421 | 0.018425 | 0.018614 | 0.019172 |
| chamfer | 0.010896 | 0.010806 | 0.010931 | 0.010263 |
| F-score | 0.979507 | 0.979542 | 0.979168 | 0.979332 |
| pose diff vs torch (deg / mm) | — | 0.0343 / 1.7 | 0.2038 / 5.0 | 1.3001 / 16.2 |

Depth = local_points camera-z (metric), scale-aligned to GT (avg_dis
protocol); f16 is within 1.2% of torch on every depth / cloud metric. On this
window q5_K is the tier whose pose drifts the most (1.30 deg) even though it
leads the 130-set table on pointmaps / ATE / rotation — single-window
quantization noise, the 130-set protocol is the ranking metric
([full table](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/charts/pi3/recon_comparison.md)).

- **Speed** (518x518x2, P50; CUDA/Vulkan cpp 2026-11-27, CPU cpp 2026-11-28
  under shared desktop load, torch CPU 09-22 exclusive):

| Backend | torch fp32 | f16 | q8_0 | q5_K |
|---|---|---|---|---|
| CUDA | 238.4ms | 175.6 (1.36x) | **115.5 (2.06x)** | 119.4 (2.00x) |
| Vulkan | — | **122.9 (1.94x)** | 119.2 (2.00x) | 123.4 (1.93x) |
| CPU | 13744ms | **9145 (1.50x)** | 9683 (1.42x) | 10328 (1.33x) |

![pi3 recon depth](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3/recon_depth_comparison.png)

![pi3 recon pointcloud](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3/recon_pointcloud_comparison.png)

![pi3 recon metrics](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3/recon_metrics_comparison.png)

![pi3 latency](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3/e2e_latency_bar.png)

![pi3 quant pareto](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3/quant_pareto_3d.png)

![pi3 parity](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3/parity_scatter.png)

### 3.6 pi3x (pi3 + metric scale)

- **ckpt**: `pytorch/pi3x/` (official yyfz233/Pi3X, `model.safetensors`)
- **Default resolution**: 518 (patch 14)
- **Outputs**: the pi3 contract plus a metric-scale head (`.scale.bin`)
- **Use cases**: metric-scale N-view reconstruction; balanced alternative
  with a pinned paper protocol
- **GGUF**: f16 2.04 GB / q8_0 1.13 GB / q6_K 0.89 GB
- **Gate** (2026-11-28, 9/9 PASS): f16 pose16 0.00011-0.00210, local_points
  0.00259-0.01321; q8_0 all PASS (lp 0.00477-0.01179); q6_K pose16
  0.00401-0.00512, local_points 0.01886 (CPU) / 0.01453 / 0.01121 — the CPU
  cell passed at 0.08182 FAIL on 2026-11-27; thresholds unchanged, the root
  cause was fixed (§4). q5_K was removed on
  2026-10-01 (ConvHead chain sensitive to 4.5-bit weights).
- **Official protocol** (130 sets, 518x336, 2 views):

| Metric | PyTorch f32 | f16 | q8_0 | q6_K |
|---|---|---|---|---|
| Point AbsRel down | 0.05334 | **0.05346** | 0.05373 | 0.05363 |
| Depth AbsRel down | 0.03692 | 0.03694 | 0.03718 | **0.03688** |
| Pose ATE RMSE down | 0.01623 | 0.01626 | 0.01639 | **0.01620** |
| Pose AUC@5 up (x100) | 66.92 | 66.46 | **67.23** | 65.85 |
| Rotation error (deg) | 2.108 | 2.165 | 2.151 | **2.086** |
| Metric scale AbsRel | 0.2507 | **0.2507** | 0.2521 | 0.2517 |

- **Paper protocol** (13 scenes): torch/cpp deltas <= 0.0021 on every
  metric
- **Real-scene reconstruction** (courtyard, window [5,0], 518x336):

| metric | torch | f16 | q8_0 | q6_K |
|---|---|---|---|---|
| depth AbsRel | 0.015778 | 0.015819 | 0.016197 | 0.015835 |
| depth RMSE | 0.020100 | 0.020142 | 0.020413 | 0.020133 |
| chamfer | 0.011814 | 0.011753 | 0.011946 | 0.011925 |
| F-score | 0.981636 | 0.981976 | 0.981739 | 0.981686 |
| pose diff vs torch (deg / mm) | — | 0.0593 / 6.9 | 0.0989 / 37.3 | 0.2114 / 17.4 |

Depth = local_points camera-z (metric), scale-aligned to GT (avg_dis
protocol); f16 is within 0.9% of torch on every depth / cloud metric
([full table](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/charts/pi3x/recon_comparison.md)).

- **Speed** (518x518x2, P50; CUDA/Vulkan cpp 2026-11-27, CPU cpp 2026-11-28
  under shared desktop load, torch CPU 09-22 exclusive):

| Backend | torch fp32 | torch TF32 | f16 | q8_0 | q6_K |
|---|---|---|---|---|---|
| CUDA | 290.9ms | 242.2 | 265.5 (1.10x) | **209.1 (1.39x)** | 216.4 (1.34x) |
| Vulkan | — | — | 255.3 (1.14x) | **249.8 (1.16x)** | 256.3 (1.13x) |
| CPU | 17526ms | — | 13090 (1.34x) | **12618 (1.39x)** | 12752 (1.37x) |

![pi3x recon depth](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3x/recon_depth_comparison.png)

![pi3x recon pointcloud](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3x/recon_pointcloud_comparison.png)

![pi3x recon metrics](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3x/recon_metrics_comparison.png)

![pi3x latency](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3x/e2e_latency_bar.png)

![pi3x quant pareto](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3x/quant_pareto_3d.png)

![pi3x parity](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3x/parity_scatter.png)

### 3.7 mapanything (unified, AAT)

- **ckpt**: `pytorch/mapanything/` (official facebook/map-anything,
  `model.safetensors` + `config.json` for `from_pretrained`)
- **Default resolution**: 518 (patch 14)
- **Outputs**: unified N-view model with alternating-attention tokens;
  rays + non-ambiguous mask (`.mask.bin`) + metric scale (`.scale.bin`) on
  top of the pi3-family contract
- **Use cases**: the pick for metric scale and camera poses
- **GGUF**: f16 2.95 GB / q8_0 1.32 GB / q5_K 0.90 GB (q6_K 1.05 GB retired
  2026-11-28 — see below)
- **Gate** (2026-11-28, 9/9 PASS): f16 pose_raw 0.00012-0.00098, depth
  0.00028-0.00181; q8_0 pose_raw 0.00141-0.00159, depth 0.00778 (CPU) /
  0.00390 / 0.00546 (thresholds 0.03); q5_K pose_raw 0.00093-0.00746, depth
  0.05029 (CPU) / 0.02594 / 0.04216, pts3d 0.02522-0.04564 (thresholds 0.06 /
  0.12) — its CPU depth cell leaves a 16% margin like vggt-1b q8_0 (pi3 q5_K's
  4% is the thinnest in the fleet). The q5_K cells come from a separate
  same-day run after the 57-cell fleet pass
  (`gate_matrix_log_mapanything_q5_K_2026-11-28.txt`, appended to the 11-28
  log). q5_K had been removed on 2026-10-01 (q6_K was better on all six
  metrics then) and was re-added on 2026-11-28 as a size tier; q6_K retired
  2026-11-28.
- **Official protocol** (130 sets, 518x336, 2 views):

| Metric | PyTorch f32 | f16 | q8_0 | q5_K | q6_K (retired) |
|---|---|---|---|---|---|
| Point AbsRel down | 0.05526 | **0.05524** | 0.05548 | 0.05590 | 0.05558 |
| Depth AbsRel down | 0.04692 | **0.04693** | 0.04718 | 0.04771 | 0.04706 |
| Pose ATE RMSE down | 0.01243 | **0.01241** | 0.01242 | 0.01257 | 0.01256 |
| Pose AUC@5 up (x100) | 57.38 | 57.54 | **57.85** | 55.69 | 56.15 |
| Rotation error (deg) | 0.921 | 0.915 | **0.890** | 0.894 | 0.931 |
| Metric scale AbsRel | 0.1620 | **0.1614** | 0.1615 | 0.1621 | 0.1637 |

  q8_0 is the sweet spot here: best AUC@5 and rotation at half the f16 size,
  with the metric-scale head within 0.1% of f16 (0.1615 vs 0.1614). **q6_K was
  retired on 2026-11-28** (local + HuggingFace): it is not the best cpp tier on
  any of the six headline metrics on the 2026-11-27 table (f16 wins depth /
  ATE / pointmaps / metric scale, q8_0 wins AUC@5 / rotation; on the 2026-10-01
  table q6_K led depth), and on 2026-11-27 its gate depth range (0.00326-0.02551)
  was up to 4.7x the q8_0 one (0.00128-0.00546). q8_0 is the default quant tier;
  the q6_K tables stay in `benchmarks/results/mapanything/` as the record.
  **q5_K shipped on 2026-11-28 as the size tier** (0.90 GB = 68% of q8_0, 31%
  of f16): it is the weakest of the three shipped tiers on five of the six
  headline metrics (+1.2% pointmaps, +1.65% depth, +1.35% ATE and −3.2% AUC@5
  against f16; its rotation 0.894 sits between q8_0 and f16) and 2-4% slower
  than q8_0, so it is a download-size choice, not an accuracy one — the same
  positioning as pi3's q5_K.
- **Real-scene reconstruction** (courtyard, window [5,0], 518x336):

| metric | torch | f16 | q8_0 | q5_K |
|---|---|---|---|---|
| depth AbsRel | 0.077096 | 0.077146 | 0.077233 | 0.077955 |
| depth RMSE | 0.078520 | 0.078560 | 0.078627 | 0.079231 |
| chamfer | 0.053206 | 0.053196 | 0.053257 | 0.053783 |
| F-score | 0.587795 | 0.587891 | 0.587566 | 0.585815 |
| pose diff vs torch (deg / mm) | — | 0.0087 / 1.5 | 0.0176 / 8.1 | 0.0967 / 35.5 |

Depth = local_points camera-z (metric), scale-aligned to GT (avg_dis
protocol), re-run 2026-11-28 on the shipped tiers only. The absolute level
(AbsRel 0.077, F-score 0.59) is the model's own
output on this window — torch f32 sits at the same level; f16 is within 0.2%
of torch on every depth / cloud metric, q5_K within 1.2% (AbsRel 0.077955
= +1.1% vs torch, F-score 0.585815)
([full table](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/charts/mapanything/recon_comparison.md)).

- **Speed** (518x518x2, P50; all cpp rows 2026-11-28, a heavier shared-load
  session than the fleet's 11-27 pass — see §1.1; torch CPU 09-22 exclusive):

| Backend | torch fp32 | f16 | q8_0 | q5_K |
|---|---|---|---|---|
| CUDA | 247.8ms | 206.8 (1.20x) | **130.1 (1.91x)** | 133.7 (1.85x) |
| Vulkan | — | 195.9 (1.26x) | **191.2 (1.30x)** | 198.2 (1.25x) |
| CPU | 12814ms | 11473 (1.12x) | **11535 (1.11x)** | 11805 (1.09x) |

![mapanything recon depth](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/mapanything/recon_depth_comparison.png)

![mapanything recon pointcloud](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/mapanything/recon_pointcloud_comparison.png)

![mapanything recon metrics](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/mapanything/recon_metrics_comparison.png)

![mapanything latency](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/mapanything/e2e_latency_bar.png)

![mapanything quant pareto](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/mapanything/quant_pareto_3d.png)

![mapanything parity](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/mapanything/parity_scatter.png)

### 3.8 dust3r-512_dpt (pair-wise ancestor, M5)

- **ckpt**: `pytorch/dust3r/` (`model.safetensors` + `config.json`;
  official naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt,
  HF PyTorchModelHubMixin layout, no .pth in the repo)
- **Default resolution**: 512 (patch 16; pair-wise — exactly S=2 inputs)
- **Outputs**: two pointmaps in view1's camera frame (`.local_points.bin`),
  conf = 1+exp, depth; **no pose** (the model has no pose head — the
  official poses come from the out-of-network global-alignment optimizer,
  not ported; the CLI emits no .pose.bin, the bench recovers poses via
  closed-form Procrustes)
- **Use cases**: two-view pointmap regression, the family's common ancestor
- **GGUF**: f16 1.23 GB / q8_0 0.73 GB / q6_K 0.60 GB
- **Gate** (2026-11-28, 9/9 PASS; local_points med_rel CPU / CUDA / Vulkan):
  f16 0.00016 / 0.00143 / 0.00159; q8_0 0.00198 / 0.00984 / 0.00254; q6_K
  0.01314 / 0.02135 / 0.01391 — the most quant-robust architecture in the
  repo (the CPU q6_K cell dropped from 0.03234 on 2026-11-27 with the same
  thresholds). q5_K was removed on 2026-10-01 (dominated by q6_K).
- **Official protocol** (130 sets x 2 views, seed 777, 512x336, two-sided;
  pose via closed-form Procrustes — the official protocol itself is
  num_views=2):

| Metric | PyTorch f32 | f16 | q8_0 | q6_K |
|---|---|---|---|---|
| Point AbsRel down | 0.10081 | **0.10088** | 0.10101 | 0.10114 |
| Depth AbsRel down | 0.10328 | 0.10332 | 0.10319 | **0.10299** |
| Pose ATE RMSE down | 0.05094 | 0.05095 | 0.05095 | **0.05072** |
| Pose AUC@5 up (x100) | 7.69 | 7.38 | 7.38 | **8.00** |
| Rotation error (deg) | 2.775 | **2.746** | 2.810 | 2.787 |
| Metric scale AbsRel | 0.8975 | 0.8976 | 0.8975 | 0.8975 |

  (dust3r's AUC@5 is near zero on every side: two-view poses are recovered by
  Procrustes, so the 5-degree-pose success rate is not a meaningful tier
  discriminator for this model.)
- **Real-scene reconstruction** (courtyard, window [5,0], 512x336):

| metric | torch | f16 | q8_0 | q6_K |
|---|---|---|---|---|
| depth AbsRel | 0.132069 | 0.132130 | 0.132205 | 0.131909 |
| depth RMSE | 0.112874 | 0.112912 | 0.112756 | 0.112507 |
| chamfer | 0.081603 | 0.081633 | 0.081445 | 0.081290 |
| F-score | 0.373848 | 0.373856 | 0.373817 | 0.373657 |
| pose diff vs torch (deg / mm) | — | 0.0000 / 0.1 | 0.0198 / 0.2 | 0.0198 / 0.4 |

Depth = local_points camera-z (metric), scale-aligned to GT (avg_dis
protocol). The absolute level (AbsRel 0.13, F-score 0.37) is the pair-wise
ancestor's own accuracy on this window — torch f32 sits at the same level;
f16 is within 0.1% of torch on every depth / cloud metric
([full table](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/charts/dust3r/recon_comparison.md)).

- **Speed** (512x512x2, P50; CUDA/Vulkan cpp 2026-11-27, CPU cpp 2026-11-28
  under shared desktop load, torch CPU 09-23 exclusive):

| Backend | torch fp32 | f16 | q8_0 | q6_K |
|---|---|---|---|---|
| CUDA | 132.9ms | 89.7 (1.48x) | **77.8 (1.71x)** | 79.5 (1.67x) |
| Vulkan | — | 78.5 (1.69x) | **76.8 (1.73x)** | 81.1 (1.64x) |
| CPU | 5559ms | 4186 (1.33x) | **4117 (1.35x)** | 4170 (1.33x) |

![dust3r recon depth](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/dust3r/recon_depth_comparison.png)

![dust3r recon pointcloud](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/dust3r/recon_pointcloud_comparison.png)

![dust3r recon metrics](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/dust3r/recon_metrics_comparison.png)

![dust3r latency](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/dust3r/e2e_latency_bar.png)

![dust3r quant pareto](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/dust3r/quant_pareto_3d.png)

![dust3r parity](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/dust3r/parity_scatter.png)

### 3.9 pi4 (pi3-family + metric + sparse depth refiner)

- **ckpt**: `pytorch/pi4/model.safetensors` (official yyfz233/Pi4, 1.99 GB)
- **Default resolution**: 512 (patch 16; refiner z-bins are
  resolution-independent)
- **Outputs**: metric c2w poses (`.pose.bin`), local pointmaps, conf,
  metric scale; optional `--tracking` heads (tracks / visibility /
  dynamic mask / 3D tracks)
- **Use cases**: metric-scale 4D scene geometry — custom ViT encoder
  (periodic 2D rotary, blocks 11/17 dual-scale projection), 16-step gated
  geometry decoder, camera/metric/point heads, and a FlexGEMM sparse 3D-conv
  UNet depth refiner expressed in ggml as device-built neighbor-index
  tables + fused gather/GEMM kernels (ggml patches 0001-0003)
- **GGUF**: f16 1.24 GB / q8_0 0.89 GB. Not shipped: q6_K (a measured
  negative, metric-scale error 12%) and f32 (2.00 GB, retired 2026-11-28
  local + HuggingFace). The official weights are F32, but the official
  forward runs under bf16 autocast and the f16 tier's weight rounding is
  below that reference noise (130-set pointmaps 0.048071 vs 0.048481, torch
  0.048321) — f32 is only a dev probe against the autocast-off torch
  reference and is regenerated on demand
  (`convert_pi4_to_gguf.py --outtype f32`). Both shipped files are on
  HuggingFace `Asher-1/multi_view_recon` next to the other models.
- **Gate** (2026-12-08, 6/6 PASS on f16/q8_0 x CPU/CUDA/Vulkan; pose16 /
  local_points / metric-scale med_rel): f16 CPU 0.00459 / 0.00502 / 0.00906,
  CUDA 0.01455 / 0.01055 / 0.01870, Vulkan 0.00648 / 0.00749 / 0.00200; q8_0 CPU 0.00750 /
  0.00665 / 0.00501 (conf 0.00531), CUDA 0.00214 / 0.00945 / **0.00468**, Vulkan
  0.00802 / 0.02317 / 0.02980. The q8_0 CPU cell moved against the 2026-11-27
  lev24 gate (pose16 0.01287 -> 0.00750, lp 0.01306 -> 0.00665, scale 0.01556 ->
  0.00501): the CPU backend dequantizes the `enc.blocks` weights to F32 at load
  (`Pi4Impl::cpu_dequant_prefixes`, §4). The q8_0 **CUDA** cell moved on
  2026-12-08 when `Pi4Impl::cuda_dequant_prefixes()` replaced the all-or-nothing
  staging: scale 0.00682 -> 0.00468 (i.e. it now matches the CPU floor, 0.00501),
  lp 0.01042 -> 0.00945, pose16 0.00216 -> 0.00214; RESULTS §13.1-13.2 has the
  per-prefix attribution and the reason the scale floor is weight-bound.
  **K tier stops at q8_0**: q6_K's metric-scale rel
  reaches 0.12 (5-13x the f32 floor) and pose16 max 0.16-0.23 — a metric
  model cannot ship a 12% scale error (**q8_0 is the recommended quant**).
  The `--f16-act` opt-in tier passes 6/6 (kart 3/3 + teaser 3/3).
- **Official protocol** (130 sets, 512x336, 2 views; 2026-11-27):

| Metric | torch f32 | cpp f32 (retired) | cpp f16 | cpp q8_0 | cpp q6_K (not shipped) |
|---|---|---|---|---|---|
| pointmaps_abs_rel | 0.048321 | 0.048481 | **0.048071** | 0.047852 | 0.049953 |
| z_depth_abs_rel | 0.037086 | 0.037015 | 0.036774 | **0.036651** | 0.037540 |
| pose_ate_rmse | 0.011890 | 0.011859 | 0.011814 | **0.011751** | 0.012421 |
| pose_auc_5 (x100) | 63.846 | 63.846 | 63.692 | 63.846 | 61.385 |
| rot_err_deg | 1.347 | 1.299 | 1.350 | 1.302 | 1.409 |
| metric_scale_abs_rel | 0.197143 | 0.202741 | 0.207679 | 0.208358 | 0.207448 |

  The q8_0 column is the 2026-12-08 re-run on the ALLBUT staging
  (`bench_official_eth3d_pi4_q8_0_cudaprefix.md`); against the all-staged build
  only `metric_scale_abs_rel` (0.208470 -> 0.208358), `pointmaps_abs_rel`
  (0.047853 -> 0.047852), `pointmaps_inlier_thres_103` (0.692205 -> 0.692197)
  and `center_err` (3.283158 -> 3.283223) move, all in the 6th decimal.
  The remaining metric_scale +2.8% is the official bf16 autocast's own
  offset (the f32 probe's raw scale matches torch fp32 to 0.09%).

- **Real-scene reconstruction** (courtyard, window [5,0], 512x336):

| metric | torch | f16 | q8_0 |
|---|---|---|---|
| depth AbsRel | 0.020717 | 0.021404 | 0.021457 |
| depth RMSE | 0.020211 | 0.021022 | 0.021059 |
| chamfer | 0.013396 | 0.014202 | 0.014346 |
| F-score | 0.982510 | 0.982944 | 0.982723 |
| pose diff vs torch (deg / mm) | — | 0.0000 / 114.2 | 0.1146 / 198.1 |

  f16 vs torch: AbsRel +3.3%, chamfer +6.0%, F-score +0.04%. Rotation agrees
  to 0.11 deg; the translation differs by 0.11-0.20 m in metric frames (the
  scale-aligned depth metrics do not carry that offset).

- **Viewer**: `./run_mapggml.sh pi4-viewer` exports the official
  `pi4_scene_v1` (save_visualization verbatim) — scene.json structurally
  identical to `example.py`'s
- **Speed** (512x512x2, P50; CUDA/Vulkan 2026-11-27 same session, CPU
  2026-11-28 under shared desktop load; torch = official example.py fp32
  path, baseline 2026-11-21):

| Backend | torch fp32 | f32 (retired) | f16 | q8_0 |
|---|---|---|---|---|
| CUDA | 183.7ms | 246.1 (0.75x) | **171.5 (1.07x)** | **171.0 (1.07x)** |
| Vulkan | — | 219.0 (0.84x) | **189.9 (0.97x)** | 187.7 (0.98x) |
| CPU | — | 14752 | 14633 | 14827 |

  2026-12-08 re-measurement in one idle session (torch re-run in the SAME
  session, `results/pi4/ab/bench_torch_pi4_cuda_2026-12-08.json`): torch fp32
  **179.3 ms**,
  cpp q8_0 **152.57 ms (1.18x)**, f16 152.39 ms. The 11-27 row above was a
  heavier session — compare tiers within a session, not across. In the same
  12-08 session the staging variants are q8_0 152.57 (ALLBUT, shipped) /
  155.28 (`enc.blocks` only) / 163.98 (`none`, native int8), i.e. the CUDA
  staging buys 11.4 ms (7.5%) and costs 1.07 GB of VRAM (0.89 -> 1.96 GB).
  torch fp32 + tracking heads: 593.1 ms. The first port took 2416.7 ms on
  CUDA; the 2026-11-26/27 optimization series (lev14-lev24, fused sparse
  gather+GEMM, device-built index tables, cuBLAS direct F16 output, pool
  fusion) brought it to 171 ms = **14.1x**, on par with official torch.
  The largest remaining stage is the refiner (~64 ms), now compute-bound;
  full per-lever A/B history:
  [`benchmarks/charts/pi4/pi4_report.md`](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/charts/pi4/pi4_report.md).

- **Do NOT set `MAPGGML_F16_GEMM_ACC32` for pi4** (ggml patch 0005). pi4's F16
  activation island writes its dst F16 through patch 0001's `direct_out` path,
  and moving THAT GEMM from FP16 to FP32 accumulation measured **3.3x worse**
  on the metric scale (0.00468 -> 0.01538) and lp 0.00945 -> 0.01332 on the
  kart gate frames — the opposite of what the same patch does for moge2,
  whose F16 GEMMs write an F32 dst. The gate floor is calibrated against the
  FP16 accumulator, and the scale target here is a CPU match (0.00501), so
  pi4 keeps the upstream default; `Pi4Impl` deliberately does not override
  `configure_backend_env()`. RESULTS §13.6 has the full attribution.

![pi4 recon depth](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi4/recon_depth_comparison.png)

![pi4 recon pointcloud](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi4/recon_pointcloud_comparison.png)

![pi4 recon metrics](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi4/recon_metrics_comparison.png)

![pi4 latency](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi4/e2e_latency_bar.png)

![pi4 quant pareto](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi4/quant_pareto_3d.png)

![pi4 parity](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi4/parity_scatter.png)

![pi4 pose heatmap](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi4/pose_error_heatmap.png)

### 3.10 moge2 (Ruicheng/moge-2-vitl — MONOCULAR, the 4th output contract)

- **ckpt**: `pytorch/moge2/model.pt` (1.3 GB, 483 tensors, official
  `Ruicheng/moge-2-vitl`; **not** the `-normal` repo — this checkpoint has no
  normal head)
- **Paradigm**: DINOv2 ViT-L/14 encoder with taps + ConvStack neck and two
  heads (points / mask) + a CLS-token scale MLP; the intrinsics are recovered
  HOST-side (`recover_focal_shift` on a 64x64 nearest downsample, then
  `force_projection`) exactly like the official `infer()`
- **Default resolution**: 518 (patch 14, 37x37 grid); **monocular — S must be 1**
  (the builder hard-fails otherwise). `--out-size <H> <W>` resizes the head
  output to the ORIGINAL image size, which is what the official `infer()` does.
- **Outputs** (the repo's **fourth** contract family; file names as in
  `src/cli.cpp`): `.local_points.bin` (metric camera-frame pointmap rebuilt by
  force_projection), `.depth.bin` (camera-z), `.mask.bin` (binary sigmoid > 0.5
  validity), `.intrinsics.bin` (NORMALIZED 3x3: fx/fy relative to W/H,
  cx = cy = 0.5), `.scale.bin` (exp of the scale head). **No pose**
  (`meta.json` records `layout.pose = "none"`).
- **Use cases**: single-image metric geometry — metric pointmap, metric depth,
  validity mask and camera FOV from one image
- **GGUF**: f16 0.70 GB / q8_0 0.41 GB (576 tensors: 147 F16 + 429 F32 in f16;
  147 Q8_0 + 429 F32 in q8_0). **No K tier** — q8_0 is the size tier.
- **Gate** (2026-12-08, **6/6 PASS**; `benchmarks/results/moge2/gate_matrix_moge2_2026-12-08g.txt`,
  fleet log `results/gate_matrix_fleet_2026-12-08g.log` = 63/63):

| quant | backend | local_points med_rel | depth med_rel | mask disagree | intrinsics fx rel | scale rel |
|---|---|---|---|---|---|---|
| f16 | CPU | 0.00046 | 0.00039 | 0.00006 | 0.00008 | 0.00043 |
| f16 | CUDA | **0.00028** | **0.00062** | 0.00038 | 0.00079 | **0.00010** |
| f16 | Vulkan | 0.00190 | 0.00206 | 0.00222 | 0.00023 | 0.00261 |
| q8_0 | CPU | 0.00192 | 0.00441 | 0.00079 | 0.00281 | 0.00177 |
| q8_0 | CUDA | 0.01526 | 0.02040 | 0.00127 | 0.00529 | 0.01409 |
| q8_0 | Vulkan | 0.00189 | 0.00104 | 0.00244 | 0.00326 | 0.00309 |

  Thresholds are per-quant and calibrated to this model's own noise floor
  (x1.5 headroom, written into `cmp_gate_matrix.py`'s moge2 comment): q8_0 does
  NOT follow the global 3x scale constant — CUDA's q8_0 point floor is 8x the
  f16 one while the mask floor is quant-independent. The two CUDA cells moved
  through five builds on 12-08: F16 im2col (RESULTS §13.3) took f16 depth
  0.00051 -> 0.00170 and q8_0 depth 0.01977 -> 0.02040; patch 0004 (replicate
  pad) moved neither (bit-exact); patch 0005 (F16 weights kept F16 + FP32
  accumulation, RESULTS §13.6) took f16 lp 0.00130 -> 0.00016, depth 0.00170
  -> 0.00012 and scale 0.001209 -> 0.000099, and q8_0 0.02040 -> 0.02022;
  patch 0006 (im2col adjacent-iow tiling, RESULTS §13.7.1) moved neither
  (bit-exact, md5 identical); patch 0007 (k==s conv_transpose as GEMMs,
  RESULTS §13.7.2) costs f16 lp 0.00016 -> 0.00028, depth 0.00012 -> 0.00062 and
  fx 0.00027 -> 0.00079 (the F16 rounding of the GEMM input — the ONE precision
  cost of the round, and the fx cell is now at 79% of its 0.001 floor), while
  q8_0 is unchanged to four decimals. CPU and Vulkan are bit-for-bit unchanged
  by all five (all CUDA-only).
- **Official protocol** — this model is NOT on the 130-set multi-view ETH3D
  protocol above (it takes one image); it is evaluated on the **official MoGe
  harness** (`scripts/bench_moge_official.py`, `--mg moge2`,
  `resolution_level=9`, 10 benchmarks / 7500 images, two-sided). **Both quant
  tiers were run on the identical protocol** (the q8_0 row re-runs only the cpp
  side and merges against the unchanged `torch_full.json`):

| tier | rows | median \|delta\| | max \|delta\| | rows > 1e-2 | worst NON-`fov_x` |
|---|---|---|---|---|---|
| f16 | 191 | 6.7e-5 | 0.047 | 15 (all `fov_x`) | 0.0038 |
| q8_0 | 191 | 1.4e-4 | 0.125 | 19 (all `fov_x`) | 0.0067 |

  Every group degrades 1.3-2.7x from f16 to q8_0 and **no non-`fov_x` row
  exceeds 0.0067**; the rows above 1e-2 are all `fov_x` and sit inside that
  metric's own noise band (see the report).
- **Paper protocol**: `--mg moge2` IS the paper's metric set and
  `resolution_level=9` its protocol, so the same run is the paper protocol.
  Seven-metric-dataset means vs arXiv 2507.02546: metric point Rel **8.163**
  (paper 8.19) and inlier delta1 **93.598** (paper 93.6); boundary F1 r1 on
  iBims-1 **18.49** (paper 17.9). Paper column provenance: alphaXiv's AI
  overview (secondary source — arXiv's HTML/PDF endpoints timed out on every
  fetch); the torch/cpp columns are locally measured on both sides.
- **Real-scene reconstruction** (`scripts/compare_reconstruction_moge.py`,
  CUDA, f16 / q8_0 vs the official torch fp32 on the SAME pixels; four aspect
  ratios, three of them through the non-square `--out-size` path):

| case | f16 depth med_rel | f16 points med_rel | f16 mask disagree | f16 fx rel | q8_0 depth med_rel |
|---|---|---|---|---|---|
| NYUv2/00000 square 518 | 0.00018 | 0.00011 | 0.000000 | 0.00025 | 0.00178 |
| NYUv2/00000 native 464x624 (grid 52x70) | 0.00167 | 0.00474 | 0.000000 | 0.00362 | 0.00631 |
| KITTI native 375x1242 (grid 33x109) | 0.00071 | 0.00138 | 0.000021 | 0.00149 | 0.00096 |
| ETH3D/courtyard native 1365x2048 (grid 49x73) | 0.00551 | 0.00432 | 0.000000 | 0.00169 | 0.00580 |
| assets/teaser.png square 518 | 0.00487 | 0.00306 | 0.000559 | 0.00190 | 0.07458 |

  Re-run 2026-12-08 on the final build (patch stack 0001-0007). The f16 depth
  column across the day's builds: 12-07 `0.00021 / 0.00186 / 0.00066 / 0.00565 /
  0.00199`, F16 im2col `0.00016 / 0.00194 / 0.00085 / 0.00564 / 0.00331`,
  replicate pad (bit-exact) unchanged from that, patch 0005
  `0.00012 / 0.00157 / 0.00068 / 0.00541 / 0.00452`, patches 0006+0007
  `0.00018 / 0.00167 / 0.00071 / 0.00551 / 0.00487`. 0006 is bit-exact; 0007's
  F16 rounding of the conv_transpose input costs +0.00006..+0.00035 on this
  column. q8_0 unchanged to 3 decimals except ETH3D (0.00464 -> 0.00580).
  The teaser row is the model's OOD stress case (q8_0 0.074 vs 0.0018 on
  NYUv2 at the same resolution). `scripts/diag_moge2_teaser.py` proves the
  mechanism: the official `infer()` computes `depth = (z_raw + shift) *
  metric_scale` and `metric_scale` never sees the recovered intrinsics, so the
  whole excess is one global scalar. Dividing each side's `metric_scale` out
  drops the q8_0 depth med_rel from 0.0740 to **0.0097**, and removing a
  constant offset takes it to 0.00049; the mask inside/outside split
  (0.0740 / 0.0742), the near-white/non-white split (0.0736 / 0.0743) and
  `|z - depth| = 0` rule out the mask boundary, the background and
  `force_projection`. Fake-quantizing only the `shead.*` weights explains
  **3.0%** of the scale error (2.24 MB of 411.6 MB, 0.54% of the file), so
  excluding them from quantization would not help — 97% is q8_0 noise already
  in the CLS token, amplified by `exp()`. On ordinary frames the same q8_0
  scale rel is 0.00036 / 0.00125 / 0.00289 (NYUv2 / KITTI / ETH3D): teaser is a
  16-128x outlier on the same mechanism, not a defect. See RESULTS §12.7.
- **Speed** (518x518 S=1, P50; CUDA/Vulkan warmup 3 / repeats 10, CPU 1/3;
  `bench_torch_pi3x.py --arch moge2` times the FULL official `infer()` =
  encoder + heads + scipy focal/shift + force_projection, i.e. exactly what
  the C++ `run()` covers):

| Backend | torch fp32 | f16 | q8_0 |
|---|---|---|---|
| CUDA | 45.7 ms | 67.2 (1.47x) | **58.1 (1.27x)** |
| Vulkan | — | 58.7 (1.29x) | **57.8 (1.27x)** |
| CPU | 2167.9 ms | **2635.8 (1.22x)** | 2693.9 (1.24x) |

  That table is the **pre-F16-im2col** build (12-07). The shipped build stages
  the ConvStack weights F16 on CUDA (`f16_weight_prefixes()`), which was 31.3%
  of the kernel time as `im2col_kernel<float,float>`; same-session 12-08
  measurement, torch re-run in the SAME session:

| Backend | torch fp32 | f16 | q8_0 |
|---|---|---|---|
| CUDA | 45.07 ms | **31.67 (1.42x)** | **29.16 (1.55x)** |
| Vulkan | — | 57.36 | 56.65 |

  (Five alternating rounds, GPU idle, min of the per-process p50s; the spread
  was 31.67..31.73 / 29.16..29.19 / 45.07..45.85 ms. The CUDA row is the
  shipped build with the patch stack 0001-0007.)

  Five independent CUDA levers, each with its own same-binary A/B (interleaved
  rounds, GPU idle):
  - `f16_weight_prefixes()` — F16 im2col island (`MAPGGML_NO_F16CONV`):
    q8_0 43.65 vs 48.42 ms (**-9.9%**), f16 51.87 vs 56.62 ms (**-8.4%**).
  - `ggml_pad_ext_replicate` (ggml patch **0004**, `MAPGGML_NO_PADREP`) — one
    kernel replaces the REPLICATE ring's four full-tensor concats: q8_0 40.16 vs
    43.66 ms (**-8.0%**), f16 48.45 vs 51.97 ms (**-6.8%**). Bit-exact (all
    four outputs hash identically), so the gate cells do not move.
    See RESULTS §13.3 / §13.5.
  - `f16_native_prefixes()` + ggml patch **0005** (`MAPGGML_NO_F16NATIVE` /
    `MAPGGML_NO_F16ACC32`) — keep the f16 GGUF's 147 F16 linears F16 instead of
    widening them to F32 (which forced the TF32 GEMM, 17.88 ms = 31.7% of the
    f16 tier), and accumulate F16 x F16 in FP32: f16 46.21 vs 52.12 ms
    (**-11.3%**), q8_0 44.26 vs 45.58 ms (-2.9%). It also makes the f16 tier
    **8x more accurate** (lp 0.00130 -> 0.00016, scale 0.001209 -> 0.000099)
    and halves the weight buffer (1.27 -> 0.67 GB). The opt-in is
    `MAPGGML_F16_GEMM_ACC32`, set by `MoGe2Impl::configure_backend_env`;
    pi4 must NOT set it (see the pi4 card). See RESULTS §13.6.
  - ggml patch **0006** (`MAPGGML_NO_IM2COL_TP4`) — adjacent-iow tiling of the
    im2col kernel: f16 43.3 -> 35.3 ms (**-18.5%**), q8_0 40.8 -> 32.9 ms
    (**-19.6%**). **Bit-exact** (all four outputs hash identically with and
    without it). The im2col share had been read as "already at the bandwidth
    bound"; dividing the traced traffic by the measured time gives 273 GB/s,
    27% of the part's peak, so it was a read-reuse problem all along.
    See RESULTS §13.7.1.
  - ggml patch **0007** (`MAPGGML_NO_CONVT_GEMM`) — the k==s conv_transpose as
    four cuBLAS GEMMs: q8_0 32.76 -> 29.37 ms (**-3.39 ms**), f16 37.71 ->
    33.51 ms (**-4.20 ms**). NOT bit-exact (the GEMM input is rounded to F16);
    the moge2 f16 CUDA fx cell moves 0.000265 -> 0.000789 against a 0.001
    floor, i.e. the headroom drops from 74% to 21%. See RESULTS §13.7.2.

  Against the official torch `infer()` both tiers are now well ahead of
  upstream: q8_0 **1.55x**, f16 **1.42x**; the 12-07 build was 1.27x slower
  (58.1 ms) and the 0005 build only reached parity (0.998x / 0.939x).
  CPU is unchanged by any of the five (all are CUDA-only).

- **Known limitations**: (a) fixed 518x518 training grid for `pos_embed`
  (bilinear + the bicubic `interpolate_offset` path is out of scope; the
  non-square grids above are exact because the patch grid is recomputed);
  (b) no normal head — if a checkpoint carries `normal_head` the converter
  keeps the weights and flags `has_normal_head`, the builder does not
  implement it; (c) `fov_x` is a REFERENCE metric, not a gate: the official
  metric itself notes that fair FOV evaluation needs random augmentation, and
  the focal/shift solve amplifies ordinary fp noise ~20x; (d) `metric_scale`
  is a single global multiplier, so q8_0 CLS-token noise lands 1:1 on the whole
  output — worst observed 6.4% on the OOD `assets/teaser.png` (RESULTS §12.7).
  The mitigation was **measured on 12-08 and not shipped**: staging the encoder
  as F32 on CUDA (`MAPGGML_CUDA_DEQUANT_PREFIXES=bb.`) cuts the scale error
  7.7x (0.014087 -> 0.001837, depth 0.02040 -> 0.00467) but costs 22.8%
  latency (43.65 -> 53.62 ms, i.e. 1.19x slower than torch), so it trades away
  the speed parity the model now has. It stays available as an opt-in knob.
  (Measured against the §13.3 build; the shipped build is 40.16 ms, so the
  absolute cost is larger, the ratio is the same.)
- **Report**: [benchmarks/charts/moge2/moge2_report.md](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/charts/moge2/moge2_report.md)
  (includes the `fov_x` root-cause analysis and the solver fix).

![moge2 recon depth](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/moge2/recon_depth_comparison.png)

![moge2 recon pointcloud](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/moge2/recon_pointcloud_comparison.png)

![moge2 recon mask](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/moge2/recon_mask_comparison.png)

![moge2 latency](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/moge2/e2e_latency_bar.png)

![moge2 quant pareto](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/moge2/quant_pareto_3d.png)

![moge2 parity](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/moge2/parity_scatter.png)

![moge2 local_points heatmap](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/moge2/pose_error_heatmap.png)

## 4. Quantization formats and the gate

| Format | Positioning | Accuracy tier |
|---|---|---|
| f16 | **accuracy-first default** | official metrics within ~1% of torch f32 for every model |
| q8_0 | **speed tier**: near-f16 accuracy, fastest on CUDA for omega/dust3r/mapanything/pi3; the default quant tier for pi4/mapanything/vggt-1b | official metrics within a few % of torch f32 |
| q6_K / q5_K | one measured K tier for omega/pi3x/dust3r (q6_K) and pi3/mapanything (q5_K), ~half the f16 size or less | model-specific, see below |

- **f16 vs f32**: since 2026-10-17 the runtime stages F16 weights as F32 at
  load, so f16 is the accuracy tier; every f32 GGUF (the six older models'
  and pi4's) was retired on 2026-11-28 (local + HuggingFace). The two tiers
  are not bit-identical — f16 carries the F32->F16 weight rounding (~5e-4
  per weight) — but that rounding moves the gate floors in the fourth
  decimal (omega Vulkan pose 0.00042 vs 0.00040, depth 0.00059 vs 0.00047)
  and the 130-set metrics by ~1% in a random direction, at 2x the size; a
  f32 file is a dev probe, regenerated on demand from the converter.
- **Quantization applies only to 2-D Linear weights**; LayerNorm/conv/RoPE
  stay floating point.
- **Gate** = quant x backend parity against the official torch f32 on fixed
  2-view frames, median relative error per output with per-model thresholds
  (`scripts/cmp_gate_matrix.py`). **2026-11-28 status: 57/57 PASS** (7 archs x
  shipped tiers x CPU/CUDA/Vulkan — plus the mapanything q5_K tier added later
  that day, 3/3 in a separate run: 60 shipped cells), same thresholds as
  before. The
  2026-11-27 run (51/54) had three CPU FAILs on the teaser parity frames that
  replaced the random LCG frames after the 2026-11-05 /tmp wipe: omega q8_0
  depth 0.01707 (thr 0.015), pi3 q5_K local_points 0.07286 (thr 0.06), pi3x
  q6_K local_points 0.08182 (thr 0.06), while the same tiers passed on
  CUDA/Vulkan. Root cause: ggml-cpu's quantized matmul kernel also quantizes
  the ACTIVATIONS (Q8_0 blocks of 32 for q8_0 weights, Q8_K blocks of 256 with a
  single fp16 scale for the K-quants), whereas CUDA/Vulkan dequantize the
  weights and run an f16/f32 matmul; the ViT activation outliers make the CPU
  K-tier floor several times the GPU one. Fix (builder-level
  `cpu_dequant_prefixes()` hook): on the CPU backend the runtime dequantizes the
  encoder weights to F32 at load (omega/vggt-1b/pi3/pi3x `bb.`, dust3r `enc.`, pi4
  `enc.blocks`): +1.12 GiB RAM for the 302M-param encoders, +2.53 GiB
  for mapanything, +0.84 GiB for pi4, only for q8_0/K GGUFs; the staged F32
  matmul is also what f16 already runs. `MAPGGML_CPU_NATIVE_QUANT=1` restores the
  old path (not gated). After the fix: omega q8_0 CPU 0.00544, pi3 q5_K 0.05739,
  pi3x q6_K 0.01886, pi4 q8_0 CPU 0.00750 / 0.00665 / 0.00501. The three
  thinnest margins left: pi3 q5_K CPU local_points 0.05739 vs 0.06, vggt-1b
  q8_0 CPU depth 0.01852 vs 0.022 and mapanything q5_K CPU depth 0.05029 vs
  0.06.
  Full tables: [`benchmarks/results/gate_matrix.md`](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/results/gate_matrix.md).
- **K-quant assignments are strictly data-driven** (per-model 130-set
  verdicts, [`benchmarks/results/FLEET_QUANT_CONFIRMATION.md`](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/results/FLEET_QUANT_CONFIRMATION.md)
  — the quant response is NOT monotonic in bit width, so each model ships
  exactly ONE measured K tier, or none). 2026-11-28 decisions on the
  2026-11-27 re-measured tables:

| Model | K tier | K tier is best on | Verdict |
|---|---|---|---|
| vggt-omega | q6_K | depth (0.02084), ATE (0.00655) | keep — best of the three tiers on both, 1.05 GB |
| pi3x | q6_K | depth, ATE, rotation (q8_0 keeps AUC@5) | keep |
| mapanything | q5_K | nothing outright (q6_K retired: f16 wins depth / ATE / pointmaps / scale, q8_0 wins AUC@5 / rotation; q5_K is the weakest shipped tier on 5 of 6, within 1.7% of f16 on depth) | **q5_K shipped 2026-11-28 as a size tier** (0.90 GB = 68% of q8_0) — q8_0 stays the default quant tier |
| dust3r | q6_K | depth, ATE, AUC@5 | keep — mildest quantization response in the fleet |
| pi3 | q5_K | pointmaps (0.0660 vs 0.0695), ATE, rotation | keep (f16 keeps depth, q8_0 keeps AUC@5) |
| vggt-1b | — | q5_K: pointmaps (0.07159 vs f16 0.07160, +0.02%) and ATE (0.02195); worst on depth / AUC@5 / rotation | **q5_K retired 2026-11-28** — q8_0 is the default quant tier |
| pi4 | — | q6_K and q5_K are measured negatives (gate 0/3 each on the 2026-11-28 kart-frame run; the worst two tiers on the 130-set table; neither file is more than 5% smaller than q8_0) | ships f16/q8_0 only (f32 retired) |
- q4_K was removed on 2026-09-18 (not a valid Pareto point), see
  [`benchmarks/RESULTS.md`](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/RESULTS.md) §6.

![quant pareto](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-omega/quant_pareto_3d.png)

## 5. Output directory conventions (vs the official demo)

| Side | Command | Output directory/files |
|---|---|---|
| Official PyTorch demo | `demo_gradio.py` (default config) | `demo_outputs/input_images_<ts>/predictions.npz` + GLB |
| C++ CLI | `vggt-cli --images ... --out-prefix P` | `P.pose.bin (S,9)` / `P.depth.bin (S,H,W)` / `P.depth_conf.bin (S,H,W)` / `P.meta.json` |
| Official npz packaging | `scripts/make_predictions_npz.py --prefix P` | `P.predictions.npz` (official keys incl. extrinsic/intrinsic/world_points_from_depth)` |
| Dual-runtime comparison | `scripts/compare_official_demo.py` | `<out>/torch/predictions.npz` vs `<out>/cpp/out.*.bin` + `COMPARISON.md` |

Key mapping: `pose_enc ↔ .pose.bin`, `depth[...,0] ↔ .depth.bin`,
`depth_conf ↔ .depth_conf.bin`; `extrinsic/intrinsic/world_points_from_depth`
are derived from `pose_enc+depth` with the official formulas (built into both
helper scripts).

## 6. One-click reproduction

```bash
./run_mapggml.sh demo                 # newcomers: download -> convert -> build -> infer
./run_mapggml.sh gate                 # dual-runtime parity gate
./run_mapggml.sh bench --backend cuda # steady-state latency matrix
# official-protocol tables (python = a CUDA-torch env, e.g. ~/anaconda3/envs/python3.13):
PYTHONPATH=<repo> python3 cpp_ggml/scripts/bench_official_eth3d.py \
    --arch vggt_omega --data-root <eth3d> --metadata-dir <metadata> \
    --cli cpp_ggml/build-cuda/bin/vggt-cli --gguf cpp_ggml/models/gguf/vggt-omega-1b-512-f16.gguf
PYTHONPATH=<repo> python3 cpp_ggml/scripts/compare_official_demo.py \
    --images a.jpg b.jpg --out-dir /tmp/demo_compare   # official demo dual-runtime compare
```

## 7. Where the raw numbers live

| Artifact | Location |
|---|---|
| Official-protocol tables (torch + per-quant, per backend) | `benchmarks/results/<model>/bench_official_eth3d*.md` |
| Omega 13-set matrix (512 / 416-reproduce / 256-text) | `benchmarks/results/eval_eth3d_matrix.md` + `vggt-omega/eval_eth3d_*.md` |
| Gate logs | `benchmarks/results/gate_matrix.md`, `gate_matrix_fleet_2026-11-28.log`, `gate_matrix_fleet_2026-11-27.log`, `<model>/gate_matrix_log_2026-11-28.txt` (current), `<model>/gate_matrix_log_2026-11-27.txt`, `mapanything/gate_matrix_log_mapanything_q5_K_2026-11-28.txt` (separate q5_K run, appended to the 11-28 log) |
| Latency / torch baselines | `benchmarks/results/<model>/latency_*.json`, `bench_torch_*.json`, `vggt-omega/pytorch_baseline_*.json` |
| K-tier verdicts | `benchmarks/results/FLEET_QUANT_CONFIRMATION.md` |
| Charts + illustrated per-model reports | `benchmarks/charts/<model>/` (`<model>_report.md`, `recon_comparison.md`), `benchmarks/charts/fleet/` |
| Index of every result file | `benchmarks/results/README.md`, `benchmarks/README.md` |

## 8. Changes against the 2026-10-06 edition

- **2026-11-28 follow-up**: the three CPU gate FAILs of the 11-27 run were
  closed by fixing the root cause (CPU activation quantization under
  quantized weights; encoder weights now dequantized to F32 at load on the
  CPU backend) — 57/57 PASS, thresholds untouched. mapanything q6_K, vggt-1b
  q5_K and the eight f32 GGUFs of the six older models were retired (local +
  HuggingFace, 41 -> 27 files); the CPU latency column was re-measured on the
  new binary. Later that day: pi4's f32 GGUF retired as well (27 -> 26 files,
  no model ships f32 any more) and mapanything shipped q5_K as its K tier —
  a size tier, 3/3 gate + 130-set bench (26 -> 27 files = 25 GGUFs); its three
  latency rows were re-measured for it (§1.1).
- **pi4 added** as the seventh model (f16/q8_0 on HuggingFace; its f32
  GGUF was retired on 2026-11-28 like every other f32).
- **Every official-protocol table re-measured on the current binary.** The
  graph numerics changed for every tier on 2026-10-17 (F16 weights staged as
  F32; every conv through the F32-im2col path). f16 columns are unchanged
  to <= 0.5% relative; the q8_0/q6_K/q5_K columns moved by up to ~5%
  (vggt-1b point AbsRel q8_0 +2.0%/q5_K −3.9%, omega ATE +1.8-2.1%).
- **Protocol unification**: pi3's two-sided table now uses 518x336 like the
  rest of the fleet (it was 518x392) and vggt-1b's f16 table now uses 518x336
  (it was 512x336, the bench script's default before the per-model override;
  its q8_0/q5_K tables were already at 518x336) — the torch and cpp columns of
  those two tables moved with the resolution.
- **torch environment**: the old tables were produced with torch
  2.6.0+cu124, the re-run with 2.7.1+cu126. mapanything's torch column
  reproduced bit-exactly under the new environment and pi3x's to 1e-6;
  omega's moved (AUC@5 79.23 -> 78.15, rot 0.556 -> 0.682 deg) with an
  unchanged dataset, so the shift is omega-specific rather than a
  torch-version effect; its cause was not isolated (the bench prints the same
  RoPE2D fallback for every arch).
- **Gate frames**: the 09-30/10-01 gate tables used random LCG frames; the
  current frames are real-image derived (teaser / kart extract), so the
  absolute med_rel floors are not comparable across dates.
- **Latency**: all 21 latency rows re-measured 2026-11-27 in one session
  under desktop load (the 09-24 numbers were exclusive-GPU); the f32 latency
  column of the six older models is gone with the f32 GGUFs (pi4's f32
  column is kept above as the retired record); mapanything's three rows were
  re-measured 2026-11-28 in a heavier session (§1.1).
  Why the f16 column looks slower than in the old edition: a paired A/B of
  the current binary against the 2026-10-06 tree, alternating two rounds in
  one session, shows the CUDA f16 tier +14% (dust3r) to +43-47% (pi3,
  omega) — the 2026-10-17 F32 staging of F16 weights — while the q8_0/K
  tiers stay within +-5% (vggt-1b +5-8%); on Vulkan the round-to-round
  spread is 5-13% and the two-round means are −1 to −10% for omega/pi3
  (the Vulkan levers lev12-17 landed in that window), +2-6% for pi3x,
  and +4-13% for dust3r, mapanything and vggt-1b — small and not
  attributed to a single lever.
  Tables: `benchmarks/results/latency_ab_2026-11-27.md`.
- **GGUF sizes** are now measured file sizes (the old figures were
  estimates: e.g. omega f16 2.18 -> 2.29 GB, pi4 f32 1.66 -> 2.00 GB).
