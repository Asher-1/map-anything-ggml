# pi3x evaluation report — C++ ggml vs official PyTorch

> Data dates: accuracy tables + CUDA/Vulkan latency 2026-11-27, gate matrix + CPU latency 2026-11-28 · official Pi3X torch f32 vs cpp `pi3x-{f16,q8_0,q6_K}.gguf` · RTX 4090 (shared desktop load) · every number in the tables is read from this repo's own artifacts by the report generator; optimization history in [RESULTS.md](../../RESULTS.md).

## 1. Summary

| Dimension | Result |
|---|---|
| Gate matrix (3 tiers x CPU/CUDA/Vulkan, teaser parity frames, 2026-11-28) | 9/9 PASS; threshold table in [results/gate_matrix.md](../../results/gate_matrix.md). pi3x gate thresholds are calibrated to its own noise floor — flash_attn_ext keeps K/V f16 and the retrained decoder amplifies it, so the f16 local_points floor is already above the other architectures' (results/gate_matrix.md) |
| Official ETH3D protocol (130 sets, 2 views, 518x336, two-sided) | cpp f16 within 0.22% of torch on pointmaps / z-depth / ATE (0.05346 vs 0.05334, 0.03694 vs 0.03692, 0.01626 vs 0.01623); AUC@5 66.46 vs 66.92. q6_K is the best cpp tier on z-depth, ATE, rotation. The torch column reproduced the 2026-10-06 run to 1e-6 |
| Real-scene reconstruction (courtyard, window [5,0]) | cpp f16 within 0.83% of torch on every depth / cloud metric (largest gap on accuracy: 0.00791 vs 0.00798); pose diff of f16 vs torch 0.0593 deg / 6.9 mm. |
| Speed (518x518x2 steady-state P50) | CUDA q8_0 1.39x vs the official fp32 forward, q6_K 1.34x, f16 1.10x; Vulkan q8_0 1.16x. |

## 2. End-to-end accuracy charts

Gate cells (median relative error vs torch f32 on the teaser parity frames, per output, with the per-output threshold):

| quant | CPU | CUDA | Vulkan |
|---|---|---|---|
| f16 | pose16 0.00011 (<0.01) · local_points 0.00259 (<0.02) · conf 0.00303 (<0.1) | pose16 0.00210 (<0.01) · local_points 0.00465 (<0.02) · conf 0.00893 (<0.1) | pose16 0.00065 (<0.01) · local_points 0.01321 (<0.02) · conf 0.00724 (<0.1) |
| q8_0 | pose16 0.00465 (<0.03) · local_points 0.00477 (<0.06) · conf 0.01600 (<0.3) | pose16 0.00424 (<0.03) · local_points 0.01179 (<0.06) · conf 0.02986 (<0.3) | pose16 0.00133 (<0.03) · local_points 0.01195 (<0.06) · conf 0.01686 (<0.3) |
| q6_K | pose16 0.00401 (<0.03) · local_points 0.01886 (<0.06) · conf 0.07394 (<0.3) | pose16 0.00470 (<0.03) · local_points 0.01453 (<0.06) · conf 0.08073 (<0.3) | pose16 0.00512 (<0.03) · local_points 0.01121 (<0.06) · conf 0.05816 (<0.3) |

![pose error heatmap](pose_error_heatmap.png)

![quant pareto](quant_pareto_3d.png)

![parity scatter](parity_scatter.png)

Full matrices: [results/gate_matrix.md](../../results/gate_matrix.md) (2026-11-28 fleet re-gate) and `results/pi3x/gate_matrix_log_2026-11-28.txt`.

## 3. Official ETH3D protocol (130 sets x 2 views, seed 777, 518x336)

| Metric | torch f32 | cpp f16 | cpp q8_0 | cpp q6_K |
|---|---|---|---|---|
| pointmaps_abs_rel down | 0.053339 | 0.053457 | 0.053729 | 0.053627 |
| z_depth_abs_rel down | 0.036922 | 0.036944 | 0.037177 | 0.036876 |
| pose_ate_rmse down | 0.016232 | 0.016259 | 0.016390 | 0.016198 |
| pose_auc_5 up | 66.92 | 66.46 | 67.23 | 65.85 |
| rot_err_deg down | 2.108 | 2.165 | 2.151 | 2.086 |
| rot_auc_30 up | 90.28 | 90.36 | 90.46 | 89.79 |
| center_err down | 3.666 | 3.634 | 3.651 | 3.814 |
| ray_dirs_err_deg down | 0.8396 | 0.8483 | 0.8494 | 0.8442 |
| pointmaps_inlier@1.03 up | 0.7187 | 0.7177 | 0.7145 | 0.7175 |
| z_depth_inlier@1.03 up | 0.6319 | 0.6306 | 0.6276 | 0.6298 |
| metric_scale_abs_rel down | 0.250749 | 0.250695 | 0.252073 | 0.251745 |

Tier ranking over the cpp tiers (best / worst value per metric):

| metric | best tier | value | worst tier | value |
|---|---|---|---|---|
| pointmaps_abs_rel | f16 | 0.053339 | q8_0 | 0.053729 |
| z_depth_abs_rel | q6_K | 0.036876 | q8_0 | 0.037177 |
| pose_ate_rmse | q6_K | 0.016198 | q8_0 | 0.016390 |
| pose_auc_5 | q8_0 | 67.23 | q6_K | 65.85 |
| rot_err_deg | q6_K | 2.086 | q8_0 | 2.151 |
| metric_scale_abs_rel | f16 | 0.250749 | q8_0 | 0.252073 |

Raw tables: `results/pi3x/bench_official_eth3d*.md` (torch + f16 in `bench_official_eth3d_pi3x.md`, each quant tier cpp-only); protocol: official `mapanything` benchmarking split, `ResizedDataset` (seed 777, 10 random walks per scene, 2 views, covisibility >= 0.025) with the official metric functions; lower is better except the AUC / inlier columns.

## 4. Real-scene reconstruction comparison (courtyard, window [5,0])

| metric | torch | f16 | q8_0 | q6_K |
|--------|--------|--------|--------|--------|
| AbsRel | 0.015778 | 0.015819 | 0.016197 | 0.015835 |
| SqRel | 0.000546 | 0.000550 | 0.000563 | 0.000546 |
| RMSE | 0.020100 | 0.020142 | 0.020413 | 0.020133 |
| RMSE-log | 0.026026 | 0.026198 | 0.026560 | 0.025984 |
| d1 | 0.999368 | 0.999368 | 0.999368 | 0.999361 |
| accuracy | 0.007978 | 0.007912 | 0.008112 | 0.008073 |
| completeness | 0.015649 | 0.015595 | 0.015779 | 0.015778 |
| chamfer | 0.011814 | 0.011753 | 0.011946 | 0.011925 |
| fscore | 0.981636 | 0.981976 | 0.981739 | 0.981686 |
| rot_deg | nan | 0.059347 | 0.098912 | 0.211368 |
| trans_m | nan | 0.006860 | 0.037262 | 0.017413 |

depth = local_points[..., 2] (camera z, metric), scale-aligned to the GT avg_dis factor (repo protocol); pose diff = cpp vs torch (mean over views, metric frames). Full per-view numbers: [recon_comparison.md](recon_comparison.md).

![depth comparison](recon_depth_comparison.png)

![pointcloud comparison](recon_pointcloud_comparison.png)

![reconstruction metrics](recon_metrics_comparison.png)

### 4.1 pi3 paper protocol (13 scenes, stride 5, width 518, Umeyama+ICP; measured 2026-09-24)

| metric | torch | cpp | paper |
|---|---|---|---|
| acc_mean | 0.0566 | 0.0570 | 0.194 |
| acc_med | 0.0259 | 0.0260 | 0.131 |
| comp_mean | 0.2632 | 0.2618 | 0.21 |
| comp_med | 0.1503 | 0.1489 | 0.128 |
| nc_mean | 0.4752 | 0.4773 | 0.883 |
| nc_med | 0.4794 | 0.4786 | 0.969 |

torch/cpp deltas <= 0.0021 on every metric. Not re-run on 2026-11-28: the protocol is binary-independent of the graph changes only through the conv routing; per-run outputs and the protocol notes in `results/pi3x/eval_pi3_paper_eth3d_pi3x_{torch,cpp}.md`.

## 5. Speed (P50 ms, 518x518x2, RTX 4090; CUDA/Vulkan cpp measured 2026-11-27, CPU cpp 2026-11-28; shared desktop load)

![e2e latency](e2e_latency_bar.png)

| Backend | torch fp32 | cpp f16 | cpp q8_0 | cpp q6_K |
|---|---|---|---|---|
| CUDA | 290.9 | 265.5 (1.10x) | 209.1 (1.39x) | 216.4 (1.34x) |
| Vulkan | 290.9 | 255.3 (1.14x) | 249.8 (1.16x) | 256.3 (1.13x) |
| CPU | 17526 | 13090 (1.34x) | 12618 (1.39x) | 12752 (1.37x) |

Speedup = torch fp32 / cpp on the same device (torch has no Vulkan baseline: the Vulkan speedup uses the CUDA torch forward as reference; the torch CPU column keeps the 2026-09-22/23 exclusive measurement). CUDA/Vulkan 10 repeats / 3 warm-up, CPU 3 repeats / 1 warm-up. The f16 GGUF stages F16 weights as F32 since 2026-10-17, so f16 is the accuracy tier and q8_0 the speed tier. Paired old/new-binary A/B of these numbers and their attribution: [results/latency_ab_2026-11-27.md](../../results/latency_ab_2026-11-27.md). Raw JSONs: `results/pi3x/latency_*.json`, `bench_torch_*.json`.

The CLI defaults its CPU thread count to `hardware_concurrency` (--threads overrides; a gate cell was verified bit-identical at 4 vs 32 threads on 2026-09-22). The first CPU measurements of that date ran with ggml's 4-thread library default and were ~2x off.

## 6. Reproduce

```bash
# gate matrix (CPU/CUDA/Vulkan)
scripts/e2e_gate_matrix.sh pi3x "f16 q8_0 q6_K"
# official ETH3D protocol: f16 run carries the torch column, quant runs are cpp-only
env PYTHONPATH=<repo> python3 scripts/bench_official_eth3d.py --arch pi3x \
    --data-root <eth3d scenes> --metadata-dir <metadata> \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/pi3x-f16.gguf \
    --resolution 518x336 --out benchmarks/results/pi3x/bench_official_eth3d_pi3x.md
env PYTHONPATH=<repo> python3 scripts/bench_official_eth3d.py --arch pi3x \
    --data-root <eth3d scenes> --metadata-dir <metadata> --skip-torch \
    --gguf models/gguf/pi3x-q8_0.gguf --resolution 518x336 \
    --out benchmarks/results/pi3x/bench_official_eth3d_pi3x_q8_0.md   # and q6_K -> bench_official_eth3d_pi3x_q6_K.md
# real-scene reconstruction + the three recon charts
env PYTHONPATH=<repo> python3 scripts/compare_reconstruction_pi3x.py --arch pi3x \
  --data-root <eth3d scenes> --metadata-dir <metadata>
# latency on the three backends (one call per build-*/bin/vggt-cli) + charts
python3 benchmarks/bench_latency.py --cli build-cuda/bin/vggt-cli --models-dir models/gguf \
    --model pi3x --quants "f16 q8_0 q6_K" --frames frames518.bin \
    --H 518 --W 518 --S 2
python3 scripts/plot_charts_model.py --arch pi3x \
  --gate-log benchmarks/results/pi3x/gate_matrix_log_2026-11-28.txt \
  --torch-prefix <torch-dump> --cpp-prefix <cpp-f16-dump>
```

