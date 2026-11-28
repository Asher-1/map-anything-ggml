# vggt-1b evaluation report — C++ ggml vs official PyTorch

> Data dates: accuracy tables + CUDA/Vulkan latency 2026-11-27, gate matrix + CPU latency 2026-11-28 · official facebookresearch VGGT-1B torch f32 vs cpp `vggt-1b-{f16,q8_0}.gguf` · RTX 4090 (shared desktop load) · every number in the tables is read from this repo's own artifacts by the report generator; optimization history in [RESULTS.md](../../RESULTS.md).

## 1. Summary

| Dimension | Result |
|---|---|
| Gate matrix (2 tiers x CPU/CUDA/Vulkan, teaser parity frames, 2026-11-28) | 6/6 PASS; threshold table in [results/gate_matrix.md](../../results/gate_matrix.md) |
| Official ETH3D protocol (130 sets, 2 views, 518x336, two-sided) | cpp f16 within 0.67% of torch on pointmaps / z-depth / ATE (0.07160 vs 0.07176, 0.05092 vs 0.05097, 0.02335 vs 0.02351); AUC@5 63.69 vs 62.92. Its K tier q5_K was retired on 2026-11-28 (GGUF removed local + HF; the K tier stops at q8_0): on the 130 sets it was the best cpp tier on pointmaps, ATE and the worst on z-depth, AUC@5, rotation, metric scale (measured table kept as the evidence: `bench_official_eth3d_vggt_q5_K.md`). Evaluated at the fleet protocol 518x336; the 2026-09-20 f16 table was measured at 512x336 (the script default of that date), hence its different torch column — not a regression |
| Real-scene reconstruction (courtyard, window [5,0]) | cpp f16 within 0.46% of torch on every depth / cloud metric (largest gap on SqRel: 0.00108 vs 0.00109); pose diff of f16 vs torch 0.0018 deg / 0.2 mm. |
| Speed (518x518x2 steady-state P50) | CUDA q8_0 1.64x vs the official fp32 forward, f16 1.24x; Vulkan q8_0 1.46x. |

## 2. End-to-end accuracy charts

Gate cells (median relative error vs torch f32 on the teaser parity frames, per output, with the per-output threshold):

| quant | CPU | CUDA | Vulkan |
|---|---|---|---|
| f16 | pose_enc 0.00001 (<0.005) · depth 0.00027 (<0.012) · depth_conf 0.00000 (<0.03) · points 0.00012 (<0.03) · points_conf 0.00020 (<0.1) | pose_enc 0.00026 (<0.005) · depth 0.00207 (<0.012) · depth_conf 0.00000 (<0.03) · points 0.00049 (<0.03) · points_conf 0.00062 (<0.1) | pose_enc 0.00003 (<0.005) · depth 0.00791 (<0.012) · depth_conf 0.00000 (<0.03) · points 0.00207 (<0.03) · points_conf 0.00681 (<0.1) |
| q8_0 | pose_enc 0.00083 (<0.015) · depth 0.01852 (<0.022) · depth_conf 0.00000 (<0.09) · points 0.00500 (<0.09) · points_conf 0.00968 (<0.3) | pose_enc 0.00026 (<0.015) · depth 0.01561 (<0.022) · depth_conf 0.00000 (<0.09) · points 0.00419 (<0.09) · points_conf 0.00733 (<0.3) | pose_enc 0.00047 (<0.015) · depth 0.01458 (<0.022) · depth_conf 0.00000 (<0.09) · points 0.00384 (<0.09) · points_conf 0.00662 (<0.3) |

![pose error heatmap](pose_error_heatmap.png)

![quant pareto](quant_pareto_3d.png)

![parity scatter](parity_scatter.png)

Full matrices: [results/gate_matrix.md](../../results/gate_matrix.md) (2026-11-28 fleet re-gate) and `results/vggt-1b/gate_matrix_log_2026-11-28.txt`.

## 3. Official ETH3D protocol (130 sets x 2 views, seed 777, 518x336)

| Metric | torch f32 | cpp f16 | cpp q8_0 |
|---|---|---|---|
| pointmaps_abs_rel down | 0.071762 | 0.071604 | 0.072853 |
| z_depth_abs_rel down | 0.050970 | 0.050924 | 0.051238 |
| pose_ate_rmse down | 0.023508 | 0.023351 | 0.024033 |
| pose_auc_5 up | 62.92 | 63.69 | 63.08 |
| rot_err_deg down | 2.300 | 2.237 | 2.320 |
| rot_auc_30 up | 88.64 | 88.82 | 88.74 |
| center_err down | 4.408 | 4.404 | 4.283 |
| ray_dirs_err_deg down | 0.8296 | 0.8309 | 0.8329 |
| pointmaps_inlier@1.03 up | 0.6207 | 0.6219 | 0.6197 |
| z_depth_inlier@1.03 up | 0.5379 | 0.5391 | 0.5362 |
| metric_scale_abs_rel down | 0.788397 | 0.788409 | 0.788388 |

Tier ranking over the cpp tiers (best / worst value per metric):

| metric | best tier | value | worst tier | value |
|---|---|---|---|---|
| pointmaps_abs_rel | f16 | 0.071762 | q8_0 | 0.072853 |
| z_depth_abs_rel | f16 | 0.050970 | q8_0 | 0.051238 |
| pose_ate_rmse | f16 | 0.023508 | q8_0 | 0.024033 |
| pose_auc_5 | q8_0 | 63.08 | f16 | 62.92 |
| rot_err_deg | f16 | 2.300 | q8_0 | 2.320 |
| metric_scale_abs_rel | q8_0 | 0.788388 | f16 | 0.788397 |

Raw tables: `results/vggt-1b/bench_official_eth3d*.md` (torch + f16 in `bench_official_eth3d_vggt.md`, each quant tier cpp-only); protocol: official `mapanything` benchmarking split, `ResizedDataset` (seed 777, 10 random walks per scene, 2 views, covisibility >= 0.025) with the official metric functions; lower is better except the AUC / inlier columns.

## 4. Real-scene reconstruction comparison (courtyard, window [5,0])

| metric | torch | f16 | q8_0 |
|--------|--------|--------|--------|
| AbsRel | 0.021174 | 0.021101 | 0.021614 |
| SqRel | 0.001089 | 0.001084 | 0.001134 |
| RMSE | 0.023148 | 0.023115 | 0.023571 |
| RMSE-log | 0.058837 | 0.058690 | 0.060364 |
| d1 | 0.982441 | 0.982673 | 0.981650 |
| accuracy | 0.008488 | 0.008456 | 0.008589 |
| completeness | 0.018467 | 0.018422 | 0.018628 |
| chamfer | 0.013477 | 0.013439 | 0.013609 |
| fscore | 0.974106 | 0.974197 | 0.974182 |
| rot_deg | nan | 0.001826 | 0.024416 |
| trans_m | nan | 0.000202 | 0.000468 |

depth = the model's dedicated depth head (z-depth), scale-aligned to the GT avg_dis factor (repo protocol); pose diff = cpp vs torch (mean over views, quat->se3). Full per-view numbers: [recon_comparison.md](recon_comparison.md).

![depth comparison](recon_depth_comparison.png)

![pointcloud comparison](recon_pointcloud_comparison.png)

![reconstruction metrics](recon_metrics_comparison.png)

## 5. Speed (P50 ms, 518x518x2, RTX 4090; CUDA/Vulkan cpp measured 2026-11-27, CPU cpp 2026-11-28; shared desktop load)

![e2e latency](e2e_latency_bar.png)

| Backend | torch fp32 | cpp f16 | cpp q8_0 |
|---|---|---|---|
| CUDA | 293.6 | 235.9 (1.24x) | 179.6 (1.64x) |
| Vulkan | 293.6 | 207.1 (1.42x) | 200.5 (1.46x) |
| CPU | 12738 | 12726 (1.00x) | 13341 (0.95x) |

Speedup = torch fp32 / cpp on the same device (torch has no Vulkan baseline: the Vulkan speedup uses the CUDA torch forward as reference; the torch CPU column keeps the 2026-09-22/23 exclusive measurement). CUDA/Vulkan 10 repeats / 3 warm-up, CPU 3 repeats / 1 warm-up. The f16 GGUF stages F16 weights as F32 since 2026-10-17, so f16 is the accuracy tier and q8_0 the speed tier. Paired old/new-binary A/B of these numbers and their attribution: [results/latency_ab_2026-11-27.md](../../results/latency_ab_2026-11-27.md). Raw JSONs: `results/vggt-1b/latency_*.json`, `bench_torch_*.json`.

## 6. Reproduce

```bash
# gate matrix (CPU/CUDA/Vulkan)
scripts/e2e_gate_matrix.sh vggt "f16 q8_0"
# official ETH3D protocol: f16 run carries the torch column, quant runs are cpp-only
env PYTHONPATH=<repo> python3 scripts/bench_official_eth3d.py --arch vggt \
    --data-root <eth3d scenes> --metadata-dir <metadata> \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/vggt-1b-f16.gguf \
    --resolution 518x336 --out benchmarks/results/vggt-1b/bench_official_eth3d_vggt.md
env PYTHONPATH=<repo> python3 scripts/bench_official_eth3d.py --arch vggt \
    --data-root <eth3d scenes> --metadata-dir <metadata> --skip-torch \
    --gguf models/gguf/vggt-1b-q8_0.gguf --resolution 518x336 \
    --out benchmarks/results/vggt-1b/bench_official_eth3d_vggt_q8_0.md
# real-scene reconstruction + the three recon charts
env PYTHONPATH=<repo> python3 scripts/compare_reconstruction_vggt.py --arch vggt-1b \
  --data-root <eth3d scenes> --metadata-dir <metadata>
# latency on the three backends (one call per build-*/bin/vggt-cli) + charts
python3 benchmarks/bench_latency.py --cli build-cuda/bin/vggt-cli --models-dir models/gguf \
    --model vggt-1b --quants "f16 q8_0" --frames frames518.bin \
    --H 518 --W 518 --S 2
python3 scripts/plot_charts_model.py --arch vggt \
  --gate-log benchmarks/results/vggt-1b/gate_matrix_log_2026-11-28.txt \
  --torch-prefix <torch-dump> --cpp-prefix <cpp-f16-dump>
```

