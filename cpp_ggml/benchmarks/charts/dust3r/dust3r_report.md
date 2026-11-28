# DUSt3R evaluation report — C++ ggml vs official PyTorch

> Data dates: accuracy tables + CUDA/Vulkan latency 2026-11-27, gate matrix + CPU latency 2026-11-28 · official naver/DUSt3R `DUSt3R_ViTLarge_BaseDecoder_512_dpt` torch f32 vs cpp `dust3r-{f16,q8_0,q6_K}.gguf` · RTX 4090 (shared desktop load) · every number in the tables is read from this repo's own artifacts by the report generator; optimization history in [RESULTS.md](../../RESULTS.md).

## 1. Summary

| Dimension | Result |
|---|---|
| Gate matrix (3 tiers x CPU/CUDA/Vulkan, teaser parity frames, 2026-11-28) | 9/9 PASS; threshold table in [results/gate_matrix.md](../../results/gate_matrix.md) |
| Official ETH3D protocol (130 sets, 2 views, 512x336, two-sided) | cpp f16 within 0.07% of torch on pointmaps / z-depth / ATE (0.10088 vs 0.10081, 0.10332 vs 0.10328, 0.05095 vs 0.05094); AUC@5 7.38 vs 7.69. q6_K is the best cpp tier on z-depth, ATE, AUC@5. AUC@5 is near zero for every tier incl. torch: the pairwise model has no pose head, poses come from the closed-form Procrustes alignment of the two heads' pointmaps and two-view poses are far from GT on this split — a torch-matched column, not a cpp defect. metric_scale_abs_rel has no metric-head semantics for dust3r (placeholder column) |
| Real-scene reconstruction (courtyard, window [5,0]) | cpp f16 within 0.08% of torch on every depth / cloud metric (largest gap on SqRel: 0.01420 vs 0.01419); pose diff of f16 vs torch 0.0000 deg / 0.1 mm. |
| Speed (512x512x2 steady-state P50) | CUDA q8_0 1.71x vs the official fp32 forward, q6_K 1.67x, f16 1.48x; Vulkan q8_0 1.73x. |

## 2. End-to-end accuracy charts

Gate cells (median relative error vs torch f32 on the teaser parity frames, per output, with the per-output threshold):

| quant | CPU | CUDA | Vulkan |
|---|---|---|---|
| f16 | local_points 0.00016 (<0.02) · conf 0.00000 (<0.1) | local_points 0.00143 (<0.02) · conf 0.00002 (<0.1) | local_points 0.00159 (<0.02) · conf 0.00024 (<0.1) |
| q8_0 | local_points 0.00198 (<0.06) · conf 0.00020 (<0.3) | local_points 0.00984 (<0.06) · conf 0.00139 (<0.3) | local_points 0.00254 (<0.06) · conf 0.00039 (<0.3) |
| q6_K | local_points 0.01314 (<0.06) · conf 0.00212 (<0.3) | local_points 0.02135 (<0.06) · conf 0.00338 (<0.3) | local_points 0.01391 (<0.06) · conf 0.00191 (<0.3) |

![pose error heatmap](pose_error_heatmap.png)

![quant pareto](quant_pareto_3d.png)

![parity scatter](parity_scatter.png)

Full matrices: [results/gate_matrix.md](../../results/gate_matrix.md) (2026-11-28 fleet re-gate) and `results/dust3r/gate_matrix_log_2026-11-28.txt`.

## 3. Official ETH3D protocol (130 sets x 2 views, seed 777, 512x336)

| Metric | torch f32 | cpp f16 | cpp q8_0 | cpp q6_K |
|---|---|---|---|---|
| pointmaps_abs_rel down | 0.100813 | 0.100882 | 0.101011 | 0.101135 |
| z_depth_abs_rel down | 0.103280 | 0.103323 | 0.103191 | 0.102992 |
| pose_ate_rmse down | 0.050941 | 0.050951 | 0.050954 | 0.050720 |
| pose_auc_5 up | 7.69 | 7.38 | 7.38 | 8.00 |
| rot_err_deg down | 2.775 | 2.746 | 2.810 | 2.787 |
| rot_auc_30 up | 56.44 | 56.33 | 56.31 | 56.46 |
| center_err down | 16.626 | 16.647 | 16.642 | 16.642 |
| ray_dirs_err_deg down | 2.4216 | 2.4224 | 2.4240 | 2.4211 |
| pointmaps_inlier@1.03 up | 0.5174 | 0.5175 | 0.5172 | 0.5168 |
| z_depth_inlier@1.03 up | 0.3029 | 0.3026 | 0.3022 | 0.3024 |
| metric_scale_abs_rel down | 0.897498 | 0.897580 | 0.897517 | 0.897525 |

Tier ranking over the cpp tiers (best / worst value per metric):

| metric | best tier | value | worst tier | value |
|---|---|---|---|---|
| pointmaps_abs_rel | f16 | 0.100813 | q6_K | 0.101135 |
| z_depth_abs_rel | q6_K | 0.102992 | f16 | 0.103280 |
| pose_ate_rmse | q6_K | 0.050720 | q8_0 | 0.050954 |
| pose_auc_5 | q6_K | 8.00 | q8_0 | 7.38 |
| rot_err_deg | f16 | 2.775 | q8_0 | 2.810 |
| metric_scale_abs_rel | f16 | 0.897498 | q6_K | 0.897525 |

Raw tables: `results/dust3r/bench_official_eth3d*.md` (torch + f16 in `bench_official_eth3d_dust3r.md`, each quant tier cpp-only); protocol: official `mapanything` benchmarking split, `ResizedDataset` (seed 777, 10 random walks per scene, 2 views, covisibility >= 0.025) with the official metric functions; lower is better except the AUC / inlier columns.

## 4. Real-scene reconstruction comparison (courtyard, window [5,0])

| metric | torch | f16 | q8_0 | q6_K |
|--------|--------|--------|--------|--------|
| AbsRel | 0.132069 | 0.132130 | 0.132205 | 0.131909 |
| SqRel | 0.014188 | 0.014200 | 0.014188 | 0.014125 |
| RMSE | 0.112874 | 0.112912 | 0.112756 | 0.112507 |
| RMSE-log | 0.131258 | 0.131323 | 0.131444 | 0.131168 |
| d1 | 0.976821 | 0.976623 | 0.974886 | 0.975525 |
| accuracy | 0.077815 | 0.077851 | 0.077694 | 0.077534 |
| completeness | 0.085391 | 0.085415 | 0.085196 | 0.085047 |
| chamfer | 0.081603 | 0.081633 | 0.081445 | 0.081290 |
| fscore | 0.373848 | 0.373856 | 0.373817 | 0.373657 |
| rot_deg | nan | 0.000000 | 0.019782 | 0.019782 |
| trans_m | nan | 0.000091 | 0.000239 | 0.000371 |

depth = local_points[..., 2] (camera z, metric), scale-aligned to the GT avg_dis factor (repo protocol); pose diff = cpp vs torch (mean over views, metric frames). Full per-view numbers: [recon_comparison.md](recon_comparison.md).

![depth comparison](recon_depth_comparison.png)

![pointcloud comparison](recon_pointcloud_comparison.png)

![reconstruction metrics](recon_metrics_comparison.png)

## 5. Speed (P50 ms, 512x512x2, RTX 4090; CUDA/Vulkan cpp measured 2026-11-27, CPU cpp 2026-11-28; shared desktop load)

![e2e latency](e2e_latency_bar.png)

| Backend | torch fp32 | cpp f16 | cpp q8_0 | cpp q6_K |
|---|---|---|---|---|
| CUDA | 132.9 | 89.7 (1.48x) | 77.8 (1.71x) | 79.5 (1.67x) |
| Vulkan | 132.9 | 78.5 (1.69x) | 76.8 (1.73x) | 81.1 (1.64x) |
| CPU | 5559 | 4186 (1.33x) | 4117 (1.35x) | 4170 (1.33x) |

Speedup = torch fp32 / cpp on the same device (torch has no Vulkan baseline: the Vulkan speedup uses the CUDA torch forward as reference; the torch CPU column keeps the 2026-09-22/23 exclusive measurement). CUDA/Vulkan 10 repeats / 3 warm-up, CPU 3 repeats / 1 warm-up. The f16 GGUF stages F16 weights as F32 since 2026-10-17, so f16 is the accuracy tier and q8_0 the speed tier. Paired old/new-binary A/B of these numbers and their attribution: [results/latency_ab_2026-11-27.md](../../results/latency_ab_2026-11-27.md). Raw JSONs: `results/dust3r/latency_*.json`, `bench_torch_*.json`.

CPU numbers use the default `hardware_concurrency` thread count. The torch CPU number reflects the slow-path RoPE2D (curope is CUDA-only); torch CUDA runs the same slow path (2026-09-23 note).

## 6. Reproduce

```bash
# gate matrix (CPU/CUDA/Vulkan)
scripts/e2e_gate_matrix.sh dust3r "f16 q8_0 q6_K"
# official ETH3D protocol: f16 run carries the torch column, quant runs are cpp-only
env PYTHONPATH=<repo> python3 scripts/bench_official_eth3d.py --arch dust3r \
    --data-root <eth3d scenes> --metadata-dir <metadata> \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/dust3r-f16.gguf \
    --resolution 512x336 --out benchmarks/results/dust3r/bench_official_eth3d_dust3r.md
env PYTHONPATH=<repo> python3 scripts/bench_official_eth3d.py --arch dust3r \
    --data-root <eth3d scenes> --metadata-dir <metadata> --skip-torch \
    --gguf models/gguf/dust3r-q8_0.gguf --resolution 512x336 \
    --out benchmarks/results/dust3r/bench_official_eth3d_dust3r_q8_0.md   # and q6_K -> bench_official_eth3d_dust3r_q6_K.md
# real-scene reconstruction + the three recon charts
env PYTHONPATH=<repo> python3 scripts/compare_reconstruction_pi3x.py --arch dust3r \
  --data-root <eth3d scenes> --metadata-dir <metadata>
# latency on the three backends (one call per build-*/bin/vggt-cli) + charts
python3 benchmarks/bench_latency.py --cli build-cuda/bin/vggt-cli --models-dir models/gguf \
    --model dust3r --quants "f16 q8_0 q6_K" --frames frames512.bin \
    --H 512 --W 512 --S 2
python3 scripts/plot_charts_model.py --arch dust3r \
  --gate-log benchmarks/results/dust3r/gate_matrix_log_2026-11-28.txt \
  --torch-prefix <torch-dump> --cpp-prefix <cpp-f16-dump>
```

