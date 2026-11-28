# vggt-omega evaluation report — C++ ggml vs official PyTorch

> Data dates: accuracy tables + CUDA/Vulkan latency 2026-11-27, gate matrix + CPU latency 2026-11-28 · official `facebook/VGGT-Omega` torch f32 (1B) vs cpp `vggt-omega-1b-512-{f16,q8_0,q6_K}.gguf` · RTX 4090 (shared desktop load) · every number in the tables is read from this repo's own artifacts by the report generator; optimization history in [RESULTS.md](../../RESULTS.md).

## 1. Summary

| Dimension | Result |
|---|---|
| Gate matrix (3 tiers x CPU/CUDA/Vulkan, teaser parity frames, 2026-11-28) | 9/9 PASS; threshold table in [results/gate_matrix.md](../../results/gate_matrix.md). omega ships no f32 GGUF (retired 2026-11-28: f16 weights are staged as F32 at load) |
| Official ETH3D protocol (130 sets, 2 views, 512x336, two-sided) | cpp f16 within 0.49% of torch on pointmaps / z-depth / ATE (0.03014 vs 0.03018, 0.02088 vs 0.02087, 0.00661 vs 0.00657); AUC@5 78.31 vs 78.15. q6_K is the best cpp tier on z-depth, ATE, metric scale. |
| Real-scene reconstruction (courtyard, window [5,0]) | cpp f16 within 2.21% of torch on every depth / cloud metric (largest gap on AbsRel: 0.00917 vs 0.00937). |
| Speed (512x512x2 steady-state P50) | CUDA q8_0 0.88x vs the official fp32 forward, q6_K 0.82x, f16 0.58x; Vulkan q8_0 0.71x. The only fleet model where the official fp32 forward is still faster than every cpp tier (64.9 ms vs 74.1 ms for the fastest tier): a 24-block backbone with 1029 tokens/frame is a strong baseline; optimization history in RESULTS.md §2.1/§4.5. |

## 2. End-to-end accuracy charts

Gate cells (median relative error vs torch f32 on the teaser parity frames, per output, with the per-output threshold):

| quant | CPU | CUDA | Vulkan |
|---|---|---|---|
| f16 | pose_enc 0.00012 (<0.01) · depth 0.00069 (<0.005) · depth_conf 0.00005 (<0.05) | pose_enc 0.00042 (<0.01) · depth 0.00314 (<0.005) · depth_conf 0.00008 (<0.05) | pose_enc 0.00154 (<0.01) · depth 0.00416 (<0.005) · depth_conf 0.00033 (<0.05) |
| q8_0 | pose_enc 0.00142 (<0.03) · depth 0.00544 (<0.015) · depth_conf 0.00027 (<0.15) | pose_enc 0.00115 (<0.03) · depth 0.00802 (<0.015) · depth_conf 0.00045 (<0.15) | pose_enc 0.00385 (<0.03) · depth 0.00871 (<0.015) · depth_conf 0.00035 (<0.15) |
| q6_K | pose_enc 0.00539 (<0.04) · depth 0.02623 (<0.035) · depth_conf 0.00220 (<0.15) | pose_enc 0.00480 (<0.04) · depth 0.01930 (<0.035) · depth_conf 0.00143 (<0.15) | pose_enc 0.00459 (<0.04) · depth 0.02418 (<0.035) · depth_conf 0.00121 (<0.15) |

![pose error heatmap](pose_error_heatmap.png)

![quant pareto](quant_pareto_3d.png)

![parity scatter](parity_scatter.png)

Full matrices: [results/gate_matrix.md](../../results/gate_matrix.md) (2026-11-28 fleet re-gate) and `results/vggt-omega/gate_matrix_log_2026-11-28.txt`.

## 3. Official ETH3D protocol (130 sets x 2 views, seed 777, 512x336)

| Metric | torch f32 | cpp f16 | cpp q8_0 | cpp q6_K |
|---|---|---|---|---|
| pointmaps_abs_rel down | 0.030182 | 0.030136 | 0.030545 | 0.030312 |
| z_depth_abs_rel down | 0.020869 | 0.020877 | 0.021093 | 0.020839 |
| pose_ate_rmse down | 0.006574 | 0.006606 | 0.006610 | 0.006554 |
| pose_auc_5 up | 78.15 | 78.31 | 77.54 | 77.38 |
| rot_err_deg down | 0.682 | 0.660 | 0.693 | 0.766 |
| rot_auc_30 up | 95.56 | 95.54 | 95.13 | 95.00 |
| center_err down | 1.640 | 1.649 | 1.766 | 1.796 |
| ray_dirs_err_deg down | 0.9967 | 0.9948 | 0.9993 | 0.9562 |
| pointmaps_inlier@1.03 up | 0.8529 | 0.8536 | 0.8500 | 0.8563 |
| z_depth_inlier@1.03 up | 0.7948 | 0.7952 | 0.7926 | 0.7958 |
| metric_scale_abs_rel down | 0.761639 | 0.761733 | 0.761771 | 0.761323 |

Tier ranking over the cpp tiers (best / worst value per metric):

| metric | best tier | value | worst tier | value |
|---|---|---|---|---|
| pointmaps_abs_rel | f16 | 0.030182 | q8_0 | 0.030545 |
| z_depth_abs_rel | q6_K | 0.020839 | q8_0 | 0.021093 |
| pose_ate_rmse | q6_K | 0.006554 | q8_0 | 0.006610 |
| pose_auc_5 | f16 | 78.15 | q6_K | 77.38 |
| rot_err_deg | f16 | 0.682 | q6_K | 0.766 |
| metric_scale_abs_rel | q6_K | 0.761323 | q8_0 | 0.761771 |

Raw tables: `results/vggt-omega/bench_official_eth3d*.md` (torch + f16 in `bench_official_eth3d_130set.md`, each quant tier cpp-only); protocol: official `mapanything` benchmarking split, `ResizedDataset` (seed 777, 10 random walks per scene, 2 views, covisibility >= 0.025) with the official metric functions; lower is better except the AUC / inlier columns.

Per-backend f16 (cpp-only tables):

| Metric | CUDA f16 | cpu f16 | vulkan f16 |
|---|---|---|---|
| pose_auc_5 | 78.31 | 78.46 | 78.77 |
| pose_ate_rmse | 0.006606 | 0.006619 | 0.006612 |
| z_depth_abs_rel | 0.020877 | 0.020847 | 0.020843 |
| pointmaps_abs_rel | 0.030136 | 0.030139 | 0.030093 |
| rot_err_deg | 0.660 | 0.682 | 0.654 |

The 416-reproduce and 256-text variants: [results/eval_eth3d_matrix.md](../../results/eval_eth3d_matrix.md) (13-set matrix, 2026-11-27).

## 4. Real-scene reconstruction comparison (courtyard, window [5,0])

| metric | torch | f16 | q8_0 | q6_K |
|--------|--------|--------|--------|--------|
| AbsRel | 0.009374 | 0.009167 | 0.009153 | 0.009284 |
| SqRel | 0.000329 | 0.000323 | 0.000324 | 0.000320 |
| RMSE | 0.015645 | 0.015525 | 0.015481 | 0.015493 |
| RMSE-log | 0.018968 | 0.018607 | 0.018775 | 0.018571 |
| d1 | 0.999346 | 0.999354 | 0.999301 | 0.999369 |
| accuracy | 0.005436 | 0.005453 | 0.005322 | 0.005628 |
| completeness | 0.015151 | 0.015243 | 0.014087 | 0.015246 |
| chamfer | 0.010293 | 0.010348 | 0.009704 | 0.010437 |
| fscore | 0.983494 | 0.983562 | 0.983536 | 0.983585 |

Depth metrics on the model's depth output, scale-aligned to GT (repo protocol). Full per-view numbers: [recon_comparison.md](recon_comparison.md).

![depth comparison](recon_depth_comparison.png)

![pointcloud comparison](recon_pointcloud_comparison.png)

![reconstruction metrics](recon_metrics_comparison.png)

## 5. Speed (P50 ms, 512x512x2, RTX 4090; CUDA/Vulkan cpp measured 2026-11-27, CPU cpp 2026-11-28; shared desktop load)

![e2e latency](e2e_latency_bar.png)

| Backend | torch fp32 | cpp f16 | cpp q8_0 | cpp q6_K |
|---|---|---|---|---|
| CUDA | 64.9 | 111.5 (0.58x) | 74.1 (0.88x) | 78.6 (0.82x) |
| Vulkan | 64.9 | 96.2 (0.67x) | 92.0 (0.71x) | 96.0 (0.68x) |
| CPU | — | 7087 | 7371 | 7265 |

Speedup = torch fp32 / cpp on the same device (torch has no Vulkan baseline: the Vulkan speedup uses the CUDA torch forward as reference; the torch CPU column keeps the 2026-09-22/23 exclusive measurement). CUDA/Vulkan 10 repeats / 3 warm-up, CPU 3 repeats / 1 warm-up. The f16 GGUF stages F16 weights as F32 since 2026-10-17, so f16 is the accuracy tier and q8_0 the speed tier. Paired old/new-binary A/B of these numbers and their attribution: [results/latency_ab_2026-11-27.md](../../results/latency_ab_2026-11-27.md). Raw JSONs: `results/vggt-omega/latency_*.json`, `bench_torch_*.json` `pytorch_baseline_*.json`.

## 6. Reproduce

```bash
# gate matrix (CPU/CUDA/Vulkan)
scripts/e2e_gate_matrix.sh vggt_omega "f16 q8_0 q6_K"
# official ETH3D protocol: f16 run carries the torch column, quant runs are cpp-only
env PYTHONPATH=<repo> python3 scripts/bench_official_eth3d.py --arch vggt_omega \
    --data-root <eth3d scenes> --metadata-dir <metadata> \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/vggt-omega-1b-512-f16.gguf \
    --resolution 512x336 --out benchmarks/results/vggt-omega/bench_official_eth3d_130set.md
env PYTHONPATH=<repo> python3 scripts/bench_official_eth3d.py --arch vggt_omega \
    --data-root <eth3d scenes> --metadata-dir <metadata> --skip-torch \
    --gguf models/gguf/vggt-omega-1b-512-q8_0.gguf --resolution 512x336 \
    --out benchmarks/results/vggt-omega/bench_official_eth3d_q8_0.md   # and q6_K -> bench_official_eth3d_q6_K.md
# real-scene reconstruction + the three recon charts
env PYTHONPATH=<repo> python3 scripts/compare_reconstruction.py --arch vggt_omega \
  --data-root <eth3d scenes> --metadata-dir <metadata>
# latency on the three backends (one call per build-*/bin/vggt-cli) + charts
python3 benchmarks/bench_latency.py --cli build-cuda/bin/vggt-cli --models-dir models/gguf \
    --model vggt-omega-1b-512 --quants "f16 q8_0 q6_K" --frames frames512.bin \
    --H 512 --W 512 --S 2
python3 scripts/plot_charts_model.py --arch vggt_omega \
  --gate-log benchmarks/results/vggt-omega/gate_matrix_log_2026-11-28.txt \
  --torch-prefix <torch-dump> --cpp-prefix <cpp-f16-dump>
```

