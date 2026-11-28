# mapanything evaluation report — C++ ggml vs official PyTorch

> Data dates: accuracy tables + CUDA/Vulkan latency 2026-11-28, gate matrix + CPU latency 2026-11-28 · official facebookresearch/map-anything torch f32 vs cpp `mapanything-{f16,q8_0,q5_K}.gguf` · RTX 4090 (shared desktop load) · every number in the tables is read from this repo's own artifacts by the report generator; optimization history in [RESULTS.md](../../RESULTS.md).

## 1. Summary

| Dimension | Result |
|---|---|
| Gate matrix (3 tiers x CPU/CUDA/Vulkan, teaser parity frames, 2026-11-28) | 9/9 PASS; threshold table in [results/gate_matrix.md](../../results/gate_matrix.md). the q5_K cells are a separate same-day 3/3 run appended to the log after the 57-cell fleet pass (raw log: gate_matrix_log_mapanything_q5_K_2026-11-28.txt) |
| Official ETH3D protocol (130 sets, 2 views, 518x336, two-sided) | cpp f16 within 0.19% of torch on pointmaps / z-depth / ATE (0.05524 vs 0.05526, 0.04693 vs 0.04692, 0.01241 vs 0.01243); AUC@5 57.54 vs 57.38. q5_K is not the best cpp tier on any of the six headline metrics. The earlier K tier q6_K was retired on 2026-11-28 (no headline best on the 2026-11-27 table; measured table kept: `bench_official_eth3d_mapanything_q6_K.md`). The torch column reproduced the 2026-10-06 run bit-exactly; q5_K is a size tier (0.90 GB = 68% of q8_0), not a headline winner |
| Real-scene reconstruction (courtyard, window [5,0]) | cpp f16 within 0.11% of torch on every depth / cloud metric (largest gap on SqRel: 0.00699 vs 0.00698); pose diff of f16 vs torch 0.0087 deg / 1.5 mm. |
| Speed (518x518x2 steady-state P50) | CUDA q8_0 1.91x vs the official fp32 forward, q5_K 1.85x, f16 1.20x; Vulkan q8_0 1.30x. |

## 2. End-to-end accuracy charts

Gate cells (median relative error vs torch f32 on the teaser parity frames, per output, with the per-output threshold):

| quant | CPU | CUDA | Vulkan |
|---|---|---|---|
| f16 | pose_raw 0.00012 (<0.01) · rays 0.00000 (<0.01) · depth 0.00029 (<0.01) · conf 0.00000 (<0.01) · pts3d 0.00028 (<0.02) | pose_raw 0.00098 (<0.01) · rays 0.00002 (<0.01) · depth 0.00028 (<0.01) · conf 0.00001 (<0.01) · pts3d 0.00039 (<0.02) | pose_raw 0.00054 (<0.01) · rays 0.00010 (<0.01) · depth 0.00181 (<0.01) · conf 0.00002 (<0.01) · pts3d 0.00206 (<0.02) |
| q8_0 | pose_raw 0.00159 (<0.03) · rays 0.00064 (<0.03) · depth 0.00778 (<0.03) · conf 0.00010 (<0.03) · pts3d 0.00444 (<0.06) | pose_raw 0.00141 (<0.03) · rays 0.00043 (<0.03) · depth 0.00390 (<0.03) · conf 0.00012 (<0.03) · pts3d 0.00629 (<0.06) | pose_raw 0.00153 (<0.03) · rays 0.00044 (<0.03) · depth 0.00546 (<0.03) · conf 0.00013 (<0.03) · pts3d 0.00765 (<0.06) |
| q5_K | pose_raw 0.00746 (<0.06) · rays 0.00091 (<0.06) · depth 0.05029 (<0.06) · conf 0.00033 (<0.06) · pts3d 0.04564 (<0.12) | pose_raw 0.00093 (<0.06) · rays 0.00017 (<0.06) · depth 0.02594 (<0.06) · conf 0.00022 (<0.06) · pts3d 0.02522 (<0.12) | pose_raw 0.00117 (<0.06) · rays 0.00055 (<0.06) · depth 0.04216 (<0.06) · conf 0.00019 (<0.06) · pts3d 0.03957 (<0.12) |

![pose error heatmap](pose_error_heatmap.png)

![quant pareto](quant_pareto_3d.png)

![parity scatter](parity_scatter.png)

Full matrices: [results/gate_matrix.md](../../results/gate_matrix.md) (2026-11-28 fleet re-gate) and `results/mapanything/gate_matrix_log_2026-11-28.txt`.

## 3. Official ETH3D protocol (130 sets x 2 views, seed 777, 518x336)

| Metric | torch f32 | cpp f16 | cpp q8_0 | cpp q5_K |
|---|---|---|---|---|
| pointmaps_abs_rel down | 0.055262 | 0.055238 | 0.055478 | 0.055900 |
| z_depth_abs_rel down | 0.046921 | 0.046931 | 0.047178 | 0.047707 |
| pose_ate_rmse down | 0.012431 | 0.012407 | 0.012420 | 0.012575 |
| pose_auc_5 up | 57.38 | 57.54 | 57.85 | 55.69 |
| rot_err_deg down | 0.921 | 0.915 | 0.890 | 0.894 |
| rot_auc_30 up | 86.85 | 86.87 | 86.95 | 86.46 |
| center_err down | 4.704 | 4.706 | 4.687 | 4.889 |
| ray_dirs_err_deg down | 1.1085 | 1.1066 | 1.1188 | 1.1232 |
| pointmaps_inlier@1.03 up | 0.6177 | 0.6179 | 0.6168 | 0.6161 |
| z_depth_inlier@1.03 up | 0.5329 | 0.5332 | 0.5287 | 0.5226 |
| metric_scale_abs_rel down | 0.161961 | 0.161426 | 0.161538 | 0.162103 |

Tier ranking over the cpp tiers (best / worst value per metric):

| metric | best tier | value | worst tier | value |
|---|---|---|---|---|
| pointmaps_abs_rel | f16 | 0.055262 | q5_K | 0.055900 |
| z_depth_abs_rel | f16 | 0.046921 | q5_K | 0.047707 |
| pose_ate_rmse | q8_0 | 0.012420 | q5_K | 0.012575 |
| pose_auc_5 | q8_0 | 57.85 | q5_K | 55.69 |
| rot_err_deg | q8_0 | 0.890 | f16 | 0.921 |
| metric_scale_abs_rel | q8_0 | 0.161538 | q5_K | 0.162103 |

Raw tables: `results/mapanything/bench_official_eth3d*.md` (torch + f16 in `bench_official_eth3d_mapanything.md`, each quant tier cpp-only); protocol: official `mapanything` benchmarking split, `ResizedDataset` (seed 777, 10 random walks per scene, 2 views, covisibility >= 0.025) with the official metric functions; lower is better except the AUC / inlier columns.

## 4. Real-scene reconstruction comparison (courtyard, window [5,0])

| metric | torch | f16 | q8_0 | q5_K |
|--------|--------|--------|--------|--------|
| AbsRel | 0.077096 | 0.077146 | 0.077233 | 0.077955 |
| SqRel | 0.006985 | 0.006993 | 0.007006 | 0.007112 |
| RMSE | 0.078520 | 0.078560 | 0.078627 | 0.079231 |
| RMSE-log | 0.091700 | 0.091755 | 0.091847 | 0.092669 |
| d1 | 0.990103 | 0.989999 | 0.990102 | 0.990035 |
| accuracy | 0.046351 | 0.046304 | 0.046358 | 0.046751 |
| completeness | 0.060061 | 0.060088 | 0.060155 | 0.060815 |
| chamfer | 0.053206 | 0.053196 | 0.053257 | 0.053783 |
| fscore | 0.587795 | 0.587891 | 0.587566 | 0.585815 |
| rot_deg | nan | 0.008652 | 0.017601 | 0.096725 |
| trans_m | nan | 0.001546 | 0.008054 | 0.035480 |

depth = local_points[..., 2] (camera z, metric), scale-aligned to the GT avg_dis factor (repo protocol); pose diff = cpp vs torch (mean over views, metric frames). Full per-view numbers: [recon_comparison.md](recon_comparison.md).

![depth comparison](recon_depth_comparison.png)

![pointcloud comparison](recon_pointcloud_comparison.png)

![reconstruction metrics](recon_metrics_comparison.png)

## 5. Speed (P50 ms, 518x518x2, RTX 4090; CUDA/Vulkan cpp measured 2026-11-28, CPU cpp 2026-11-28; shared desktop load)

![e2e latency](e2e_latency_bar.png)

| Backend | torch fp32 | cpp f16 | cpp q8_0 | cpp q5_K |
|---|---|---|---|---|
| CUDA | 247.8 | 206.8 (1.20x) | 130.1 (1.91x) | 133.7 (1.85x) |
| Vulkan | 247.8 | 195.9 (1.26x) | 191.2 (1.30x) | 198.2 (1.25x) |
| CPU | 12814 | 11473 (1.12x) | 11535 (1.11x) | 11805 (1.09x) |

Speedup = torch fp32 / cpp on the same device (torch has no Vulkan baseline: the Vulkan speedup uses the CUDA torch forward as reference; the torch CPU column keeps the 2026-09-22/23 exclusive measurement). CUDA/Vulkan 10 repeats / 3 warm-up, CPU 3 repeats / 1 warm-up. The f16 GGUF stages F16 weights as F32 since 2026-10-17, so f16 is the accuracy tier and q8_0 the speed tier. Paired old/new-binary A/B of these numbers and their attribution: [results/latency_ab_2026-11-27.md](../../results/latency_ab_2026-11-27.md). Raw JSONs: `results/mapanything/latency_*.json`, `bench_torch_*.json`.

mapanything's three backends were re-measured on 2026-11-28 after its q5_K tier was added, in a heavier shared-load session than the 2026-11-27 fleet pass: its f16 control reads CUDA 206.8 ms vs 184.0 (+12%), Vulkan 195.9 vs 159.3 (+23%), CPU 11473 vs 11362 (+1%) — compare its tiers with each other, not with the other models' rows.

## 6. Reproduce

```bash
# gate matrix (CPU/CUDA/Vulkan)
scripts/e2e_gate_matrix.sh mapanything "f16 q8_0 q5_K"
# official ETH3D protocol: f16 run carries the torch column, quant runs are cpp-only
env PYTHONPATH=<repo> python3 scripts/bench_official_eth3d.py --arch mapanything \
    --data-root <eth3d scenes> --metadata-dir <metadata> \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/mapanything-f16.gguf \
    --resolution 518x336 --out benchmarks/results/mapanything/bench_official_eth3d_mapanything.md
env PYTHONPATH=<repo> python3 scripts/bench_official_eth3d.py --arch mapanything \
    --data-root <eth3d scenes> --metadata-dir <metadata> --skip-torch \
    --gguf models/gguf/mapanything-q8_0.gguf --resolution 518x336 \
    --out benchmarks/results/mapanything/bench_official_eth3d_mapanything_q8_0.md   # and q5_K -> bench_official_eth3d_mapanything_q5_K.md
# real-scene reconstruction + the three recon charts
env PYTHONPATH=<repo> python3 scripts/compare_reconstruction_pi3x.py --arch mapanything \
  --data-root <eth3d scenes> --metadata-dir <metadata>
# latency on the three backends (one call per build-*/bin/vggt-cli) + charts
python3 benchmarks/bench_latency.py --cli build-cuda/bin/vggt-cli --models-dir models/gguf \
    --model mapanything --quants "f16 q8_0 q5_K" --frames frames518.bin \
    --H 518 --W 518 --S 2
python3 scripts/plot_charts_model.py --arch mapanything \
  --gate-log benchmarks/results/mapanything/gate_matrix_log_2026-11-28.txt \
  --torch-prefix <torch-dump> --cpp-prefix <cpp-f16-dump>
```

