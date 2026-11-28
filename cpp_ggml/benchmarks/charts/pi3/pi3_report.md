# pi3 evaluation report — C++ ggml vs official PyTorch

> Data dates: accuracy tables + CUDA/Vulkan latency 2026-11-27, gate matrix + CPU latency 2026-11-28 · official yyfz/Pi3 torch f32 vs cpp `pi3-{f16,q8_0,q5_K}.gguf` · RTX 4090 (shared desktop load) · every number in the tables is read from this repo's own artifacts by the report generator; optimization history in [RESULTS.md](../../RESULTS.md).

## 1. Summary

| Dimension | Result |
|---|---|
| Gate matrix (3 tiers x CPU/CUDA/Vulkan, teaser parity frames, 2026-11-28) | 9/9 PASS; threshold table in [results/gate_matrix.md](../../results/gate_matrix.md) |
| Official ETH3D protocol (130 sets, 2 views, 518x336, two-sided) | cpp f16 within 3.89% of torch on pointmaps / z-depth / ATE (0.06951 vs 0.07215, 0.05067 vs 0.05110, 0.01842 vs 0.01916); AUC@5 52.46 vs 52.46. q5_K is the best cpp tier on pointmaps, ATE, rotation. Evaluated at the fleet protocol 518x336; the 2026-10-06 table used 518x392, hence its smaller numbers — not a regression |
| Real-scene reconstruction (courtyard, window [5,0]) | cpp f16 within 1.22% of torch on every depth / cloud metric (largest gap on accuracy: 0.00727 vs 0.00736); pose diff of f16 vs torch 0.0343 deg / 1.7 mm. |
| Speed (518x518x2 steady-state P50) | CUDA q8_0 2.06x vs the official fp32 forward, q5_K 2.00x, f16 1.36x; Vulkan q8_0 2.00x. |

## 2. End-to-end accuracy charts

Gate cells (median relative error vs torch f32 on the teaser parity frames, per output, with the per-output threshold):

| quant | CPU | CUDA | Vulkan |
|---|---|---|---|
| f16 | pose16 0.00003 (<0.01) · local_points 0.00136 (<0.01) · conf 0.00276 (<0.1) | pose16 0.00016 (<0.01) · local_points 0.00113 (<0.01) · conf 0.01799 (<0.1) | pose16 0.00034 (<0.01) · local_points 0.00338 (<0.01) · conf 0.03871 (<0.1) |
| q8_0 | pose16 0.00107 (<0.03) · local_points 0.00608 (<0.03) · conf 0.06130 (<0.3) | pose16 0.00151 (<0.03) · local_points 0.01162 (<0.03) · conf 0.09605 (<0.3) | pose16 0.00100 (<0.03) · local_points 0.00558 (<0.03) · conf 0.04582 (<0.3) |
| q5_K | pose16 0.00465 (<0.06) · local_points 0.05739 (<0.06) · conf 0.23226 (<0.6) | pose16 0.00579 (<0.06) · local_points 0.04780 (<0.06) · conf 0.30095 (<0.6) | pose16 0.00429 (<0.06) · local_points 0.05847 (<0.06) · conf 0.24909 (<0.6) |

![pose error heatmap](pose_error_heatmap.png)

![quant pareto](quant_pareto_3d.png)

![parity scatter](parity_scatter.png)

Full matrices: [results/gate_matrix.md](../../results/gate_matrix.md) (2026-11-28 fleet re-gate) and `results/pi3/gate_matrix_log_2026-11-28.txt`.

## 3. Official ETH3D protocol (130 sets x 2 views, seed 777, 518x336)

| Metric | torch f32 | cpp f16 | cpp q8_0 | cpp q5_K |
|---|---|---|---|---|
| pointmaps_abs_rel down | 0.072148 | 0.069515 | 0.069682 | 0.066001 |
| z_depth_abs_rel down | 0.051099 | 0.050674 | 0.051778 | 0.051694 |
| pose_ate_rmse down | 0.019161 | 0.018415 | 0.018086 | 0.015576 |
| pose_auc_5 up | 52.46 | 52.46 | 52.77 | 50.46 |
| rot_err_deg down | 2.020 | 1.340 | 1.273 | 1.118 |
| rot_auc_30 up | 84.62 | 84.41 | 84.23 | 84.69 |
| center_err down | 5.736 | 5.721 | 5.778 | 5.499 |
| ray_dirs_err_deg down | 1.9554 | 1.9647 | 1.9474 | 1.7341 |
| pointmaps_inlier@1.03 up | 0.6568 | 0.6578 | 0.6590 | 0.6582 |
| z_depth_inlier@1.03 up | 0.5084 | 0.5084 | 0.5106 | 0.5235 |
| metric_scale_abs_rel down | 0.733245 | 0.733272 | 0.733457 | 0.733777 |

Tier ranking over the cpp tiers (best / worst value per metric):

| metric | best tier | value | worst tier | value |
|---|---|---|---|---|
| pointmaps_abs_rel | q5_K | 0.066001 | f16 | 0.072148 |
| z_depth_abs_rel | f16 | 0.051099 | q8_0 | 0.051778 |
| pose_ate_rmse | q5_K | 0.015576 | f16 | 0.019161 |
| pose_auc_5 | q8_0 | 52.77 | q5_K | 50.46 |
| rot_err_deg | q5_K | 1.118 | f16 | 2.020 |
| metric_scale_abs_rel | f16 | 0.733245 | q5_K | 0.733777 |

Raw tables: `results/pi3/bench_official_eth3d*.md` (torch + f16 in `bench_official_eth3d_pi3.md`, each quant tier cpp-only); protocol: official `mapanything` benchmarking split, `ResizedDataset` (seed 777, 10 random walks per scene, 2 views, covisibility >= 0.025) with the official metric functions; lower is better except the AUC / inlier columns.

## 4. Real-scene reconstruction comparison (courtyard, window [5,0])

| metric | torch | f16 | q8_0 | q5_K |
|--------|--------|--------|--------|--------|
| AbsRel | 0.013733 | 0.013639 | 0.013930 | 0.014454 |
| SqRel | 0.000485 | 0.000485 | 0.000491 | 0.000523 |
| RMSE | 0.018421 | 0.018425 | 0.018614 | 0.019172 |
| RMSE-log | 0.023601 | 0.023629 | 0.023719 | 0.024750 |
| d1 | 0.999174 | 0.999159 | 0.999151 | 0.999047 |
| accuracy | 0.007359 | 0.007269 | 0.007322 | 0.006453 |
| completeness | 0.014432 | 0.014343 | 0.014541 | 0.014072 |
| chamfer | 0.010896 | 0.010806 | 0.010931 | 0.010263 |
| fscore | 0.979507 | 0.979542 | 0.979168 | 0.979332 |
| rot_deg | nan | 0.034264 | 0.203816 | 1.300092 |
| trans_m | nan | 0.001656 | 0.004973 | 0.016164 |

depth = local_points[..., 2] (camera z, metric), scale-aligned to the GT avg_dis factor (repo protocol); pose diff = cpp vs torch (mean over views, metric frames). Full per-view numbers: [recon_comparison.md](recon_comparison.md).

![depth comparison](recon_depth_comparison.png)

![pointcloud comparison](recon_pointcloud_comparison.png)

![reconstruction metrics](recon_metrics_comparison.png)

### 4.1 pi3 paper protocol (13 scenes, stride 5, width 518, Umeyama+ICP; measured 2026-09-24)

| metric | torch | cpp | paper |
|---|---|---|---|
| acc_mean | 0.0515 | 0.0516 | 0.194 |
| acc_med | 0.0225 | 0.0225 | 0.131 |
| comp_mean | 0.2243 | 0.2231 | 0.21 |
| comp_med | 0.1251 | 0.1236 | 0.128 |
| nc_mean | 0.5300 | 0.5271 | 0.883 |
| nc_med | 0.5267 | 0.5290 | 0.969 |

torch/cpp deltas <= 0.0029 on every metric. Not re-run on 2026-11-28: the protocol is binary-independent of the graph changes only through the conv routing; per-run outputs and the protocol notes in `results/pi3/eval_pi3_paper_eth3d_{torch,cpp}.md`.

## 5. Speed (P50 ms, 518x518x2, RTX 4090; CUDA/Vulkan cpp measured 2026-11-27, CPU cpp 2026-11-28; shared desktop load)

![e2e latency](e2e_latency_bar.png)

| Backend | torch fp32 | cpp f16 | cpp q8_0 | cpp q5_K |
|---|---|---|---|---|
| CUDA | 238.4 | 175.6 (1.36x) | 115.5 (2.06x) | 119.4 (2.00x) |
| Vulkan | 238.4 | 122.9 (1.94x) | 119.2 (2.00x) | 123.4 (1.93x) |
| CPU | 13744 | 9145 (1.50x) | 9683 (1.42x) | 10328 (1.33x) |

Speedup = torch fp32 / cpp on the same device (torch has no Vulkan baseline: the Vulkan speedup uses the CUDA torch forward as reference; the torch CPU column keeps the 2026-09-22/23 exclusive measurement). CUDA/Vulkan 10 repeats / 3 warm-up, CPU 3 repeats / 1 warm-up. The f16 GGUF stages F16 weights as F32 since 2026-10-17, so f16 is the accuracy tier and q8_0 the speed tier. Paired old/new-binary A/B of these numbers and their attribution: [results/latency_ab_2026-11-27.md](../../results/latency_ab_2026-11-27.md). Raw JSONs: `results/pi3/latency_*.json`, `bench_torch_*.json`.

## 6. Reproduce

```bash
# gate matrix (CPU/CUDA/Vulkan)
scripts/e2e_gate_matrix.sh pi3 "f16 q8_0 q5_K"
# official ETH3D protocol: f16 run carries the torch column, quant runs are cpp-only
env PYTHONPATH=<repo> python3 scripts/bench_official_eth3d.py --arch pi3 \
    --data-root <eth3d scenes> --metadata-dir <metadata> \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/pi3-f16.gguf \
    --resolution 518x336 --out benchmarks/results/pi3/bench_official_eth3d_pi3.md
env PYTHONPATH=<repo> python3 scripts/bench_official_eth3d.py --arch pi3 \
    --data-root <eth3d scenes> --metadata-dir <metadata> --skip-torch \
    --gguf models/gguf/pi3-q8_0.gguf --resolution 518x336 \
    --out benchmarks/results/pi3/bench_official_eth3d_pi3_q8_0.md   # and q5_K -> bench_official_eth3d_pi3_q5_K.md
# real-scene reconstruction + the three recon charts
env PYTHONPATH=<repo> python3 scripts/compare_reconstruction_pi3x.py --arch pi3 \
  --data-root <eth3d scenes> --metadata-dir <metadata>
# latency on the three backends (one call per build-*/bin/vggt-cli) + charts
python3 benchmarks/bench_latency.py --cli build-cuda/bin/vggt-cli --models-dir models/gguf \
    --model pi3 --quants "f16 q8_0 q5_K" --frames frames518.bin \
    --H 518 --W 518 --S 2
python3 scripts/plot_charts_model.py --arch pi3 \
  --gate-log benchmarks/results/pi3/gate_matrix_log_2026-11-28.txt \
  --torch-prefix <torch-dump> --cpp-prefix <cpp-f16-dump>
```

