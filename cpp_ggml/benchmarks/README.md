# benchmarks — charts, tables and the cross-model comparison

> All figures (raw links) and all referenced documents (blob links) use
> **absolute GitHub URLs** (branch `main`), so this index renders anywhere
> — no checkout needed:
> `https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/...`

Every model ships the full five-piece verification suite (see
[../FEATURE_PARITY_AUDIT.md](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/FEATURE_PARITY_AUDIT.md)): the
quantization x backend gate matrix, the official-protocol ETH3D bench
(two-sided), the real-scene reconstruction comparison, latency benchmarks,
and an illustrated report. This README is the visual index. The gate matrix
is **57/57 PASS on 2026-11-28** (every shipped tier x CPU/CUDA/Vulkan, + 3/3
for the mapanything q5_K tier added later that day; the
three CPU cells that failed on 2026-11-27 were fixed at the root — the CPU
backend stages the encoder's quantized weights as F32 — with the thresholds
unchanged: [results/gate_matrix.md](results/gate_matrix.md)).

**Measurement date of the tables below: 2026-11-27** (accuracy tables and
latency matrices re-measured on the current binary; torch baselines re-run in
the same session; exceptions: mapanything's q5_K accuracy column and its
three latency rows are 2026-11-28). Latency was measured on a shared desktop RTX 4090 (not an
exclusive GPU) at S=2, steady-state P50.

## Cross-model comparison (official MapAnything ETH3D protocol, 130 sets, seed 777, 2 views)

Absolute accuracy of the official torch side (cpp f16 is within 1% of
torch on pointmaps / depth / ATE for six models and within 3.9% for pi3,
where cpp is the better side — the full two-sided tables are in
`results/<model>/`). CUDA speedup = torch fp32 P50 / cpp P50 for
q8_0 / the shipped K tier / f16:

| Model | pointmaps_abs_rel↓ | z_depth_abs_rel↓ | ATE RMSE↓ | rot_err°↓ | metric scale↓ | CUDA speedup q8_0 / K / f16 |
|---|---|---|---|---|---|---|
| **vggt-omega** | **0.0302** | **0.0209** | **0.0066** | **0.68** | 0.762 | 0.88x / 0.83x / 0.58x |
| **pi4** | 0.0483 | 0.0371 | 0.0119 | 1.35 | 0.197 | 1.07x / — / 1.07x |
| pi3x | 0.0533 | 0.0369 | 0.0162 | 2.11 | 0.251 | 1.39x / 1.34x / 1.10x |
| mapanything | 0.0553 | 0.0469 | 0.0124 | 0.92 | **0.162** | 1.91x / 1.85x / 1.20x † |
| vggt-1b | 0.0718 | 0.0510 | 0.0235 | 2.30 | 0.788 | 1.63x / — / 1.24x |
| pi3 | 0.0721 | 0.0511 | 0.0192 | 2.02 | 0.733 | 2.06x / 2.00x / 1.36x |
| dust3r | 0.1008 | 0.1033 | 0.0509 | 2.77 | 0.897 | 1.71x / 1.67x / 1.48x |

(the K tier stops at q8_0 for pi4 (q6_K / q5_K fail the gate, 0/3 each) and vggt-1b
(its q5_K was best on no headline metric — retired 2026-11-28; mapanything's
q6_K was retired for the same reason and replaced the same day by q5_K, a
size tier at 68% of q8_0 — `results/FLEET_QUANT_CONFIRMATION.md`). **The f16 GGUF is the
accuracy tier, not the speed tier**: since
2026-10-17 F16-stored weights are staged as F32 on every backend, so the f16
tier runs F32 math at half the download size — q8_0 is the fastest tier for
every model.)

† mapanything's three latency rows were re-measured on 2026-11-28 (when q5_K
was added) in a heavier shared-load session than the 2026-11-27 fleet pass (its
f16 control: CUDA +12%, Vulkan +23%); compare its tiers with each other, not
across rows (`models/MODEL_CARDS.md` §1.1).

Protocol notes for the 2026-11-27 edition: pi3 is now evaluated at the fleet
protocol's 518x336 (its 2026-10-06 table used 518x392) and vggt-1b's f16 table
at 518x336 (its 2026-09-20 table used 512x336) — hence their different torch
numbers, not regressions: torch and cpp moved together with the resolution.
The torch side ran torch 2.7.1+cu126 (mapanything's torch column reproduced
bit-exactly, pi3x's to 1e-6; omega's rotation column moved 0.56 -> 0.68 for a
reason that was not isolated).

### Strengths, trade-offs and when to use which

| Model | Core strengths | Trade-offs | Best for |
|---|---|---|---|
| **vggt-omega** (default) | best accuracy on every metric; text-aligned embeddings (`.text_embedding.bin`); very quantization-robust | CUDA 0.83-0.88x vs its strong official baseline (the only model slower than official) | maximum-accuracy N-view reconstruction |
| **pi4** | best metric scale of the pi3 family (0.197) with the second-best ATE of the fleet (0.0119); sparse depth refiner + tracking (`--tracking`) | CUDA 1.07x (the sparse refiner dominates; 14x faster than the first port, 2416 -> 171 ms); K tier cannot go below q8_0 (metric-scale error) | metric 4D geometry, dynamic scenes, tracking |
| **mapanything** | best metric scale (0.162) and near-best poses; fastest large model on CUDA (q8_0 1.91x); rays + non-ambiguous-mask outputs | geometry slightly behind pi3x/pi4 | metric 3D, camera poses, AR/robotics deployments |
| **pi3x** | best geometry among the 130-set-native models; paper protocol pinned (<= 0.0021); CUDA 1.34-1.39x | scale head behind mapanything/pi4 | balanced accuracy + speed without metric-scale needs |
| **pi3** | the minimal cross-view decoder; parity reference; q8_0 2.06x | no dedicated metric head (scale 0.73) | lineage / ablation baseline, fast non-metric geometry |
| **vggt-1b** | official VGGT-1B; world point-map head (`.points.bin`); f16 2.54 GB / q8_0 1.50 GB | slowest official baseline of the fleet (294 ms torch; cpp q8_0 180 ms); accuracy behind pi3x/pi4 | official-VGGT compatibility |
| **dust3r** | family ancestor; CUDA 1.67-1.71x; mildest quantization degradation; lowest latency (78 ms) and the smallest CPU time | pair-wise S=2 only; no pose head (Procrustes-recovered) | resource-constrained devices, throughput, two-view matching |

### Fleet charts

![accuracy vs latency](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/fleet/accuracy_vs_latency.png)

![speedup vs torch](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/fleet/speedup_vs_torch.png)

![size vs accuracy](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/fleet/size_vs_accuracy.png)

Reading the three charts (full rank tables and per-model reading in
`models/MODEL_CARDS.md` §1.2-1.3):

- *accuracy vs latency*: filled = f16 (accuracy tier, F32 math), ring = the
  shipped K tier (q8_0 for pi4 / vggt-1b), line = one model; a short line is a
  quantization-robust model. A ring AROUND a dot = both tiers equally fast (pi4:
  q8_0 buys no latency, 171.5 -> 171.0 ms). omega first on all five accuracy panels and lowest
  absolute CUDA latency (74 ms q8_0); pi4 second
  on geometry at 2.3x omega's latency; mapanything owns metric scale
  (0.161); dust3r second-fastest / least accurate.
- *speedup vs torch*: pi3 2.00x leads, omega 0.82x is the only sub-parity
  model; q8_0/K is 37%-13% faster than f16 on CUDA
  (except pi4, 0.3%); on CPU q8_0 vs f16 is -3.6%..+5.9% (no speed gain).
- *size vs accuracy*: q8_0 = 45%-72% of the f16 file (28%-55% smaller), the K tier a further
  17%-35% off q8_0; K-vs-f16 pointmaps move -5.1%..+1.2%
  (pi3's sign flips across metrics — protocol noise, not a gain). The metric-scale
  panel is meaningful only for pi4 / pi3x / mapanything.

Source table: [charts/fleet/fleet_summary.md](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/charts/fleet/fleet_summary.md)
(every model x shipped tier x backend, P50 + speedup + GGUF size).

## Per-model charts (click through)

| Model | Latency (backends x quants) | Gate heatmap | Quant Pareto | Parity scatter | Recon |
|---|---|---|---|---|---|
| [vggt-omega](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/charts/vggt-omega/omega_report.md) | ![lat](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-omega/e2e_latency_bar.png) | ![hm](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-omega/pose_error_heatmap.png) | ![qp](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-omega/quant_pareto_3d.png) | ![ps](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-omega/parity_scatter.png) | ![rc](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-omega/recon_depth_comparison.png) |
| [vggt-1b](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/charts/vggt-1b/vggt1b_report.md) | ![lat](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-1b/e2e_latency_bar.png) | ![hm](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-1b/pose_error_heatmap.png) | ![qp](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-1b/quant_pareto_3d.png) | ![ps](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-1b/parity_scatter.png) | ![rc](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/vggt-1b/recon_depth_comparison.png) |
| [pi3](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/charts/pi3/pi3_report.md) | ![lat](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3/e2e_latency_bar.png) | ![hm](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3/pose_error_heatmap.png) | ![qp](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3/quant_pareto_3d.png) | ![ps](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3/parity_scatter.png) | ![rc](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3/recon_depth_comparison.png) |
| [pi3x](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/charts/pi3x/pi3x_report.md) | ![lat](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3x/e2e_latency_bar.png) | ![hm](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3x/pose_error_heatmap.png) | ![qp](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3x/quant_pareto_3d.png) | ![ps](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3x/parity_scatter.png) | ![rc](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi3x/recon_depth_comparison.png) |
| [mapanything](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/charts/mapanything/mapanything_report.md) | ![lat](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/mapanything/e2e_latency_bar.png) | ![hm](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/mapanything/pose_error_heatmap.png) | ![qp](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/mapanything/quant_pareto_3d.png) | ![ps](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/mapanything/parity_scatter.png) | ![rc](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/mapanything/recon_depth_comparison.png) |
| [dust3r](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/charts/dust3r/dust3r_report.md) | ![lat](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/dust3r/e2e_latency_bar.png) | ![hm](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/dust3r/pose_error_heatmap.png) | ![qp](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/dust3r/quant_pareto_3d.png) | ![ps](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/dust3r/parity_scatter.png) | ![rc](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/dust3r/recon_depth_comparison.png) |
| [pi4](https://github.com/Asher-1/map-anything-ggml/blob/main/cpp_ggml/benchmarks/charts/pi4/pi4_report.md) | ![lat](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi4/e2e_latency_bar.png) | ![hm](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi4/pose_error_heatmap.png) | ![qp](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi4/quant_pareto_3d.png) | ![ps](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi4/parity_scatter.png) | ![rc](https://github.com/Asher-1/map-anything-ggml/raw/main/cpp_ggml/benchmarks/charts/pi4/recon_depth_comparison.png) |

Each linked report contains: the gate matrix table, the official-protocol
two-sided metric table, the courtyard reconstruction figures
(`recon_{depth,pointcloud,metrics}_comparison.png` + `recon_comparison.md`)
and reproduction commands.

## Directory layout

```
results/<model>/   raw artifacts: gate logs, official-protocol benches,
                   latency JSONs (CPU/CUDA/Vulkan), torch baselines, recon tables
                   (results/pi4/lev*/ = one archive per optimization lever)
charts/<model>/    rendered figures + <model>_report.md + gate_summary.json
charts/fleet/      cross-model charts + fleet_summary.{md,json}
results/gate_matrix.md           the full (model x quant x backend) gate matrix
results/eval_eth3d_matrix.md    vggt-omega 512 / 416-reproduce / 256-text x tier matrix (13 sets)
RESULTS.md         historical optimization records (vggt-omega journey)
bench_latency.py   steady-state latency of one gguf tier (all backends)
aggregate_fleet_quant.py, scripts/plot_fleet_comparison.py   fleet tables/charts
refresh_latency_charts.sh        re-measure + redraw everything (exclusive GPU!)
```

## Benchmark data (official protocol source)

All seven models are evaluated on the **MapAnything Benchmarking Dataset**
(`facebook/map-anything-benchmarking` on HuggingFace, WAI format): the ETH3D
13 test scenes expanded to the official 130 sets via `ResizedDataset` (seed
777, 10 random walks per scene, 2 views, covisibility >= 0.025).

Local cache — every committed result in this repo was produced from it. The
repo keeps only the archives and the metadata (`data/map-anything-benchmarking/`,
gitignored); the extracted scenes live outside the repo:

```
<repo>/data/map-anything-benchmarking/
├── eth3d/*.zip                                  # 13 scene archives, 9.2 GB
└── metadata/test/eth3d_scene_list_test.npy

<extract-root>/map_anything_test_data/<scene>/     # 13 extracted scenes
├── courtyard, delivery_area, electro, facade, kicker, meadow, office,
│   pipes, playground, relief, relief_2, terrace, terrains
└── <scene>/{images,depth,covisibility,scene_meta.json}
```

The bench scripts take `--data-root <extract-root>/map_anything_test_data`
and `--metadata-dir <repo>/data/map-anything-benchmarking/metadata`.

Re-download from scratch if ever needed:

```bash
# from the repo root (--output_dir defaults to <repo>/data/map-anything-benchmarking)
python3 data_processing/download_and_extract_benchmarking_data.py \
    --download --extract --delete-zips
```

Regenerate everything for one model:

```bash
# accuracy (torch f32 vs cpp, official protocol) — python env with CUDA torch
python3 scripts/bench_official_eth3d.py --arch <arch> \
    --data-root <...>/map_anything_test_data --metadata-dir <...>/metadata \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/<model>-<tier>.gguf \
    --resolution <W>x336 --out benchmarks/results/<model>/bench_official_eth3d_<tier>.md
# charts (latency bars + gate heatmap + pareto + parity scatter)
python3 scripts/plot_charts_model.py --arch <arch> \
  --gate-log <gate.log> --torch-prefix <torch-dump> --cpp-prefix <cpp-dump>
# courtyard reconstruction comparison (omega and vggt-1b: compare_reconstruction.py
# / compare_reconstruction_vggt.py with the same arguments)
python3 scripts/compare_reconstruction_pi3x.py \
  --arch <arch> --data-root <extract-root>/map_anything_test_data \
  --metadata-dir ../data/map-anything-benchmarking/metadata
python3 scripts/plot_fleet_comparison.py        # fleet tables + the three fleet charts
python3 scripts/rerun_eval_matrix.sh            # omega 13-set matrix (3 variants x 4 tiers)
python3 scripts/build_matrix_md.py              # -> results/eval_eth3d_matrix.md
```
