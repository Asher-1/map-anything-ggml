# Changelog

All notable changes to MapAnything will be documented in this file.

## [Unreleased] — cpp_ggml pi4 phase 2 (2026-11-22)

### Added
- pi4 tracking heads fully ported to C++/ggml: MotionDecoder (8 steps + modulation), Tracker (4-step correlation + convex upsample), MotionMask (16-block Hiera + FPN), host lift_tracks; `--tracking` CLI flag writes `.tracks/.visibility/.track_conf/.dynamic_mask/.tracks_3d/.motion`
- All 1559 official pi4 tensors now converted AND consumed (699 geometry + 860 tracking, ~135M params)
- Tracking gate matrix 9/9 PASS (f32/f16/q8_0 x CPU/CUDA/Vulkan; thresholds = measured bf16-reference floors, flat across quants — see `cmp_gate_matrix.py` pi4 comment)
- `run_mapggml.sh infer --models pi4 --tracking` launcher entry; `pi4-viewer` auto-consumes the tracking bins (official viewer tracks + motion-mask layers verified in-browser)
- Two-sided tracking latency: `bench_latency.py --tracking` / `bench_torch_pi3x.py --arch pi4 --tracking`

### Fixed
- CPU quant-tier gate FAILs closed at the root (2026-11-28, fleet gate 57/57 PASS with the thresholds untouched): ggml-cpu's quantized matmul also quantizes the activations (Q8_0 blocks for q8_0 weights, Q8_K blocks with one fp16 scale for the K-quants) while CUDA/Vulkan dequantize the weights — the 2026-11-27 run had three CPU-only FAILs (omega q8_0 depth 0.01707 > 0.015, pi3 q5_K / pi3x q6_K local_points 0.07286 / 0.08182 > 0.06) with the same tiers passing on the GPUs. The builder-level `cpu_dequant_prefixes()` hook makes `stage_weights()` dequantize the encoder's quantized weights to F32 on the CPU backend only (`bb.` / `enc.` / `enc.blocks`); cost +1.12 GiB RAM (302M encoder params; mapanything +2.53 GiB, pi4 +0.84 GiB) on q8_0/K GGUFs only; `MAPGGML_CPU_NATIVE_QUANT=1` restores the old path (not gated). After the fix: omega q8_0 CPU 0.00544, pi3 q5_K 0.05739, pi3x q6_K 0.01886, pi4 q8_0 CPU 0.00750 / 0.00665 / 0.00501 — `cpp_ggml/benchmarks/results/gate_matrix.md` (2026-11-28 section), AGENTS.md pitfall #45
- MotionMask porting bugs: C++ negative modulo in window padding (`(win - H % win) % win`), FPN top-down merge condition (index 2 only), upscaling skip-add order (before norm/activation) — dynamic_mask cos 0.99996 vs official
- pi4 CUDA q8_0 metric-scale drift (21% -> 1.55%): CUDA dequant staging avoids MMQ online activation quantization noise
- vggt-1b f16 official table: its 2026-11-27 phase-6 re-run had failed silently (`ModuleNotFoundError: No module named 'vggt'` — the script's default `--vggt-src` pointed at a `/tmp` checkout wiped on 11-05 — while the wrapper printed `exit=0`), leaving the 09-20 table in place; the default now points at `third_party/vggt-src`, the step was re-run and its dependents (fleet charts, recon) re-drawn. That 09-20 table was measured at 512x336 (the script default of that date) while the fleet protocol is 518x336 — torch and cpp move together, not an accuracy regression. Lesson (`benchmarks/RESULTS.md` §9.1): grep the phase log for `Traceback` before trusting a table

### Changed
- pi4 CUDA geometry latency 2416.7 -> 641.3 ms (3.77x): im2col submconv (82 -> 4 nodes/conv), fixed-capacity static refiner graph, direct-address slot tables, CUDA-only f16 gather + tensor-core GEMM; geometry outputs bit-exact on CPU/Vulkan, gate 9/9 on both frame sets
- Remaining speed inversion honestly recorded: geometry 0.29x / with-tracking 0.49x vs official torch (refiner gather-bandwidth-bound; closing it needs a fused sparse-conv CUDA kernel) — see `cpp_ggml/benchmarks/charts/pi4/pi4_report.md`
- The speed inversion above is superseded (lev15–lev20, 2026-11-26/27): same-scene interleaved against official torch fp32 (187–189 ms, teaser 512x512 S=2 geometry, desktop load) CUDA 183 ms (1.02x) and Vulkan 171 ms (1.09x faster than official) — `cpp_ggml/benchmarks/results/pi4/lev14_gap1_plan/README.md` §5
- lev21/lev22 (2026-11-27, outputs bit-exact; gate 9/9 + `--f16-act` tier 6/6 + fleet Vulkan 21/21): refiner epilogue folded into graph B writing the `local_points`/`conf` layout directly; load-time staged F16 for the island weights; ggml patches 0021 (Vulkan refiner sync-point merge) and 0022 (cuBLAS direct F16 output) — CUDA 165.6 -> 150.7 ms (-9.0%, same-binary interleaved A/B under desktop load); staged F16 is CUDA-only (on Vulkan it fires only under `--f16-act`, where it saves 0.6% for +81 ms load — turned off 11-27, re-gate 9/9 + 6/6 + fleet Vulkan 21/21); lev23: the refiner's sentinel-padded gather source is a cpy into a persistent buffer instead of cast + concat (CUDA only, bit-exact, stage3 -4.1% / e2e -1.9%, re-gate 9/9 + 6/6) — `cpp_ggml/benchmarks/results/pi4/lev21_fastpath/README.md`
- ggml patch stack consolidated (2026-11-27) from 21 per-lever patches into two — `0001-ggml-generic-kernels` (kernels every model may execute) and `0002-ggml-pi4-refiner-and-submconv` (pi4-only) — by a line-level attribution splitter, not a hand merge: pristine + 0001 + 0002 is byte-identical to the worktree the 21-patch stack produced, `-R` returns to pristine, `scripts/verify_ggml_patch_stack.sh` PASS; the 21 old patches are archived verbatim under `cpp_ggml/third_party/ggml-patches/archive-2026-11-27_per-lever/` (old-number -> new-patch map in `ggml-patches/README.md`)
- lev24 (2026-11-27, outputs bit-identical, gate 9/9 + `--f16-act` 6/6): the pi4 refiner's pool layers collapse 8x `get_rows` + 7x `add` into one fused CUDA kernel (same left-to-right F32 accumulation order; graph B 360 -> 280 nodes) and the tensor-core submconv adds its bias in its epilogue — same-binary interleaved A/B (desktop load) CUDA f16 stage3 68.6 -> 63.3 ms, e2e 162.0 -> 156.3 ms (-3.5 ~ -4.7%); the bias fold is wall-clock neutral and kept for the fewer nodes. Shipped as the third ggml patch, `0003-ggml-pi4-refiner-pool-and-tc-bias.patch` (CUDA-only; Vulkan binary md5 unchanged) — `cpp_ggml/benchmarks/results/pi4/lev24_pool_fuse/README.md`
- Fleet re-measurement (2026-11-27): all six other models re-run under the official ETH3D protocol (both sides) and the gate x backend matrix after the Vulkan NORM / GET_ROWS / refiner shared-kernel changes; charts, `models/MODEL_CARDS.md` (now seven models, pi4 included) and the fleet comparison regenerated — `cpp_ggml/benchmarks/results/gate_matrix.md`, `cpp_ggml/models/MODEL_CARDS.md`
- Fleet re-measurement, continued (2026-11-27): omega 13-set eval matrix re-run on the current binary (12 tables + torch vs cpp; continuous columns within 3.15% of the 09-30 run) and assembled by the new `cpp_ggml/scripts/build_matrix_md.py` — `cpp_ggml/benchmarks/results/eval_eth3d_matrix.md`
- Latency attribution A/B (2026-11-27): two builds of the same lineage (d76732e of 10-06 vs the current one) ran alternating on the same frames — the CUDA f16 tier is what moved (+14% dust3r .. +40-47% omega/pi3: the 10-17 change that stages F16 weights as F32, so q8_0 is now the fastest tier everywhere; q8_0 / K tiers: first round within +-5%, the second round's +5-8% hits all tiers of every model alike — load drift; the exception is vggt-1b, end of this bullet), and Vulkan stays inside the old binary's own 5-13% round-to-round spread for omega/pi3 (-1..-10%, the Vulkan levers lev12-17) while pi3x/dust3r/mapanything/vggt-1b moved +2-13% without a consistent sign. vggt-1b q8_0/q5_K are the exception: a real +5-8% on CUDA in both orders that was not pinned to a single lever — `cpp_ggml/benchmarks/results/latency_ab_2026-11-27.md`
- The six fleet reports `charts/<model>/*_report.md` are generated from the raw artifacts by the new `cpp_ggml/scripts/gen_model_reports.py` (re-run after re-measuring); `results/pi3x/speed_pi3x.md` and `results/dust3r/speed_dust3r.md` (09-22/23 notes with q5_K columns) deleted; `charts/pi4/pi4_report.md` §1/§2.2/§3/§4 brought to the 11-27 tables with a new §5.0 (current geometry + tracking latency, lev15-lev24 index), its §5-§5.20 kept as the phase-2 history
- Stale fleet numbers corrected wherever they were copied (root `README.md`, `cpp_ggml/README.md`, `benchmarks/README.md`, `benchmarks/RESULTS.md` §9, `benchmarks/results/FLEET_QUANT_CONFIRMATION.md`, `AGENTS.md` §8, `models/MODEL_CARDS.md`): vggt-1b now on its 518x336 table, and mapanything q6_K is no longer the best depth tier (f16 is, 0.046931 vs 0.04706) — that K tier was retired on 2026-11-28 (see below)
- Quant tiers trimmed (2026-11-28): mapanything q6_K (best on no headline metric of the 2026-11-27 130-set table) and vggt-1b q5_K (best pointmaps/ATE by 0.02%/6% over f16, worst on depth / AUC@5 / rotation) retired — local and on HuggingFace `Asher-1/map_anything_vggt`, where the eight f32 GGUFs of the six older models were deleted too (41 -> 27 files; f16 weights are staged as F32 at load since 10-17, pi4's f32 followed later the same day, 27 -> 26). Shipped tiers after that step: f16/q8_0 + q6_K for omega/pi3x/dust3r, q5_K for pi3, no K tier for pi4/mapanything/vggt-1b. The measured tables of the retired tiers stay in `results/` as the evidence — `cpp_ggml/benchmarks/results/FLEET_QUANT_CONFIRMATION.md`
- pi4 f32 GGUF retired (2026-11-28, later the same day; 27 -> 26 files, no model ships f32 any more): the official forward runs under bf16 autocast and the f16 tier's weight rounding is below that reference noise, so the file was a dev probe — regenerated on demand with `convert_pi4_to_gguf.py --outtype f32`
- mapanything q5_K shipped (2026-11-28): the K tier of mapanything after q6_K's retirement — a size tier (0.90 GB = 68% of q8_0, 31% of f16). Gate 3/3 in a separate run appended to `cpp_ggml/benchmarks/results/mapanything/gate_matrix_log_2026-11-28.txt` (CPU pose_raw 0.00746 / depth 0.05029 / pts3d 0.04564, thresholds 0.06 / 0.06 / 0.12); 130-set bench `bench_official_eth3d_mapanything_q5_K.md` (depth 0.047707 vs f16 0.046931 / q8_0 0.047178, AUC@5 55.69 vs 57.85 — weakest shipped tier on 5 of the 6 headline metrics); recon comparison with a q5_K column. Local + HuggingFace `Asher-1/map_anything_vggt` (26 -> 27 files = 25 GGUFs). mapanything's three latency rows were re-measured for it on 2026-11-28 in a heavier shared-load session (f16 control CUDA 206.8 vs 184.0 ms = +12%, Vulkan +23%, CPU +4%): CUDA q8_0 130.1 ms = 1.91x, q5_K 133.7 ms = 1.85x, f16 1.20x; Vulkan q8_0 1.30x; CPU q8_0 1.11x — the earlier 2.12x / 1.60x / 1.17x figures are replaced by these everywhere in the docs; read them within the model
- `refresh_latency_charts.sh`, `e2e_gate_matrix.sh`, `run_mapggml.sh --quants`, `gen_model_reports.py`, `plot_charts_model.py`, `plot_fleet_comparison.py` and `compare_reconstruction_pi3x.py` switched mapanything to the shipped tier list f16/q8_0/q5_K
- pi4 K tiers measured, none shipped (2026-11-28): q6_K re-converted and re-gated, q5_K converted and measured for the first time — gate 0/3 each on the kart frames (q8_0 control 3/3, digit-identical), both the worst tiers on the 130-set table (q5_K vs f16: pointmaps +9.9%, depth +8.1%, ATE +10.3%, AUC@5 -6.46 points, rotation +14.0%), worse than q6_K on all five geometry / pose metrics, and neither file more than 5% smaller than q8_0 (`cpp_ggml/benchmarks/results/pi4/bench_official_eth3d_pi4_q5_K.md`, `gate_matrix_pi4_k_tiers_2026-11-28.log`). q4_K stays removed (2026-09-18, `cpp_ggml/benchmarks/RESULTS.md` §6)
- Chart audit (2026-11-28): the pi4 heatmap / quant pareto / latency bar were redrawn without the retired f32 row they still carried; all seven per-model chart sets and `charts/fleet/*` regenerated, the `fleet_summary.md` notes restructured (`plot_fleet_comparison.py`)
- Fleet comparison written up: the three fleet charts are now embedded with a reading guide
  and rank tables (accuracy / speed / size, every number from `fleet_summary.json`) in
  `cpp_ggml/models/MODEL_CARDS.md` §1.2-1.3, the root README, `cpp_ggml/README.md`,
  `benchmarks/README.md` and `benchmarks/RESULTS.md` §11; chart fixes (x-label overflow,
  colliding bar labels / AUC@5 labels, metric-scale panel title); the K-tier marker
  became a ring drawn over the f16 dot so pi4 (q8_0 = f16 latency) no longer
  looks like a single-point model.
- Merged `origin/main` (capi `BackendOptions` f32-accuracy profiles replacing the global env-writer
  functions, `RuntimeOptions::cameras_only`, the shared-weights `VGGTRuntime` constructor, legacy-quant
  dequant under `f32_accuracy`). `vggt_graph.cpp` auto-merged; `RuntimeOptions` kept both sides'
  fields. `cli.cpp` now builds `BackendOptions` explicitly with both accuracy profiles tied to
  `--f32-accuracy`, so the default binary keeps the TF32 / Vulkan fp16 paths every published latency
  table and gate threshold was measured on. Verified on the merged binary: lev24 md5 protocol
  identical on CUDA/Vulkan/CPU f16 + CUDA/Vulkan q8_0, pi4 q8_0 and omega f16/q8_0 gate cells
  metric-identical to the 2026-11-28 archives, full-fleet gate re-run (see the section below).
- CPU latency re-measured (2026-11-28) on the dequant-staged binary under shared desktop load (`models/MODEL_CARDS.md` §1.1); the first omega q8_0/q6_K rows of that session (10.1 s / 21.2 s, iteration times rising monotonically inside one process) were discarded as load drift after an interleaved staged-vs-native A/B reproduced 7.0-7.5 s for both arms and a re-run at lower load was written back

## [1.1.0] - 2026-01-18

### Added

**Modular Architecture**
- Model factory interface (`model_factory`, `init_model_from_config`) for running different 3D reconstruction models through a unified API
- Support for external models: VGGT, DUSt3R, MASt3R, MUSt3R, Pi3-X, Pow3R, MoGe, AnyCalib, Depth Anything 3
- Unified output format across all model wrappers (`pts3d`, `pts3d_cam`, `ray_directions`, `cam_trans`, `cam_quats`, `conf`, etc.)
- Optional dependencies installation for external models via pip extras

**New Model Capabilities**
- DINO initialization support for Multi-View Transformer
- Relative Pose Loss + Absolute Pose Loss training objectives
- Memory efficient inference mode (`memory_efficient_inference=True`) enabling up to 2000 views on 140GB

**New Checkpoints**
- MapAnything V1.1 checkpoints on Hugging Face Hub
- V1 checkpoints preserved as `facebook/map-anything-v1` and `facebook/map-anything-apache-v1`

**Profiling**
- GPU memory usage and inference speed profiling script
- Comparison profiling against external models
- Visualization outputs (memory and speed plots)

**Datasets**
- AerialMegaDepth dataset integration to WAI format
- ScanNet++V2 rendering and config updates for WAI

**Demos and Tools**
- Demo script for running MapAnything on COLMAP outputs (`demo_inference_on_colmap_outputs.py`)
- Confidence slider in Gradio demo
- Pure local weight implementation

**Documentation**
- Copyright headers added to source files

### Fixed
- Inference with depth map as input (Issue #17)
- COLMAP demo handling of partial pose information
- Various misspellings across codebase

### Changed
- TA-WB download source migrated to Hugging Face Hub
- Removed MPSD downloader script (users must accept TOS on dataset website)
- Updated finetuning results documentation
- Cleaned up `hf_helpers.py`
- Updated installation instructions

## [1.0.0] - 2025-09-15

### Added
- Initial public release of MapAnything: Universal Feed-Forward Metric 3D Reconstruction
- Complete codebase for inference, data processing, benchmarking, training, and ablations
- Two pre-trained model variants on Hugging Face Hub:
  - `facebook/map-anything` (CC-BY-NC 4.0 License) - Research & Academic Use
  - `facebook/map-anything-apache` (Apache 2.0 License) - Commercial Use
- Image-only inference support for metric 3D reconstruction from images
- Multi-modal inference support with flexible combinations of:
  - Images + Camera intrinsics
  - Images + Depth maps
  - Images + Camera poses
  - Any combination of the above inputs
- Interactive demos:
  - Online Hugging Face demo
  - Local Gradio demo with GUI interface
  - Rerun demo for interactive 3D visualization
- COLMAP & GSplat integration:
  - Direct export to COLMAP format
  - Bundle adjustment support
  - Gaussian Splatting compatibility
- Comprehensive data processing pipeline for 13 training datasets
- Complete training framework with:
  - Memory optimization support
  - All main model and ablation training scripts
  - Fine-tuning support for other geometry estimation models
- Benchmarking suite with:
  - Dense Up-to-N-View Reconstruction Benchmark
  - Single-View Image Calibration Benchmark
  - RobustMVD Benchmark
- Building blocks for the community:
  - UniCeption library for modular network components
  - WorldAI (WAI) unified data format for 3D/4D/Spatial AI
- Apache 2.0 licensed codebase for open-source development
- Complete documentation with installation instructions, API reference, and examples
