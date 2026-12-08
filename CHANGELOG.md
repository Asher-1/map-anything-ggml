# Changelog

All notable changes to MapAnything will be documented in this file.

## [Unreleased] — cpp_ggml CUDA staging granularity: pi4 scale floor + moge2 F16 im2col + replicate pad + F16 GEMM accumulator + im2col tiling + conv_transpose GEMM (2026-12-08)

### Added
- **ggml patch `0007-ggml-generic-convt-gemm.patch`** — the `k==s==2`
  conv_transpose runs as four cuBLAS GEMMs plus a phase scatter instead of the
  per-output-pixel `c_in` dot product. `oh = 2*ih+kh, ow = 2*iw+kw`, phase
  `p = kh*2+kw` turns `O_p[co, pix] = sum_ci Wp[p][co, ci] * X[ci, pix]` into a
  plain GEMM; `X` is already `[Cin, NP]` row-major in ggml order, only `W` needs
  a one-off repack (its ne layout interleaves the phase into the fastest axis).
  6.9x / 6.8x / 5.8x on the three moge2 shapes (3.4 -> 31.5 TFLOPS), **q8_0
  32.76 -> 29.37 ms, f16 37.71 -> 33.51 ms** end to end. The rewrite lives inside
  the op with pool buffers precisely because a 6-D interleave cannot be
  expressed with ggml's 4-D views. `MAPGGML_NO_CONVT_GEMM` is the A/B control.
- **ggml patch `0006-ggml-generic-im2col-adjacent-iow.patch`** — the CUDA im2col
  kernel gives one block 4 adjacent `iow` instead of 1, so with `s0==1` the 9x
  window taps land on consecutive elements of the same src cache line. Upstream
  gathers 576 elements over 64 channel planes 1.41 MB apart, so every tap misses
  to L1 and the kernel runs at 273 GB/s on a ~1000 GB/s part — the 34.7% im2col
  share was **not** bandwidth bound. Microbench 2.4-2.9x; **f16 43.3 -> 35.3 ms
  (-18.5%), q8_0 40.8 -> 32.9 ms (-19.6%)**. **Bit-exact** (all four moge2
  outputs hash identically with and without it); `MAPGGML_NO_IM2COL_TP4` is the
  A/B control. The four `(src, dst)` type pairs are declared in `im2col.cuh` so
  the template dispatch inside `im2col_cuda()` stays clear of 0001's hunks.
- `scripts/bench_torch_moge2.py` — the official torch reference arm of the
  same-session three-way speed comparison (fp32 weights, `num_tokens =
  (H//14)*(W//14)`, `apply_mask=False`, `use_fp16=False`, matching
  `spy_torch_moge2.py`). The `infer()` defaults would resolve `resolution_level=9`
  to `num_tokens=3600` and resize the image, which is a different model run.
- **ggml patch `0005-ggml-generic-f16-gemm-fp32-accum.patch`** — F16 x F16 GEMMs
  accumulate in **FP32** (`CUBLAS_COMPUTE_32F`) instead of upstream's FP16
  (`CUBLAS_COMPUTE_16F`), **opt-in** through `MAPGGML_F16_GEMM_ACC32` (default =
  upstream, because the change is not universally better — see Changed). Upstream
  only reaches FP32 compute (and F32 *operands*, losing the F16 bandwidth win)
  through `prefer_f32_output`, which fires on Volta / RDNA4 / CDNA and therefore
  never on SM 8.9. A uniform `get_compute_type()` accessor is added to the
  F32/BF16 traits as well: a dependent `traits::compute_type()` cannot be parsed
  while one specialisation exposes it as a variable. `verify_ggml_patch_stack.sh`
  replays 0001-0005 from HEAD byte-identically (`RESULT: PASS`).
- Two new hooks in `VGGTRuntime`, both defaulting to no-op / empty so no arch
  that does not override them changes behaviour: `f16_native_prefixes()` (which
  GGUF-F16 tensors stay F16 on CUDA instead of being widened to F32) and
  `configure_backend_env()` (backend knobs a model must set before the first
  kernel runs). A/B knobs `MAPGGML_NO_F16NATIVE`, `MAPGGML_F16NATIVE_PREFIXES`
  (attribution probe) and `MAPGGML_NO_F16ACC32`.
- `MoGe2Impl::f16_native_prefixes()` (`bb.` / `shead.`, 147 tensors) and
  `MoGe2Impl::configure_backend_env()` (sets `MAPGGML_F16_GEMM_ACC32`).
- **ggml patch `0004-ggml-generic-pad-replicate.patch`** — a third `GGML_OP_PAD`
  mode (`op_params[8] == 2`, edge clamp) exposed as `ggml_pad_ext_replicate()`.
  No new op enum and no new file: `ggml_pad_ext()` already carries a mode in
  `op_params[8]` (0 = zero, 1 = circular), so replicate is one more branch in
  `pad_f32`. CUDA-only by design — the CPU op is a zero/circular template pair
  and the Vulkan shader reads `op_params[8]` as a circular flag, so the builder
  keeps the concat chain there and CPU/Vulkan stay byte-for-byte unchanged.
  `verify_ggml_patch_stack.sh` replays 0001-0004 from HEAD byte-identically
  (`RESULT: PASS`).
- Two new **prefix hooks** in `VGGTRuntime::stage_weights()`, both defaulting to
  EMPTY so no arch that does not override them changes behaviour:
  `cuda_dequant_prefixes()` (which quantized tensors are staged F32 on CUDA,
  finer-grained than the all-or-nothing `dequant_quant_on_cuda()`) and
  `f16_weight_prefixes()` (which F32 weights are stored F16 on CUDA, to reach
  the F16 im2col path). A/B knobs `MAPGGML_CUDA_DEQUANT_PREFIXES`
  (comma-separated prefixes, `none` = native int8) and `MAPGGML_NO_F16CONV`
  (set-but-empty also disables, so an "on" run must UNSET it).
- `Pi4Impl::cuda_dequant_prefixes()` — the eight prefixes that are NOT the
  scale head (359 of 366 quantized tensors).
- `MoGe2Impl::f16_weight_prefixes()` (`neck.` / `phead.` / `mhead.`) plus
  `conv_2d_p16_moge` / `conv1x1_moge` / `conv3x3_rep_moge`, the F16 im2col
  conv path (biases and the resamplers' conv_transpose weights stay F32 —
  `ggml_add` does not type-check and `ggml_conv_transpose_2d` is F32-only).

### Changed
- **pi4 q8_0 CUDA metric scale 0.00682 -> 0.00468**, i.e. it now matches the CPU
  cell (0.00501) at the same latency. Per-prefix attribution on the gate frames
  showed **326 of the 366 quantized tensors are numerically INERT** — every
  weight consumed through `w16()`/`w16s()` is `f16(dequant(q8_0))` whether it is
  staged F32 (retyped at load) or left quantized (in-graph dequant+cast), so
  staging them only moves the cast from per-inference graph nodes to load time
  (245 island weights / 1 MB -> 371 / 529 MB). Only `ref.network` (geometry),
  `gdec.` (scale 0.00497 -> 0.00468) and `shead.` (0.00497 -> **0.00765**) are
  active, and the scale is fully determined by `{gdec., shead.}`. **The floor is
  the q8_0 WEIGHT error, not the arithmetic**: `--f32-accuracy` (every Q8_0
  weight dequantized per call, TF32 off) is the WORST variant on these frames
  (0.00894) while the f32 weight tier reaches 0.00041. Gate 63/63 PASS, official
  130-set bench `metric_scale_abs_rel` 0.208470 -> 0.208358 with every other row
  identical to the 6th decimal. Same-session speed: torch fp32 179.3 ms vs cpp
  q8_0 152.57 ms (**1.18x**), and the staging itself is worth 11.4 ms (7.5%) over
  native int8 at +1.07 GB VRAM. This supersedes the old hook comment that blamed
  MMQ's q8_1 activation noise.
- **moge2 CUDA is now faster than the official torch `infer()`.** `nsys` showed
  `im2col_kernel<float,float>` at 31.3% of the kernel time (15.55 ms of 49.7 ms);
  an F16 im2col dst halves its write traffic and drops the f16->f32->f16 round
  trip. Same-binary interleaved A/B (`MAPGGML_NO_F16CONV`): q8_0 48.42 -> **43.65
  ms (-9.9%)**, f16 56.62 -> **51.87 ms (-8.4%)**; against torch fp32 45.2 ms in
  the SAME session that is **1.04x faster** on q8_0, where the 12-07 build was
  1.27x slower. Gate 6/6 PASS (f16 CUDA depth 0.00051 -> 0.00170, gate 0.0032;
  q8_0 CUDA depth 0.01977 -> 0.02040, gate 0.03; CPU/Vulkan bit-for-bit unchanged,
  the `scale` column does not move at all because the scale head is a CLS-token
  MLP, not a conv). The first attempt measured nothing because the exclusion
  rule `name.find(".resamplers.")` also caught the resamplers' `.1.weight` — an
  ordinary 3x3 conv and the LARGEST im2col in the graph (592x592), i.e. 17 F32
  im2cols worth 10.4 ms; narrowing it to `.resamplers.` + `.0.weight` took the
  staged set from 41 to 62 weights.
- **moge2's REPLICATE pad was 144 of the graph's 146 concat nodes.** Re-profiling
  the build above put `concat_cont` at 4.83 ms (10.0%) and `cpy_scalar` at
  1.78 ms; `--dot` on the graph shows the shapes are all pad intermediates
  (`[594,594,64]`, `[594,593,64]`, `[593,592,64]`, ... — only `[37,37,1026]` and
  `[1024,1370]` are real concats), i.e. `pad_replicate_moge` built each ring out
  of four FULL-TENSOR concats plus four edge conts. One ring at level 4 is
  594x594x64 = 90 MB, so the chain moved ~720 MB where one kernel moves 180 MB.
  With patch 0004 the ring is a single `ggml_pad_ext_replicate` kernel:
  `concat_cont` disappears from the profile, `pad_f32` is 36 instances / 1.34
  ms, `cpy_scalar` drops 149 -> 77 instances. Same-binary interleaved A/B
  (`MAPGGML_NO_PADREP`): q8_0 43.66 -> **40.16 ms (-8.0%)**, f16 51.97 -> **48.45
  ms (-6.8%)**. **Bit-exact** — all four outputs hash identically, because the op
  is a pure gather — so the gate cells do not move at all. Cumulative on q8_0
  CUDA against torch's 45.2 ms: 58.1 ms (12-07, 1.27x slower) -> 43.65 (F16
  im2col, 1.04x) -> 40.16 (pad, 0.89x).
- **moge2's f16 tier now matches the official torch `infer()` too.** The gap was
  one line: `stage_weights()` widens every GGUF-F16 tensor to F32, so the f16
  tier's linears ran the **TF32** GEMM (17.88 ms = 31.7% of its kernel time,
  159 `cutlass s1688gemm` instances) instead of the F16 tensor-core path.
  Keeping the 147 F16 linears F16 **failed the gate** on its own (lp 0.00488, fx
  0.002731, scale 0.004778) — attribution by prefix isolated it to `bb.` (24
  blocks of 1024/4096-wide inner products) while `shead.` alone got *better*.
  The cause was **FP16 accumulation**, not operand precision: with patch 0005's
  FP32 accumulator the same F16 weights reach lp **0.00016** / depth 0.00012 /
  scale **0.000099**, i.e. **8x better than the widened baseline** (0.00130 /
  0.001209) *and* faster. Same-session three-way: torch fp32 45.70 ms vs cpp
  f16 **45.63 ms (0.998x)** and q8_0 **42.93 ms (0.939x)**; lever A/B f16 52.12
  -> 46.21 ms (**-11.3%**), weight buffer 1.27 -> 0.67 GB. Patch 0005 is opt-in
  because pi4's F16 island writes its dst F16 through 0001's `direct_out` path
  and gets **3.3x worse** on the metric scale (0.00468 -> 0.01538) under FP32
  accumulate — pi4's q8_0 CUDA cell stays bit-identical
  (md5 `80c96cfa6a` / `e1ad5e7d31`).

- **moge2 f16/q8_0 CUDA 45.63 / 42.93 ms -> 31.67 / 29.16 ms** — the two new
  generic CUDA patches (im2col adjacent-iow tiling, bit-exact; k==s conv_transpose
  as cuBLAS GEMMs) take both tiers from "at parity with upstream" to **1.42x /
  1.55x faster than the official torch `infer()`** (45.07 ms, five alternating
  rounds on a cold GPU, min of the per-process p50s; spread 31.67..31.73 /
  29.16..29.19 ms). The 12-07 build was 1.27x SLOWER (58.1 ms). CPU and Vulkan
  are untouched — both patches are CUDA-only. Gate **63/63 PASS**, moge2 6/6.
- **The one precision cost of the round is patch 0007.** 0006 is bit-exact
  (md5 identical); 0007 rounds the conv_transpose input to F16 before the GEMM,
  so moge2 f16 CUDA moves lp 0.00016 -> 0.00028, depth 0.00012 -> 0.00062 and
  fx 0.00027 -> 0.00079 (the fx cell is now at 79% of its 0.001 floor, was 26%).
  The recon f16 depth column moves +0.00006..+0.00035. Keeping `X` F32 through a
  TF32 GEMM would be WORSE, not better (10 vs 11 mantissa bits).

### Not shipped (measured, recorded)
- **cuBLAS writing the F32 dst directly out of an F16/FP32-accumulate GEMM**
  would drop the F16 `dst_temp` + `to_fp32_cuda` round trip
  (`convert_unary<__half,float>`, 1.74 ms over 197 instances) — but cuBLAS then
  picks `ampere_s1688gemm_fp16_..._tn`, a kernel **without** the `f2f` marker,
  i.e. it silently falls back to FP16 accumulation: lp 0.00016 -> 0.00144,
  scale 0.000099 -> 0.001529. `CUBLAS_COMPUTE_32F_PEDANTIC` recovers only part
  (lp 0.00061, fx 0.000826). The "free" 1.74 ms is an FP16-accumulate
  regression in disguise.
- **moge2 pad emitting F16** (so im2col would read half the bytes): costed, not
  attempted. `GGML_OP_PAD` is src-type-preserving, so an F32 conv input needs a
  cast kernel in front (90 MB read + 45 MB write at level 4) to save only 45 MB
  of im2col reads — the 3x3 window already amortises the read through cache and
  the write (9x the input, already F16) dominates. Net loss.
- moge2 encoder F32 staging on CUDA (`MAPGGML_CUDA_DEQUANT_PREFIXES=bb.`, the
  lever pi4 uses): scale error 7.7x better (0.014087 -> 0.001837, depth 0.02040
  -> 0.00467) but +22.8% latency (43.65 -> 53.62 ms, back to 1.19x slower than
  torch). Rejected because the task is speed parity with upstream; it stays
  available as an opt-in knob.

## [Unreleased] — cpp_ggml MoGe-2, the first monocular model (2026-12-07)

### Added
- **MoGe-2 (`Ruicheng/moge-2-vitl`) end-to-end in C++/ggml** — the repo's eighth
  architecture and its first MONOCULAR one (`general.architecture="moge2"`,
  S must be 1). DINOv2 ViT-L/14 encoder with taps + ConvStack neck and two
  heads (points / mask) + a CLS-token scale MLP, plus the host-side
  `recover_focal_shift` / `force_projection` post-processing that the official
  `infer()` performs. New **monocular output contract**: `.local_points.bin`
  (metric camera-frame pointmap), `.depth.bin`, `.mask.bin`,
  `.intrinsics.bin` (normalized 3x3, cx = cy = 0.5), `.scale.bin`;
  `meta.json` records `layout.pose = "none"`. `--out-size <H> <W>` reproduces
  the official "resize the head output to the ORIGINAL image size" behaviour.
- `scripts/convert_moge2_to_gguf.py` (QTYPES ctypes drift guard, `coerce()` in
  `main()`, qkv-split-aware `_LINEAR_PAT`, non-Linear tensors kept F32),
  `scripts/spy_torch_moge2.py`, `scripts/bench_moge_official.py`,
  `scripts/compare_reconstruction_moge.py` (now with `--native` for the
  official `round()` grid + non-square `--out-size` path), `scripts/gen_moge2_report.py`
  and `scripts/diag_moge2_fov.py` (the per-sample fov probe).
- `scripts/diag_moge2_teaser.py` + `scripts/diag_moge2_shead.py`: the two probes
  that attribute a `metric_scale` discrepancy to the CLS token rather than to the
  `shead.*` weights (see Changed below).
- `benchmarks/baselines/mapggml_cpp_moge2.py`: a drop-in replacement for
  `baselines/moge.py` under the official `moge/scripts/eval_baseline.py`
  harness; one `vggt-cli --serve` process per shape so the 1.3 GB weights and
  the built graph stay resident.
- `run_mapggml.sh` registry entry (`--models moge2`, infer forces `s=1`);
  `plot_charts_model.py --arch moge2`; `make_predictions_npz.py` monocular
  branch; `e2e_gate_matrix.sh` per-arch `VIEWS` (moge2 forces S=1 and derives
  the frame file from view 0 of the S=2 matrix frames); `cmp_gate_matrix.py`
  moge2 branch with per-quant thresholds calibrated to its own noise floor.
- Gate matrix **63/63 PASS** with moge2's six cells added
  (`benchmarks/results/gate_matrix_fleet_2026-12-07.log`); zero new ggml
  patches — `scripts/verify_ggml_patch_stack.sh` → RESULT: PASS, stack still
  0001/0002/0003.

### Fixed
- **`MoGe2Impl::lm_shift` solved nothing on ~9% of ETH3D images.** It took a
  finite-difference Hessian of the scalar cost with `h = 1e-6` and floored it
  with `std::max(..., 1e-12)`. The second difference of a cost of order 1 is
  `~H*1e-12` while the cost's own double rounding is `~1e-15`, so on some
  images the estimate landed `<= 0`; the floor then turned "no curvature
  information" into `step = -g/(1e-12*(1+lambda)) ~ 1e13`, every trial was
  rejected, `lambda` ran past 1e12 and the loop broke with `shift` still at 0 —
  cost ~1000x the optimum and `fov_x` off by 15-18 degrees. This was the whole
  `fov_x` tail of the official bench (17 of 191 rows above 1e-2, worst ETH3D
  deviation torch 2.074 vs cpp 1.399). Replaced by the ANALYTIC gradient and
  Gauss-Newton Hessian of the residual vector (`J^T J >= 0` by construction,
  so the state is unreachable). A faithful Python port reproduced both
  failures on torch's OWN point map — ruling out the point map, the protocol
  and the K convention — and after the fix matches scipy on 23/23 ETH3D
  samples (`benchmarks/results/moge2/fov_diag.json`; affected samples were
  `pipes/DSC_0639` and `terrains/DSC_0658`, now +0.037 / +0.117 degrees).
- `make_predictions_npz.py` crashed for EVERY family: it parsed
  `meta.json`'s `layout.depth` as three integers, but `cli.cpp` writes the
  literal `"S,<oH>,<oW>"` (the leading `S` is a label for the view axis), so
  every invocation raised `ValueError: invalid literal for int() with base
  10: 'S'`. Regression-tested on all four families (vggt / pi3 / dust3r /
  moge2) plus the `--out-size` path.

### Changed
- `bench_moge_official.py` gained `--merge-only`, so one side can be re-run
  after a builder fix without burning GPU time re-running the unchanged side.
- **The official MoGe bench now covers BOTH quant tiers.** Previously only f16
  (the `--gguf` default) ran the 10-benchmark / 7500-image protocol, so q8_0 was
  covered by the gate matrix and the reconstruction cases only. The q8_0 row
  re-runs just the cpp side and merges against the unchanged `torch_full.json`:
  191 rows, median |delta| 1.4e-4, max |delta| 0.125 (vs f16's 6.7e-5 / 0.047),
  and **no non-`fov_x` row above 0.0067**. Every metric group degrades 1.3-2.7x
  from f16 to q8_0. The q8_0 run used a different CUDA-torch interpreter than
  the f16 one (2.10.0+cu128 vs 2.6.0+cu124); the resulting metric difference was
  measured on a shared subset at 2.8e-8, i.e. 5000x below the smallest delta.
- **`metric_scale` is documented as a q8_0 sensitivity, not a defect.** The
  official `infer()` computes `depth = (z_raw + shift) * metric_scale` and
  `metric_scale` never sees the recovered intrinsics, so a CLS-token error lands
  1:1 on every output pixel. On the OOD `assets/teaser.png` the q8_0 scale is off
  by 6.4%, which is 88% of that case's 0.073 depth med_rel (dividing each side's
  scale out drops it to 0.0087; removing a constant offset takes it to 0.00046).
  Fake-quantizing only the `shead.*` weights accounts for 3.0% of that error, so
  excluding them from the converter would buy nothing (they are 0.54% of the
  file) — 97% is q8_0 noise already in the CLS token. The CPU backend is 8x
  better because `MoGe2Impl` inherits the base `cpu_dequant_prefixes() = {"bb."}`,
  staging the q8_0 encoder as F32. No code change was made; opting into
  `dequant_quant_on_cuda()` (as pi4 does) is a tier trade-off, left open.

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
- Quant tiers trimmed (2026-11-28): mapanything q6_K (best on no headline metric of the 2026-11-27 130-set table) and vggt-1b q5_K (best pointmaps/ATE by 0.02%/6% over f16, worst on depth / AUC@5 / rotation) retired — local and on HuggingFace `Asher-1/multi_view_recon`, where the eight f32 GGUFs of the six older models were deleted too (41 -> 27 files; f16 weights are staged as F32 at load since 10-17, pi4's f32 followed later the same day, 27 -> 26). Shipped tiers after that step: f16/q8_0 + q6_K for omega/pi3x/dust3r, q5_K for pi3, no K tier for pi4/mapanything/vggt-1b. The measured tables of the retired tiers stay in `results/` as the evidence — `cpp_ggml/benchmarks/results/FLEET_QUANT_CONFIRMATION.md`
- pi4 f32 GGUF retired (2026-11-28, later the same day; 27 -> 26 files, no model ships f32 any more): the official forward runs under bf16 autocast and the f16 tier's weight rounding is below that reference noise, so the file was a dev probe — regenerated on demand with `convert_pi4_to_gguf.py --outtype f32`
- mapanything q5_K shipped (2026-11-28): the K tier of mapanything after q6_K's retirement — a size tier (0.90 GB = 68% of q8_0, 31% of f16). Gate 3/3 in a separate run appended to `cpp_ggml/benchmarks/results/mapanything/gate_matrix_log_2026-11-28.txt` (CPU pose_raw 0.00746 / depth 0.05029 / pts3d 0.04564, thresholds 0.06 / 0.06 / 0.12); 130-set bench `bench_official_eth3d_mapanything_q5_K.md` (depth 0.047707 vs f16 0.046931 / q8_0 0.047178, AUC@5 55.69 vs 57.85 — weakest shipped tier on 5 of the 6 headline metrics); recon comparison with a q5_K column. Local + HuggingFace `Asher-1/multi_view_recon` (26 -> 27 files = 25 GGUFs). mapanything's three latency rows were re-measured for it on 2026-11-28 in a heavier shared-load session (f16 control CUDA 206.8 vs 184.0 ms = +12%, Vulkan +23%, CPU +4%): CUDA q8_0 130.1 ms = 1.91x, q5_K 133.7 ms = 1.85x, f16 1.20x; Vulkan q8_0 1.30x; CPU q8_0 1.11x — the earlier 2.12x / 1.60x / 1.17x figures are replaced by these everywhere in the docs; read them within the model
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
