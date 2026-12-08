# Feature Parity Audit — cpp_ggml integrated models vs the official repos, end to end

> 2026-09-24. Model-by-model comparison of every inference-side feature
> module in the official source repos (third_party/*-src + the mapanything
> main repo) against the current C++ (src/) implementation. Every row cites
> file-level evidence from the official side.
> Status: ✅ aligned and numerically verified / ⚠️ semantically equivalent,
> different implementation path / ❌ not implemented (with reasoning and a
> follow-up home).

## 1. vggt-omega (facebook/vggt-omega)

| Official feature | Official location | C++ status |
|---|---|---|
| DINOv2 ViT-L backbone + patch_embed | `vggt_omega/models/layers/vision_transformer.py`, `patch_embed.py` | ✅ `DinoVisionTransformer` (bb.*) |
| Aggregator: frame blocks + inter-frame global/register alternation (incl. AAT qk-norm) | `aggregator.py` `_run_frame_block` / `_run_inter_frame_attention_block` | ✅ `aggregator()` (register_attn_block_idx parameterized) |
| CameraHead -> pose_enc(9) | `heads/camera_head.py` | ✅ (gate pose < 0.005) |
| DenseHead -> depth/depth_conf (pixel-shuffle) | `heads/dense_head.py` | ✅ |
| **TextAlignmentHead** (language-aligned embedding: camera/register tokens -> 4 SelfAttentionBlocks -> projector -> L2 norm) | `heads/text_alignment_head.py` | ✅ **implemented 2026-09-24**: `text_head()` (reuses `block()`, rope-free), CLI emits `.text_embedding.bin`; 256-text f16 gate **PASS** (pose 0.0002 / depth 0.0001 / **text cos = 1.000000**) |
| enable_alignment switch | `vggt_omega.py:37` | ✅ GGUF `vggt.enable_text_alignment` (written by the converter's `has_text_head`) |
| Arbitrary /16-resolution inference | demo | ✅ 512 weights @ 256 input first-verified, pose maxdiff 8.7e-5 (2026-09-24) |
| autocast / amp | model side | N/A (C++ backends have their own precision semantics, calibrated by the f16/f32 gates) |

Weight variants: 512 / 416-reproduce / 256-text are all converted, each in
f32 / f16 / q8_0 / q6_K (q5_K removed 2026-09-30, dominated by q6_K).

## 2. vggt-1b (facebook/vggt, third_party/vggt-src)

| Official feature | C++ status |
|---|---|
| DINOv2 backbone + alternating aggregator | ✅ (gate 12/12) |
| CameraHead / DepthHead / PointHead | ✅ (pt.* point head gate-verified) |
| **PointHead output to disk** (`.points.bin`/`.points_conf.bin`) | ✅ **fixed 2026-09-24**: VGGTImpl always captured world_points but the cli's vggt-family branch never wrote the files (the torch reference generator always did); after the fix the gate passes (points med_rel 0.00004 / conf 0.00000) |
| **TrackHead** (`vggt/heads/track_head.py` 104 lines + `track_modules/` 4 files ~26KB: DPT features + correlation pyramid (7 levels, radius 4) + 4-iteration trajectory refinement) | ❌ **not implemented**. The converter drops `track_head.*` explicitly (counted). Two parts are missing: (a) the C++ graph for BaseTrackerPredictor (the correlation pyramid is data-dependent, needs an im2col/warp scheme); (b) the CLI needs a **query-point input interface** (the official head accepts a grid or user-specified queries). **Follow-up: M6 candidate (~2-3 person-days)** |
| Multi-view S>2 | ✅ **numerically first-verified 2026-09-24**: vggt-1b S=4 gate PASS (pose/depth/depth_conf/points/points_conf med_rel <= 0.00006, point map included); omega S=4 pose max 0.0015 / depth med_rel 0.0006 PASS. Before that only S=2 gates and an omega throughput sweep existed |

## 3. pi3 (yyfz/Pi3) / pi3x

| Official feature | C++ status |
|---|---|
| backbone + per-layer cross-view decoder | ✅ |
| local_points / conf heads | ✅ |
| c2w pose (SVD orthogonalization) | ✅ |
| pi3x: metric scale head (`.scale.bin`) + ConvHead regression chain | ✅ (gate 12/12 + paper protocol pinned on 13 scenes <= 0.0021) |
| Multi-view | ✅ |

## 3a. pi4 (yyfz233/Pi4)

| Official feature | C++ status |
|---|---|
| custom ViT encoder (periodic 2D rotary pairs (i,i+32), blocks 11/17 dual-scale + 2048→1024 projection) | ✅ (encoder rel 0.54% vs bf16-autocast ref = the bf16 floor) |
| 16-step gated geometry decoder (TimeGates on attn/ff/output residual terms) | ✅ (gate semantics verified against official Block.forward; dec/readout 9-16% max = bf16 2048-sum accumulation) |
| CameraHead (SVD orthogonalization) / MetricHead (exp scale) | ✅ (host double-precision Jacobi SVD == torch fp32 svd; pose16 max 0.029 gate floor) |
| PointHead ConvPyramid (PixelShuffle c-major + ConfidenceHead) | ✅ (phead rel 5% vs bf16 ref) |
| DepthRefiner: FlexGEMM sparse 3D-conv UNet, 3 iterations | ✅ zero-ggml-patch: host hash-map active sets + neighbor/pool/up index tables + get_rows/mul_mat submconv; REFDIR isolated parity **1e-3** vs torch with identical inputs; dynamic graph-B rebuild on active-set change |
| viewer `pi4_scene_v1` via save_visualization | ✅ export script reuses the OFFICIAL code; scene.json structurally identical to example.py; served viewer verified in-browser (299.5k points, 0 console errors) |
| motion_decoder / tracker / motion_mask (tracking) | ✅ phase 2: converter 1559 tensors (mdec./trk./mmask. 712 tensors / 134.9M); MotionDecoder 8-step + modulation (f32 probe med 0.004 / cos 0.99999); Tracker graph (tracks cos 0.999998 / vis+conf 0.99999, official-formula replay bit-exact); MotionMask 16-block Hiera + FPN (f32 dynamic_mask cos 0.99996 after neg-mod pad / FPN-merge / skip-add-order fixes); lift_tracks host bilinear (tracks_3d cos 0.9984, NaN-mask agree 0.9995); CLI --tracking writes .tracks/.visibility/.track_conf/.dynamic_mask/.tracks_3d/.motion; gate matrix 6/6 shipped (f16/q8_0 x cpu/cuda/vulkan; the 2026-11-28 log reads 9/9 incl. the three f32 cells of the tier retired later that day; thresholds = worst bf16-ref floor x 1.4, flat across quants — see cmp_gate_matrix.py); geometry path bit-exact unchanged (tracking on/off 7/7) |
| Multi-view | ✅ (S=2 gated; decoder alternation is view-count agnostic) |

## 4. mapanything (facebook/map-anything)

| Official feature | Official evidence | C++ status |
|---|---|---|
| DINOv2 encoder + decoder + AAT | `mapanything/models/mapanything/model.py` | ✅ |
| Output heads depth/conf/pts3d/pose/ray_dirs/non_ambiguous_mask/metric scale | same file, `[raydirs(3)\|depth(1)\|conf(1)\|mask(1)]` head | ✅ all emitted (`.mask.bin` sigmoid / `.scale.bin` exp / rays unit-sphere normalized) |
| Geometric input injection (use_pose/use_depth/use_calibration) | `model.py` `_configure_geometric_input_config`: a **training-time random-injection config**; overall_prob=0 is images-only mode | N/A — the official inference path IS images-only; the posed/registration tasks are **evaluation-protocol layers** (GT pose used only for scale alignment), not network inputs |
| memory_efficient_inference / minibatch_size | `forward()` | ⚠️ semantically equivalent: the C++ single merged graph + chunked compute differs in memory behavior but outputs match (two-sided gate/bench parity) |
| Multi-resolution / aspect ratio | many-AR configs | ✅ (official 512x336 protocol bench, two-sided parity) |

## 5. dust3r (naver/dust3r)

| Official feature | Official evidence | C++ status |
|---|---|---|
| CroCo ViT-L/16 encoder + 12 cross-attn decoder pairs + dual DPT heads | `dust3r/model.py`, `croco/models/blocks.py`, `dust3r/heads/dpt_head.py` | ✅ Dust3rImpl (gate 12/12) |
| Pair-wise pointmaps (both heads in view1's frame) + conf = 1+exp | `dust3r/heads/postprocess.py` | ✅ |
| 2-view pose recovery | official num_views=2 protocol | ✅ closed-form rigid Procrustes (`assemble_dust3r` shared by both runtimes; 130-set bench two-sided parity < 0.1%) |
| **>2-view global alignment optimizer** | `dust3r/cloud_opt/global_align.py` (PairwiseRelation + pairwise-graph BA, 800+ lines) | ❌ intentionally not ported. Rationale: the pair-wise model's input semantics are exactly 2 views; for >2 views the official paradigm itself was superseded by VGGT/MapAnything (N-view aggregators); porting an out-of-network optimizer adds no network-alignment value. If ever needed, the bench Procrustes extends to pairwise closed-form + a pose-graph backend |
| MASt3R matching head | separate repo (naver/mast3r) | out of scope for this model (components already paved for M6+) |
| demo/Gradio/visualization | `demo_gradio.py`, `visual_util.py` | N/A (demo layer, not core inference) |

## 5a. moge2 (microsoft/MoGe, third_party/moge-src) — MoGe-2 vitl

First **monocular** family in the repo: a DINOv2 ViT-L/14 encoder with taps +
a pure-convolution ConvStack neck/heads and a **host-side** intrinsics
recovery. Output contract family #4 (`.local_points` / `.depth` / `.mask` /
`.intrinsics` / `.scale`, NO pose).

| Official feature | Official location | C++ status |
|---|---|---|
| DINOv2 ViT-L/14 encoder, `get_intermediate_layers(n=[5,11,17,23], norm=True)` | `moge/model/modules/dinov2_encoder.py`, `dinov2/models/vision_transformer.py` | ✅ `encoder_moge()` — taps at block indices 5/11/17/23, each through `bb.norm`, patch rows only (vitl14 has no register tokens), last tap's cls row feeds the scale head |
| `output_projections` 1x1 per tap, **summed** | `dinov2_encoder.py:60` | ✅ `encproj.N` conv1x1 + `ggml_add` |
| ConvStack neck: per-level 1x1 input block -> (+ running x) -> ResidualConvBlocks -> 1x1 output block -> resampler | `moge/model/modules/conv_stack.py` | ✅ `conv_stack()` |
| ResidualConvBlock `[norm, act, conv3x3(replicate), norm, act, conv3x3(replicate)] + skip` | same file | ✅ `res_block_moge()` — `in_norm`/`hidden_norm` come from GGUF metadata (this ckpt: both `none`); replicate pad materialized with views + concat |
| Resampler `conv_transpose` = `Sequential(ConvTranspose2d(k=s=2), Conv2d 3x3 replicate)`; `bilinear` = `Sequential(Upsample(align_corners=False), Conv2d 3x3 replicate)` | same file | ✅ `resampler_moge()` — **both** layers; the second conv3x3 is the one that is easy to miss (the ConvTranspose weight is NOT broadcast after training) |
| uv pyramid `normalized_view_plane_uv(base_w*2^l, base_h*2^l, aspect_ratio)` | `moge/utils/geometry_torch.py:43` | ✅ `fill_uv()` — ggml `{w,h,2}` is **plane-separated** (channel 0 = u over `[0,w*h)`, channel 1 = v over `[w*h,2*w*h)`) |
| points / mask / scale heads | `moge/model/v2.py` | ✅ `phead` / `mhead` ConvStacks + `shead` MLP on the cls token |
| Head-output resize to the ORIGINAL image size | `v2.py` `forward()` (`F.interpolate(..., align_corners=False, antialias=False)`) | ✅ `ggml_interpolate` (pixel-offset 0.5 == torch `align_corners=False`), target overridable with `--out-size h w` (the encoder input is the patch-grid size, which is NOT the original size) |
| `_remap_points` (`exp` / `sinh` / `sinh_exp` / `linear`) | `v2.py` | ✅ host, kind read from GGUF metadata |
| `recover_focal_shift` (64x64 nearest downsample + scipy `least_squares(method='lm', ftol=1e-3, x0=0)`) | `moge/utils/geometry_torch.py`, `geometry_numpy.py` | ✅ host-side C++ damped LM on the same scalar residual vector (`lm_shift()`), with an **ANALYTIC** gradient and Gauss-Newton Hessian (`JᵀJ >= 0` by construction). Matches scipy on 23/23 ETH3D samples (`scripts/diag_moge2_fov.py`, `benchmarks/results/moge2/fov_diag.json`), so the gate's intrinsics floor is input noise, not a solver mismatch. **2026-12-07 fix:** the first version used a finite-difference Hessian of the scalar cost (`h = 1e-6`) floored with `std::max(..., 1e-12)`; the second difference of a cost of order 1 is `~H·1e-12` against `~1e-15` of cost rounding, so on some images the estimate landed `<= 0` and the floor turned it into a `~1e13` step — every trial rejected, `lambda > 1e12`, `shift` left at 0 (cost ~1000x the optimum, `fov_x` off by 15-18 deg). This was the entire `fov_x` tail of the official bench; see `benchmarks/RESULTS.md` §12.4 |
| `fx/fy` + `intrinsics_from_focal_center(fx, fy, 0.5, 0.5)`, `depth = z + shift`, `force_projection`, `x exp(scale)` | `v2.py` `infer()` | ✅ host, same formulas |
| `apply_mask` (+inf outside the mask) | `v2.py` `infer()` | N/A — the CLI emits the unmasked maps plus the binary `.mask.bin`; the official eval baseline also runs `apply_mask=False` |
| normal head | `normal_head` | ❌ `moge-2-vitl` has none (converter keeps the weights + a metadata flag if a `*-normal` ckpt is ever converted; the builder does not implement it) |
| Variable `num_tokens` / `resolution_level` | `v2.py` | ✅ any patch-multiple H/W (pos_embed bicubic + `interpolate_offset=0.1`, `antialias=False`); the official `round()` grid formula is reproduced in `benchmarks/baselines/mapggml_cpp_moge2.py` |
| fp16 autocast | model side | N/A (C++ backends have their own precision semantics, calibrated by the f16/q8_0 gate) |

Weight variants: `Ruicheng/moge-2-vitl` converted in f16 / q8_0 (0.70 / 0.41 GB,
576 tensors: 147 quantized Linear + 429 float conv/GN/LN/embeddings).

## 6. Cross-model metric comparison (official MapAnything ETH3D protocol, seed 777, 2 views)

Absolute accuracy on the official torch side under the same protocol (the
cpp<->torch two-sided deltas are < 1% for every model; torch values shown):

| Model | sets | pointmaps_abs_rel | z_depth_abs_rel | ATE RMSE | rot_err_deg | metric_scale_abs_rel |
|---|---|---|---|---|---|---|
| **vggt-omega** | **130** | **0.0302** | **0.0208** | **0.0065** | **0.56** | 0.762 |
| pi4 | 130 | 0.0484 | 0.0369 | 0.0119 | 1.30 | 0.203 |
| pi3x | 130 | 0.0533 | 0.0369 | 0.0162 | 2.11 | 0.251 |
| mapanything | 130 | 0.0553 | 0.0469 | 0.0124 | 0.92 | **0.162** |
| pi3 | 130 | 0.0650 | 0.0485 | 0.0172 | 1.82 | 0.733 |
| vggt-1b | 130 | 0.0674 | 0.0541 | 0.0208 | 2.28 | 0.788 |
| dust3r | 130 | 0.1008 | 0.1033 | 0.0509 | 2.77 | 0.897 |

Conclusions (answering "which model has the best metrics"):
- **Absolute accuracy: vggt-omega is first across the board** (after the
  full 130-set run: pointmaps 43% better than the runner-up, depth 44%,
  ATE 47%, rot 63%; pose_auc_5 79.2 vs the official reference 79.53).
- Within the fully-130-set evaluations: pi3x leads geometry (pointmaps/
  depth); mapanything leads pose/metric scale (ATE 0.0124, rot 0.92 deg,
  metric scale 0.162).
- dust3r ranks last, as expected for the 2024 ancestor (its value is
  speed: CUDA 1.75x and the family's mildest quantization degradation).
- Engineering parity (cpp vs torch two-sided deltas) is < 1% everywhere,
  independent of model choice.

## 7. Fixes and verifications triggered by this audit

1. **Latency chart pipeline fix**: backend-name normalization in
   `plot_charts_model.py` (the CLI records ggml's native `CUDA0/Vulkan0`
   while the chart loop matched `CUDA/Vulkan` — every model's
   e2e_latency_bar silently showed CPU bars only). All models now render
   the full 3 backends x 4 quantizations.
2. **cpp f32 latency filled in** for pi3/pi3x/vggt-1b/mapanything/dust3r on
   all backends (incl. the newly converted mapanything-f32 GGUF); dust3r
   Vulkan latency added.
3. **omega TextAlignmentHead implemented** (see §1); the 256-text variant
   entered the gate for the first time.
4. **Resolution generalization first-verified**: omega 512 weights @ 256
   input PASS (gates previously covered only the nominal resolution).
5. **vggt-1b point-map output to disk** (found by this audit's second
   pass): fixed and gate-verified.
6. **First S>2 numeric parity**: vggt-1b S=4 (5 outputs) and omega S=4 all
   PASS; `cmp_gate_matrix.py` gained an optional `[S H W]` override.
7. **vggt-omega official bench extended from 10 to 130 sets**:
   `bench_official_eth3d_130set.md`, two-sided deltas all < 1%, pose_auc_5
   79.2 vs the official reference 79.53.
8. **CPU latency exclusivity discipline**: an earlier latency batch ran
   concurrently with a full-core build and was contaminated (pi3 CPU f16
   17609 ms vs the true 10249 ms, 42% off); all CPU rows re-measured
   exclusively, GPU f32 rows re-verified.
9. **CPU quant-tier gate floors fixed at the root (2026-11-28)**: the
   three CPU FAILs of the 2026-11-27 fleet gate (omega q8_0 depth, pi3 q5_K
   and pi3x q6_K local_points) were ggml-cpu quantizing the ACTIVATIONS
   under quantized weights while CUDA/Vulkan run f16/f32 matmuls. The
   builder's `cpu_dequant_prefixes()` hook stages the encoder's quantized
   weights as F32 on the CPU backend only; the full matrix (7 archs incl.
   pi4) is 57/57 PASS with the thresholds unchanged (+ 3/3 for the
   mapanything q5_K tier added later that day) —
   `benchmarks/results/gate_matrix.md` (2026-11-28 section).

## 8. Known unimplemented list (by priority)

| Item | Model | Estimate | Value |
|---|---|---|---|
| TrackHead + CLI query-point interface | vggt-1b | 2-3 person-days | One of the official four heads (the point-tracking demo's core selling point) |
| >2-view global alignment optimizer | dust3r | 3-5 person-days | Low (see §5 for the reasoning) |
| MASt3R model as a whole | new model, M6 | same scale as M5 | matching/dense-correspondence capability |
