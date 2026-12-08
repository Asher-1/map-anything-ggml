# MoGe-2 (Ruicheng/moge-2-vitl) — cpp_ggml model report

Monocular family: DINOv2 ViT-L/14 encoder + ConvStack neck/heads +
host-side intrinsics recovery. Output contract has **no pose**.

## Official MoGe eval (`--mg moge2`, tag `full`)

Driver: `scripts/bench_moge_official.py --side both`. Both sides run the official `moge/scripts/eval_baseline.py` harness on the same protocol (`resolution_level=9`, i.e. 3600 base tokens, official `round()` patch grid, `apply_mask=False`).

- metric rows compared: **191**
- median |delta|: **6.682e-05**
- max |delta|: **0.04695** (Sintel / fov_x / deviation)
- rows above 1e-2: **15** (all in `fov_x`: True)
- worst NON-`fov_x` row: **0.00384**

| benchmark | group | metric | torch | cpp | delta |
| --- | --- | --- | --- | --- | --- |
| Sintel | fov_x | deviation | 6.62088 | 6.57393 | -0.04695 |
| iBims-1 | fov_x | deviation | 3.86049 | 3.90229 | +0.04180 |
| Spring | fov_x | deviation | 31.99799 | 31.96240 | -0.03559 |
| Spring | fov_x | mae | 31.99799 | 31.96240 | -0.03559 |
| NYUv2 | fov_x | deviation | 0.13868 | 0.17362 | +0.03494 |
| ETH3D | fov_x | deviation | 2.07411 | 2.10352 | +0.02941 |
| iBims-1 | fov_x | mae | 4.70712 | 4.73560 | +0.02848 |
| KITTI | fov_x | deviation | 11.11074 | 11.13301 | +0.02227 |
| KITTI | fov_x | mae | 11.11074 | 11.13301 | +0.02227 |
| GSO | fov_x | deviation | 0.65916 | 0.67774 | +0.01859 |
| HAMMER | fov_x | deviation | 11.25804 | 11.24051 | -0.01752 |
| HAMMER | fov_x | mae | 11.26352 | 11.24652 | -0.01700 |
| ETH3D | fov_x | mae | 3.50577 | 3.52064 | +0.01488 |
| DDAD | fov_x | deviation | 4.34541 | 4.33103 | -0.01438 |
| Sintel | fov_x | mae | 11.57067 | 11.55730 | -0.01337 |
| DDAD | fov_x | mae | 6.26917 | 6.27718 | +0.00801 |
| GSO | fov_x | mae | 5.15899 | 5.16384 | +0.00484 |
| KITTI | depth_metric | delta1 | 0.63609 | 0.63226 | -0.00384 |
| DIODE | depth_metric | delta1 | 0.65947 | 0.65627 | -0.00321 |
| mean | fov_x | deviation | 7.91126 | 7.91440 | +0.00314 |
| NYUv2 | fov_x | mae | 1.61060 | 1.61356 | +0.00296 |
| mean | fov_x | mae | 9.43754 | 9.43901 | +0.00147 |
| mean | depth_metric | delta1 | 0.76931 | 0.76793 | -0.00138 |
| ETH3D | depth_metric | delta1 | 0.91157 | 0.91038 | -0.00119 |
| DIODE | fov_x | deviation | 7.04711 | 7.04595 | -0.00116 |

## Official MoGe eval (`--mg moge2`, tag `full_q8_0`)

Driver: `scripts/bench_moge_official.py --side cpp --gguf moge2-q8_0.gguf --tag full_q8_0`, then `--merge-only` against the unchanged `torch_full.json`. Same protocol as `full` (`resolution_level=9`, 3600 base tokens, official `round()` patch grid, `apply_mask=False`).

- metric rows compared: **191**
- median |delta|: **1.396e-04**
- max |delta|: **0.12514** (iBims-1 / fov_x / deviation)
- rows above 1e-2: **19** (all in `fov_x`: True)
- worst NON-`fov_x` row: **0.00673**

| benchmark | group | metric | torch | cpp | delta |
| --- | --- | --- | --- | --- | --- |
| iBims-1 | fov_x | deviation | 3.86049 | 3.98563 | +0.12514 |
| NYUv2 | fov_x | deviation | 0.13868 | 0.25685 | +0.11816 |
| GSO | fov_x | deviation | 0.65916 | 0.75011 | +0.09095 |
| ETH3D | fov_x | deviation | 2.07411 | 2.15698 | +0.08288 |
| KITTI | fov_x | deviation | 11.11074 | 11.17908 | +0.06835 |
| KITTI | fov_x | mae | 11.11074 | 11.17908 | +0.06835 |
| iBims-1 | fov_x | mae | 4.70712 | 4.77443 | +0.06731 |
| mean | fov_x | deviation | 7.91126 | 7.96364 | +0.05238 |
| HAMMER | fov_x | mae | 11.26352 | 11.31222 | +0.04870 |
| HAMMER | fov_x | deviation | 11.25804 | 11.30545 | +0.04741 |
| ETH3D | fov_x | mae | 3.50577 | 3.53923 | +0.03346 |
| mean | fov_x | mae | 9.43754 | 9.46373 | +0.02619 |
| DIODE | fov_x | deviation | 7.04711 | 7.06774 | +0.02063 |
| Sintel | fov_x | deviation | 6.62088 | 6.60416 | -0.01672 |
| DIODE | fov_x | mae | 7.18082 | 7.19577 | +0.01494 |
| GSO | fov_x | mae | 5.15899 | 5.17320 | +0.01421 |
| DDAD | fov_x | mae | 6.26917 | 6.28189 | +0.01272 |
| NYUv2 | fov_x | mae | 1.61060 | 1.62303 | +0.01243 |
| DDAD | fov_x | deviation | 4.34541 | 4.33478 | -0.01062 |
| Sintel | fov_x | mae | 11.57067 | 11.56289 | -0.00777 |
| KITTI | depth_metric | delta1 | 0.63609 | 0.62937 | -0.00673 |
| ETH3D | depth_metric | delta1 | 0.91157 | 0.90824 | -0.00333 |
| iBims-1 | depth_metric | delta1 | 0.82678 | 0.82367 | -0.00311 |
| HAMMER | depth_metric | delta1 | 0.65973 | 0.65703 | -0.00270 |
| mean | depth_metric | delta1 | 0.76931 | 0.76670 | -0.00261 |

## Official MoGe eval (`--mg moge2`, tag `subset40`)

Driver: `scripts/bench_moge_official.py --side both --subset 40`. Both sides run the official `moge/scripts/eval_baseline.py` harness on the same protocol (`resolution_level=9`, i.e. 3600 base tokens, official `round()` patch grid, `apply_mask=False`).

- metric rows compared: **58**
- median |delta|: **9.969e-05**
- max |delta|: **0.08639** (iBims-1 / fov_x / deviation)
- rows above 1e-2: **5** (all in `fov_x`: True)
- worst NON-`fov_x` row: **0.00245**

| benchmark | group | metric | torch | cpp | delta |
| --- | --- | --- | --- | --- | --- |
| iBims-1 | fov_x | deviation | 7.07401 | 7.16040 | +0.08639 |
| mean | fov_x | deviation | 3.57442 | 3.63336 | +0.05893 |
| iBims-1 | fov_x | mae | 7.17758 | 7.22345 | +0.04587 |
| NYUv2 | fov_x | deviation | 0.07484 | 0.10631 | +0.03147 |
| mean | fov_x | mae | 4.31000 | 4.33006 | +0.02007 |
| NYUv2 | fov_x | mae | 1.44241 | 1.43667 | -0.00574 |
| iBims-1 | depth_metric | rel | 0.20497 | 0.20742 | +0.00245 |
| NYUv2 | depth_metric | delta1 | 0.96823 | 0.97004 | +0.00181 |
| iBims-1 | points_metric | delta1 | 0.96034 | 0.95872 | -0.00162 |
| mean | depth_metric | rel | 0.14426 | 0.14527 | +0.00101 |
| iBims-1 | boundary | radius1_f1 | 0.25195 | 0.25106 | -0.00089 |
| mean | boundary | radius1_f1 | 0.25195 | 0.25106 | -0.00089 |
| iBims-1 | points_metric | rel | 0.07407 | 0.07485 | +0.00077 |
| mean | points_metric | delta1 | 0.97465 | 0.97388 | -0.00077 |
| iBims-1 | depth_metric | delta1 | 0.36727 | 0.36658 | -0.00069 |
| iBims-1 | points_affine_invariant | rel | 0.04329 | 0.04397 | +0.00069 |
| mean | depth_metric | delta1 | 0.66775 | 0.66831 | +0.00056 |
| iBims-1 | boundary | radius2_f1 | 0.34742 | 0.34688 | -0.00054 |
| mean | boundary | radius2_f1 | 0.34742 | 0.34688 | -0.00054 |
| iBims-1 | points_scale_invariant | rel | 0.05839 | 0.05888 | +0.00048 |
| NYUv2 | depth_metric | rel | 0.08355 | 0.08312 | -0.00043 |
| iBims-1 | boundary | radius3_f1 | 0.44354 | 0.44320 | -0.00034 |
| mean | boundary | radius3_f1 | 0.44354 | 0.44320 | -0.00034 |
| mean | points_affine_invariant | rel | 0.03775 | 0.03808 | +0.00033 |
| mean | points_metric | rel | 0.06139 | 0.06170 | +0.00031 |

## Paper protocol (MoGe-2, arXiv 2507.02546)

`--mg moge2` IS the paper's metric set (moge-src `docs/eval.md`: "The metric set reported by MoGe-2"), and `resolution_level=9` is the paper protocol — so the full run above already IS the paper protocol, on both sides.

**Equivalence boundary (iron rule 3).** The paper's metric-point table averages the seven benchmarks whose config sets `depth_unit` (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER) and aligns predictions by TRANSLATION ONLY, which is exactly what the official `points_metric` group does. Our GGUF is fixed at the checkpoint's own 518x518 training grid, whereas the paper's protocol lets the patch grid follow the image aspect ratio at 3600 base tokens — the two agree whenever the aspect ratio maps 3600 tokens onto the same grid, and diverge for extreme aspect ratios. This is a protocol difference to be aware of, not a discrepancy.

| metric | paper | our torch | our cpp | cpp - torch |
| --- | --- | --- | --- | --- |
| points_metric rel (7-set mean, %) | 8.19 | 8.163 (n=7) | 8.161 | -0.0015 |
| points_metric delta1 (7-set mean, %) | 93.6 | 93.598 (n=7) | 93.569 | -0.0296 |
| boundary radius1_f1 iBims-1 (%) | 17.9 | 18.493 | 18.489 | -0.0038 |

Paper column provenance: alphaXiv's AI overview of arXiv 2507.02546 (secondary source — arXiv's own HTML/PDF endpoints timed out on every fetch from this machine, so the primary table was NOT read). The torch/cpp columns are locally measured on both sides with the official harness.

## `fov_x` tail: root cause and fix

The 2026-12-07 full bench had 17 of 191 metric rows above 1e-2 and **all of them were `fov_x`** (ETH3D deviation torch 2.074 vs cpp 1.399 was the worst). `scripts/diag_moge2_fov.py` is the per-sample probe that settled it.

| probe (degrees) | mean | absmax |
| --- | --- | --- |
| cpp - torch (end to end) | +0.0460 | 0.4735 |
| scipy `ftol=1e-3` - fully converged, SAME point map | +0.0000 | 0.0001 |
| C++ `lm_shift` port - fully converged, SAME point map | +0.0000 | 0.0000 |
| perturbation spread at the measured point-map eps | 0.0544 | 0.7704 |

Samples where the C++ solver's cost was worse than scipy's: **0/23**.

**Root cause (proven, not inferred).** `MoGe2Impl::lm_shift` took a FINITE-DIFFERENCE Hessian of the scalar cost with `h = 1e-6` and floored it with `std::max(..., 1e-12)`. The second difference of a cost of order 1 is `~H*1e-12` while the cost's own double rounding is `~1e-15`, so on some images the estimate landed `<= 0`; the floor then turned "no curvature information" into `step = -g/(1e-12*(1+lambda)) ~ 1e13`, every trial was rejected, `lambda` ran past 1e12 and the loop broke with `shift` still at 0 — cost ~1000x the optimum and `fov_x` off by 15-18 degrees. A faithful Python port reproduced BOTH failures on torch's OWN point map, which rules out the point map, the protocol and the K convention; the affected ETH3D samples were `pipes/DSC_0639` and `terrains/DSC_0658`.

**Fix.** `lm_shift` now uses the ANALYTIC gradient and Gauss-Newton Hessian of the residual vector `r = f*p - uv`; `J^T J >= 0` by construction, so the solver can never enter that state. On the same ETH3D subset the port then matched scipy on **all** samples, and the two failures collapsed to +0.037 / +0.117 degrees.

**What is left is the metric, not the port.** The official metric comments on itself: *"If there is no random augmentation applied to the input images, all GT FOV are generally the same. Fair evaluation of FOV requires random augmentation."* The residual cpp-vs-torch delta is bounded by the perturbation spread at the measured point-map eps, i.e. `fov_x` amplifies ordinary fp noise by ~20x through the ill-conditioned focal/shift solve. It is reported as a REFERENCE metric, not a gate.

## The `teaser_518` q8_0 outlier: `metric_scale` is a global multiplier

`recon_comparison_teaser_518.md` reports a q8_0 depth med_rel of **0.07418** on `assets/teaser.png` while every other recon case stays <= 0.0064 and f16 on the SAME image is 0.00452 — a 16x amplification. `scripts/diag_moge2_teaser.py` decomposes it; the probe reads the official `infer()` control flow (moge/model/v2.py:290-320), where `depth = (z_raw + shift) * metric_scale` and `metric_scale` NEVER sees the recovered intrinsics — so an fx error can only move `points`, never `depth`.

| probe (q8_0, CUDA build) | value |
| --- | --- |
| `metric_scale` cpp vs torch | 5.510338 vs 5.180341 (rel **0.06370**) |
| depth med_rel, full image | 0.07418 |
| depth med_rel, mask intersection | 0.07414 |
| depth med_rel, OUTSIDE the mask | 0.07432 |
| depth med_rel after dividing out each side's `metric_scale` | **0.00981** |
| ... and after removing a constant offset (p50 +0.01386) | 0.00049 |
| depth med_rel on the near-white background | 0.07379 |
| depth med_rel on the rest of the image | 0.07447 |
| `|local_points z - depth|` max | 0.000e+00 |

**Root cause.** `metric_scale` is a SINGLE SCALAR that the official `infer()` multiplies into every depth and point pixel, so any error in it lands 1:1 on the whole output. It comes from a 3-layer MLP on the CLS token followed by `exp()` (v2.py:204/219), so the error budget is (CLS token) + (shead weights) + (exp). The probe separates them: fake-quantizing ONLY the `shead.*` weights to q8_0 moves the scale by 0.134% (log-space +0.00133) against the measured +0.04519 — i.e. the shead weights explain **3.0%** and the remaining 97% is q8_0 noise already present in the CLS token. Excluding `shead.*` from quantization would therefore buy almost nothing (it is 2.24 MB of 411.6 MB, 0.54%).

**Not the mask, not the background, not the projection.** The mask inside/outside med_rel agree to 4 decimals, the near-white and non-white regions agree to 3, and `|z - depth|` is exactly 0, so `force_projection` and the host-side intrinsics are bit-consistent.

**Why CPU beats CUDA by 8x.** `MoGe2Impl` does NOT override `cpu_dequant_prefixes()`, so it inherits the base `{"bb."}` (src/vggt_graph.cpp:1102): on the CPU backend the q8_0 ENCODER weights are staged as F32, while CUDA runs the real int8 GEMM. The gate matrix shows the same 8x on its own frame (q8_0 `scale` rel: CPU 0.00177 vs CUDA 0.01409), and re-running this probe against `build-cpu/bin/vggt-cli` reproduces it on teaser (CPU scale rel 0.04622 vs the CUDA 0.06370 above).

**Why teaser specifically.** `assets/teaser.png` is 2938x1128 (aspect 2.6) BICUBIC-squashed to 518x518 with 45.6% near-white and 1.1% near-black pixels — far outside the training distribution, which pushes the CLS token into a region where the encoder's quantization noise is amplified. On ordinary frames the same q8_0 scale rel is 0.00036 (NYUv2), 0.00125 (KITTI) and 0.00289 (ETH3D), i.e. teaser is a 16-128x outlier on the SAME mechanism, not a different bug.

**Verdict: not a defect.** The gate matrix is 6/6 PASS, the official q8_0 bench's worst non-`fov_x` row is 0.0067, and the mechanism is quantization noise through a global multiplier — inherent to the q8_0 tier, not a porting error. A possible mitigation is to have `MoGe2Impl` opt into `dequant_quant_on_cuda()` (pi4 already does, for the same reason: "deep stack + massive activations chaotically amplify MMQ's q8_1 activation-quantization noise on degenerate inputs"), at the cost of losing the encoder's int8 speedup on CUDA. That is a tier trade-off, not a fix, and is left as a decision.

## Gate matrix (f16 / q8_0 x CPU / CUDA / Vulkan)

Command: `scripts/e2e_gate_matrix.sh moge2 "f16 q8_0"`. Reference: `scripts/spy_torch_moge2.py` (fp32, vendored `MoGeModel`, 518x518 S=1).

| quant | backend | depth med_rel | intrinsics cx rel | intrinsics cy rel | intrinsics fx rel | intrinsics fy rel | local_points med_rel | mask disagree | scale rel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| f16 | cpu | 0.00039 | 0.00000 | 0.00000 | 0.00008 | 0.00008 | 0.00046 | 0.00006 | 0.00043 |
| f16 | cuda | 0.00062 | 0.00000 | 0.00000 | 0.00079 | 0.00079 | 0.00028 | 0.00038 | 0.00010 |
| f16 | vulkan | 0.00206 | 0.00000 | 0.00000 | 0.00023 | 0.00023 | 0.00190 | 0.00222 | 0.00261 |
| q8_0 | cpu | 0.00441 | 0.00000 | 0.00000 | 0.00281 | 0.00281 | 0.00192 | 0.00079 | 0.00177 |
| q8_0 | cuda | 0.02040 | 0.00000 | 0.00000 | 0.00529 | 0.00529 | 0.01526 | 0.00127 | 0.01409 |
| q8_0 | vulkan | 0.00104 | 0.00000 | 0.00000 | 0.00326 | 0.00326 | 0.00189 | 0.00244 | 0.00309 |

## Latency

518x518 S=1. `bench_torch_pi3x.py --arch moge2` times the FULL official `infer()` (encoder + heads + scipy focal/shift + force_projection), which is exactly what the C++ `run()` covers, so the two columns measure the same work. warmup/repeats: 3/10 on CUDA/Vulkan, 1/3 on CPU.

| harness | tier | HxW | S | p50 ms | p95 ms |
| --- | --- | --- | --- | --- | --- |
| torch cpu | fp32 | 518x518 | 1 | 2167.9 | 2195.9 |
| torch cuda | fp32 | 518x518 | 1 | 45.5 | 46.4 |
| cpp CPU | f16 | 518x518 | 1 | 2635.8 | 2675.8 |
| cpp CPU | q8_0 | 518x518 | 1 | 2693.9 | 2748.3 |
| cpp CUDA | f16 | 518x518 | 1 | 31.8 | 33.8 |
| cpp CUDA | q8_0 | 518x518 | 1 | 29.2 | 29.2 |
| cpp Vulkan | f16 | 518x518 | 1 | 57.4 | 57.8 |
| cpp Vulkan | q8_0 | 518x518 | 1 | 56.6 | 56.8 |

Ratios below are cpp time / torch time, so **lower is faster**; the READMEs and MODEL_CARDS quote the reciprocal (torch/cpp) as a speedup — 0.70x here is the 1.42x there.

| cpp backend | tier | cpp / torch of the SAME device class (lower = faster) |
| --- | --- | --- |
| CPU | f16 | 1.22x |
| CPU | q8_0 | 1.24x |
| CUDA | f16 | 0.70x |
| CUDA | q8_0 | 0.64x |
| Vulkan | f16 | 1.26x |
| Vulkan | q8_0 | 1.24x |

## F16 im2col island (CUDA) — same-binary A/B

`nsys` on the q8_0 CUDA build put `im2col_kernel<float,float>` at 31.3% of the kernel time (15.55 ms of 49.7 ms); the im2col kernel's DST type drives its write traffic, so an F16 dst halves it. `MoGe2Impl::f16_weight_prefixes()` stages the ConvStack weights F16 (biases and the resamplers' conv_transpose weights stay F32 — `ggml_add` does not type-check and `ggml_conv_transpose_2d` is F32-only). Control arm: `MAPGGML_NO_F16CONV=1` (set-but-empty also disables, so the "on" run must UNSET it). Rounds were interleaved on an idle GPU.

| tier | F16 conv (shipped) | F32 conv (control) | delta |
| --- | --- | --- | --- |
| f16 | 51.87 ms | 56.62 ms | -8.4% |
| q8_0 | 43.65 ms | 48.42 ms | -9.9% |

Raw: `benchmarks/results/moge2/ab/latency_ab_*.json`. Gate cost: f16 CUDA depth 0.00051 -> 0.00170 (gate 0.0032), q8_0 CUDA depth 0.01977 -> 0.02040 (gate 0.03); the `scale` column does not move (the scale head is a CLS-token MLP, not a conv). CPU/Vulkan are bit-for-bit unchanged (CUDA-only hook).

## Replicate pad (CUDA, ggml patch 0004) — same-binary A/B

Re-profiling the F16-im2col build put `concat_cont` at 4.83 ms (10.0%, 146 instances). The first report blamed the neck's uv concat — that was wrong: `vggt-cli --dot` shows 144 of those 146 nodes are `pad_replicate_moge`'s four FULL-TENSOR concats per conv3x3 (`[594,594,64]`, `[594,593,64]`, `[593,592,64]`, ...; only `[37,37,1026]` and `[1024,1370]` are real concats). A ring at level 4 is 90 MB, so the chain moved ~720 MB where one kernel moves 180 MB. `GGML_OP_PAD` already carried a mode in `op_params[8]` (0 zero / 1 circular), so patch 0004 adds a third one (edge clamp) plus `ggml_pad_ext_replicate()` — no new op enum, no new .cu. CUDA-only: the CPU op is a zero/circular template pair and the Vulkan shader reads `op_params[8]` as a boolean, so the builder keeps the concat chain there. Control arm: `MAPGGML_NO_PADREP=1`.

| tier | pad kernel (shipped) | concat chain (control) | delta |
| --- | --- | --- | --- |
| f16 | 48.45 ms | 51.97 ms | -6.8% |
| q8_0 | 40.16 ms | 43.66 ms | -8.0% |

**Bit-exact**, verified not assumed: all four outputs hash identically (depth `443999dc6929`, local_points `02e4124f9eb2`, mask `9e7174dc51c3`, scale `f80f24887955`) — the op is a pure gather, so the gate cells do not move at all. After the change `concat_cont` is gone from the profile, `pad_f32` is 36 instances / 1.34 ms, and `cpy_scalar` fell 149 -> 77 instances.

## F16-native linears + FP32 accumulate (CUDA, ggml patch 0005) — same-binary A/B

The f16 tier still trailed torch after the two levers above, and both tiers share the same conv island — so the gap had to be in the linears. `nsys` on the f16 tier: `cutlass s1688gemm` (**TF32**) was 17.88 ms of 56.4 ms = **31.7%**, 159 instances. Cause: `stage_weights()` widens every GGUF-F16 tensor to F32 so the f16 tier is bit-identical to the f32 tier, which swaps the F16 tensor-core path for TF32 (10 mantissa bits vs F16's 11).

Keeping the 147 F16 linears F16 (`f16_native_prefixes()`) on its own **FAILED the gate** — lp 0.00488, fx 0.002731, scale 0.004778. Attribution by prefix isolated it: `shead.` alone (a small MLP) got **better** (lp 0.00105), `bb.` (24 blocks of 1024/4096-wide inner products) was the entire regression. The cause is **FP16 accumulation**, not operand precision: ggml pins `CUBLAS_COMPUTE_16F` in `batched_mul_mat_traits<GGML_TYPE_F16>`, and upstream only escapes that through `prefer_f32_output`, which fires on Volta / RDNA4 / CDNA and never on SM 8.9. Patch 0005 selects `CUBLAS_COMPUTE_32F` (operands still F16, accumulator FP32 — the native Ampere/Ada tensor-core mode). Control arms: `MAPGGML_NO_F16NATIVE=1` + `MAPGGML_NO_F16ACC32=1`.

| tier | F16-native + FP32 accum (shipped) | widened F32 + FP16 accum (control) | delta |
| --- | --- | --- | --- |
| f16 | 46.21 ms | 52.12 ms | -11.3% |
| q8_0 | 44.26 ms | 45.58 ms | -2.9% |

Gate (f16 CUDA cell): lp 0.00130 -> **0.00016**, depth 0.00170 -> **0.00012**, fx 0.000526 -> 0.000265, scale 0.001209 -> **0.000099** — i.e. **8x better than the widened baseline** AND faster. The f16 weight buffer also drops 1.27 -> 0.67 GB.

**Opt-in, not default** (`MAPGGML_F16_GEMM_ACC32`, set by `MoGe2Impl::configure_backend_env()`): FP32 accumulation is NOT universally better. pi4's F16 island writes its dst F16 through patch 0001's `direct_out` path, and the same change moved its metric scale 0.00468 -> 0.01538 (3.3x worse); pi4's q8_0 CUDA cell stays bit-identical (`80c96cfa6a` / `e1ad5e7d31`).

**Negative result, not shipped:** letting cuBLAS write the F32 dst directly out of that F16/FP32-accumulate GEMM would drop the F16 `dst_temp` + `to_fp32_cuda` round trip (`convert_unary<__half,float>`, 1.74 ms over 197 instances) — but cuBLAS then picks `ampere_s1688gemm_fp16_..._tn`, a kernel WITHOUT the `f2f` marker, i.e. it silently falls back to FP16 accumulation (lp 0.00016 -> 0.00144, scale 0.000099 -> 0.001529). `CUBLAS_COMPUTE_32F_PEDANTIC` recovers only part (lp 0.00061).

## im2col adjacent-iow tiling + k==s conv_transpose GEMM (CUDA, ggml patches 0006 + 0007)

The `im2col<float,__half>` 34.7% share had been read as "already at the bandwidth bound, the store is F16". It is not: the `--dot` traffic (4330.5 MB over 53 instances) divided by the measured 15.84 ms is **273 GB/s** on a ~1000 GB/s part. Two microbenchs settled the mechanism:

- **The store width is not the lever.** Vectorising the store (V dst elements per thread; the dst offset is affine in the index) reached only 388 GB/s, and `V=2/TP=2` was *slower* than `V=1/TP=4` on every 3x3 shape (880 vs 741 us on the largest).

- **The reads are.** Upstream gives one block ONE `(iow, ioh)` and gathers 576 elements spread over 64 channel planes 1.41 MB apart, so the 9x window reuse never reaches L1. Giving a block 4 adjacent `iow` (s0==1 makes their taps consecutive in the same cache line) is worth 2.4-2.9x **bit-exactly** — moge2 f16 CUDA md5 for `local_points`/`depth`/`mask`/`scale` are `71829fa9f5` / `88af0e2477` / `04107539bc` / `fcf5cc91f2` with and without `MAPGGML_NO_IM2COL_TP4=1`. Shipped: **f16 43.3 -> 35.3 ms (-18.5%)**, **q8_0 40.8 -> 32.9 ms (-19.6%)**.

With `k==s` every output element is fed by exactly one input pixel, so `conv2d_transpose_ks_kernel` degenerates into a per-output-pixel `c_in` dot product with both operands strided by a whole plane: **3.4 TFLOPS**, 1/24 of cuBLAS. But `oh = 2*ih+kh`, `ow = 2*iw+kw`, phase `p = kh*2+kw` makes `O_p[co, pix] = sum_ci Wp[p][co, ci] * X[ci, pix]` a plain GEMM, and `X` is already `[Cin, NP]` row-major in ggml order — only `W` needs a one-off repack (its ne layout interleaves the phase into the fastest axis). Microbench 6.9x / 6.8x / 5.8x; shipped **q8_0 32.76 -> 29.37 ms (-3.39)**, **f16 37.71 -> 33.51 ms (-4.20)**, 10 symmetric alternating rounds, `MAPGGML_NO_CONVT_GEMM=1` control. nsys confirms `conv2d_transpose_ks_kernel` is gone entirely.

**This one is NOT bit-exact** — the GEMM rounds `X` to F16 (the ks kernel kept it F32). The moge2 f16 CUDA cell moves lp 0.00016 -> 0.00028, depth 0.00012 -> 0.00062, fx 0.00027 -> **0.00079** against a 0.001 floor (headroom 74% -> 21%); scale is unchanged. Keeping `X` F32 through a TF32 GEMM would be worse, not better (10 vs 11 mantissa bits).

Deliberately left alone: `k_bin_bcast op_add` (3.54 ms, 342 instances) is already at the hardware limit — 9.58 GB of add traffic at 2.7 TB/s of mixed L2/DRAM bandwidth. The only lever is fusing the bias into a `CUBLASLT_EPILOGUE_BIAS` epilogue, which needs a new ggml op.

## Reconstruction comparison

- image: `../data/eval/NYUv2/00000/image.jpg`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/map-anything-ggml/cpp_ggml/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.83797 | 0.00000 | 268324 |
| f16 | 0.00018 | 0.00011 | 0.000000 | 0.83817 | 0.00025 | 268324 |
| q8_0 | 0.00178 | 0.00137 | 0.000000 | 0.83556 | 0.00287 | 268324 |

Figures: `recon_depth_comparison.png`, `recon_mask_comparison.png`, `recon_pointcloud_comparison.png`.

## Reconstruction comparison (`recon_comparison_eth3d_2048x1365`)

- image: `../data/eval/ETH3D/courtyard/DSC_0286/image.jpg`
- geometry: native 1365x2048, official grid 49x73 (num_tokens=3600) -> encoder 686x1022, --out-size 1365 2048
- cli: `/home/asher/develop/code/dl/map-anything-ggml/cpp_ggml/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.55171 | 0.00000 | 2795520 |
| f16 | 0.00551 | 0.00432 | 0.000000 | 0.55078 | 0.00169 | 2795520 |
| q8_0 | 0.00580 | 0.00573 | 0.000000 | 0.55165 | 0.00010 | 2795520 |

Figures: `recon_depth_comparison_eth3d_2048x1365.png`, `recon_mask_comparison_eth3d_2048x1365.png`, `recon_pointcloud_comparison_eth3d_2048x1365.png`.

## Reconstruction comparison (`recon_comparison_kitti_1242x375`)

- image: `../data/eval/KITTI/2011_09_26_drive_0002/image_02/0000000006/image.jpg`
- geometry: native 375x1242, official grid 33x109 (num_tokens=3600) -> encoder 462x1526, --out-size 375 1242
- cli: `/home/asher/develop/code/dl/map-anything-ggml/cpp_ggml/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.51583 | 0.00000 | 413415 |
| f16 | 0.00071 | 0.00138 | 0.000021 | 0.51659 | 0.00149 | 413407 |
| q8_0 | 0.00096 | 0.00219 | 0.000041 | 0.51726 | 0.00278 | 413414 |

Figures: `recon_depth_comparison_kitti_1242x375.png`, `recon_mask_comparison_kitti_1242x375.png`, `recon_pointcloud_comparison_kitti_1242x375.png`.

## Reconstruction comparison (`recon_comparison_nyuv2_624x464`)

- image: `../data/eval/NYUv2/00000/image.jpg`
- geometry: native 464x624, official grid 52x70 (num_tokens=3600) -> encoder 728x980, --out-size 464 624
- cli: `/home/asher/develop/code/dl/map-anything-ggml/cpp_ggml/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.77238 | 0.00000 | 289536 |
| f16 | 0.00167 | 0.00474 | 0.000000 | 0.76958 | 0.00362 | 289536 |
| q8_0 | 0.00631 | 0.00283 | 0.000000 | 0.76574 | 0.00860 | 289536 |

Figures: `recon_depth_comparison_nyuv2_624x464.png`, `recon_mask_comparison_nyuv2_624x464.png`, `recon_pointcloud_comparison_nyuv2_624x464.png`.

## Reconstruction comparison (`recon_comparison_teaser_518`)

- image: `../assets/teaser.png`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/map-anything-ggml/cpp_ggml/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 1.32641 | 0.00000 | 229428 |
| f16 | 0.00487 | 0.00306 | 0.000559 | 1.32893 | 0.00190 | 229286 |
| q8_0 | 0.07458 | 0.05957 | 0.003153 | 1.34584 | 0.01465 | 230160 |

Figures: `recon_depth_comparison_teaser_518.png`, `recon_mask_comparison_teaser_518.png`, `recon_pointcloud_comparison_teaser_518.png`.

