# lev13 vk-1 — Vulkan GroupNorm builder-side tree decomposition (POSITIVE, shipped)

Date: 2026-11-25. Scope: pi4 only (`conv_residual`); pi3x `res_block_conv` untouched.
Builder-only change in `src/vggt_graph.cpp` (`gn_vk` helper + `in_eps4` constant
input plumbed into graph A / t0 / t1) — **no ggml patch**.

## Problem

Vulkan `group_norm.comp` dispatches ONE workgroup per group (BLOCK_SIZE 512).
At groups=1 the phead's finest taps reduce 262144 elements on a single block:
perf logger (teaser 512 S=2 f16, loaded day) measured **18 GN calls x 1787 us
= 32.2 ms/frame** — the single largest GPU op in graph A. The CUDA twin of
this was fixed by lev10 GN-mb (patch 0011); Vulkan never got the port.

## Fix

`gn_vk` (guard: Vulkan && n_groups==1 && n>=8192 && F32 && eps==1e-5 &&
n/S power-of-two; else fall back to `ggml_group_norm`):

1. reshape each frame's group to {B, R, S} (B = pow2 chunk count <= 4096);
2. log2(R) halving ADDs over views (full-grid elementwise kernels -> occupancy),
   then reshape {1, B, S} + log2(B) halving ADDs -> {1,1,S} per-frame sum;
3. same tree on x*x; mean = sum/(n/S), var = E[x^2] - mean^2 (the CUDA mb
   kernel's single-pass formula);
4. scale = 1/sqrt(var+eps) via `ggml_div(repeat(one), denom)` — this ggml has
   no rsqrt/add_scalar; `in_eps4` {1,1,1,1} F32=1e-5 constant input created +
   uploaded in EACH graph's own ictx (cross-graph refs forbidden), numerator
   1.0 derived as eps*1e5;
5. broadcast-normalize: (x - mean{1,1,1,S}) * scale{1,1,1,S}.

`MAPGGML_NO_GNVK=1` restores ggml_group_norm (same-binary A/B ctrl).

## Bug chain (6 crashes, all layout/API semantics — recorded for reuse)

1. `ggml_add_scalar`/`ggml_rsqrt` do not exist in this ggml -> constant input.
2. First tree reduced only R, leaving B chunk partials -> added B-axis tree.
3. Cross-graph `in_one4` reference -> per-graph `in_eps4`.
4. Tree collapsed the S batch axis -> reshape_4d element-count assert; GN(1,C)
   normalizes EACH FRAME independently -> carry S through every view.
5. `ggml_div` asserts can_repeat(denom, numer): 1-element numerator cannot
   divide a {1,1,1,S} denominator.
6. The "fix" for #5 used reshape_4d(one, {1,1,1,S}) — reshape REINTERPRETS,
   it cannot GROW a 1-element tensor. Graph A is S=1 so it slipped through;
   t0's motion branch is S=2 and asserted. Correct tool: `ggml_repeat`.
   Lesson: **reshape never changes element count; broadcast = repeat**.
   Also added the pow2 guard: odd R would silently drop the remainder row
   in the halving views.

## Numerical verification

- new vs NO_GNVK ctrl (kart 512 S=2 --tracking): med_rel ~3e-3 on
  depth/points — NOT reduction noise alone; the refiner's chaotic active-set
  amplifies tiny GN perturbations. pose/pose_raw/scale/motion/dynamic_mask
  bit-identical; tracks_3d NaN counts 26886 vs 26910 (visibility-threshold
  boundary flips, both sides carry NaNs by design).
- Anchor against the torch ref (pi4_kart_trk): new local_points med_rel
  9.36e-3 vs ctrl 9.53e-3 — new is marginally CLOSER to torch; the
  new-vs-ctrl delta is chaos, not semantic error.

## Gates (all PASS, 30/30)

| suite | result |
|---|---|
| kart f16/f32/q8_0 x CPU/CUDA/Vulkan | 9/9 (gate_kart.log) |
| kart f16act x CUDA/Vulkan | 6/6 (gate_kart_f16act.log) |
| teaser f16/f32/q8_0 x 3 backends | 9/9 (gate_teaser.log) |
| teaser f16act x CUDA/Vulkan | 6/6 (gate_teaser_f16act.log) |

CPU/CUDA unaffected (backend-name guard) but rebuilt + re-gated per pitfall #9.

## Perf evidence

perf logger (teaser 512 S=2 f16): GROUP_NORM 18 x 1787 us = 32.2 ms ->
14 x ~585 us = 8.2 ms (the remaining 14 are groups=C/32 fallbacks, one
workgroup per group is fine there). Tree ADD cost: 846 x 13.8 us = 11.7 ms.
Net op-time ~ -12 ms, but end-to-end gain is LARGER (single-workgroup GN
also stalled the async pipeline between dependent kernels).

## Same-load A/B (loaded day, compositor ~14%, alternating off/on, 3 rounds)

bench_latency.py, build-vulkan, pi4 f16, teaser 512 S=2, repeats 7 warmup 2:

| path | off med (ms) | on med (ms) | delta | ratio | wins |
|---|---|---|---|---|---|
| geo | 472.6 | 417.2 | **-55.4** | 0.883x | 3/3 |
| trk | 1081.4 | 1011.4 | **-70.0** | 0.935x | 3/3 |

Per-round p50 (off/on): geo 500.4/434.9, 468.3/416.9, 472.6/417.2;
trk 1151.2/1011.4, 1075.2/1016.1, 1081.4/1009.7.

## Decision

POSITIVE — shipped default-on for Vulkan (guard-gated, NO_GNVK ctrl kept).
Vulkan geo ~472 -> ~417 ms on this loaded day. Next levers: vk-2 (phead f16
island on Vulkan, needs im2col-f16-src patch), vk-3 (encoder island re-probe),
vk-4 (GPU-idx port, ~122 ms host floor).