# lev13 vk-2 — Vulkan phead F16 island: patch 0013 im2col-f16-src + ph16/i2c16 extension (POSITIVE, shipped)

Date: 2026-11-25. Scope: pi4 graph A (ph16 scope unchanged: t0/t1 stay F32).
ggml patch **0013-vulkan-im2col-f16-src.patch** + builder guard extensions.

## Problem

After vk-1 (GN tree), graph A's remaining hot ops on Vulkan were the F32
stream: im2col 47 x 208 us = 9.8 ms (F32 reads + F32->F16 boundary casts),
F32 GEMMs (finest conv m=262144 n=32 k=288 at 3.2 TFLOPS), and full-tensor
F32 pad/concat/pixel_shuffle copies. CUDA had the full f16 island since
lev9/lev10 (patches 0005/0011); Vulkan's im2col read F32 only, so ph16 was
CUDA-gated.

## Patch 0013 (Vulkan twin of CUDA patch 0011's im2col half)

- `vulkan-shaders-gen.cpp`: two new 2D variants `im2col_f16` (f16->f16)
  and `im2col_f16_f32` (f16->f32); 3D stays F32-src.
- `im2col.comp`: the `A_TYPE val` LOCAL became `float val` — a float16_t
  local needs GL_EXT_shader_explicit_arithmetic_types (16bit_storage only
  covers buffer members; glslc rejected all four f16 variants).
  half->float->half is lossless; the f32 instantiation is codegen-identical.
- `ggml-vulkan.cpp`: pipeline decls + IM2COL macro registrations + pipeline
  selection branches; `offset_delta/batch_offset` now divide by
  `ggml_type_size(src1->type)` (was hardwired /4); supports_op IM2COL
  accepts F16 src.

Patch-set integrity: HEAD + 0001..0013 replayed with `patch --forward`
reproduces ALL 19 touched files byte-exact (cmp authority; the 0010
"reversed patch" message is a --forward false positive on new-file hunks).
Note: `git apply --check --reverse` of the whole set is unreliable once
patch hunks overlap across patches (0005/0011 norm.cu head) — use the
replay-cmp protocol instead.

## Builder changes

- `i2c16()`: CUDA || Vulkan (was CUDA-only).
- `ph16()`: CUDA || Vulkan, same f32-weight-tier guard, same a_ph16 scope.
- `gn_vk`: accepts F16 input — tree ALWAYS reduces in F32 (ggml_add returns
  F32 anyway), stats cast back to F16 for the final normalize (mirrors the
  CUDA f16 GN shader's f32-accum/half-store semantics). Without this the
  island's groups=1 GN would fall back to the single-workgroup shader and
  re-create the vk-1 pathology.

## Numerical verification

- f16act tier, i2c16 on vs NO_I2C16 ctrl (kart 512 S=2 --tracking):
  **ALL outputs BIT-EXACT** (equal_nan) — the boundary-cast deletion is a
  pure value identity end-to-end, proving patch 0013's gather correctness.
- Default tier, ph16 on vs NO_PH16+NO_I2C16 ctrl: local_points med_rel
  1.014e-2 vs 9.356e-3 against the torch ref (same magnitude as CUDA ph16's
  perturbation); pose/pose_raw/scale/motion/dynamic_mask bit-identical.
- Default-path regression after patch 0013 alone (before builder changes):
  ALL outputs bit-exact vs pre-patch (f32-src im2col codegen unchanged).

## Gates (all PASS, 30/30)

kart 9/9 + kart f16act 6/6 + teaser 9/9 + teaser f16act 6/6
(gate_*.log). CPU/CUDA rebuilt + re-gated per pitfall #9 (behavior there
unchanged: ph16/i2c16 already on for CUDA, gn_vk Vulkan-guarded).

## Same-load A/B (loaded day, alternating off/on, 3 rounds)

bench_latency.py, build-vulkan, pi4 f16, teaser 512 S=2, repeats 7 warmup 2;
off = MAPGGML_NO_PH16=1 MAPGGML_NO_I2C16=1:

| path | off med (ms) | on med (ms) | delta | ratio | wins |
|---|---|---|---|---|---|
| geo | 419.7 | 397.1 | **-22.6** | 0.946x | 3/3 |
| trk | 1025.5 | 1005.2 | **-20.3** | 0.980x | 3/3 |

Cumulative lev13 (vk-1 + vk-2): Vulkan geo 472.6 -> 397.1 ms (-75.5 ms,
0.840x) on this loaded day; trk 1081.4 -> 1005.2 (-76.2 ms).

## Decision

POSITIVE — shipped default-on for Vulkan non-f32 tiers. Next: vk-3
(encoder island Vulkan re-probe with the existing F16ACT knob), vk-4
(GPU-idx port feasibility, ~122 ms host floor).