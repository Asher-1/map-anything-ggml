# lev5: phead conv3x3_rep F16 weight (im2col-F16-output + tensor-core GEMM)

**Date**: 2026-11-23 (loaded-day, GPU ~17% desktop)
**Verdict**: POSITIVE — CUDA phead −11.6 ms, Vulkan phead −16.5 ms; gate 30/30 PASS.
**No ggml patch needed** (pure builder change in `src/vggt_graph.cpp`).

## Mechanism

Under `--f16-act`, `conv3x3_rep` casts its weight to F16 via `w16()`.
`conv_2d_p16` already has an F16 branch: when the weight is F16 on
CUDA/Vulkan it calls `ggml_im2col(..., GGML_TYPE_F16)` (F32 input → F16
output) followed by an f16×f16 `ggml_mul_mat` (tensor cores). Previously
the phead passed F32 weights, so `conv_2d_p16` fell through to
`conv_2d_f32` (F32 im2col + F32 GEMM).

The 3×3 im2col expands the activation 9×; writing it F16 halves that
gather write traffic. nsys showed `im2col_kernel<float>` ~22 ms/run was
the phead's biggest single kernel on CUDA. Both backends' im2col kernels
take F32 input only (CUDA `im2col_cuda_f16`, Vulkan
`pipeline_im2col_f32_f16`), so the activation stays F32 into im2col —
no island type rules apply, no ggml patch needed.

Toggle: `MAPGGML_NO_CONV16=1` disables (same-binary A/B ctrl).

## Vulkan bit-identical paradox

Vulkan f16act new == ctrl **bit-identical** (kart depth md5
`ed4e60a8b00b10e1f0688e6b1769f718`, teaser `630257398f1c30b6e2839d946a4b910a`,
all outputs 0 diff including conf). Yet the perf logger confirms
different kernels (f16 GEMM ~5× faster than f32) and graph A Total time
NEW 53.0 ms vs CTRL 65.9 ms (phead ~13 ms/frame faster). The fprintf
probe confirmed wt_type new=1 (F16) / ctrl=0 (F32). Mechanism not fully
understood (conf direct output also 0 diff is puzzling), but the gate is
the arbiter (iron rule #2): bit-exact + faster = positive.

CUDA conv16 changes output (new `4307e4da` vs ctrl `cd557769`), as
expected for f16 rounding.

## Gate

| suite | result |
|---|---|
| kart default (f16/f32/q8_0 × cpu/cuda/vulkan) | 9/9 PASS |
| kart f16act (f16/f32/q8_0 × cuda/vulkan) | 6/6 PASS |
| teaser default | 9/9 PASS |
| teaser f16act | 6/6 PASS |

Logs: `gate_matrix_pi4_lev5{,_f16act,_teaser,_teaser_f16act}.log`.

## A/B latency (loaded-day, teaser 512×512 S=2, f16, --tracking --f16-act)

3 rounds alternating ctrl/new per backend, repeats 7 warmup 2.

| backend | ctrl total P50 | new total P50 | Δtotal | ctrl phead | new phead | Δphead |
|---|---|---|---|---|---|---|
| CUDA | 828.1 | 811.7 | **−16.4** | 78.0 | 66.4 | **−11.6** |
| Vulkan | 1074.0 | 1042.2 | **−31.8** | 112.6 | 96.2 | **−16.5** |

Per-round consistency: every round new < ctrl on both backends.
Absolute values inflated by desktop load; deltas valid (same-load A/B).

## md5 baseline (kart depth)

| config | md5 |
|---|---|
| Vulkan default | `4113f3f6128aa27afa21a9cc356d82e3` |
| Vulkan f16act new=ctrl | `ed4e60a8b00b10e1f0688e6b1769f718` |
| CUDA f16act new | `4307e4da56d08a3f25621623eed73b12` |
| CUDA f16act ctrl (=default) | `cd55776996a1fac7ac63124e0e32b296` |
| Vulkan teaser f16act new=ctrl | `630257398f1c30b6e2839d946a4b910a` |

## Files

- `ab_lev5.sh` — A/B script (env toggle, same binary)
- `build-{cuda,vulkan}_{ctrl,new}_r{1,2,3}.json` — raw timing JSONs
- `summary.json` — aggregated deltas