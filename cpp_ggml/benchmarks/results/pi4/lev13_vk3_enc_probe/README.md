# lev13 vk-3: Vulkan encoder F16 island re-probe — FLAT, not shipped

Date: 2026-11-25. Re-probe of the lev11 "encoder island churns graph-B
capacities" verdict under the CURRENT monotonic gb_caps policy (pitfall
#34: negative verdicts expire when their premises change — lev12-D had
already reversed the churn mechanism on CUDA, §5.18).

## Question

Does `MAPGGML_F16ACT=1` (the encoder residual-highway F16 island, shipped
for CUDA in lev11/lev12-D) help on VULKAN now that the capacity churn is
gone? The Vulkan backbone runs F32 coopmat GEMMs; the island halves
activation bandwidth but the GEMM inputs are cast anyway.

## Measurement (loaded day, teaser 512x512 S=2, f16, geometry)

Same-load 3-round alternating A/B, repeats 7 warmup 2
(ab_geo_r{1,2,3}_{off,on}.json):

| round | off P50 (ms) | on P50 (ms) | Δ |
|---|---|---|---|
| r1 | 397.20 | 397.72 | +0.52 |
| r2 | 395.52 | 394.94 | −0.58 |
| r3 | 403.11 | 396.91 | −6.20 |
| **med** | **397.20** | **396.91** | **−0.29** |

## Verdict: FLAT (−0.3 ms, inside loaded-day noise)

1/3 rounds favors on, 1/3 off, 1/3 mixed — no consistent signal. The
Vulkan backbone bottleneck is the F32 coopmat GEMM path, not activation
bandwidth: the island's byte savings do not translate while the GEMMs
stay F32. NOT default-on; `MAPGGML_F16ACT` remains opt-in on Vulkan
(the knob already gates both backends; no code change this round).

Contrast with CUDA (§5.18): there the island gave −11.9 ms because the
CUDA f16 GEMM path consumes the f16 activations natively. A Vulkan win
would need an F16 coopmat GEMM path first — a separate, larger lever.

## Context

Measured AFTER vk-1 (GN tree, −55.4 ms) and vk-2 (patch 0013 + phead F16
island, −22.6 ms): the 397 ms baseline is the post-vk-2 Vulkan geometry
P50 (was 472.6 ms at lev13 start).