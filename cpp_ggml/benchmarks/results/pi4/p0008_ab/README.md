# p0008 — phead GN/pad f16 island: same-load A/B (2026-11-23, loaded-day)

## Change
- ggml patch 0008: Vulkan `group_norm_f16` pipeline (group_norm.comp was
  already A_TYPE/D_TYPE-generic with f32 accumulation; CUDA GN f16 = patch
  0005). Pure additive; full patch-set reverse verified.
- Builder (`conv_residual` in vggt_graph.cpp): under `--f16-act` the
  GN→affine→ReLU→pad chain runs F16; the island exits at the im2col
  boundary (both backends' im2col is F32-input-only). Weights via w16()
  (q8_0 two-step dequant). Default path bit-exact (F32 unchanged).

## Identity verification (pitfall #20)
The P8-PROBE disable flag lived in a COMMENT — `strings` cannot verify
the ctrl binary. Behavioral probe instead:
- ctrl Vulkan depth md5 9eaf27cd7c52055c5e5a33c7444d8e1b,
  ctrl CUDA ba159d67e5d3419287c10dd2576dbe0e — both != new ed4e60a8...
  (island disabled), ctrl-vs-new mean_rel 8.8e-3 (f16 rounding scale).
- new binaries re-verified: depth md5 ed4e60a8b00b10e1f0688e6b1769f718
  identical to the pre-probe build.

## Gates (all PASS before A/B)
gate_matrix_pi4_p0008{,_f16act,_teaser,_teaser_f16act}.log — kart 9/9+6/6,
teaser 9/9+6/6 on both quants paths. f16act tracking metrics near but
inside thresholds (tracks_2d mean 3.32 vs gate 3.6; visibility 0.0142 vs
0.015).

## A/B protocol
Both arms `--f16-act` (encoder island ON); ctrl = phead island disabled
(P8-PROBE build), new = current. 3 alternating rounds, repeats 7 warmup 2,
512x512 S=2, loaded-day (chrome ~12% / Qoder ~6% sm, same load both arms).
16 cells: 2 backends x {ctrl,new} x 3 rounds geometry + 4 tracking.

## Results (p50 median across rounds; see summary.txt)
| cell | ctrl ms | new ms | delta |
|---|---|---|---|
| CUDA geo | 387.5 | 383.8 | -0.9% |
| CUDA trk | 867.9 | 858.0 | -1.1% |
| Vulkan geo | 504.1 | 500.4 | -0.7% |
| Vulkan trk | 1100.3 | 1091.2 | -0.8% |

Stage-level: CUDA stage2_point_head -4.7 ms geo / -7.9 ms trk (the
island's target); Vulkan point head -0.4 geo / -6.6 trk. Vulkan
stage3_refiner +14.4 ms geo is loaded-day noise (refiner untouched by
this change; trk shows +4.3). End-to-end deltas sit near the loaded-day
noise floor (~1-3%).

## Verdict
WEAK POSITIVE — kept. The island is opt-in (`--f16-act`), gate-green,
default path bit-exact, and the point-head stage delta is consistently
negative on CUDA. No claim of a large end-to-end win on loaded-day numbers.