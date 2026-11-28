# lev12 lever B: Vulkan GET_ROWS flat 16B-chunk gather — POSITIVE (ggml patch 0012)

Date: 2026-11-25. Lever B from the post-lev11 gap analysis ("Vulkan
GET_ROWS coopmat, +108 ms still open"). The original "coopmat" framing
was a misnomer: GET_ROWS is a pure gather, not a GEMM — coopmat does not
apply. Per-op profiling (§5.11) had already corrected the hypothesis to
bandwidth-bound gather. This round localizes the REAL mechanism one
level deeper and fixes it.

## Mechanism: narrow-row lane waste, not DRAM bandwidth

get_rows.comp maps `local_size_x = 512` threads onto `ne00` columns
(dispatch elements = {ne00, ne10 capped 65535, ne11*ne12}). The pi4
refiner's gather rows are C=32..128 channels wide:

- lvl0 (C=32 f16): only 32 of 512 lanes active (94% idle), each active
  lane copies 2 bytes;
- the §5.11 "already grid-stride, NOT dispatch" conclusion was about the
  workgroup-COUNT cap — the per-workgroup lane utilization was never
  examined.

Microbench (tests/get_rows_vk_bench.cpp, pi4 kart shapes R=27*N, ~70%
valid random rows + 30% sentinel, bit-exact check vs host):

| shape | C | dst MB | scalar ms | scalar GB/s |
|---|---|---|---|---|
| lvl0 | 32 | 453 | 1.378 | 657 |
| lvl1 | 64 | 226 | 0.599 | 757 |
| lvl2 | 128 | 113 | 0.304 | 746 |
| lvl3 | 256 | 57 | 0.120 | 945 |
| lvl4 | 512 | 28 | 0.061 | 936 |
| **lvl0-wide-ctrl** | **512** | **453** | **0.661** | **1371** |

The wide-row control moves the SAME 453 MB 2.08x faster — the bottleneck
is the lane mapping, not DRAM bandwidth (f32 arm: lvl0 1064 GB/s already
near peak because 4B/lane wastes less).

## Fix: ggml patch 0012 (additive, 3 files)

`get_rows_vec.comp`: the x dimension covers rows*chunks-per-row densely;
every lane copies one uvec4 (16B) through aliased buffer views (the same
idiom as A_TYPE_PACKED16). f16: 8 halves/lane, f32: 4 floats/lane.
Selection gate in ggml_vk_op_get_pipeline: src type == dst type ∈
{F16, F32}, contiguous rows, row bytes % 16 == 0, tensor offsets 16B
aligned, 2D idx — every other layout keeps the scalar path unchanged.
`MAPGGML_NO_GET_ROWS_VEC=1` forces scalar (same-binary A/B knob).

Microbench after (all EXACT):

| shape | scalar ms | vec ms | speedup |
|---|---|---|---|
| lvl0 | 1.378 | 0.611 | **2.26x** |
| lvl1 | 0.599 | 0.359 | 1.67x |
| lvl2 | 0.304 | 0.187 | 1.63x |
| lvl3 | 0.120 | 0.071 | 1.69x |
| lvl4 | 0.061 | 0.039 | 1.56x |

## Gates

- Vulkan full fleet (gate_vulkan_all.log): 16/19 PASS. The 3 FAILs
  (vggt_omega f16 depth med 0.00576 vs 0.005, vggt_omega q6_K 0.02718 vs
  0.01, vggt q8_0 0.01634 vs 0.015) are BIT-IDENTICAL under
  MAPGGML_NO_GET_ROWS_VEC=1 ctrl — 0012 has ZERO effect on those models
  (their gathers, if any, never meet the vec selection gate); pre-existing
  threshold drift, NOT a 0012 regression.
- pi4 f16act tier (gate_vulkan_pi4_f16act.log): 6/6 PASS (kart frames,
  geometry + tracking).
- Production path confirmation (GGML_VK_PERF_LOGGER, kart 512 S=2
  --tracking --f16-act): GET_ROWS total 116.18 ms (ctrl) -> 77.64 ms
  (vec), -33%.

## Same-load A/B (loaded day, teaser 512x512 S=2, f16 --f16-act)

3 rounds alternating ctrl/vec, repeats 7 warmup 2, geo + tracking
(ab_{geo,trk}_r{1,2,3}_{ctrl,vec}.json):

| run | ctrl P50 (3 rounds) | vec P50 (3 rounds) | Δmed |
|---|---|---|---|
| geometry | 489.6 / 499.7 / 495.5 | 458.0 / 462.3 / 460.4 | **−35.2 ms (0.929x)** |
| tracking | 1078.4 / 1096.2 / 1078.7 | 1052.4 / 1036.5 / 1037.1 | **−41.6 ms (0.961x)** |

Every vec round beats every ctrl round — the gain is load-independent.
Matches the per-op prediction (GET_ROWS −38.5 ms/run on kart; teaser
geometry slightly less gather-heavy). Vulkan geo now ~460 ms loaded-day
(was ~500 at vk16); the remaining Vulkan gap is the deep-level coopmat
GEMM + host idx phase.

## Decision: POSITIVE, shipped as patch 0012

Default-on (selection gate is layout-safe; every non-qualifying gather
keeps the scalar path bit-identical). Knob MAPGGML_NO_GET_ROWS_VEC=1
retained for A/B. CUDA/CPU untouched (Vulkan-only files).

## Patch acceptance (iron rule #1)

0012 forward-applies on a clean HEAD+0001..0011 worktree and
reverse-checks clean; the patched files in the real worktree are
byte-identical to the clean-stack result. (The combined
`git apply --check --reverse *.patch` invocation checks each patch
against the CURRENT worktree independently — files touched by two
patches (norm.cu <- 0005+0011) make that combined check fail by
construction; per-patch + clean-stack forward is the valid acceptance.)