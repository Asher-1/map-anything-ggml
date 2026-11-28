# lev13 vk-4: Vulkan refiner conv0 indices on device — POSITIVE (ggml patch 0014)

Date: 2026-11-25. The last cheap lever of the lev13 Vulkan series. The
full GPU-side hashmap port (the CUDA patch-0009 twin) remains a
multi-session project; this round extracts its largest SINGLE-LEVEL win
without any hashmap.

## Step 1: upload microbench FALSIFIES the per-call hypothesis

Production `refiner_upload` = 43.96 ms for ~53 MB (~1.2 GB/s) looked like
per-call overhead: the non-CUDA path issues 47 independent
`ggml_backend_tensor_set`, and `ggml_vk_buffer_write_2d` on a device-local
buffer does temporary-context + staging-memcpy + submit + waitForFences
PER CALL (ggml-vulkan.cpp ~8804-8838).

`tests/upload_vk_bench.cpp` (47 production-shaped tensors, teaser GB_TRACE
caps, dedicated device buffer, no graph) measured (upload_microbench.txt):

| arm | p50 ms | GB/s |
|---|---|---|
| 47-set pageable (production mirror) | 4.911 | 10.80 |
| 1-set pageable (same bytes, one blob) | 4.896 | 10.84 |
| 47-set pinned (vk host buffer) | 4.904 | 10.82 |
| 1-set pinned | 4.897 | 10.83 |
| 47-set prefix (alive only, −5.5% bytes) | 4.654 | 10.79 |

All arms equal: the fence round trip costs MICROseconds; upload is
bandwidth-bound at ~10.8 GB/s (PCIe ceiling). Merging calls, pinning, or
prefix-only are all dead levers. The 43.96 ms = 6 uploads (S=2 frames x 3
refiner iters) x ~7.3 ms. **The lever is BYTES.**

## Step 2: level 0 needs no hashmap — patch 0014

Byte audit: `b_idx[0]` (level-0 conv neighbor indices, N0*27 ints) is
28.3 MB = 53% of the upload traffic. Level 0 is the DENSE pixel grid
(slot t = pixel (r,c) at z=bins[t]), so its 27-way submanifold probe is a
pure function of the 1 MB z-bin array — a direct array read, no hashmap
(the host fill already exploited this; the insight is that the GPU can
run the SAME probe).

Patch 0014 (additive, 4 files, Vulkan-only):
- `vulkan-shaders/refiner_conv0.comp`: one thread per (pixel, k) probe,
  integer math, layout contract in the docstring (iron rule #4);
- `vulkan-shaders-gen.cpp`: `refiner_conv0` variant;
- `ggml-vulkan.cpp`: pipeline + `vk_refiner_conv0_push_constants` +
  exported `ggml_vk_refiner_conv0()` — synchronous compute-queue submit,
  same fence protocol as buffer_write, `ggml_vk_sync_buffers` barrier
  before the subsequent graph compute reads the indices;
- `include/ggml-vk-refiner.h`: the API + layout contract (CUDA-refiner.h
  twin style).

Builder (src/vggt_graph.cpp, normal commit): `vk_conv0()` knob
(Vulkan-only, `MAPGGML_NO_VKCONV0=1` ctrl); graph B gains a {N0} I32
`b_zbin0` input; the host conv0 fill is skipped; upload sends 1 MB z-bins
+ calls the kernel instead of the 28 MB index tensor. `b_idx[0]` stays an
input leaf written by the kernel before each compute (one compute per
write — pitfall #16 safe). CPU/CUDA paths untouched.

## Numeric identity

Integer-only probe, bit-identical to the host formula by construction.
Verified: teaser 512 S=2 f16, vk_conv0 on vs `MAPGGML_NO_VKCONV0=1` —
**7/7 outputs byte-identical** (conf/depth/local_points/points/pose/
pose_raw/scale). (First comparison showed false DIFFs: the shell loop
compared `vk4a_off.vk4a_on.<name>` — basename carried the prefix; the
files were identical all along.)

## Gates: 30/30 PASS

- kart matrix (gate_kart.log): 9/9 (f16/f32/q8_0 x CPU/CUDA/Vulkan)
- kart f16act (gate_kart_f16act.log): 6/6
- teaser matrix (gate_teaser.log): 9/9
- teaser f16act (gate_teaser_f16act.log): 6/6

## Same-load A/B (loaded day, teaser 512x512 S=2, f16)

3 rounds alternating ctrl/vk, repeats 7 warmup 2 (ab_{geo,trk}_r{1,2,3}_*.json):

| run | ctrl P50 (3 rounds) | vk P50 (3 rounds) | Δmed |
|---|---|---|---|
| geometry | 344.8 / 341.2 / 343.0 | 315.9 / 320.0 / 320.1 | **−23.0 ms (0.933x)** |
| tracking | 982.7 / 840.9 / 846.9 | 936.3 / 819.2 / 823.7 | **−23.2 ms (0.973x)** |

Every vk round beats every ctrl round. (The ctrl baseline today is ~343
vs 397 at vk-2 archive time — loaded-day absolute drift; the alternating
delta is the load-independent number.)

Per-phase evidence (perf_vkconv0.log, --timing):
- refiner_upload 43.96 → **27.24 ms** (−16.7, the 28.3→1 MB swap x6)
- refiner_fill_conv0 9.12 → **0.01 ms** (host fill deleted)
- refiner_host_idx 52.64 → 42.97 ms

## Patch acceptance (iron rule #1)

replay-cmp protocol (the combined `git apply --check --reverse` is invalid
for overlapping hunk contexts, see lev13_vk2_ph16): fresh tree from HEAD +
0001..0014 applied in order → **21/21 files byte-identical** to the real
worktree (0010's "Reversed patch" notice is the known --forward new-file
false positive).

## Remaining gap / full GPU-idx feasibility (vk-4 assessment)

Post-vk-4 Vulkan refiner host+upload floor ≈ 43 (host idx) + 27 (upload)
= 70 ms; the pooled levels 1-4 still build bins/slots on the host. The
full CUDA-0009-style Vulkan port needs: bins_raw/bins_sub kernels + a
device min/max readback, 4x pool_level kernels with per-level n_alive
readbacks (first-touch order is part of the numeric contract), the
gen-stamped direct-address table (or a GPU hashmap), and the fill kernels
— each with its own layout/identity probes. Estimated multi-session
engineering; the conv0 slice shipped here was the only level tractable
without a hashmap. Next-best Vulkan levers after this: F16 coopmat GEMM
path for the backbone (vk-3 showed the encoder island is flat while
GEMMs stay F32) and the phead finest conv (compute-bound, lev12-C).

## lev13 cumulative (Vulkan geometry, loaded-day deltas)

| lever | Δmed geo | Δmed trk | status |
|---|---|---|---|
| vk-1 GN tree | −55.4 | −70.0 | shipped (builder) |
| vk-2 patch 0013 + phead F16 | −22.6 | −20.3 | shipped |
| vk-3 encoder island re-probe | −0.3 | — | flat, opt-in kept |
| vk-4 conv0 device idx (0014) | −23.0 | −23.2 | shipped |

Vulkan geo P50 today: **320 ms** (472.6 at lev13 start; ~0.68x of the
start, loaded-day absolute numbers drift — the deltas are the evidence).