# lev4 — CUDA batched-async refiner upload: same-load A/B (2026-11-23, loaded-day)

## Change (repo-side only, NO ggml patch)
`upload_refiner_indices` (vggt_graph.cpp): the generic path issues 45
`ggml_backend_tensor_set` calls per refiner iteration, each a
cudaMemcpyAsync + cudaStreamSynchronize round trip on cudaStreamPerThread.
All ggml CUDA buffer ops share that stream, so the CUDA branch now batches
all copies async and syncs ONCE at the tail — the sync still completes
before run() launches graph compute on the backend main stream (same
ordering guarantee as the per-set syncs). Also extends MAP_CUDA_HOSTPIN
page-locking from conv0/feat to ALL index sources (pool idx/inv, pooled
conv idx, up idx, cond idx). `MAPGGML_SYNC_UPLOAD=1` restores the legacy
path (used as the A/B ctrl — same binary, no control-identity risk).
Vulkan/CPU paths unchanged.

## Verification
- Bit-exact: new vs legacy depth md5 identical on kart frames
  (cd55776996a1fac7ac63124e0e32b296); Vulkan kart f16act still
  ed4e60a8b00b10e1f0688e6b1769f718; teaser f16act 5a9312726e63373d...
- Gates: gate_matrix_pi4_lev4{,_f16act,_teaser,_teaser_f16act}.log —
  kart 9/9 + 6/6, teaser 9/9 + 6/6, all PASS.
- Full ggml patch set (0001-0006+0008) reverse check OK (untouched).

## A/B (3 alternating rounds, repeats 7 warmup 2, 512x512 S=2, teaser
## frames, loaded-day; default geometry path + tracking; see summary.txt)
| cell | ctrl ms | new ms | delta |
|---|---|---|---|
| CUDA geo | 385.1 | 381.8 | -0.9% |
| CUDA trk | 861.5 | 861.7 | +0.0% |

refiner_upload: 21.3 -> 19.1 ms geo (-2.2), 21.8 -> 19.7 trk (-2.2).

## Verdict
WEAK POSITIVE — kept (bit-exact, gate-green, no downside). Honest
finding: the upload phase is DMA-VOLUME-bound (~45 MB of int32 indices
per iteration x 6 iterations), NOT sync-round-trip-bound — removing 44
of 45 syncs only bought ~2 ms. The remaining host cost (refiner_host_idx
~50-58 ms: serial first-touch slot numbering + OMP index fill) was already
optimized in earlier rounds (z-domain shrink, tail-only sentinel fill,
parallel-first-touch measured slower); no further compression found
without changing the index dtype (ggml get_rows requires I32) or moving
slot construction to the GPU (major port, out of scope).