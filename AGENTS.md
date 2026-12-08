# AGENTS.md — cpp_ggml multi-model end-to-end inference: extension guide and iron rules

> Audience: AI agents / developers extending this repo with new models
> (the VGGT paradigm: DINOv2-style encoder + globally-attentive decoder +
> multiple output heads) into ggml C++ end-to-end inference.
> This file records only **field-proven** rules; implementation details live
> in `cpp_ggml/FEATURE_PARITY_AUDIT.md` (alignment status and the
> cross-model metric table), and the per-model `benchmarks/results/*/`
> reports.

---

## 0. Five iron rules (violating any of them means redoing the work)

1. **Every change to third_party/ggml must go through a git patch**
   (`cpp_ggml/third_party/ggml-patches/NNNN-*.patch`, applied idempotently
   at CMake configure time by `scripts/apply_ggml_patches.sh`).
   Hand-editing the vendored ggml sources is forbidden. Since 2026-12-08
   the stack is SEVEN patches — `0001-ggml-generic-kernels` (kernels every
   model may execute), `0002-ggml-pi4-refiner-and-submconv` and
   `0003-ggml-pi4-refiner-pool-and-tc-bias` (both pi4-only, CUDA-only),
   `0004-ggml-generic-pad-replicate` (generic, CUDA-only: a third
   `GGML_OP_PAD` mode for REPLICATE rings, pitfall #48),
   `0005-ggml-generic-f16-gemm-fp32-accum` (generic, CUDA-only, OPT-IN via
   `MAPGGML_F16_GEMM_ACC32`: FP32 accumulation for F16 x F16 GEMMs,
   pitfall #49),
   `0006-ggml-generic-im2col-adjacent-iow` (generic, CUDA-only, BIT-EXACT:
   one block owns 4 adjacent iow so the 9x window reuse reaches L1,
   pitfall #50) and
   `0007-ggml-generic-convt-gemm` (generic, CUDA-only, NOT bit-exact:
   k==s==2 conv_transpose as 4 cuBLAS GEMMs + a phase scatter, pitfall #50);
   all are applied for every build, the split is organisational. The former 21
   per-lever patches are archived verbatim in
   `ggml-patches/archive-2026-11-27_per-lever/` (not applied); code comments,
   reports and this file still cite them as lever ids — the old-number ->
   new-patch table is `ggml-patches/README.md`. A NEW ggml change is appended
   as `0008-<generic|pi4>-*.patch`; never hand-edit 0001..0007
   (regenerating them means re-running the line-level splitter documented in
   the README).
   Verification:
   for a SINGLE patch, inside `third_party/ggml`
   `git apply --check --reverse ../ggml-patches/NNNN-*.patch` passing
   <=> that patch's diff matches the worktree. Once patches STACK (a
   later patch edits an earlier patch's lines) the per-patch reverse
   check FAILS for the earlier one and `--check` over `*.patch` does
   NOT simulate sequential application — the authoritative check is a
   temp worktree from HEAD + full-stack `--3way` replay (the canonical
   applier's mode; plain `git apply` hits context drift) + byte-for-byte
   `cmp` of every touched file (pitfall #32b) — canned as
   `bash scripts/verify_ggml_patch_stack.sh`, which additionally requires
   ZERO patches skipped (a skipped patch's NEW files never appear on a
   fresh worktree; pitfall #40). The repo's own code
   (`src/*.cpp`) is committed normally and does not go through patches.
2. **No gate, no "done".** An integration counts as done only when the
   full five-piece suite passes: the gate matrix (quantizations x backends)
   + the official-protocol bench + (if the paper defines one) the paper
   protocol eval + the real-scene reconstruction comparison + the speed
   comparison. Numbers must be measured on both sides (official torch vs
   cpp); quoting one side or upstream prose is forbidden.
3. **The comparison protocol must be aligned item-by-item with the baseline
   implementation** (scale alignment, masks, resolution, sampling window).
   This repo's reconstruction comparisons always use avg_dis scale
   alignment + view0-frame point clouds (the pi3 family takes depth from
   `local_points[...,2]`, the vggt family from its dedicated depth head).
   Skipping the alignment makes even the torch reference "fail" (pi3x once
   showed a bogus AbsRel of 0.52 this way).
4. **Layout first**: before writing any numeric comparison, write both
   sides' tensor memory layouts verbatim in the script docstring (pitfall
   #10: ggml's fastest axis is ne[0]; the numpy equivalent of {W,H,C,S} is
   (S,C,H,W); for square grids the flat torch/cpp bytes coincide, which
   hides axis errors).
5. **Chain of numeric evidence**: every conclusion needs dump/replay/
   identity-probe support; a self-contradiction like "corr ~0 but the final
   corr is 0.9999" means the comparison script's layout is wrong, not the
   model.

---

## 1. Unified architecture (registry pattern, same as mapanything)

```
src/graph_builder.hpp   IGraphBuilder interface + the unified ModelOutputs struct
src/vggt_graph.cpp      one Impl per model + static RegisterBuilder at the file bottom
src/gguf_loader.cpp     per-architecture metadata branch keyed on general.architecture
src/cli.cpp             arch-agnostic: read inputs -> builder.build -> compute ->
                        write .pose/.depth/.conf/... files per ModelOutputs family
```

- Each builder = `struct XImpl : IGraphBuilder` plus, at the file bottom,
  `static RegisterBuilder g_reg_x("arch_name", []{...});`.
  New models **add** an Impl and a registration; modifying the public
  behavior of existing Impls is forbidden (backward compatibility).
- Output contracts come in **three** families (where cli.cpp writes files);
  within a family the file names are identical:
  - vggt family: `pose.bin` = pose_enc (S,9), `.depth.bin`,
    `.depth_conf.bin` (+ `.points.bin`/`.points_conf.bin` for vggt-1b's
    point head, + `.text_embedding.bin` for the omega text variant);
  - pi3 family: `pose.bin` = row-major c2w 4x4 (translation at flat
    3/7/11!), `.local_points.bin`, `.conf.bin`, `.depth.bin` (= the
    local_points camera-z; the pi3 family has no dedicated depth head and
    the CLI writes it so downstream viz/npz work uniformly),
    `.points.bin`, `.pose_raw.bin` (pi3x/mapanything also write
    `.scale.bin`; mapanything also `.mask.bin`);
  - dust3r family: no pose (pair-wise; both pointmaps in view1's frame),
    `.local_points.bin`, `.conf.bin`, `.depth.bin`, `.points.bin`.
  A new model must fall into one of these families or explicitly extend
  ModelOutputs + the cli write-out branch. Token-consuming models (decoders
  built on top of the backbone tokens, e.g. QuerySplat) do not need a dump
  build: construct the runtime with `RuntimeOptions::expose_tokens = true`
  and read `VGGTOutputs::cached_tokens` (cached layers {2C, Nagg, S} f32
  appended in cached_layer_idx order) plus `patch_token_start` — available
  in every production build.
- Shared components (encoder/rope/decoder/attention_v/block_v) are reused
  through inheritance (Pi3XImpl : Pi3Impl). Changing a shared component
  requires re-running the gates of **all** models.

## 2. New-model onboarding (ten steps, each with acceptance)

| Step | Artifact | Acceptance |
|---|---|---|
| 1. Source repo as submodule | `third_party/<model>-src/` | registered in `.gitmodules` + `check_submodules` probes for key source files (an empty leftover directory does not count); never hand-edit submodule content |
| 2. Checkpoint | `models/pytorch/<model>/` | HF/official download, record the source |
| 3. Converter | `scripts/convert_<model>_to_gguf.py` | dry-run enumerates every key; verify the type distribution with gguf.GGUFReader (see §3) |
| 4. Builder | a new Impl in `src/vggt_graph.cpp` | the whole graph runs (518x518 S=2 smoke) |
| 5. Spy reference | `scripts/spy_torch_<model>.py` | hook the official intermediates (leaf modules + counters, see pitfall #8) |
| 6. Gate | `scripts/e2e_gate_matrix.sh <arch>` | the model's quant set (f16/q8_0 + at most ONE measured K tier: q6_K for omega/pi3x/dust3r, q5_K for pi3/mapanything, none for pi4/vggt-1b; no model ships an f32 GGUF) x CPU/CUDA/Vulkan all PASS; thresholds calibrated to that model's noise floor and written into the cmp_gate_matrix.py comments; on the CPU backend the encoder's quantized weights are staged as F32 via `cpu_dequant_prefixes()` in the builder (pitfall #45 — add the prefix for a new arch and A/B it) |
| 7. Official bench | `scripts/bench_official_eth3d.py --arch <arch>` | two-sided metric-level parity (130 sets, or 10 first) |
| 8. Paper protocol (if any) | `scripts/eval_pi3_paper_eth3d.py --arch` | two-sided delta < 1e-2; pin the paper numbers when possible |
| 9. Launcher | the `model_info` registry in `run_mapggml.sh` + CKPTS in `scripts/download_pytorch_ckpts.py` | `./run_mapggml.sh demo --models <alias> --dry-run` prints the whole chain; infer/gate/bench pass for the new alias |
| 10. Report | `charts/<model>/` + `results/<model>/` | 3 recon figures + 4 statistical charts + an illustrated report (reuse `compare_reconstruction_pi3x.py --arch` / `compare_reconstruction_vggt.py` / `plot_charts_model.py --arch`) |

Shared tooling (do not reinvent):
`bench_latency.py` (CLI steady-state latency),
`bench_torch_pi3x.py --arch {pi3,pi3x,vggt1b,mapanything,dust3r}` (official
torch baseline, incl. --tf32/--device cpu),
`cmp_gate_matrix.py <arch> <prefix> <quant> [ref] [S H W]` (gate
comparison, branching per arch; ref overrides the session cache path),
`eval_cpp_cli.py` (WAI data/metric helper), `make_predictions_npz.py`
(detects the vggt/pi3/dust3r family contract automatically),
`run_mapggml.sh` (one-click launcher; the model registry is the single
source of truth).

## 3. Converter iron rules (already trodden flat by the existing converters)

- Runtime **drift guard** for the `QTYPES` table: query
  `ggml_type_size/ggml_blck_size` from the loaded libggml via ctypes and
  assert (q8_0's tsize was once written as 20 -> undersized buffers ->
  SIGSEGV inside quantize_row_q8_0_ref).
- `_LINEAR_PAT` must list the `.attn.q/.k/.v.weight` tensors **after the
  qkv split** (missing them -> the attention Linears silently stay F32;
  symptom: the f16 and f32 gguf outputs have identical md5).
- `coerce()` must live inside main() (module level cannot see args); f16
  needs an explicit `t.half()` branch; **everything non-Linear stays F32**
  (token/pos_embed/norm weights in F16 break concat types or precision).
- Quantization skip condition: `t.shape[1] % blck_size != 0` (heads with an
  odd row width stay float).
- Fused-qkv splitting and multimodal-weight dropping (images-only) are
  listed explicitly in the key map.

## 4. High-frequency builder pitfalls (ordered by how often they bit)

1. **`ggml_view_4d` has no nb0** (the innermost axis is implicitly
   contiguous; signature nb1/nb2/nb3/offset, offset last). Bitten four
   times (dpt_vggt, pi3 linear_pts3d, pi3x rep_pad2, the metric kn/kr read).
2. **`ggml_set_input()` only marks, it does not upload data** — every input
   tensor must be `ggml_backend_tensor_set()` in the static upload block
   (pi3x missed the decoder rope tables -> the whole decoder had no
   positions -> rot stuck at 24.85°).
3. **torch GroupNorm defaults to affine=True** — after a GN you must
   mul/add the per-channel weight/bias; broadcasting only works with
   `ne[0]==1`: reshape (C,) into `{1,1,C,1}`; hidden-dim GN is 2C.
4. **Per-head rope tables must be filled looping over the head axis**
   ([row*nh+h]*dh layout; writing only head0 leaves 7/8 of the heads
   position-less). Identity probe: the token at position (0,0) must have
   rope(k)==k — check the identity rows first.
5. **Diff every hand-written static table against the tensor shape formula
   one-to-one** (uv_table once had the channel fastest while the tensor
   expected x fastest, scrambling coordinates with channels).
6. **Row-major c2w translation sits at flat 3/7/11** (last column), not
   12/13/14.
7. **Incremental cmake may reuse stale objects**: verify with
   `strings bin/vggt-cli | grep <new-string>`; `grep -c && cmd` short-circuits
   and skips cmd.
8. **gallocr does not allocate non-main-chain nodes**: a dumped node must be
   set_output AND on the main chain expanded by build_forward_expand; an
   isolated view/cont chain never gets allocated -> all-zero mirages. On
   the torch side, hooks on shared modules (e.g. one RoPE2D serving every
   block) need an incrementing counter, otherwise last-write-wins.
9. **Multiple build directories go stale**: after adding a
   builder/registration, build-cpu/cuda/vulkan/dump must **all** be rebuilt
   (debugging only in build-dump = the other backends throw "unknown
   architecture" at runtime).
10. **Layout reinterpretation**: numpy's C-order last axis is fastest <=>
    ggml's ne[0] is fastest; reinterpreting a dump requires reversing the
    axis order (np.fromfile().reshape((d,c,b,a)) corresponds to ne{a,b,c,d}).
11. **`ggml_permute` axis_i is the DESTINATION of source axis i**
    (`ne[axis_i] = a->ne[i]`, ggml.c) — the inverse of numpy transpose.
    Writing numpy-style axes silently scrambles the cont'd buffer (pi4
    convex-upsample mask: cos 0.62 against the official softmax while the
    input weights were cos 0.9999). Derive every permutation from the
    target flat-index formula, then verify with a value-level probe.
12. **`ggml_reshape_*` reinterprets the flat buffer; it never reorders**.
    Before any reshape, the source's fastest axis must already match the
    target's ne[0] semantics — otherwise permute+cont first. Bitten twice
    in one function (pi4 convex-upsample: mask row views need {Ntot,36}
    n-fastest; the phase acc {2,Ntot} c-fastest fed to reshape_4d
    {Npix,2,1,S} folded the channel into the pixel index). A "self-
    consistent" match between two dumps read with the SAME wrong layout
    proves nothing — always anchor against the official formula replay.
13. **C++ `%` truncates toward zero; Python `%` floors**. Porting
    `-H % win` pad math verbatim gives a NEGATIVE pad in C++
    (-64 % 14 = -8 -> pH 56 instead of 70): the pi4 Hiera window grid
    silently shrank 25->16 windows at every win-14/7 block (blk4-15
    cos 0.65) while the divisible stages looked perfect. Write
    `(win - H % win) % win`. The dump SIZE was the decisive evidence
    (3136 rows vs the expected 4900) — check shapes before values.
14. **Read the official control flow, not the module names**. Two pi4
    MotionMask bugs came from assuming structure: (a) the FPN "top-down
    merge" only fires at index 2 (index 3 has previous=None) — merging
    at index 1 too polluted middle (cos 0.156) while fine stayed
    perfect; (b) the upscaling skip adds come BEFORE the norm/activation
    (`up[1](up[0](x) + s1)`), not after — LN(up0)+s1 vs LN(up0+s1) gave
    cos 0.9914 with every weight correct. When a stage diverges but its
    inputs and weights replay bit-exact, diff the OPERATOR ORDER against
    the official forward line by line.
15. **A replay that disagrees with the spy ref is not automatically a
    cpp bug**. Feed the spy's OWN captured input through the official
    module: if that also disagrees with the spy's captured output, the
    reference side is inconsistent (wrong hook point / stale dump /
    different input than assumed) — pi4 up1 "divergence" was exactly
    this, and the replay-vs-replay probe exposed the skip-add order.
16. **gallocr reuses INPUT-flagged leaf buffers after their last in-graph
    consumer** (ggml-alloc.c: the INPUT flag only orders allocation, it
    does not pin bytes). One compute per upload is safe; a microbench
    that computes the SAME graph N times with ONE upload reads round-1
    outputs as round-2 indices (pi4 submconv bench: get_rows illegal
    access, idx head overwritten by f32 activation bits, tail intact —
    the head/tail readback probe is the decisive discriminator). Fix:
    leaf inputs in a dedicated external buffer
    (ggml_backend_buft_alloc_buffer + ggml_backend_tensor_alloc; gallocr
    skips tensors that already have data). Production never hits this
    when indices are re-uploaded every iteration and weights live in the
    model buffer.
17. **Generating a numbered ggml patch: `git diff` with NO pathspec sweeps
    in the dirty diffs of all previously applied patches** (the worktree
    carries 0001+0002+... on top of HEAD). Always
    `git add -N <new files> && git diff -- <only-this-patch's-files>`;
    verify the `diff --git` header list before writing the patch file,
    then `bash scripts/verify_ggml_patch_stack.sh` (RESULT: PASS). The
    worktree now carries 0001+0002+0003, so an unscoped `git diff` would
    sweep all three whole patches into the new one.
18. **Gather kernels have two non-bandwidth bottlenecks** (pi4 patch 0004,
    refiner 253→167 ms): (a) a lossless dtype round trip — ggml_get_rows
    hardwires F32 dst, so f16 activations gathered for an f16 mul_mat go
    f16→f32→f16 (bit-exact but 6.9 ms/pass of convert_unary); the CUDA
    kernels already support f16 dst, only the API blocks it
    (ggml_get_rows_typed is the additive fix). (b) block-dispatch bound —
    one-block-per-row gathers at ~1M blocks hit the GigaThread ~0.6
    ns/block launch rate, NOT bandwidth; f16/vectorizing made it SLOWER
    until an i10 grid-stride loop with grid.x capped at 8192 (numerically
    identity when ne10<=cap). Profile with nsys before optimizing: high
    convert_unary share = round trip; ~1M micro-kernels = dispatch bound.
19. **sed on near-duplicate lines silently hits the wrong branch**: an
    A/B restore sed matched the ternary's FALSE arm (same trailing
    comment as the true arm), inverting CUDA/CPU dispatch — it compiled
    fine and only surfaced at runtime. For temporary code swaps use
    whole-file cp backup/restore or exact-context SearchReplace + Read
    back-verification + a two-backend smoke gate; never sed across
    parallel branches differing only in a comment/constant.
20. **`git checkout -- <file>` restores the INDEX, not your pre-work
    state**: the staged vggt_graph.cpp was the pre-fused old version, so
    every checkout-based A/B "v8 baseline" was actually the OLD binary
    (refiner 392 ms) — the whole "baseline drifts with iteration history"
    alarm was a control-identity error. Verify a control binary BEFORE
    measuring: `strings bin | grep <new-kernel-name>` (method symbols may
    predate the change; pick a genuinely NEW symbol like
    ggml_cuda_submconv_fun) + `git show :0:./file | grep -c <symbol>`.
    After a verified closure, `git add` the correct version so the trap
    cannot recur.
21. **Sentinel pre-fill: fill the TAIL, and never trust monotonicity**:
    assign(capacity, sentinel) over the full host index buffers added
    ~8 ms/iter of memset and ate the upload gain; fill only
    [n_alive, capacity) (the OMP loop overwrites the real prefix). An
    incremental watermark assuming n_alive shrinks monotonically within
    a frame SEGFAULTED — measured counterexample: 106170→113423 between
    iterations. Probe the actual trajectory before writing any
    incremental logic that relies on a runtime trend.
22. **Gen-stamped direct-address tables: decouple allocation from the
    addressed domain, and initialize EVERY level's bounds**: shrinking
    the pi4 da_table z domain to the actual bin span is bit-exact and
    cuts the touched set from 512 MB to L3-scale — but re-assigning the
    table on every span change zeroed hundreds of MB per iteration
    (idx_lvl0 1.7→61.8 ms): allocate once at the hard cap, address the
    Hl*Wl*zdom[l] prefix with the runtime domain. And zdom[0] left
    uninitialized (=0) made find_slot(0, …) always reject, silently
    sentinel-ing every level-0 pool member (only depth/points md5
    changed — the 7/7 md5 check caught it, not the gate metrics).
23. **Order-preserving parallelization can be a net loss — measure
    before shipping**: a bit-identical parallel first-touch (atomicMin
    earliest-parent + sort by first-touch order + gen dedup + counting
    pass) ran 53 vs 20 ms — the auxiliary-array reset, CAS traffic and
    touched-sort cost more than the serial loop. After the table fits
    in L3 the serial dependent probe chain is already fast; the real
    win was the domain shrink itself (pi4 §5.7).
24. **ggml's type rules for an F16-activation island** (pi4 --f16-act,
    all crashed or silently wrong before being codified): (a)
    ggml_mul_mat ALWAYS returns F32, even f16xf16 — cast the OUTPUT
    back to f16 (output-sized casts are cheap; the historical
    input-sized per-call cast experiment was SLOWER, 176→189 ms).
    Patch 0022 (CUDA only) is the exception: `ggml_cuda_mul_mat_cublas_impl`
    now writes the dst DIRECTLY when `dst->type == compute_type` — the
    builder's `mul_mat_f16()` retypes the result to F16 BEFORE gallocr sizes
    it (gallocr takes the size from the type at allocation time); a non-F32
    dst with a DIFFERENT compute type aborts, Vulkan/CPU still return F32
    and keep the cast (pi4 lev22b: −8 ms of convert + re-cast kernels);
    (b) ggml_add does NOT type-check — dst dup(a), an f32+f16 mix
    asserts in binbcast.cu (nb10 % sizeof(src1_t)); audit every
    ADD/SUB/MUL/DIV for src-type mixes before computing; (c)
    flash_attn_ext requires F32 Q (fattn-common.cuh assert) while K/V
    run f16 natively; (d) CUDA scale.cu is F32-only — to scale an f16
    tensor, fold the factor into a weight/bias instead (exact for
    powers of two) or scale in F32 before the cast.
25. **F16 activations overflow on DINOv2-style outlier channels — scale
    only the residual highway**: pi4's encoder stream measured
    per-channel max p50 1.3 / p99 4030 / max 129739 (2x the f16 max
    65504) → raw f16 goes inf at block 0, all-NaN by block 1. Fix: run
    the highway at x/s (s=4 power-of-two, exact); every branch starts
    with LayerNorm which is EXACTLY scale-invariant, so all branch math
    (ln weights/biases, rope, flash scale, gelu, residual_scales) stays
    in the true domain; fold 1/s into the branch-final linear's f16
    weight AND bias (w16s). Intermediate LN taps leave the scaled
    domain naturally — no exit rescale. Probe the per-channel max
    distribution on the f32 path FIRST (a CPU probe suffices); a
    global-scale design that also rescales biases/flash/gelu is
    needlessly complex and error-prone.
26. **Gate torch-ref caches live in /tmp and get wiped by tmp cleanup**:
    a full-fleet gate then "fails" with FileNotFoundError, not metric
    regressions — classify FAILs before reacting (39/40 were missing
    refs). scripts/regen_gate_refs.sh regenerates all five family refs
    on the CPU system torch (spy scripts auto-fall back to CPU; frames
    must match e2e_gate_matrix.sh: 518 for N-view families, 512 for
    dust3r/omega). pi4's spy is the exception: its FlexGEMM refiner
    ref requires CUDA torch (MAPGGML_PYTHON). mapanything's uniception
    encoder pulls dinov2 via torch.hub — cache the REPO at
    ~/.cache/torch/hub/facebookresearch_dinov2_main (shallow github
    clone; the GnuTLS TLS error is transient, retry) and let the spy's
    offline guard force pretrained=False (the HF checkpoint carries
    every encoder weight; the multi-GB hub download is redundant).
27. **Numbered-patch generation: `git diff` baselines on the INDEX, and
    new hunks must stay out of old hunks' context windows**: the ggml
    submodule index can already be staged to HEAD+previous-patches, so
    a plain `git diff` sweeps them into the "new" patch (0007 once
    carried 0006's whole diff). Generate against a TEMP index:
    `GIT_INDEX_FILE=/tmp/pX.index git read-tree HEAD && git apply
    --cached <prior patches> && git add -N <new files> && git diff --
    <only-this-patch's-files>`. And an insertion point inside an earlier
    patch hunk's 3-line lead/tail context breaks that patch's reverse —
    pick a site outside every existing hunk window (after the rms_norm
    series worked for 0006/0008); a supports_op line that is another
    hunk's context must not be edited even if the edit looks harmless.
    Always finish with the full-set `git apply --check --reverse`.
28. **A probe flag in a COMMENT never reaches the binary — verify
    control identity behaviorally**: `strings bin | grep P8-PROBE`
    returned 0 for BOTH ctrl and new (the disable flag was commented
    code). When the change adds no new symbol (nm -D unusable), run the
    ctrl binary once and discriminate on OUTPUT: ctrl depth md5 must
    differ from new at exactly the expected rounding scale (mean_rel
    ~1e-2 for an f16 island), and new must reproduce its pre-probe md5.
    An env-var A/B toggle (MAPGGML_SYNC_UPLOAD) avoids the whole
    control-binary problem when the change is branch-local.
27. **GPU empty-marker atomics have two compounding traps** (pi4 lev6
    GPU index build, patch 0009): (a) `cudaMemsetAsync` fills BYTES —
    `0x7F` gives 0x7F7F7F7F = 2139062143, NOT INT_MAX (2147483647), so a
    `prev == INT_MAX` empty check silently never fires (n_claimed=0 →
    grid-0 invalid launch). Use -1 / memset 0xFF (byte-correct). (b)
    SIGNED `atomicMin(-1, t) = -1` forever (-1 is the smallest signed
    int) — the empty marker is never replaced and EVERY thread claims
    (n_claimed == n_parents). Use UNSIGNED atomicMin: 0xFFFFFFFF =
    UINT_MAX > any t >= 0, and the returned prev reinterpreted as int
    == -1 still detects empty. Decisive evidence was a prev-value dump
    (prev0=2139062143 exposed (a); t0/t1 same cell both prev=-1 exposed
    (b)). Also: a kernel that reads a per-slot coordinate array must
    special-case any level whose coords are IMPLICIT (level 0 slot t ==
    pixel t; only slot_z materialized) — reading the unmaterialized
    slot_r/c gives uninitialized memory (up3 fully wrong while 36 other
    index buffers were bit-exact).
29. **Exactly-half-zero output = tile arithmetic vs instruction shape,
    not a race** (pi4 lev7 tc submconv): rel mean EXACTLY 0.5 on every
    Co>=64 shape survived six falsified hypotheses (buf-parity race,
    register spill, guard hoisting, 3D-acc miscompile, atomicAdd,
    B-load form; full SASS audit clean) because the real bug was
    `(Co+63)/64` tiles with a 64-stride while mma m16n8k16 x 4 ntt
    covers only 32 cols — the upper half was never written. The Co=32
    shape "worked" and masked it, and the HALF-WORK faked deep perf
    wins (1.65x/1.25x evaporated after the fix: real 0.87x/0.43x).
    Check the coverage arithmetic against the instruction's N BEFORE
    suspecting races/compiler; and print EVERY variant's rel in a
    multi-variant bench (the broken ones' rel was computed but never
    shown). Related: a summation-order change (mma vs scalar FMA) is
    run-to-run deterministic yet flips chaotic tracks at depth
    discontinuities (105/515k tracks_3d > gate in the f16act tier,
    max 1.77->3.74) — precision tiers whose gate floor was calibrated
    to one summation order keep that order (`!f16a()` guard); the
    default tier's wider floor absorbs the same perturbation.
30. **F16-island reuse and A/B harness traps** (pi4 lev8 dec16):
    (a) reusing a scaled-highway helper (w16s 1/s folding in proj/fc2)
    at s=1 silently attenuates every residual branch 4x — depth med_rel
    0.29 vs the ~1e-2 f16 floor exposed it before any gate; the scale
    domain must be a PARAMETER (highway flag) flipped at every folded
    weight/bias, not just the entry/exit casts. Probe the residual
    per-channel max first: the pi4 decoder stream is tame (global max
    5.74 vs the encoder's 129739) -> s=1, no folding at all. (b) An
    f16-activation perturbation lands on the TIGHTEST-floor tier first:
    default-on dec16 failed ONLY CUDA-f32 tracks_3d (3.49 > 2.6) — the
    fp32-faithful weight tier keeps the F32 path (dtype != "f32" guard),
    f16/q8_0 floors absorb it. (c) `MAPGGML_NO_X=""` still disables —
    getenv != nullptr treats empty-but-set as on; the A/B "on" arm must
    UNSET the variable. (d) `pkill -f bench_latency.py` kills only the
    python child; the parent bash loop survives and launches the next
    iteration, silently overlapping the re-run (on-arm p50 faked to
    ~500 ms) — kill the process group or drain the loop, verify with ps.
31. **Island scope, type-aware dump reads, control identity** (pi4 lev9
    ph16): (a) conv helpers SHARED with other graphs (tracking t0/t1
    reuse conv1x1_p/conv_residual/conv3x3_rep on F32 streams) leak F16
    outputs into F32 downstream (ggml_add type-mix assert) — scope the
    island with a build-time member flag set ONLY while the target
    graph is constructed; grep every helper call site before enabling.
    (b) dump-build read loops must be type-aware (F16 tap: ne*2 bytes +
    ggml_fp16_to_fp32); blind ne*4 reads trip the backend nbytes assert
    — and the pattern existed at TWO sites, fixing one still crashed.
    (c) md5 control identity must MATCH warmup/repeats: the refiner
    capacity history depends on the repeat configuration (warmup1/
    repeats3 depth DIFFed the warmup2/repeats7 archive while pose/conf
    stayed SAME). (d) post-CUDA-graph nsys attribution: host gaps <2 ms
    break gap segmentation — group kernels by graphNodeId>>32 (graph
    ID) and identify each graph by its kernel signature.
32. **Single-block reduction occupancy, stacked-patch verification,
    control-archive knob state** (pi4 lev10 GN-mb + im2col-f16-src):
    (a) a one-block-per-group reduction (group_norm_t) is an OCCUPANCY
    catastrophe at groups=1: pi4 phead {512,512,32} f16 = 1824 us vs a
    ~50 us bandwidth bound; groups=2 on the same shape = 930 us (exact
    halving = linear occupancy proof). Fix = deterministic multi-block
    partials (float2 single-pass E[x^2]-mean^2, f32 accum, thread0
    serial-sum -> normalize, NO atomics -> run-to-run deterministic;
    3 traversals replace 5, no intermediate half rounding so precision
    IMPROVES). Microbench the shape BEFORE integrating (29x here).
    (b) stacked patches: 0011 edits 0005's lines -> per-patch
    `git apply --check --reverse` FAILS for 0005 and multi-file --check
    does NOT simulate sequential application; verify via a temp
    worktree from HEAD + full-stack --3way replay + byte cmp, and make
    the applier skip "reverse-fail AND forward-fail" as superseded
    (else --3way mis-reapplies). (c) a control ARCHIVE's knob state must
    be confirmed before md5 identity: /tmp/p4_ph16_off7 was PH16-OFF
    (lev8), not lev9-default — the new binary needs ALL island knobs
    off (NO_PH16+NO_GNMB+NO_I2C16) to reproduce it 4/4 SAME.
33. **A backbone F16 island can be net-negative through a downstream
    data-dependent sparse refiner — measure END-TO-END, not per-stage**
    (pi4 lev11, reverted): decoupling the encoder F16 island from f16a()
    to default-on (dec16/ph16 pattern) saves stage1 ~5 ms (nsys: the F32
    encoder GEMM cutlass s1688gemm is the main graph's biggest kernel,
    6.58 ms/frame) and passes gate 30/30, BUT the f16 depth perturbation
    (med_rel ~1e-2, points cos 0.997 vs the usual 0.9996) spreads points
    into MORE unique voxels -> n_alive exceeds the persistent gb_caps ->
    graph B REBUILDS every iteration (refiner_build_b 0.54 -> 9.31 ms) +
    bigger submconv (+18..78 ms stage3). Same-load ALTERNATING A/B: net
    geometry +59.79 ms (0.80x), tracking +53.75 ms (0.93x); a quiet run
    still nets +9.5 ms. dec16/ph16 were positive because their
    perturbation is smaller AND they sit downstream of the encoder; the
    encoder's outlier-driven s=4 highway rounding propagates through the
    decoder into the voxel grid. This ALSO unifies the f16act
    net-negative beyond the scalar-refiner guard. REVERTED (enc16 =
    f16a() restored); encoder island stays OPT-IN (--f16-act). A single
    sequential ctrl->on run first misread the +67 ms as load noise —
    alternating arms are mandatory. See §5.17. **SUPERSEDED by lev12-D
    (§5.18, pitfall 34)**: the churn was a property of the then-current
    capacity policy; under the monotonic gb_caps it no longer reproduces
    and the island is net POSITIVE (geo −11.9 ms) — now default-on.
34. **A negative verdict whose mechanism lives in another subsystem
    EXPIRES when that subsystem changes — re-probe with telemetry
    before trusting it** (pi4 lev12-D): lev11 rejected the encoder F16
    island because graph B rebuilt every iteration (pitfall 33). A later
    capacity-policy change (monotonic gb_caps = max(old, alive*1.1+1))
    silently removed that mechanism; the rejection stayed quoted for a
    round, leaving −12 ms on the table. Telemetry-first: two GB_TRACE
    runs (kart + teaser, island on/off) showed ONE rebuild and <0.2%
    n_alive difference — the premise falsified BEFORE any optimization
    was written, and the "stabilization" lever (GB_HEADROOM) turned out
    to have nothing to fix. When reviving a reverted lever, re-measure
    its NEGATIVE mechanism first, not its positive gain.
35. **"Bandwidth-bound, not dispatch" must check per-workgroup LANE
    utilization, not just workgroup COUNT** (pi4 lev12-B, patch 0012):
    Vulkan get_rows.comp maps local_size_x=512 lanes to ne00 columns;
    pi4's refiner gathers have C=32..128, so lvl0 ran 32/512 lanes
    (94% idle, 2 B/lane) while the §5.11 profiling had only verified the
    65535-workgroup cap + grid-stride and concluded "bandwidth-bound".
    Discriminator microbench: a WIDE-row control (C=512, same bytes)
    ran 2.08x faster -> lane waste, not bandwidth. Fix = flat 16B-chunk
    uvec4 mapping (get_rows_vec.comp, aliased buffer views), gated to
    same-type F16/F32 + contiguous + 16B-aligned rows + 2D idx so every
    other gather stays scalar bit-identical: f16 lvl0 2.26x, production
    GET_ROWS 116.2→77.6 ms, A/B geo −35.2 ms / trk −41.6 ms. (GLSL
    `flat` is a reserved interpolation qualifier — name loop vars fid.)
36. **An N-small-uploads "per-call overhead" hypothesis must pass a
    same-bytes 1-call microbench before any batching/pinning work**
    (pi4 lev13 vk-4): 47 tensor_set calls costing 43.96 ms for ~53 MB
    looked like per-call staging+fence overhead (each
    ggml_vk_buffer_write_2d does temporary-context + memcpy + submit +
    waitForFences). A 5-arm microbench (47/1-set x pageable/pinned +
    prefix-only, production-shaped tensors, dedicated device buffer)
    showed ALL arms ~4.9 ms @ 10.8 GB/s — fence round trips cost
    MICROseconds; upload is bandwidth-bound at the PCIe ceiling and the
    43.96 ms was simply 6 uploads. Two planned levers (merge calls,
    pinning) died in one 20-minute bench. The real lever was BYTES:
    b_idx[0] (28.3 MB, 53% of traffic) is a pure integer function of the
    1 MB level-0 z-bin array (dense grid, NO hashmap) — a device probe
    kernel (patch 0014, ggml_vk_refiner_conv0, sync compute submit +
    ggml_vk_sync_buffers barrier, exported-API style like CUDA 0009)
    replaced 28 MB with 1 MB + kernel: 7/7 bit-exact, upload 43.96→27.24
    ms, A/B geo −23.0 ms. Audit which uploaded tensors are DERIVABLE on
    device before optimizing the transfer itself.
37. **Shell A/B comparison harness traps: basename carries the source
    prefix; #ifdef context decides whether new code compiles at all**
    (pi4 lev13 vk-4): (a) `for f in on.*.bin; do cmp $f off.$(basename
    $f)` builds `off.on.<name>` paths — 7/7 false DIFFs on byte-identical
    files; strip with `${f#prefix}` and confirm any surprising DIFF with
    a value-level probe (np.abs max / uint32 ndiff) before reacting.
    (b) A Vulkan-only knob inserted next to a similar CUDA knob landed
    INSIDE the `#ifdef MAP_USE_CUDA` block — the Vulkan build never
    compiled it ("not declared"); check the enclosing conditional, not
    just the anchor line, when inserting backend-gated members.
38. **Driver FMA contraction is CONTEXT-SENSITIVE — cross-shader
    bit-exact needs `precise` on BOTH sides, and benign-data microbenches
    false-negative** (pi4 lev14-vk5, patch 0015): the NV driver contracted
    `s2 += v*v` into FMA in the new subgroup shader but NOT in legacy
    norm.comp's shared-vec2 loop (1 ulp at C=64), and contracted
    `var = s2/N - mean*mean` in legacy but not in the precise subgroup
    version (inv_std 8 ulp on large-mean rows). Fix: GLSL `precise` on
    every accumulator/mean/var/inv_std in BOTH shaders (double pin) —
    never assume the driver treats the same expression identically in
    different shader/loop contexts. The benign [-1,1] uniform microbench
    data (var~0.33, no cancellation) hid the var-form difference through
    every shape probe; only adversarial data (mean=1000/std=0.006,
    mean=1e4) reproduced it. Bit-exact acceptance MUST include
    large-mean/small-variance rows. Shared-component semantic changes
    (norm.comp serves every model) require the FULL fleet gate re-run;
    classify borderline FAILs with a ctrl-switch + temporary-revert A/B
    (whole-file cp backup, md5 restore verification) + cross-backend
    probes before recalibrating thresholds to the measured floors.
39. **A gate-script copy in /tmp silently gates NOTHING**: the matrix
    script's `cd "$(dirname "$0")/.."` resolves to / for a /tmp copy, so
    every `[[ -f models/gguf/... ]]` fails and the loop `continue`s —
    MATRIX 0/0 with no error. Pin an absolute cd when copying launcher
    scripts out of the repo; a 0/0 matrix is a harness failure, not a
    pass.
40. **The ascending `--check --reverse` stack check is order-fragile, and
    the applier's "superseded" skip is LOSSY for new files** (lev14 Gap1
    S1 patch-stack audit): (a) a later patch that edits lines an earlier
    patch ADDED (or a file it created) breaks the earlier patch's reverse
    context, so the ascending --check reports false failures for patches
    that are perfectly applied (0005/0006/0012; 0014 once 0016 touched
    its header) — a failed reverse-check on the live worktree is NOT
    evidence of a broken stack. (b) The flip side is real: 0003 had been
    regenerated as a superset of 0010's .h/.cu hunks, so 0010 failed BOTH
    checks, the applier classified the WHOLE patch as superseded (the
    #32b rule) and skipped it — together with 0010's two NEW files
    (submconv_tc.cu/.cuh), which no other patch carries. A fresh worktree
    then never creates them while ggml-cuda.cu already includes the .cuh:
    every EXISTING build dir passes (incremental builds keep the files);
    only a fresh CUDA build breaks. Rules: the authoritative iron-rule-#1
    check is a REPLAY — `bash scripts/verify_ggml_patch_stack.sh` (archive
    HEAD -> ascending apply with the applier's logic, require N/N applied
    + byte-identical to the worktree -> descending reverse back to
    pristine); run it after EVERY patch-stack change, before generating
    the next patch. A patch may be regenerated as a superset of another
    only if that other is DELETED from the stack. (c) Replay-harness trap:
    diff the replay against the worktree BEFORE any reverse-apply —
    diffing an already-reversed copy "shows" every file differing (a
    false alarm that cost a round).
41. **A tensor created in a graph context is gallocr-owned and its block
    IS reused after its last in-graph consumer** (pi4 lev20, zbuf): the
    refiner's five sentinel "zero rows" were graph-context tensors that
    no graph node consumes after the fill kernels, so the gallocr freed
    their blocks and the next small tensor landed on them — the "zero"
    row became garbage from a later compute. Symptom: the first compute
    after the build is clean, every later one is stale, so the output
    depends on the RUN INDEX (run 2 vs 1 mean|d| 0.20) and on the
    gallocr plan (an unrelated extra node moved the reuse: local_points
    med_rel 0.017 vs 0.010, gate max 8.2 > 6.8). Pinning them with
    set_output only dodged it by luck. Rule: a tensor that outlives one
    compute (sentinels, scratch, cross-graph state) lives in a
    DEDICATED external context buffer (`ggml_backend_alloc_ctx_tensors`
    with the graph's own ctx), where gallocr skips it (`data != NULL`);
    the acceptance probe is "same frame, run N times in ONE process,
    outputs bit-identical" — a one-shot gate can never see this.
42. **A cross-graph `ggml_view_*` DRAGS the base tensor's history into the
    second graph** (pi4 lev20, graph B reading graph A's a_cond_t —
    lev18a shipped it, all three backends): the visitor follows src[0]
    into the base and expands its producers, so graph B carried the whole
    feature_projector chain (24 nodes f32 / 37 f16) and re-ran it on
    every one of the 6 refiner iterations per frame, writing through
    STALE `->data` pointers into graph A's buffer (gallocr counts
    n_children per graph only; `is_allocated` = `data || buffer || own`).
    In graph A's own plan those blocks had been freed and reused by the
    outputs, so the re-run clobbered graph A's outputs: the 4 MB im2col
    CONT sat exactly over a_rays_ld (f32: local_points med_rel 0.997,
    conf 0.41; f16 missed it by plan luck; dg OFF never saw it because
    it reads the planes BEFORE graph B). Fix: an ALIAS LEAF —
    `ggml_new_tensor` with `data`/`buffer` pointing at the other
    graph's storage (the lazy build runs after the first graph is
    allocated, so the address is final). Detection: list the second
    graph's nodes and flag any whose `buffer` object equals a first-graph
    output's, or simply compare node counts against the nodes you built
    (391 vs the expected 363).
43. **A bench quantity is not the model output it is named after — read the
    metric helper before building a probe on it** (pi4 lev20, metric-scale
    offset hunt, three probe rewrites). `get_all_info_for_metric_computation`
    returns `metric_scale` = pr_metric_norm_factor, the avg-dis norm factor
    of the predicted METRIC points (msf * native avg-dis, mask-dependent),
    NOT the MetricHead output. Raw msf against that factor gave a bogus 35%
    "torch nondeterminism"; `x.reshape(-1).norm()` gave a global Frobenius
    norm sold as avg-dis; `ext / scale` divided the rotation; and a ratio
    table was computed twice from wrong column indices. Every one surfaced
    as a self-contradiction against an earlier measurement (iron rule #5).
    Rules: (a) before comparing, write down for BOTH sides the exact
    definition, scale domain and layout (pi4 cpp `.local_points/.points/
    .pose.bin` are ALL metric = native * scale.bin; scale the translation
    only); (b) a csv column map goes in the script docstring and is used
    through named indices; (c) check the summary against a number the
    probe itself already printed; (d) use a per-pixel quantity
    (median distance) before any mean over a heavy-tailed map. Payoff: raw
    msf cpp vs official torch fp32 = 1.00094 +- 0.00082, and the official
    bf16 autocast itself sits 0.84% below its own fp32 (25/26 sets) — an
    "unexplained cpp bias" was the reference's rounding.
44. **Re-homing model weights after the graphs are built — three allocator
    facts and a self-consistent verify mirage** (pi4 lev22a staged F16
    weights, `finalize_f16_weights`): to drop ~370 per-frame in-graph
    weight casts, the island weights are retyped to F16 and their bytes
    are produced ONCE by a device cast graph after all graphs are built.
    (a) Retype ONLY and keep the tensor's F32 `buffer`/`data` until the
    finalize step. Clearing them made `ggml_gallocr_alloc_graph` (which
    allocates any leaf with `data==NULL && view_src==NULL` into its OWN
    pool, `ggml_gallocr_init_tensor`) park every staged weight in a 101 MB
    gallocr pool; the finalize shadow then had buffer=pool and data=old
    wbuf address, the cast read misaligned bytes (Vulkan `--f16-act`
    pose_raw cos 0.90, EVERY output wrong) while CUDA — whose plan did not
    reuse that pool — stayed bit-exact. (b) An initialized view is never
    rebound: gallocr calls `ggml_backend_view_init` only for views with
    `buffer==NULL`, so once weights move every view node in every built
    graph (residual_scales, register_tokens, ...) still points at the
    freed wbuf → CUDA illegal memory access; skipping the rebind gave
    SIGBUS. Fix: `n->buffer=nullptr; ggml_backend_view_init(n)` over ALL
    nodes. (c) On Vulkan the model buffer is a ggml MULTI-buffer
    (`suballocation_block_size` = 1 GiB cap → `ggml_backend_alloc_ctx_tensors`
    splits >1 GiB and wraps), and `ggml_vk_tensor_subbuffer` dereferences
    `tensor->buffer->context` as a vk buffer context — a shadow/alias tensor
    holding the OUTER multi-buffer SIGSEGVs in `ggml_vk_cpy`; hold the
    weight's OWN sub-buffer (`s->buffer = t->buffer`). CUDA has no
    `get_max_size` override (single buffer), which is why CUDA-only testing
    passed both (a) and (c). (d) A read-back verify whose source and
    destination go through the SAME alias path is self-consistent by
    construction: the first verify reported bad_move=0 / bad_cast=0 on the
    broken build. Anchor against an INDEPENDENT path (a host conversion
    of the pre-move bytes, a wbuf snapshot re-read after the first
    inference) AND print the buffer set the shadows actually hold — the
    101 MB pool in that set was the decisive evidence. (e) Staged bytes
    must come from the DEVICE cast op the graph would have run, never from
    a host `ggml_fp32_to_fp16` (a software bit trick whose tie rounding may
    differ from the device conversion), or "bit-identical" quietly
    becomes "within rounding". Also: the cast graph's nodes must be
    checked for a non-null buffer before compute (the same gallocr rule as
    pitfall #8) — assert, don't infer from a later wrong output. Scope note:
    the staging is CUDA-only — Vulkan's default path has no island, so
    there the lever fires only under `--f16-act`, where it saved 1.3
    ms/frame against ~81 ms of load.
45. **ggml-cpu quantizes ACTIVATIONS under quantized weights — a CPU-only
    quant-tier gate FAIL is an activation-rounding floor, not a backend
    bug and not a threshold problem** (fleet gate 2026-11-27 -> 11-28):
    `ggml_compute_forward_mul_mat` rounds the activations to Q8_0 blocks
    (q8_0 weights) or to one fp16 scale per block of 256 (K-quants) before the
    integer matmul, while CUDA/Vulkan dequantize the weights and run f16/f32
    matmuls. Three CPU cells failed on the teaser frames (omega q8_0 depth
    0.01707 vs thr 0.015, pi3 q5_K lp 0.07286 vs 0.06, pi3x q6_K lp 0.08182
    vs 0.06) with CUDA/Vulkan passing the SAME tier — the backend asymmetry
    is the signature. The 10-17 conv routing and the frames were only the
    trigger. Fix at the root, never by re-calibrating the thresholds: the
    builder's `cpu_dequant_prefixes()` hook makes `stage_weights()` dequantize
    the ENCODER's quantized weights to F32 on the CPU backend only
    (`bb.` / `enc.` / `enc.blocks`), decoder/heads keep native int8; all
    57 cells pass unchanged-threshold. Three facts from that fix: (a) the
    prefix is data-measured, not derived — pi4 `enc.` (incl.
    `enc.projection`) moved lp 0.00645 -> 0.01306 and scale 0.01556 ->
    0.02242 while `enc.blocks` gave 0.00665 / 0.00501, so A/B every prefix
    candidate on a real cell before shipping; (b) the fix is NOT monotone
    — mapanything q8_0 CPU depth 0.00128 -> 0.00778 and vggt-1b 0.00545 ->
    0.01852 ROSE to the CUDA/Vulkan level of their tier (the decoder's native
    quant is the remaining floor; activation rounding had partly masked it),
    so read every cell after the fix, not only the failing ones, and report the
    tight margins (pi3 q5_K 0.05739 vs 0.06); (c) the staged encoder costs
    F32 RAM (302M params -> 1.12 GiB, mapanything 680M -> 2.53 GiB) on q8_0/
    K GGUFs only; `MAPGGML_CPU_NATIVE_QUANT=<non-empty>` restores the old
    path and must never be set for a gate run (e2e_gate_matrix.sh unsets it).
    Rule in one line: when ONE backend fails a tier the others pass, diff
    the backend's kernel path before touching thresholds.
46. **CUDA F32 staging is numerically INERT for every weight consumed through
    an F16-island helper — it is a perf lever, not an accuracy lever**
    (pi4 q8_0 prefix attribution, 2026-12-08): of pi4's 366 quantized tensors,
    **326** are bit-identical whether staged F32 or left in native int8,
    because `w16()`/`w16s()` yields `f16(dequant(q8_0))` either way — staged
    F32 the tensor is retyped at load (`finalize_f16_weights`), left quantized
    it is dequantized+cast by an in-graph node. Staging them only moves the
    cast out of the per-inference graph (245 island weights / 1 MB -> 371 /
    529 MB at load), which is why `none` was the SLOWEST variant (163.98 ms)
    while being bit-identical to `enc.blocks` (155.28 ms). Only `ref.network`
    (geometry), `gdec.` and `shead.` were numerically active, and the metric
    scale was fully determined by `{gdec., shead.}`. Two rules: (a) md5 the
    output before attributing ANY accuracy delta to a staging prefix — an
    inert prefix looks like "no effect" and an active one looks like "the
    fix"; (b) `--f32-accuracy` is the exact-F32 evaluation of the q8_0 model
    (every Q8_0-family weight dequantized per call in `lin()`, TF32 off), so
    it separates ARITHMETIC noise from WEIGHT-quantization error: on these
    frames it was the WORST variant (scale 0.00894 vs 0.00468) while the f32
    weight tier reaches 0.00041 — i.e. the floor was the q8_0 weights, and no
    staging choice can go below it. Also: an "inert" prefix is not free —
    it still costs VRAM, and its real payoff is speed.
47. **An F16-weight exclusion rule that matches a whole module prefix
    silently drops the LARGEST conv** (moge2 F16 im2col, 2026-12-08): the
    first pass excluded every tensor containing `.resamplers.`, which also
    caught the resamplers' `.1.weight` — an ordinary 3x3 conv and the biggest
    im2col in the graph (592x592) — leaving 17 F32 im2cols worth 10.4 ms, so
    the lever measured 52.4 -> 52.5 ms and looked dead. Narrowing the rule to
    `.resamplers.` + `.0.weight` (only the F32-only conv_transpose) took the
    staged set 41 -> 62 weights and the A/B to -9.9% / -8.4%. When a staging
    lever measures nothing, print the STAGED COUNT and re-profile before
    concluding "no gain" — the count (41 vs 62) located the bug faster than
    the timing did. Related: measure a staging A/B with a default-off
    same-binary env knob (`MAPGGML_NO_F16CONV`, `MAPGGML_CUDA_DEQUANT_PREFIXES`)
    and INTERLEAVE the rounds on an idle GPU; the earlier rebuild-based pair
    was taken while the fleet gate occupied the GPU and was only good to ~1%.
48. **A kernel's INSTANCE COUNT in an nsys table is a hypothesis, not an
    attribution — dump the graph and read the shapes** (moge2 concat_cont,
    2026-12-08): `concat_cont` showed 146 instances / 4.83 ms and was first
    blamed on the neck's uv concat, but the source has exactly ONE
    `ggml_concat` on the moge2 path. `vggt-cli --dot` settled it in one command
    — `grep -c 'concat(x, y)'` = 146 and the shape histogram was all pad
    intermediates (`[594,594,64]`, `[594,593,64]`, `[593,592,64]`, ... four per
    conv3x3), i.e. `pad_replicate_moge` built each REPLICATE ring out of four
    FULL-TENSOR concats + four edge conts (ggml's conv2d zero-pads). A ring at
    level 4 is 90 MB, so the chain moved ~720 MB where one kernel moves 180 MB.
    Two consequences worth keeping: (a) before adding an op for a hot helper,
    check whether ggml already has the vehicle with a spare parameter —
    `GGML_OP_PAD` already carried a mode in `op_params[8]` (0 zero, 1 circular),
    so replicate was one more branch in `pad_f32` plus a thin
    `ggml_pad_ext_replicate()` wrapper, no new op enum and no new .cu file
    (patch 0004); (b) a NEW mode on an existing op is only safe on the backends
    that implement it — CPU's pad is a zero/circular template pair and the
    Vulkan shader reads `op_params[8]` as a boolean, so the builder keeps the
    concat chain on both and only CUDA takes the fast path. A pure-gather
    replacement must still be PROVEN equivalent, not assumed: all four outputs
    hashed identically (`443999dc6929` / `02e4124f9eb2` / `9e7174dc51c3` /
    `f80f24887955`), which is why the gate cells did not move at all.
    144 -> 1 kernel, 4.83 ms -> 1.34 ms, q8_0 43.66 -> 40.16 ms (-8.0%).
49. **A widened F16 weight is not a free accuracy choice, and cuBLAS's F16
    GEMM accumulates in FP16** (moge2 f16 tier, 2026-12-08). `stage_weights()`
    widens every GGUF-F16 tensor to F32 so the f16 tier is bit-identical to the
    f32 tier — which silently swaps the F16 tensor-core path for **TF32**
    (`cutlass s1688gemm`, 17.88 ms = 31.7% of moge2's f16 kernel time) and
    rounds the activation to 10 mantissa bits instead of F16's 11. Keeping the
    weights F16 is therefore the *more* precise operand — but it FAILED the gate
    (lp 0.00488, fx 0.002731, scale 0.004778) because ggml pins
    `CUBLAS_COMPUTE_16F` in `batched_mul_mat_traits<GGML_TYPE_F16>`, i.e. F16 x
    F16 accumulates in **FP16**; upstream only escapes that through
    `prefer_f32_output`, which fires on Volta/RDNA4/CDNA and never on SM 8.9.
    Attribution by prefix proves it is the inner-product width, not the tensor
    type: `shead.` alone (a small MLP) got BETTER, `bb.` (24 blocks of
    1024/4096-wide linears) was the whole regression. With patch 0005's FP32
    accumulator the same F16 weights reach lp 0.00016 / scale 0.000099 — **8x
    better than the widened baseline AND faster** (f16 52.12 -> 46.21 ms,
    -11.3%; buffer 1.27 -> 0.67 GB). Three traps inside that fix:
    (a) **FP32 accumulation is NOT universally better — keep it opt-in.** pi4's
    F16 island writes its dst F16 through 0001's `direct_out` path, and the same
    patch moved its metric scale 0.00468 -> 0.01538 (3.3x worse); its gate floor
    is calibrated against the FP16 accumulator. `MAPGGML_F16_GEMM_ACC32` is set
    by `MoGe2Impl::configure_backend_env()` only.
    (b) **`setenv` from the builder cannot reach an `inline static` data
    member.** `static inline const T x = []{ getenv(...) }();` is dynamically
    initialised *before* `main()`, so the opt-in never turns on and the tier
    silently keeps the old numerics — which looks exactly like a FAIL. Use a
    function with a function-local `static`. Related: a dependent
    `traits::compute_type()` will not parse while another traits specialisation
    exposes `compute_type` as a VARIABLE, so all three get a uniform
    `get_compute_type()`.
    (c) **cuBLAS silently downgrades the accumulator when C is F32.** Writing
    the F32 dst directly out of an F16-operand / FP32-accumulate GEMM removes
    the F16 `dst_temp` + `to_fp32_cuda` round trip (1.74 ms over 197 instances)
    but selects `ampere_s1688gemm_fp16_..._tn` — a kernel WITHOUT the `f2f`
    marker, i.e. FP16 accumulation again (lp 0.00016 -> 0.00144);
    `CUBLAS_COMPUTE_32F_PEDANTIC` recovers only part. Read the `f2f` in the
    kernel NAME before believing a cuBLAS compute type.
50. **"At the bandwidth bound" is a claim about BYTES PER SECOND, not about a
    kernel's share of the profile — and a k==s conv_transpose is a GEMM in
    disguise** (moge2 f16 tier, 2026-12-08, patches 0006 + 0007). The
    `im2col<float,__half>` 34.7% share had been read as "already at the
    bandwidth bound, the store is F16". Dividing the dot-traced traffic
    (4330.5 MB over 53 instances) by the measured 15.84 ms gives **273 GB/s**
    on a ~1000 GB/s part — 27% of peak. Two things had to be measured before
    the fix, and both falsified the obvious reading:
    (a) **The store width was NOT the lever.** With `T=half` a warp stores 64 B
    = 2 L2 sectors, so vectorising the store (V dst elements per thread — the
    dst offset is affine in the index, so the V stores are contiguous) looked
    like the fix. It reached only 388 GB/s, and `V=2/TP=2` was **slower** than
    `V=1/TP=4` on every 3x3 shape (880 vs 741 us on the largest). The real
    problem is that one block owns ONE `(iow, ioh)` and gathers 576 elements
    spread over 64 channel planes 1.41 MB apart, so the 9x window reuse never
    reaches L1. Giving a block 4 adjacent `iow` (s0==1 makes their taps
    consecutive in the same cache line) is worth 2.4-2.9x on its own and is
    **bit-exact** (md5 identical with and without `MAPGGML_NO_IM2COL_TP4`).
    Always microbench V and TP independently — the intuition picked the wrong
    one.
    (b) **The k==s conv_transpose is 4 cuBLAS GEMMs, not a kernel.** With
    k==s every output element is fed by exactly one input pixel, so the kernel
    degenerates into a per-output-pixel `c_in` dot product with both operands
    strided by a whole plane: 3.4 TFLOPS, 1/24 of cuBLAS. But
    `oh = 2*ih+kh, ow = 2*iw+kw`, phase `p = kh*2+kw` makes
    `O_p[co, pix] = sum_ci Wp[p][co, ci] * X[ci, pix]` a plain GEMM, and `X` is
    ALREADY `[Cin, NP]` row-major in ggml order; only `W` needs a one-off
    repack (its ne layout interleaves the phase into the fastest axis). 6.9x /
    6.8x / 5.8x on the three moge2 shapes. The rewrite lives INSIDE the op
    (pool buffers, no new ggml op) precisely because a 6-D interleave cannot be
    expressed with ggml's 4-D views.
    (c) **This one is NOT bit-exact and that is a gate decision, not a
    detail.** The GEMM rounds `X` to F16 (the ks kernel kept it F32), so moge2
    f16 CUDA fx moves 0.00027 -> 0.00079 against a 0.001 floor: headroom from
    74% to 21%. Still 6/6 and 63/63 PASS. Do not "improve" it by keeping `X`
    F32 — TF32 has 10 mantissa bits to F16's 11, so the F32-operand GEMM would
    be LESS accurate as well as slower.
    (d) **Alternating A/B runs are only trustworthy on a COLD GPU.** Three
    interleaved rounds read 3.5-4.2 ms of noise on a hot part (53 C, 2730 MHz
    vs 2565 idle); 10 symmetric rounds after a 2-minute cool-down gave a
    0.02 ms spread and matched the microbench to 0.06 ms. Check
    `nvidia-smi --query-gpu=temperature.gpu` before trusting a delta smaller
    than the thermal headroom.

## 5. Debugging methodology (proven localization chain)

```
a known-good model (same builder code) as the calibration control ->
f32/f16 gguf md5 discrimination (identical = the converter silently
degraded) -> official-module replay (feed the captured inputs through the
official implementation) -> identity probes (rope (0,0) rows kr==kn etc.)
-> per-operator dumps (layout first, §0-4)
```

GPU resources: when running torch and then the cpp CLI inside one process,
you must `del model; gc.collect(); torch.cuda.empty_cache()`, otherwise the
cpp side's cudaMalloc OOM gets misread as a porting bug. Never run
latency/benchmark measurements concurrently with builds or other GPU/CPU
loads — a concurrent full-core build once contaminated the CPU rows by 42%.

## 6. Gating and measurement principles

- A gate threshold = that model's own noise floor x margin, not a
  cross-model constant (pi3x's floor is 0.015: flash_attn_ext's K/V are
  always f16, so the f16 and f32 weight floors coincide; record q5_K's
  degradation factor honestly and recommend a quant).
- A FAIL is closed by fixing the cause, never by re-calibrating the
  threshold upward (pitfall #45: the three 2026-11-27 CPU quant-tier
  FAILs were ggml-cpu activation quantization; the CPU encoder dequant
  staging fixed them with the thresholds untouched). The gate log must
  record every cell after a fix, including cells that moved toward a
  threshold, and the document must name the tightest margins.
- **The ggml CPU default thread count = GGML_DEFAULT_N_THREADS == 4**! The
  CLI now defaults to `hardware_concurrency` (override with `--threads`;
  thread-count independence verified bit-exactly). Confirm the thread count
  before any CPU comparison (pi3x once yielded the wrong conclusion "torch
  CPU is faster"; after the correction cpp is ahead 1.15-1.35x).
- Latency measurement: CLI `--timing --warmup N --repeats M` (in-process
  steady state + CUDA graph replay); wrap the torch side in
  `torch.cuda.synchronize()`; declare fp32-faithful or TF32 (`--tf32`).
  The timing JSON is a compact format that changes fields with the repeats
  mode — grab one raw output before writing a parser.
- Speed comparisons must have exclusive GPU/CPU (staggered queues + done
  files). A shared desktop GPU counts as load even with NO compute apps:
  gnome-shell/chrome/Xorg compositors showed 12-80% util and inflated pi4
  P50 by ~15% (432 exclusive vs 487-498 loaded), faking an optimization
  regression. Check `nvidia-smi pmon` first; if load is unavoidable, run
  the A/B under the SAME load (rebuild the control binary from its patch
  blob, verify with git hash-object) and archive loaded-day numbers
  separately with the condition noted.
- An A/B is only valid on a tier where the lever actually FIRES. pi4's
  "staged F16 is neutral on Vulkan" (−0.3%) was measured on the default
  path, which has NO island on Vulkan (0 staged weights): both arms ran
  identical code and the delta was desktop noise; the valid `--f16-act`
  measurement gave −0.6% against +81 ms of load. Before measuring,
  confirm the lever engaged BEHAVIORALLY (a log line / counter that only
  the active arm emits, an md5 that changes when it is toggled), not by
  reading the code. Related: never issue a source edit and a build in the
  same parallel batch — build-vulkan compiled the file 2 s before the
  edit landed (object mtime < source mtime) and "succeeded" with the OLD
  code; build in a separate step and check object mtime > source mtime.
- Compare an md5 only under the protocol it was recorded with. pi4's
  graph B capacity follows the iteration history, so warmup 3 / repeats 10
  (`md5run.sh`) and warmup 1 / repeats 2 (`md5all.sh`) give DIFFERENT
  digests for the same binary on CUDA (another cuBLAS kernel at another
  capacity); lev23's first check read "both arms equal but neither equals the
  baseline" as a regression until the protocol was matched.

## 7. Chart and document pipeline (one set per model, into charts/<model>/)

```
latency json(s) + torch baseline json ─┐
gate matrix log ───────────────────────┼─> scripts/plot_charts_model.py --arch <a>
torch/cpp f16 output dumps ────────────┘     -> e2e_latency_bar / pose_error_heatmap
                                             / quant_pareto_3d / parity_scatter
                                             / gate_summary.json
real-scene window (courtyard [5,0]) ───> scripts/compare_reconstruction_{pi3x,vggt}.py
                                             -> recon_{depth,pointcloud,metrics}_comparison.png
                                             + recon_comparison.md
all of the above ──────────────────────> charts/<model>/<model>_report.md (illustrated)
```

## 8. Integrated models and current status (accuracy/latency re-measured 2026-11-27 — mapanything latency 2026-11-28, gate re-run 2026-11-28 after the CPU encoder dequant-staging fix: 57/57 PASS + 3/3 for the mapanything q5_K tier added later that day, thresholds unchanged; per-lever history of pi4 in its row)

| Model | gate | official bench | paper protocol | recon/charts | speed vs official |
|---|---|---|---|---|---|
| vggt-omega | 9/9 (2026-11-28, f16/q8_0/q6_K x 3 backends on the teaser frames; q8_0 CPU depth 0.01707 FAIL -> 0.00544 after the CPU encoder dequant staging, thresholds untouched, pitfall #45; q6_K CPU depth 0.02623 < 0.035) + 256-text (cos 1.0); f32 GGUF retired 11-28 | ✅ 130 sets (2026-11-27: AUC@5 78.31 vs official 79.53; 13-set 512/416/256-text matrix re-run, `results/eval_eth3d_matrix.md`) | — (no paper protocol) | ✅ (2026-11-27) | CUDA q8_0 0.88x (strong official baseline; shared desktop load) |
| vggt-1b | 6/6 (f16/q8_0 x 3 backends, 2026-11-28; q8_0 CPU depth 0.01852 vs thr 0.022 = the tightest fleet margin) (+points output); q5_K retired 11-28 (best pointmaps/ATE by 0.02%/6% over f16, worst depth/AUC@5/rotation); q6_K removed 10-01 | ✅ 130 sets (518x336 since 2026-11-27; the 09-20 f16 table was 512x336) | — | ✅ (2026-11-27) | CUDA q8_0 1.63x / Vulkan 1.46x |
| pi3 | 9/9 (f16/q8_0/q5_K, 2026-11-28; q5_K = best pointmaps/ATE/rotation; q5_K CPU local_points 0.07286 FAIL -> 0.05739 after the CPU encoder dequant staging, 4% under the unchanged 0.06 threshold; q6_K removed 10-01) | ✅ 130 sets (518x336 since 2026-11-27, was 518x392) | ✅ 13 scenes pinned (09-24) | ✅ (2026-11-27) | CUDA q8_0 2.06x / Vulkan 2.00x / CPU f16 1.50x (11-28) |
| pi3x | 9/9 (f16/q8_0/q6_K, 2026-11-28; q6_K CPU local_points 0.08182 FAIL -> 0.01886 after the CPU encoder dequant staging, thresholds untouched; q5_K removed 10-01) | ✅ 130 sets (torch column == 10-06 to 1e-6) | ✅ 13 scenes <= 0.0021 (09-22) | ✅ (2026-11-27) | CUDA q8_0 1.39x / Vulkan 1.16x / CPU 1.39x (q8_0, 11-28) |
| pi4 | 6/6 shipped (f16/q8_0; the 2026-11-28 re-gate log reads 9/9 incl. the three f32 cells of the tier retired later that day: only the q8_0 CPU cell moved, pose16 0.01287 -> 0.00750 / lp 0.01306 -> 0.00665 / scale 0.01556 -> 0.00501, the other 8 cells identical to the lev24 archive; **K tier stops at q8_0** — q6_K metric-scale rel 0.12, removed 11-21) + tracking gate 9/9 (tracks/vis/conf/dynamic_mask/tracks_3d, 11-22; geometry bit-exact under --tracking) + f16act tier 3/3; vk16 re-gate kart 9/9 + teaser 9/9 + f16act 3/3 (11-23, outputs BIT-EXACT); p0008 + lev4 re-gate kart 9/9+6/6 + teaser 9/9+6/6 (11-23); lev5 conv16 re-gate kart 9/9+6/6 + teaser 9/9+6/6 = 30/30 (11-23); lev6 GPU-idx re-gate kart 9/9+6/6 = 15/15 (11-24, GPU vs host outputs BIT-EXACT); lev7 tc-submconv re-gate kart 9/9+6/6 = 15/15 (11-24, patch 0010, f16act tier keeps scalar order); lev8 dec16 re-gate kart 9/9+6/6 + teaser 9/9+6/6 = 30/30 (11-24, builder-only, f32 weight tier keeps F32 decoder); lev9 ph16 re-gate kart 9/9+6/6 + teaser 9/9+6/6 = 30/30 (11-24, builder-only, scoped a_ph16 flag); lev10 GN-mb+im2col-f16-src re-gate kart 9/9+6/6 + teaser 9/9+6/6 = 30/30 + pi3x shared 8/9 known frame-sensitive (11-25, patch 0011, f16-only GN multi-block + im2col F16-src, f32 legacy untouched); lev11 encoder-F16-island default-on re-gate kart 9/9+6/6 + teaser 9/9+6/6 = 30/30 but PERF NET NEGATIVE, REVERTED (11-25, builder-only, §5.17); lev12-B Vulkan GET_ROWS vec fleet gate 16/19 (3 FAILs bit-identical under MAPGGML_NO_GET_ROWS_VEC = pre-existing threshold drift, ZERO 0012 effect) + pi4 f16act 6/6 (11-24, patch 0012); lev12-D enc16 default-on re-gate kart 9/9+6/6 + teaser 9/9+6/6 = 30/30 (11-24, builder-only, lev11 verdict REVERSED — churn premise falsified by GB_TRACE, §5.18); lev13 Vulkan series re-gates 30/30 EACH (11-25: vk-1 GN tree builder-only, vk-2 patch 0013 ph16/i2c16 Vulkan f16act tier BIT-EXACT, vk-4 patch 0014 conv0 device idx 7/7 outputs bit-exact); lev14-vk5 patch 0015 subgroup-per-row NORM re-gate kart 9/9+6/6 + teaser 9/9+6/6 = 30/30 + fleet Vulkan 18/18 (precise double-pin on norm.comp+norm_subgroup.comp; vggt/omega borderline depth thresholds recalibrated to measured LCG-frame floors, 11-25); lev21/lev22 re-gate 9/9 + f16act tier 6/6 + fleet Vulkan 21/21 (11-27, outputs BIT-EXACT: 9 md5s incl. the opt-in VK f16act tier + 13 CUDA --tracking files); Vulkan staged-F16 turned OFF (CUDA only) re-gate 9/9 + f16act 6/6 + fleet VK 21/21 (11-27); lev23 refiner aug-concat -> cpy re-gate 9/9 + f16act 6/6 (11-27, builder-only CUDA, bit-exact); lev24 refiner pool-fuse + tc-bias re-gate 9/9 + f16act 6/6 (11-27, patch 0003, CUDA-only, outputs BIT-EXACT incl. 14 tracking files, Vulkan binary md5 unchanged) | ✅ 130 sets (2026-11-27: cpp f16 within 1% of torch on depth / pointmaps / ATE; the metric_scale +2.8% is the official bf16 autocast's own offset; viewer scene.json structurally == example.py) | — (official protocol) | ✅ | CUDA f16 geometry ~203 ms loaded-day (lev12-D enc16 default-on 5-round A/B 214.9->203.0 = -11.9 ms, 0.945x, §5.18; lev10 same-load A/B 260.5->247.6 = -12.9 ms, 1.052x; lev9 229.2->223.3 = -5.9 ms, 1.027x; lev8 244.8->228.8 = -16 ms, 1.07x; lev7 loaded-day 317->267 = -50 ms, 1.19x) / Vulkan ~293 ms stable-loaded-day (lev14-vk5 patch 0015 subgroup NORM geo -21.1/trk -22.8 ms 3/3 stable rounds r4-r6; lev13 series 472.6->320: vk-1 GN tree -55.4 geo/-70.0 trk builder-only + vk-2 patch 0013 phead F16 island -22.6/-20.3 + vk-4 patch 0014 conv0 device idx -23.0/-23.2, each 3/3 rounds; vk-3 encoder island FLAT -0.3 NOT shipped — Vulkan GEMMs ALREADY f16 via NV_coopmat2, lev14 survey falsified the F32 premise; lev12-B GET_ROWS vec -35.2/-41.6, patch 0012) = 0.63x vs torch 183.7 ms (was 0.076x; phase-2 fused submconv + typed-f16 getrows + v8 occupancy split + host/zdom compression + vk16 + p0008 phead GN-f16 island + batched-async upload + lev5 phead conv16 im2col-F16 + lev6 GPU-side refiner index build (patch 0009, host floor ~74 ms eliminated, upload→0, §5.12) + lev7 tensor-core fused gather+GEMM (patch 0010, mma.m16n8k16 warp-autonomous cp.async + split-K, lvl0 12.9x/lvl1 4.0x/lvl2 1.68x microbench, deep lvl3/4 honest negative keep cuBLAS, §5.13) + lev8 geometry-decoder F16 island (builder-only, s=1 probe-verified, qk_norm/grid-rope/TimeGates f16, CUDA f16/q8_0 tiers, stage1 -13 ms, §5.14) + lev9 phead F16 island (builder-only, s=1 probe max 11.55, scoped a_ph16 flag, im2col-boundary casts, stage2 -6 ms, §5.15) + lev10 GN multi-block f16 + im2col F16-src (patch 0011, f16-only GN mb 29x microbench 1824->62.8us, im2col 5/5 BIT-EXACT, f32 legacy untouched so no other-model re-gate, stage2 -24 ms, §5.16) + lev11 encoder F16 island default-on NET NEGATIVE, REVERTED (builder-only, stage1 -5 ms but f16 depth perturbation spreads refiner voxels -> graph B rebuilds every iter + bigger submconv, same-load A/B geometry +59.79 ms 0.80x / tracking +53.75 ms 0.93x, enc16 = f16a() restored stays opt-in, §5.17) + lev12-B Vulkan GET_ROWS vec (patch 0012, narrow-row lane waste 32/512 -> flat 16B uvec4 mapping, f16 lvl0 microbench 2.26x bit-exact, production GET_ROWS 116.2->77.6 ms, §5.18) + lev12-D enc16 default-on REVERSAL (monotonic gb_caps already fixed the lev11 churn — GB_TRACE one rebuild both scenes, stage3 flat, geo -11.9 ms, MAPGGML_NO_ENC16 ctrl, §5.18); lev12-A deep tc co-split grid.z and lev12-C phead fused implicit-gemm HONEST NEGATIVES at microbench (0.50x/0.86x and 0.35x, no production change, lev12_cosplit/ + lev12_phead_fused/); Vulkan fused-submconv prototyped and REVERTED — scalar FMA 3x slower than coopmat im2col, p0007_negative/; remaining gap = Vulkan host idx ~43 + upload ~27 = ~70 ms floor (pooled levels 1-4 still host-built; full GPU hashmap port planned S1-S5 in lev14_gap1_plan/, the hashmap-free conv0 slice shipped as 0014) + refiner im2col GEMM 62.8 ms at 22-60 TFLOPS (lev12-C falsified fused implicit-gemm) + small-op dispatch tax ~49 ms (lev14 survey per-op profile; backbone F32-coopmat premise FALSIFIED — NV_coopmat2 f16 already active, Gap2 closed) + phead finest-conv compute bound, see pi4_report.md §5.5-5.20; **lev15–lev20 (11-26/27, `benchmarks/results/pi4/lev14_gap1_plan/README.md` §5): Vulkan host index gap closed (patches 0016-0020, device bins/pool/fill + coopmat2 fused submconv), CUDA 210 -> ~159 ms and Vulkan 272 -> ~152 ms quiet (same-binary dg A/B); same-scene interleaved x3 with persistent desktop load: torch fp32 187-189 / CUDA 183 / Vulkan 171 ms = CUDA 1.02x, Vulkan 1.09x FASTER than official, parity reached — official bench re-run 11-27 keeps depth/pointmaps/ATE within 0.4% of torch; the remaining metric_scale +2.8% is the official bf16 autocast's OWN offset (cpp == torch fp32 raw msf to 0.09%, `lev20_devglue/README.md` §6.1, AGENTS #43); lev21/lev22 (11-27, `benchmarks/results/pi4/lev21_fastpath/`, bit-exact, AGENTS #44): refiner epilogue into graph B (Vulkan glue 5.77->1.48 ms/frame), load-time staged F16 island weights + patch 0022 cuBLAS direct F16 dst (CUDA e2e 165.6->150.7 ms = -9.0%, stage1 -22%; staged F16 is CUDA-ONLY: on Vulkan it fires only under --f16-act, -0.6% for +81 ms load, turned off 11-27 — the earlier 'neutral on Vulkan' A/B was an EMPTY test on the default path, which has no island, §6), patch 0021 Vulkan refiner sync-point merge (host_idx 3.98->2.04 ms); largest remaining stage = refiner 64 ms**; lev24 (11-27, `benchmarks/results/pi4/lev24_pool_fuse/`, patch 0003, bit-exact): one fused CUDA kernel replaces the refiner's 8x get_rows + 7x add per pool layer (graph B 360->280 nodes) and the tc submconv adds its bias in the epilogue — same-binary interleaved A/B CUDA f16 stage3 68.6->63.3 ms (-5.3 ~ -6.0), e2e 162.0->156.3 ms (-3.5 ~ -4.7%); bias fold is wall-clock neutral (-0.15 +- 0.79 ms) and kept for fewer nodes; the 11-27 bench_latency row is CUDA f16 171.5 ms / Vulkan 189.9 ms (same-load interleaved vs torch 183.7 ms = CUDA 1.07x, Vulkan 0.97x; CPU f16 14.6 s re-measured 11-28, `models/MODEL_CARDS.md` §1.1)** |
| mapanything | 9/9 (f16/q8_0/q5_K x 3 backends, 2026-11-28; q8_0 CPU depth 0.00128 -> 0.00778 with the CPU encoder dequant staging, thr 0.03; q5_K CPU pose_raw 0.00746 / depth 0.05029 / pts3d 0.04564, thr 0.06 / 0.06 / 0.12, a separate 3/3 run appended to the 11-28 log); q6_K retired 11-28 (best on no headline metric of the 11-27 130-set table), q5_K re-added 11-28 as a size tier (0.90 GB = 68% of q8_0; weakest shipped tier on 5 of 6 headline metrics) | ✅ 130 sets (torch column == 10-06 bit-exactly) | — (the official protocol IS its paper protocol) | ✅ (2026-11-27) | CUDA q8_0 1.91x / Vulkan 1.30x / CPU 1.11x (q8_0; all three backends re-measured 11-28 in a heavier shared-load session, f16 control +12% / +23% / +4% vs the fleet rows — compare within the model) |
| dust3r | 9/9 (f16/q8_0/q6_K, 2026-11-28; q6_K CPU lp 0.03234 -> 0.01314 with the CPU encoder dequant staging; f32 GGUF retired 11-28; q5_K removed 10-01, dominated by q6_K) | ✅ 130 sets (pose via closed-form Procrustes) | — (the official protocol is its protocol) | ✅ (2026-11-27) | CUDA q8_0 1.71x / Vulkan 1.73x / CPU 1.35x (q8_0, 11-28) |

Model selection: vggt-omega is the default (best accuracy); mapanything
for metric scale/poses; dust3r for resource-constrained devices or
throughput. See the guide at the top of `run_mapggml.sh`.
