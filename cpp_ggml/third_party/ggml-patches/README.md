# ggml patch stack

Every change to the vendored ggml (`third_party/ggml`, pinned @ `456172e`, v0.24.0)
travels as a git patch in this directory. `scripts/apply_ggml_patches.sh` applies
`*.patch` (top level only, sorted order, idempotent) at CMake configure time;
`scripts/verify_ggml_patch_stack.sh` is the authoritative iron-rule check (replay
from HEAD must be byte-identical to the live worktree, reverse must return to
pristine HEAD, zero patches skipped).

## Active stack (2026-12-08): seven patches

| file | scope | what it carries |
|---|---|---|
| `0001-ggml-generic-kernels.patch` | **generic** — kernels/op changes every model may execute | conv_transpose k==s fast path, TF32 env knob, `ggml_get_rows_typed` (+ narrow-row grid-stride), CUDA norm / group-norm F16, CUDA GN multi-block + im2col F16 src, cuBLAS direct-F16 dst; Vulkan norm / group-norm F16, get_rows vec narrow-row, im2col F16 src |
| `0002-ggml-pi4-refiner-and-submconv.patch` | **pi4 only** | CUDA submconv custom op (+ tensor-core variant) and refiner index build; Vulkan refiner (conv0 device idx, bins, pool chain, fill, fused sync), coopmat2 fused row-gather GEMM, narrow-row subgroup NORM |
| `0003-ggml-pi4-refiner-pool-and-tc-bias.patch` | **pi4 only** (CUDA) | fused refiner pool kernel (`ggml_cuda_refiner_pool_fun`: 8 gathers + 7 adds -> one kernel, F32 accumulation in the graph's own order, bit-exact) and optional in-kernel bias for the non-split-K submconv tensor-core kernel (`ggml_cuda_submconv_tc_bias_foldable`, src[3]) |
| `0004-ggml-generic-pad-replicate.patch` | **generic** (CUDA only) | `ggml_pad_ext_replicate` — a third `GGML_OP_PAD` mode (`op_params[8] == 2`, edge clamp) so a REPLICATE ring costs one kernel instead of four full-tensor `ggml_concat` + four edge conts. MoGe-2's ConvStack is the consumer (2026-12-08: 144 of its 146 concat nodes, 4.83 ms = 10.0% of CUDA kernel time -> one 1.34 ms `pad_f32`). CPU is a zero/circular template pair and the Vulkan shader takes `op_params[8]` as a circular flag, so both keep the concat chain in the builder — their behaviour is unchanged byte-for-byte |
| `0005-ggml-generic-f16-gemm-fp32-accum.patch` | **generic** (CUDA only), **OPT-IN** | `CUBLAS_COMPUTE_32F` instead of `CUBLAS_COMPUTE_16F` for F16 x F16 GEMMs, gated on `MAPGGML_F16_GEMM_ACC32` (default = upstream FP16 accumulation). Upstream only reaches FP32 compute (and F32 *operands*, losing the F16 bandwidth win) through `prefer_f32_output`, which never fires on SM 8.9. The uniform `get_compute_type()` accessor is added to the F32/BF16 traits too — a dependent `traits::compute_type()` cannot be parsed while one specialisation exposes it as a variable. MoGe-2 opts in (`MoGe2Impl::configure_backend_env`); pi4 does NOT, because its F16 island writes its dst F16 through 0001's direct_out path and gets **3.3x worse** on the metric scale under FP32 accumulate (0.00468 -> 0.01538) |
| `0006-ggml-generic-im2col-adjacent-iow.patch` | **generic** (CUDA only), **BIT-EXACT** | one block owns 4 adjacent `iow` instead of 1, so with `s0==1` the 9x window taps land on consecutive elements of the same src cache line and the reuse reaches L1. Upstream gives a block ONE `(iow, ioh)` and gathers 576 elements spread over 64 channel planes 1.41 MB apart, so every tap misses to L2: measured 273 GB/s on a ~1000 GB/s part, i.e. the 34.7% im2col share was never bandwidth bound. Microbench 2.4-2.9x on the moge2 shapes; f16 43.3 -> 35.3 ms, q8_0 40.8 -> 32.9 ms end to end; all four moge2 outputs hash identically with and without `MAPGGML_NO_IM2COL_TP4`. The four `(src, dst)` type pairs are declared in `im2col.cuh` so the template dispatch inside `im2col_cuda()` stays clear of 0001's hunks |
| `0007-ggml-generic-convt-gemm.patch` | **generic** (CUDA only), **NOT bit-exact** | the `k==s==2` conv_transpose as four cuBLAS GEMMs plus a phase scatter. `oh = 2*ih+kh, ow = 2*iw+kw`, phase `p = kh*2+kw` turns `O_p[co, pix] = sum_ci Wp[p][co, ci] * X[ci, pix]` into a plain GEMM; `X` is already `[Cin, NP]` row-major in ggml order and only `W` needs a one-off repack (its ne layout interleaves the phase into the fastest axis). 6.9x / 6.8x / 5.8x on the three moge2 shapes (3.4 TFLOPS -> 31.5). The rewrite lives inside the op with pool buffers, precisely because a 6-D interleave cannot be expressed with ggml's 4-D views. The GEMM rounds `X` to F16, so moge2 f16 CUDA fx moves 0.00027 -> 0.00079 against a 0.001 floor (headroom 74% -> 21%, still 6/6 and 63/63 PASS); `MAPGGML_NO_CONVT_GEMM` is the control arm |

All seven are applied for every build (all 8 models). The split is organisational:
the pi3 / vggt / dust3r / mapanything / moge2 builders execute nothing from
0002/0003, so a reader can see at a glance which ggml changes a non-pi4 model
depends on. Upstream rebase therefore has one generic conflict surface and one
pi4 one.

Adding a change: append a NEW numbered patch on top (`0006-<generic|pi4>-*.patch`)
following pitfall #17 (`git add -N <new files> && git diff -- <only-this-patch's-files>`,
then `bash scripts/verify_ggml_patch_stack.sh`). Do not hand-edit 0001/0002/
0003/0004/0005.
0003 is the worked example of that rule (`RESULT: PASS` on 2026-11-27); 0004
(`RESULT: PASS` on 2026-12-08) and 0005 (`RESULT: PASS` on 2026-12-08) replay
clean on top of it.

Build note: `src/ggml-cuda/CMakeLists.txt` collects sources with a
configure-time `file(GLOB *.cu)`, so a patch that ADDS a `.cu` file (0003 adds
`refiner_pool.cu`) is invisible to an existing build tree. Re-run the configure
step once after pulling it (`cmake -S <repo> -B <build>` for the CUDA / dump
builds); a fresh worktree configures anyway. CPU / Vulkan builds do not compile
`ggml-cuda` and need nothing.
When the stack has grown again, re-consolidate with the line-level splitter
described below instead of merging by hand (it is a template, not turnkey:
its `GEN` set and its input directory are hard-wired to the archived 21-patch
stack and must be re-pointed at the then-active per-patch files).

## Old per-lever ids -> new patch (mapping)

Until 2026-11-27 the stack was 21 per-lever patches (0001-0006, 0008-0022).
They are kept verbatim in
[`archive-2026-11-27_per-lever/`](archive-2026-11-27_per-lever/) — NOT applied
(the scripts glob `*.patch` at the top level only). This directory is the ONLY
per-lever record: the submodule history stops at the pristine upstream pin (the
patches are applied to the worktree, never committed), so the lever-level diff
exists nowhere else. Code comments (~27 sites in `src/` + `scripts/`), benchmark
reports and AGENTS.md quote these ids as *lever ids*; every such reference
resolves to the archived file of the same number. Do not delete.

| old id | now in | lever | consumers |
|---|---|---|---|
| 0001 | 0001 generic | CUDA conv_transpose k==s fast path | all (CUDA) |
| 0002 | 0001 generic | TF32 disable env knob | all (CUDA) |
| 0003 | 0002 pi4 | CUDA fused submconv custom op (`ggml_cuda_submconv_fun`) | pi4 |
| 0004 | 0001 generic | `ggml_get_rows_typed` API + narrow-row grid-stride | all (CUDA), pi4 heavy user |
| 0005 | 0001 generic | CUDA norm / group-norm F16 in/out | all (CUDA) |
| 0006 | 0001 generic | Vulkan norm F16 | all (Vulkan) |
| 0008 | 0001 generic | Vulkan group-norm F16 | all (Vulkan) |
| 0009 | 0002 pi4 | CUDA refiner GPU index build | pi4 |
| 0010 | 0002 pi4 | CUDA submconv tensor-core fused (`ggml_cuda_submconv_tc_fun`) | pi4 |
| 0011 | 0001 generic | CUDA GN multi-block + im2col F16 src | all (CUDA) |
| 0012 | 0001 generic | Vulkan get_rows vec narrow-row | all (Vulkan) |
| 0013 | 0001 generic | Vulkan im2col F16 src | all (Vulkan) |
| 0014 | 0002 pi4 | Vulkan refiner conv0 device idx | pi4 |
| 0015 | 0002 pi4 | Vulkan subgroup-per-row NORM for contiguous rows with ne00 <= 64 (generic op, added for the pi4 refiner LN; bit-exact by contract) | pi4 on Vulkan (reachable by any model) |
| 0016 | 0002 pi4 | Vulkan refiner bins on device | pi4 |
| 0017 | 0002 pi4 | Vulkan refiner pool on device | pi4 |
| 0018 | 0002 pi4 | Vulkan refiner pool chain | pi4 |
| 0019 | 0002 pi4 | Vulkan refiner fill on device | pi4 |
| 0020 | 0002 pi4 | Vulkan coopmat2 fused row-gather GEMM (submconv tc) | pi4 |
| 0021 | 0002 pi4 | Vulkan refiner fused sync point | pi4 |
| 0022 | 0001 generic | CUDA mul_mat direct F16 dst (cuBLAS) | all (CUDA) |
| 0007 | — | negative result (Vulkan fused submconv), never active; kept in `benchmarks/results/pi4/p0007_negative/` | — |

(0007 was retired before this consolidation and is not part of the archive.)

## How the two patches were derived (and how to redo it)

The split is mechanical, not a hand merge — `0001 + 0002` applied to pristine
HEAD is **byte-identical** to the worktree that the 21-patch stack produced
(0003 came later, see above):

1. `archive-2026-11-27_per-lever/split_stack.py` replays the 21 patches one by
   one in a scratch clone, labels every line of every touched file with the
   patch that introduced its *current* content (a later edit relabels the
   line), then classifies each MINIMAL (`-U0`) hunk of `diff(HEAD, final)` as
   generic or pi4 by the labels of its `+` lines (and of its `-` lines, via
   the modifier of the HEAD line).
2. Four `-U0` insertion blocks held generic and pi4 lines side by side
   (`ggml-vulkan.cpp` 1036/5801, `vulkan-shaders-gen.cpp` 841/847); they were
   split by hand at line granularity (the `OVERRIDE` table in the script).
3. `archive-2026-11-27_per-lever/build_two_patch_stack.py` applies the
   generic-only zero-context patch to a pristine clone (tree A), then takes
   `0001 = diff(HEAD, A)` and `0002 = diff(A, final)` — two ordinary
   `git diff`s, so no hand-written hunk headers.
4. Verified on a third clone: `pristine -> 0001 -> 0002` byte-identical to
   the live worktree; `-R 0002` gives tree A, `-R 0001` gives pristine.
   `bash scripts/verify_ggml_patch_stack.sh` repeats exactly that on the real
   worktree and printed `RESULT: PASS` on 2026-11-27 (re-printed after 0003
   was appended).

One attribution caveat: `git diff` aligns a line that was moved with an old
line, so one inserted line (`#include "convert.cuh"` in `norm.cu`, from 0005)
fell through with an EMPTY label set (the code treats that as generic;
confirmed by eye — it is the `norm.cu` F16 include from 0005).
