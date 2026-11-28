# ggml patch stack

Every change to the vendored ggml (`third_party/ggml`, pinned @ `456172e`, v0.24.0)
travels as a git patch in this directory. `scripts/apply_ggml_patches.sh` applies
`*.patch` (top level only, sorted order, idempotent) at CMake configure time;
`scripts/verify_ggml_patch_stack.sh` is the authoritative iron-rule check (replay
from HEAD must be byte-identical to the live worktree, reverse must return to
pristine HEAD, zero patches skipped).

## Active stack (2026-11-27): three patches

| file | scope | what it carries |
|---|---|---|
| `0001-ggml-generic-kernels.patch` | **generic** — kernels/op changes every model may execute | conv_transpose k==s fast path, TF32 env knob, `ggml_get_rows_typed` (+ narrow-row grid-stride), CUDA norm / group-norm F16, CUDA GN multi-block + im2col F16 src, cuBLAS direct-F16 dst; Vulkan norm / group-norm F16, get_rows vec narrow-row, im2col F16 src |
| `0002-ggml-pi4-refiner-and-submconv.patch` | **pi4 only** | CUDA submconv custom op (+ tensor-core variant) and refiner index build; Vulkan refiner (conv0 device idx, bins, pool chain, fill, fused sync), coopmat2 fused row-gather GEMM, narrow-row subgroup NORM |
| `0003-ggml-pi4-refiner-pool-and-tc-bias.patch` | **pi4 only** (CUDA) | fused refiner pool kernel (`ggml_cuda_refiner_pool_fun`: 8 gathers + 7 adds -> one kernel, F32 accumulation in the graph's own order, bit-exact) and optional in-kernel bias for the non-split-K submconv tensor-core kernel (`ggml_cuda_submconv_tc_bias_foldable`, src[3]) |

All three are applied for every build (all 7 models). The split is organisational:
the pi3 / vggt / dust3r / mapanything builders execute nothing from 0002/0003, so a
reader can see at a glance which ggml changes a non-pi4 model depends on.
Upstream rebase therefore has one generic conflict surface and one pi4 one.

Adding a change: append a NEW numbered patch on top (`0004-<generic|pi4>-*.patch`)
following pitfall #17 (`git add -N <new files> && git diff -- <only-this-patch's-files>`,
then `bash scripts/verify_ggml_patch_stack.sh`). Do not hand-edit 0001/0002/
0003.
0003 is the worked example of that rule (`RESULT: PASS` on 2026-11-27).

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
