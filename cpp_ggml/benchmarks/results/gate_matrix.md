# (arch x quant x backend) parity gate matrix — 2026-09-21

Fixed torch-f32 references, 518x518 S=2 (frames518.bin):
pi3 <- spy_torch_pi3.py, mapanything <- spy_torch_mapanything.py,
vggt <- dump_torch_vggt.py. Gate thresholds scale with quantization
(f32/f16 x1, q8_0 x3, q5_K x6). Result: **33/33 PASS**.

## pi3 (worst-output median_rel vs torch f32)

| quant | CPU | CUDA | Vulkan |
|---|---|---|---|
| f16 | pose 0.00050 / lp 0.00363 / conf 0.0236 | 0.00066 / 0.00308 / 0.0228 | 0.00035 / 0.00268 / 0.0206 |
| f32 | 0.00051 / 0.00376 / 0.0242 | 0.00072 / 0.00341 / 0.0249 | 0.00036 / 0.00268 / 0.0206 |
| q8_0 | 0.00185 / 0.0169 / 0.0739 | 0.00174 / 0.0147 / 0.0728 | 0.00123 / 0.0110 / 0.0520 |
| q5_K | 0.00383 / 0.0159 / 0.0430 | 0.00389 / 0.0123 / 0.0855 | 0.00380 / 0.0107 / 0.0544 |

(conf is raw logits with |ref| ~ 1-10, so its med_rel overstates; the
f16 CPU numbers equal the recorded e2e gate 0.00248/0.00364/0.02266.)

## mapanything (9/9 PASS; worst-output median_rel)

| quant | CPU | CUDA | Vulkan |
|---|---|---|---|
| f16 | 0.00015 | 0.00167 | 0.00128 |
| q8_0 | 0.00212 | 0.00105 | 0.00138 |
| q5_K | 0.00498 | 0.00539 | 0.00485 |

## vggt (worst-output median_rel)

| quant | CPU | CUDA | Vulkan |
|---|---|---|---|
| f16 | 0.00248 | ~0.0011 | ~0.0025 |
| f32 | 0.00004 | 0.00205 | 0.00248 |
| q8_0 | 0.00324 | 0.00103 | 0.00171 |
| q5_K | 0.01783 | 0.01676 | 0.01375 |

Observations:
- The three backends agree to the same order on every (arch, quant);
  CUDA/Vulkan-vs-CPU deltas are backend float-order noise, not backend bugs.
- q8_0 costs < ~0.5% typical, q5_K < ~2% typical, consistent with the
  omega q8_0/q5_K ETH3D results recorded earlier.
- vggt-1b q8_0/q5_K were REGENERATED today: the converter QTYPES table had
  a wrong q8_0 type_size (20 instead of 34) that segfaults quantization and
  would have produced truncated GGUFs; the pre-existing omega q8_0/q5_K
  files predate the bug (verified by size arithmetic) and remain valid.

## pi3x — 2026-09-22, 12/12 PASS (added to the matrix)

Gate thresholds calibrated to pi3x's own noise floor: lp med_rel
~0.015 for BOTH f16 and f32 (flash_attn_ext keeps K/V f16; the
retrained decoder amplifies it ~9x) -> base threshold 0.020.
Cells: pose16 med_rel / local_points med_rel / scale rel.

| quant | CPU | CUDA | Vulkan |
|---|---|---|---|
| f16 | pose 0.00123 / lp 0.01498 / sc 0.00036 | pose 0.00174 / lp 0.01683 / sc 0.00031 | pose 0.00199 / lp 0.01858 / sc 0.00028 |
| f32 | pose 0.00125 / lp 0.01486 / sc 0.00038 | pose 0.00184 / lp 0.01631 / sc 0.00031 | pose 0.00203 / lp 0.01859 / sc 0.00029 |
| q8_0 | pose 0.00193 / lp 0.01389 / sc 0.00033 | pose 0.00281 / lp 0.01199 / sc 0.00038 | pose 0.00292 / lp 0.02340 / sc 0.00041 |
| q5_K | pose 0.00934 / lp 0.08797 / sc 0.00338 | pose 0.00917 / lp 0.07246 / sc 0.00369 | pose 0.01073 / lp 0.08421 / sc 0.00369 |


## dust3r — 2026-09-23, 12/12 PASS (M5, added to the matrix)

Pair-wise branch (512_dpt, 512x512 S=2, teaser-frame parity). Gate
thresholds calibrated to dust3r's own noise floor: lp med_rel ~0.0002
(f16/f32, the DPT head has no amplifying res-chain like pi3x's ConvHead)
-> base threshold 0.020 left generous. Cells: local_points med_rel /
conf med_rel.

| quant | CPU | CUDA | Vulkan |
|---|---|---|---|
| f16 | lp 0.00019 / conf 0.00056 | lp 0.00153 / conf 0.00475 | lp 0.00164 / conf 0.00382 |
| f32 | lp 0.00019 / conf 0.00052 | lp 0.00141 / conf 0.00304 | lp 0.00164 / conf 0.00382 |
| q8_0 | lp 0.00155 / conf 0.00881 | lp 0.00237 / conf 0.00751 | lp 0.00202 / conf 0.00539 |
| q5_K | lp 0.00387 / conf 0.01556 | lp 0.00868 / conf 0.05333 | lp 0.00690 / conf 0.05650 |

Observations:
- Quantization degradation is remarkably mild (q8_0 ~0.2%, q5_K ~0.4-0.6%
  on lp) — the croco decoder + dust3r DPT is the most quant-robust
  architecture in the repo so far; f16 is recommended (already 2x faster
  weights than f32 at identical accuracy).
- Conf is 1+exp(x) (vmin=1): its med_rel overstates (denominator ~1).
- No pose outputs (dust3r has no pose head; global alignment is an
  out-of-network optimizer, not ported).

## vggt-omega-256-text — 2026-09-24, f16 CPU PASS (text head added)

The C++ graph now implements the official TextAlignmentHead (M-omega
follow-up; weights were already travelling in the 256-text GGUF as f32/f16
extras alongside the `vggt.enable_text_alignment` flag). 256x256 S=2
teaser-frame gate, official torch reference via `dump_torch_stages.py`
(built with enable_alignment=True):

| key | value |
|---|---|
| pose_enc max_abs | 0.00016 |
| depth median_rel | 0.0001 |
| text_embedding cosine | **1.000000** (gate > 0.999) |

Also first-verified this day: resolution generalization (512 weights @ 256
input, pose maxdiff 8.7e-5) — the gate matrix had only ever covered the
nominal per-variant resolution.

## vggt-1b points output + S=4 multi-view parity — 2026-09-24

Two residual-parity findings closed the same day:
1. `.points.bin`/`.points_conf.bin` were captured by VGGTImpl but never
   written by the cli's vggt-family branch (the torch reference generator
   always emitted them). After the cli fix the S=2 gate passes with
   points med_rel 0.00004 / points_conf 0.00000.
2. First-ever S>2 numeric parity: vggt-1b at S=4 (518x518) passes all five
   outputs (med_rel <= 0.00006); vggt-omega at S=4 passes pose max 0.0015 /
   depth med_rel 0.0006. cmp_gate_matrix.py gained an optional [S H W]
   override for non-default view counts.
Also this day: vggt-omega's official ETH3D bench extended from 10 to 130
sets (bench_official_eth3d_130set.md) — two-sided deltas all <1%,
pose_auc_5 79.2 vs the official reference 79.53.

## vggt-omega — 2026-09-30, 15/15 PASS (moved into the unified matrix)

First inclusion here (omega previously gated through scripts/e2e_gate.sh
with its fixed 0.005 thresholds). Contract: pose_enc (S,9) + depth (S,H,W)
+ depth_conf (S,H,W) at 512x512 S=2 on the canonical /tmp/frames512.bin;
torch f32 reference via dump_torch_stages.py (ref.npz). med_rel per output:

| quant | CPU | CUDA | Vulkan |
|---|---|---|---|
| f16 | pose 0.00042 / depth 0.00059 / conf 0.00064 | pose 0.00496 / depth 0.00174 / conf 0.00678 | pose 0.00377 / depth 0.00180 / conf 0.00480 |
| f32 | pose 0.00040 / depth 0.00047 / conf 0.00037 | pose 0.00031 / depth 0.00323 / conf 0.00283 | pose 0.00377 / depth 0.00180 / conf 0.00480 |
| q8_0 | pose 0.00146 / depth 0.00602 / conf 0.00771 | pose 0.00304 / depth 0.00818 / conf 0.01131 | pose 0.00311 / depth 0.00325 / conf 0.00992 |
| q6_K | pose 0.02426 / depth 0.00655 / conf 0.01274 | pose 0.02563 / depth 0.00532 / conf 0.02645 | pose 0.02459 / depth 0.00857 / conf 0.02536 |
| q5_K | pose 0.02330 / depth 0.08888 / conf 0.02094 | pose 0.01183 / depth 0.10382 / conf 0.02791 | pose 0.01029 / depth 0.04394 / conf 0.02582 |
  (q5_K removed 2026-09-30 — dominated by q6_K; row kept as the final
  measured record)

(f32 Vulkan equals the f16 row: the Vulkan path upcasts weights to f32,
like the CPU lin() cast — the f16 and f32 GGUFs are numerically the same
model on that backend.)

Thresholds calibrated to the canonical-frame floors with >= 1.4x margin:
pose med < 0.010x and max < 0.050x, depth med < 0.005x (q5_K: 0.15),
depth_conf med < 0.050x; x = quant scale (f32/f16 1, q8_0 3, q5_K 6).
Per-cell numbers: results/vggt-omega/gate_matrix_log.txt and
charts/vggt-omega/gate_summary.json (rendered into pose_error_heatmap /
quant_pareto_3d).

Findings of the 2026-09-29/30 re-verification:
- Bit-identical A/B: a worktree build at 36e621b (pre "opt vggt")
  reproduces the current outputs exactly — the 09-25 commits (opt vggt,
  C API) changed no numerics; the convT k==s fast path was already part of
  the 09-19 era binaries (see RESULTS.md §1).
- The q5_K depth floor is FRAME-dependent: ~0.0027 med_rel on benign random
  frames (seed 7) vs ~0.10 on the LCG parity frames (heavy tail of
  rel = |d-r|/max(|r|,0.05) on OOD inputs). Real-data impact is far
  smaller: on the official ETH3D 130 sets the q5_K AbsRel regression vs
  torch stays <= 9% relative on every metric — q6_K is the ~1 GB sweet
  spot (ETH3D depth AbsRel matches torch f32 exactly, ATE beats it); then
  q8_0/f16. q5_K was removed for omega the same day (dominated by q6_K);
  pi3x/dust3r/mapanything followed. Final rule (2026-10-01): ONE measured
  K tier per model — pi3 and vggt-1b instead KEPT q5_K (pi3's is its best
  depth/rot/ATE/pointmaps tier, vggt-1b's has the best AUC5) and their
  q6_Ks were removed (no best metric / weakest tier on 5 of 7).
- Fresh 13-set ETH3D evals are byte-identical to the committed ones for all
  12 configs (512/416/text x torch/f16/q8_0/q5_K); the refreshed 130-set
  two-sided table matches the committed one to 4-5 decimals
  (AUC5 79.23/79.08, ATE 0.00655/0.00662).

## pi4 — 2026-11-27, 9/9 PASS (lev24 archive gate)

kart.mp4 frames (512x512 S=2) with `--tracking`, torch ref = the bf16-autocast
spy with tracking (/tmp/mapggml/ref/pi4_kart_trk). Current binary = patch
stack 0001-0003 (lev24: CUDA refiner pool-fused kernel + tensor-core bias
fold). Geometry med_rel + metric scale vs torch:

| quant | CPU | CUDA | Vulkan |
|---|---|---|---|
| f32 | pose 0.00443 / lp 0.00522 / scale 0.00938 | pose 0.00354 / lp 0.00638 / scale 0.00041 | pose 0.00638 / lp 0.00754 / scale 0.00231 |
| f16 | pose 0.00459 / lp 0.00502 / scale 0.00906 | pose 0.01455 / lp 0.01055 / scale 0.01870 | pose 0.00648 / lp 0.00749 / scale 0.00200 |
| q8_0 | pose 0.01287 / lp 0.00645 / scale 0.01556 | pose 0.00216 / lp 0.01042 / scale 0.00682 | pose 0.00802 / lp 0.02317 / scale 0.02980 |

Tracking outputs pass on every cell too (tracks_2d mean 0.006-1.9 vs
gate 3.6, tracks_3d mean 0.06-0.09 vs 0.15, tracks_3d NaN agreement
>= 0.9987 vs 0.996). The opt-in `--f16-act` encoder-island tier (CUDA only):
kart 3/3 + teaser 3/3 = **6/6 PASS**. **K tier stops at q8_0** (q6_K metric
scale rel 0.12 on the teaser frames, removed 2026-11-21; q6_K and q5_K were
re-measured on the kart frames 2026-11-28 and both fail 0/3 — last section). Logs:
[results/pi4/lev24_pool_fuse/gate_lev24.log](pi4/lev24_pool_fuse/gate_lev24.log),
`results/pi4/gate_matrix_pi4_f16act.log`.

## 2026-11-27 — full-fleet re-gate: 51/54 PASS, 3 FAIL

Command: `scripts/e2e_gate_matrix.sh "vggt_omega pi3 pi3x mapanything vggt
dust3r" "f16 f32 q8_0 q6_K q5_K"` on the current binary. Raw log:
[gate_matrix_fleet_2026-11-27.log](gate_matrix_fleet_2026-11-27.log)
(per-model splits: `results/<model>/gate_matrix_log_2026-11-27.txt`).

**The gate frames changed since the 09-30/10-01 tables above.** Those tables
were measured on random LCG frames; /tmp was wiped by the 2026-11-05 reboot
and the launcher regenerated the parity frames from real images
(`/tmp/frames518.bin` 2026-11-22 = assets/teaser.png duplicated into both
views; `/tmp/frames512.bin` 2026-11-20 = the kart.mp4 extract), and the torch
refs were re-dumped on those frames on 2026-11-23. Quant-noise floors are
frame-dependent, so the absolute med_rel values are NOT comparable with the
sections above; compare within this table. Thresholds were left at the
09-30/10-01 calibration except where cmp_gate_matrix.py was re-calibrated on
2026-11-25 (vggt depth, omega q6_K depth, pi4).

Worst-output med_rel per cell (pose / depth-or-local_points):

| model | quant | CPU | CUDA | Vulkan | vs 10-01 table (CPU cell) |
|---|---|---|---|---|---|
| vggt-omega | f16 | 0.00012 / 0.00069 | 0.00042 / 0.00314 | 0.00154 / 0.00416 | depth 0.00059 -> 0.00069 |
| vggt-omega | q8_0 | 0.00188 / **0.01707 FAIL** | 0.00115 / 0.00802 | 0.00385 / 0.00871 | depth 0.00602 -> 0.00749 (10-06 bin) -> 0.01707 |
| vggt-omega | q6_K | 0.01182 / 0.01555 | 0.00480 / 0.01930 | 0.00459 / 0.02418 | depth 0.00655 -> 0.01555 (re-calibrated 11-25) |
| pi3 | f16 | 0.00003 / 0.00136 | 0.00016 / 0.00113 | 0.00034 / 0.00338 | lp 0.00366 -> 0.00136 |
| pi3 | q8_0 | 0.00067 / 0.01086 | 0.00151 / 0.01162 | 0.00100 / 0.00558 | lp 0.01886 -> 0.01086 |
| pi3 | q5_K | 0.00490 / **0.07286 FAIL** | 0.00579 / 0.04780 | 0.00429 / 0.05847 | lp 0.01718 -> 0.06314 (10-06 bin) -> 0.07286 |
| pi3x | f16 | 0.00011 / 0.00259 | 0.00210 / 0.00465 | 0.00065 / 0.01321 | lp 0.01498 -> 0.00259 |
| pi3x | q8_0 | 0.00261 / 0.01435 | 0.00424 / 0.01179 | 0.00133 / 0.01195 | lp 0.01389 -> 0.01435 |
| pi3x | q6_K | 0.00491 / **0.08182 FAIL** | 0.00470 / 0.01453 | 0.00512 / 0.01121 | lp 0.05517 -> 0.04687 (10-06 bin) -> 0.08182 |
| mapanything | f16 | 0.00012 / 0.00029 | 0.00098 / 0.00028 | 0.00054 / 0.00181 | depth 0.00006 -> 0.00029 |
| mapanything | q8_0 | 0.00139 / 0.00128 | 0.00141 / 0.00390 | 0.00153 / 0.00546 | depth 0.00043 -> 0.00128 |
| mapanything | q6_K | 0.00529 / 0.02551 | 0.00370 / 0.00694 | 0.00327 / 0.00326 | depth 0.01120 -> 0.02551 |
| vggt-1b | f16 | 0.00001 / 0.00027 | 0.00026 / 0.00207 | 0.00003 / 0.00791 | depth 0.00007 -> 0.00027 |
| vggt-1b | q8_0 | 0.00050 / 0.00545 | 0.00026 / 0.01561 | 0.00047 / 0.01458 | depth 0.00324 -> 0.00545 |
| vggt-1b | q5_K | 0.00465 / 0.05879 | 0.00435 / 0.03592 | 0.00381 / 0.05290 | depth 0.01783 -> 0.05879 (re-calibrated 11-25) |
| dust3r | f16 | lp 0.00016 | lp 0.00143 | lp 0.00159 | lp 0.00019 -> 0.00016 |
| dust3r | q8_0 | lp 0.00980 | lp 0.00984 | lp 0.00254 | lp 0.00155 -> 0.00980 |
| dust3r | q6_K | lp 0.03234 | lp 0.02135 | lp 0.01391 | lp 0.00290 -> 0.03234 |

All 36 f16/q8_0 cells except omega q8_0 CPU pass; every f32 cell passes.

**Attribution of the 3 FAILs** — same frames, same GGUFs, same CPU backend,
current binary vs a worktree build of the 2026-10-06 tree (d76732e, before
the 2026-10-17 graph changes):

| cell (CPU) | 10-01 table (old frames) | 10-06 binary (teaser frames) | current binary (teaser frames) | cause |
|---|---|---|---|---|
| omega q8_0 depth (thr 0.015) | 0.00602 PASS | 0.00749 PASS | **0.01707 FAIL** | binary: the 10-17 conv routing (F32-im2col) moves this floor 2.3x |
| pi3 q5_K local_points (thr 0.06) | 0.01718 PASS | **0.06314 FAIL** | **0.07286 FAIL** | frames: teaser floor is 3.7x the old random-frame floor; binary adds 15% |
| pi3x q6_K local_points (thr 0.06) | 0.05517 PASS | **0.04687 FAIL** (pose max 0.16) | **0.08182 FAIL** | both: the 10-06 binary fails on pose16 max instead; current binary improves pose16 4.7x but moves lp 1.7x |

(f16 controls on the same frames: omega depth 0.00169 -> 0.00069, pi3 lp
0.00129 -> 0.00136, pi3x lp 0.00277 -> 0.00259.)

These are synthetic-frame parity floors, not real-data regressions — the
official 130-set ETH3D tables were re-measured on the current binary the
same day (see each model's `bench_official_eth3d*.md`): on CUDA the same
tiers pass the gate and their 130-set results stay within ~3% of f16 — omega
q8_0 depth 0.02109 vs f16 0.02088, pi3 q5_K and pi3x q6_K are their model's
best tier on pointmaps/ATE/rotation. Thresholds were
NOT relaxed here: the 2026-11-25 re-calibration pattern (worst backend floor
x >= 1.4) would give omega q8_0 depth 0.026, pi3 q5_K lp 0.110, pi3x q6_K lp
0.125 — that re-calibration was NOT adopted; the root cause was fixed instead
(2026-11-28 section below, same thresholds, 57/57 PASS). Reproducing this matrix needs the launcher's
parity frames; `scripts/e2e_gate_matrix.sh` does not regenerate them (run
`./run_mapggml.sh gate` once after a /tmp wipe, then
`scripts/regen_gate_refs.sh`).

## 2026-11-28 — full-fleet re-gate after the root-cause fix: 57/57 PASS, 0 FAIL

Command: `scripts/e2e_gate_matrix.sh` (all seven archs, shipped tiers) on
`build-{cpu,cuda,vulkan}` rebuilt 2026-11-28 13:24 after the CPU encoder
dequant-staging fix. Raw log:
[gate_matrix_fleet_2026-11-28.log](gate_matrix_fleet_2026-11-28.log)
(per-model splits: `results/<model>/gate_matrix_log_2026-11-28.txt`, pi4
included). Same frames and torch refs as 2026-11-27; **thresholds unchanged**
(`cmp_gate_matrix.py`).

**Root cause of the three 2026-11-27 FAILs** (all CPU cells): ggml-cpu's
`ggml_compute_forward_mul_mat` quantizes the ACTIVATIONS whenever a weight is
quantized — to Q8_0 blocks of 32 for q8_0 weights, to a single fp16 scale per
block of 256 for the K-quants — while CUDA/Vulkan dequantize the weights and
run the matmul in f16/f32. The ViT encoder's activation outlier channels
(DINOv2-style, see AGENTS.md #25) make that activation rounding the dominant
error: with native quant the CPU q8_0 floors sat 3-5x above the CUDA floors
of the same tier (omega depth 0.01707 vs 0.00802). Direct evidence: same
binary, same frames, same conv routing, only the weight staging changes — and
omega q8_0 CPU depth falls 0.01707 -> 0.00544 (table below). The teaser frames
and the 2026-10-17 F32-im2col conv routing were only the trigger that pushed
three cells over; they are not the cause.

**Fix** (`cpu_dequant_prefixes()` hook in `src/vggt_graph.cpp`, builder
layer, no ggml patch): on the CPU backend `stage_weights()` dequantizes the
encoder's quantized weights to F32 at load time, so the encoder matmuls run
in F32 exactly like the f16 tier; the decoder/heads keep their native int8
weights. Prefix per arch: `bb.` (vggt-omega, vggt-1b, mapanything, pi3,
pi3x — their quantized `bb.*` tensors are exactly the encoder blocks),
`enc.` (dust3r), `enc.blocks` (pi4). `MAPGGML_CPU_NATIVE_QUANT=<non-empty>`
restores the pre-fix native path (not gate-covered). Cost: the staged F32
encoder takes 4 bytes per encoder parameter (302M encoder params for
omega/vggt-1b/pi3/pi3x/dust3r -> 1.12 GiB, mapanything 680M -> 2.53 GiB, pi4
227M -> 0.84 GiB; the f16 tier is unchanged — it was already staged as F32)
and no measurable speed change (2026-11-28 CPU latency rows in
`models/MODEL_CARDS.md` §1.1).

pi4 q8_0 CPU A/B on the three prefix variants (pose16 / local_points / scale
med_rel, kart frames) — the decisive evidence that the prefix must stop
short of the bridge projection (`enc.projection.weight`):

| CPU q8_0 variant | pose16 | local_points | scale rel | tensors staged |
|---|---|---|---|---|
| native quant (pre-fix) | 0.01287 | 0.00645 | 0.01556 | 0 / 366 |
| `enc.` (incl. enc.projection) | 0.00805 | 0.01306 | 0.02242 | 109 / 366 |
| **`enc.blocks` (shipped)** | **0.00750** | 0.00665 | **0.00501** | 108 / 366 |

Worst-output med_rel per cell (pose / depth-or-local_points; last column =
CPU cell 2026-11-27 -> 2026-11-28):

| model | quant | CPU | CUDA | Vulkan | CPU acc med_rel 11-27 -> 11-28 |
|---|---|---|---|---|---|
| vggt-omega | f16 | 0.00012 / 0.00069 | 0.00042 / 0.00314 | 0.00154 / 0.00416 | 0.00069 -> 0.00069 |
| vggt-omega | q8_0 | 0.00142 / 0.00544 | 0.00115 / 0.00802 | 0.00385 / 0.00871 | 0.01707 FAIL -> **0.00544 PASS** (thr 0.015) |
| vggt-omega | q6_K | 0.00539 / 0.02623 | 0.00480 / 0.01930 | 0.00459 / 0.02418 | 0.01555 -> 0.02623 (thr 0.035) |
| pi3 | f16 | 0.00003 / 0.00136 | 0.00016 / 0.00113 | 0.00034 / 0.00338 | 0.00136 -> 0.00136 |
| pi3 | q8_0 | 0.00107 / 0.00608 | 0.00151 / 0.01162 | 0.00100 / 0.00558 | 0.01086 -> 0.00608 |
| pi3 | q5_K | 0.00465 / 0.05739 | 0.00579 / 0.04780 | 0.00429 / 0.05847 | 0.07286 FAIL -> **0.05739 PASS** (thr 0.06, margin 4%) |
| pi3x | f16 | 0.00011 / 0.00259 | 0.00210 / 0.00465 | 0.00065 / 0.01321 | 0.00259 -> 0.00259 |
| pi3x | q8_0 | 0.00465 / 0.00477 | 0.00424 / 0.01179 | 0.00133 / 0.01195 | 0.01435 -> 0.00477 |
| pi3x | q6_K | 0.00401 / 0.01886 | 0.00470 / 0.01453 | 0.00512 / 0.01121 | 0.08182 FAIL -> **0.01886 PASS** (thr 0.06) |
| mapanything | f16 | 0.00012 / 0.00029 | 0.00098 / 0.00028 | 0.00054 / 0.00181 | 0.00029 -> 0.00029 |
| mapanything | q8_0 | 0.00159 / 0.00778 | 0.00141 / 0.00390 | 0.00153 / 0.00546 | 0.00128 -> 0.00778 (thr 0.03) |
| mapanything | q5_K | 0.00746 / 0.05029 | 0.00093 / 0.02594 | 0.00117 / 0.04216 | not in the 11-27 run — added later that day, separate 3/3 PASS (thr 0.06, margin 16%) |
| vggt-1b | f16 | 0.00001 / 0.00027 | 0.00026 / 0.00207 | 0.00003 / 0.00791 | 0.00027 -> 0.00027 |
| vggt-1b | q8_0 | 0.00083 / 0.01852 | 0.00026 / 0.01561 | 0.00047 / 0.01458 | 0.00545 -> 0.01852 (thr 0.022, margin 16%) |
| dust3r | f16 | lp 0.00016 | lp 0.00143 | lp 0.00159 | 0.00016 -> 0.00016 |
| dust3r | q8_0 | lp 0.00198 | lp 0.00984 | lp 0.00254 | 0.00980 -> 0.00198 |
| dust3r | q6_K | lp 0.01314 | lp 0.02135 | lp 0.01391 | 0.03234 -> 0.01314 |
| pi4 | f32 | 0.00443 / 0.00522 | 0.00354 / 0.00638 | 0.00638 / 0.00754 | lev24 archive: unchanged (f32 retired later that day) |
| pi4 | f16 | 0.00459 / 0.00502 | 0.01455 / 0.01055 | 0.00648 / 0.00749 | lev24 archive: unchanged |
| pi4 | q8_0 | 0.00750 / 0.00665 | 0.00216 / 0.01042 | 0.00802 / 0.02317 | 0.01287 / 0.00645 -> 0.00750 / 0.00665 (scale 0.01556 -> 0.00501) |

Reading the table honestly:
- the three former FAILs pass with the thresholds untouched; the f16 rows are
  bit-for-bit unchanged (the fix does not touch F16 weights);
- the fix is not monotone. mapanything q8_0 CPU depth 0.00128 -> 0.00778,
  vggt-1b q8_0 CPU depth 0.00545 -> 0.01852 and omega q6_K CPU depth 0.01555
  -> 0.02623 moved UP: those CPU cells were below the GPU floors before and now
  sit at the same level as the CUDA/Vulkan cells of their tier (vggt-1b q8_0:
  CPU 0.01852 vs CUDA 0.01561 / Vulkan 0.01458) — the remaining floor is the
  decoder/heads' native quant path (staging deliberately stops at the encoder),
  which the pre-fix activation rounding happened to partly mask; that masking
  is an interpretation, the measured fact is the level match. All stay inside
  their thresholds; the two tightest margins are vggt-1b q8_0 (16%) and pi3
  q5_K (4%, and the Vulkan cell 0.05847 is as tight);
- every CUDA and Vulkan cell is identical to 2026-11-27 (the code path is CPU
  only) except pi4 q8_0 CPU vs the lev24 archive: pose16 0.01287 -> 0.00750,
  local_points 0.00645 -> 0.00665, scale 0.01556 -> 0.00501 (conf 0.00217 ->
  0.00531, thr 0.009); the other 8 pi4 cells are identical to the archive.

Retired the same day (not in the matrix any more): mapanything q6_K,
vggt-1b q5_K (vggt-1b's K tier stops at q8_0) and every f32 GGUF — the eight of
the six older models first, pi4's later that day (its three f32 cells above
are the record of the retired tier) — `benchmarks/results/FLEET_QUANT_CONFIRMATION.md`.

Added later that day: mapanything q5_K, 3/3 PASS in a separate run appended
to `mapanything/gate_matrix_log_2026-11-28.txt` (raw:
`gate_matrix_log_mapanything_q5_K_2026-11-28.txt`; thresholds 0.06, pts3d
0.12) — pose_raw / depth med_rel CPU 0.00746 / 0.05029, CUDA 0.00093 / 0.02594,
Vulkan 0.00117 / 0.04216. The fleet log keeps its 57 cells; 57 + 3 = 60
shipped cells pass.

Measured the same day, never shipped: pi4 q6_K (re-converted) and q5_K
(first measurement), 0/3 each on the matrix's own kart frames with the
shipped pi4 thresholds; the q8_0 control is 3/3 and digit-identical to the
pi4 q8_0 row above (raw `pi4/gate_matrix_pi4_k_tiers_2026-11-28.log`).
med_rel, CPU / CUDA / Vulkan:

| tier | pose16 (thr 0.053) | local_points (0.047) | conf (0.009) | points (0.49) | scale rel (0.045) | tracks_2d mean (3.6) | tracks_3d mean (0.15) |
|---|---|---|---|---|---|---|---|
| q6_K | 0.12333 / 0.13345 / 0.12445 | 0.06894 / 0.06886 / 0.08312 | 0.01518 / 0.01411 / 0.01528 | 0.75447 / 0.79893 / 0.77846 | 0.08013 / 0.08526 / 0.06459 | 24.74 / 25.39 / 25.19 | 0.698 / 0.745 / 0.729 |
| q5_K | 0.03816 / 0.06475 / 0.05833 | 0.12588 / 0.15331 / 0.14011 | 0.00859 / 0.01167 / 0.00940 | 0.26650 / 0.36864 / 0.34632 | 0.02002 / 0.04766 / 0.03208 | 17.68 / 19.39 / 19.22 | 0.345 / 0.411 / 0.402 |

The response is NOT monotonic in bit width (q5_K: better pose / scale /
tracking, 2x worse local_points) but both tiers are far outside the gate,
and on the 130-set protocol both are the worst two tiers (q5_K vs f16: pointmaps +9.9%, depth +8.1%, ATE +10.3%, AUC@5 -6.46 points, rotation +14.0%; worse than q6_K on all five geometry / pose metrics). Size is no
argument either: q6_K 0.89 GB (+0.3% vs q8_0), q5_K 0.85 GB (-4.9%): 122.2M of pi4's 498.9M parameters are non-Linear tensors (conv / refiner / norm) that stay F32 in every quant tier, and 29.5M Linear parameters in 98 tensors have a row width that is not a multiple of 256, so the 256-block K-quants reach 347.2M parameters where q8_0's 32-block reaches all 376.7M. The K tier for pi4 stays at q8_0.
