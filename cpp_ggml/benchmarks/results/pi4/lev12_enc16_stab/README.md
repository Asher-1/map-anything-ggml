# lev12-D: encoder F16 island default-on — lev11 verdict REVERSED (2026-11-24)

## Question

lev11 (§5.17) reverted the decoupled encoder F16 island as NET NEGATIVE:
stage1 −4.5 ms but stage3 +77.9 ms because graph B rebuilt EVERY iteration
(`refiner_build_b` 0.54 → 9.31 ms) — the f16 depth perturbation allegedly
spread points into more voxels, overflowing the persistent `gb_caps`.
Lever D asked: can refiner stabilization (bigger headroom / voxel policy)
make the encoder island net-positive on the default tier?

## Finding: the churn premise no longer holds

Added telemetry knobs (builder-only, `src/vggt_graph.cpp`):
- `MAPGGML_GB_TRACE=1` — per-iter `[gb]` n_alive/capacity/rebuild trace;
- `MAPGGML_GB_HEADROOM=<f>` — overrides the 1.1 capacity growth factor
  (default 1.1 = unchanged).

With the CURRENT monotonic capacity policy
(`gb_caps[l] = max(old, n_alive[l]*1.1+1)`, rebuild only on overflow):

| scene | mode | rebuilds | n_alive lvl1 trajectory (f0 it0→it2) |
|---|---|---|---|
| kart | default | 1 (f0 it0) | 113591 → 108567 → 107693 |
| kart | ENC16 on | 1 (f0 it0) | 113449 → 108415 → 107403 |
| teaser | default | 1 (f0 it0) | 90726 → 87314 → 86675 |
| teaser | ENC16 on | 1 (f0 it0) | 90741 → 87288 → 86170 |

Encoder-island on/off n_alive differs < 0.2% on BOTH scenes; the active
sets SHRINK monotonically within the 10% headroom. No churn, no capacity
overshoot — `MAPGGML_GB_HEADROOM` has nothing to stabilize. The lev11
per-iter rebuilds were a property of the then-current capacity policy
(since replaced by the monotonic max policy), NOT an intrinsic cost of
the encoder island. (Telemetry logs: `/tmp/gb_trace_d_{off,on}.log`,
`/tmp/gb_trace_dt_{off,on}.log`.)

## Numeric identity

- ctrl identity: final binary `MAPGGML_NO_ENC16=1` reproduces the
  pre-change default md5 **5/5 SAME** (kart pose/depth/local_points/
  conf/points).
- final default path == experiment ENC16-on path **5/5 SAME** (the A/B
  below carries over to the shipped binary verbatim).
- island perturbation (kart, on vs off): depth med_rel 0.0079 /
  local_points 0.0091 / points cos 0.9987 / pose cos 0.9996 — inside the
  f16 island noise floor (cf. dec16/ph16).

## A/B (loaded day, teaser 512x512 S=2, f16 tier, same-load alternating)

geo: 5 rounds, repeats 7 warmup 2 (`ab_geo_r{1..5}_{off,on}.json`):

| round | off p50 | on p50 | Δ |
|---|---|---|---|
| r1 | 220.0 | 218.6 | −1.4 |
| r2 | 227.5 | 202.1 | −25.4 |
| r3 | 214.9 | 226.6 | +11.7 |
| r4 | 205.7 | 203.0 | −2.7 |
| r5 | 207.9 | 202.9 | −5.0 |
| **med** | **214.9** | **203.0** | **−11.9 ms (0.945x)** |

on wins 4/5 rounds. Stage medians (all samples): stage1_backbone
74.2 → 68.2 (**−6.0 ms, stable every round** — the encoder GEMM gain is
real); stage2_point_head 39.2 → 43.2 (+4.0); stage3_refiner 69.3 → 70.0
(+0.7, FLAT — no lev11 penalty); `refiner_build_b` ~1 ms both modes.

trk: 3 rounds (`ab_trk_r{1..3}_{off,on}.json`): p50 med 1083.3 → 841.9,
but stage4_tracking swings 387–606 ms with desktop load and the per-round
deltas are inconsistent (r2 on loses) — treat the trk median as
load-contaminated; the reliable trk signal is stage1 −7 ms with stage3
flat. Geo is the clean end-to-end verdict.

## Gate

**30/30 PASS** (final default-on binary, all three builds rebuilt):
kart 9/9 (`gate_kart.log`) + kart f16act 6/6 (`gate_kart_f16act.log`) +
teaser 9/9 (`gate_teaser.log`) + teaser f16act 6/6
(`gate_teaser_f16act.log`). CPU/Vulkan/f32-tier metrics unchanged (the
guard is CUDA non-f32 only). Tight-but-passing margins on CUDA f16 kart
(same island as lev11's gate): visibility mean 0.01434 < 0.015,
tracks_2d mean 3.20 < 3.6, tracks_3d mean 0.123 < 0.15; pose16 med
0.0146 vs floor 0.053. q8_0 CUDA pose16 med 0.0022 / max 0.0106
(dequant staging).
Teaser gate used the launcher ref `/tmp/mapggml/ref/pi4` via a
frames/refs-swapped copy of e2e_gate_matrix.sh.

## Decision

**POSITIVE, shipped default-on** (CUDA, non-f32 weights; dec16/ph16
pattern). `enc16 = f16a() || (!NO_ENC16 && CUDA && dtype != "f32")`.
`MAPGGML_NO_ENC16=1` = same-binary ctrl. f32 weight tier / CPU / Vulkan
unchanged. GB_TRACE / GB_HEADROOM kept as documented telemetry
infrastructure (defaults preserve behavior).

Lesson (candidate AGENTS pitfall): a NEGATIVE verdict rooted in a
runtime-cost mechanism (capacity churn) must be RE-PROBED after the
mechanism's subsystem changes — the lev11 encoder-island rejection was
invalidated by the later monotonic gb_caps policy, silently leaving
−12 ms on the table for a round.