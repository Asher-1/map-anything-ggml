#!/usr/bin/env python3
"""Gate comparator for the (arch x quant x backend) matrix.

Usage: cmp_gate_matrix.py <arch> <out-prefix> [S H W]
       cmp_gate_matrix.py <arch> <out-prefix> <quant> [ref] [S H W]
       cmp_gate_matrix.py <arch> <out-prefix> <quant> [ref]
Arch keys match the GGUF general.architecture values (vggt-omega gates
through scripts/e2e_gate.sh instead). Reference caches (torch f32, fixed
parity frames):
  pi3          /tmp/pi3_spy2      (spy_torch_pi3.py)
  pi3x         /tmp/pi3x_smoke/torch.*  (spy_torch_pi3x.py)
  mapanything  /tmp/ma_spy        (spy_torch_mapanything.py)
  vggt         /tmp/vggt1b_torch  (dump_torch_vggt.py, pose_enc S,9)
  dust3r       /tmp/mapggml/ref/dust3r  (spy_torch_dust3r.py; 512x512,
               per-view files merged in the s0/s1 CLI contract order)
Prints per-output max/median errors; exits non-zero above thresholds that
scale with the weight quantization level (f32/f16 tight, q8_0 3x, q5_K 6x).

Threshold history: 2026-11-27 the full-fleet re-run on the teaser/kart
frames had 3 CPU FAILs (omega q8_0 depth 0.01707, pi3 q5_K lp 0.07286, pi3x
q6_K lp 0.08182). Root cause was in the binary, not the thresholds: ggml-cpu
quantizes ACTIVATIONS to Q8_0/Q8_K under quantized weights. The 2026-11-28
fix stages the encoder's quantized weights as F32 on the CPU backend
(cpu_dequant_prefixes() in src/vggt_graph.cpp) and the same thresholds
pass — none was widened. Retired tiers (never gated again): mapanything
q6_K, vggt-1b q5_K, pi4 q6_K.
"""
import os
import sys
import numpy as np

arch, prefix = sys.argv[1], sys.argv[2]
S, H, W = 2, 518, 518
q = sys.argv[3] if len(sys.argv) > 3 else "f16"
# optional torch-reference override (arg 4): the directory/prefix the spy
# dump was written to, joined per-family below (dir-style for pi3 and
# mapanything, prefix-style for pi3x and vggt).  Defaults are the historical
# session cache paths so old invocations keep working.
REF = sys.argv[4] if len(sys.argv) > 4 else ""
# MAPGGML_F16ACT=1: pi4 --f16-act encoder island tier (CUDA+Vulkan). The
# island adds f16 activation rounding on top of the weight quant, so the
# tracking/pose floors move; tier thresholds below are calibrated to ITS
# OWN floors (see the pi4 branch comment), not the default-path ones.
F16ACT = os.environ.get("MAPGGML_F16ACT") == "1"
# optional S/H/W override (arg 5..7) for non-default-view-count gates, e.g.
# the S=4 multi-view parity checks (defaults keep old invocations working)
if len(sys.argv) > 7:
    S, H, W = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
scale = {"f32": 1.0, "f16": 1.0, "q8_0": 3.0, "q6_K": 3.0,
         "q5_K": 6.0}.get(q, 1.0)


def load(p, shape=None):
    a = np.fromfile(p, dtype=np.float32)
    return a.reshape(shape) if shape else a


def rep(name, a, b, thr_med=0.010, thr_max=None):
    d = np.abs(a - b)
    rel = d / np.maximum(np.abs(b), 0.05) if name.startswith(("depth", "local", "pts")) else None
    med = float(np.median(rel)) if rel is not None else float(d.mean())
    mx = float(d.max())
    line = f"  {name:16s} max {mx:.5f}  med_rel {med:.5f}  (gate med < {thr_med:g})"
    ok = med < thr_med and (thr_max is None or mx < thr_max)
    print(line + ("" if ok else "  [FAIL]"))
    return ok


def rep_rel(name, a, b, thr_med, floor=0.05):
    """Median relative error (the rep() rule, but usable for any tensor)."""
    d = np.abs(a - b)
    med = float(np.median(d / np.maximum(np.abs(b), floor)))
    mx = float(d.max())
    okk = med < thr_med
    print(f"  {name:16s} max {mx:.5f}  med_rel {med:.5f}  (gate med < {thr_med:g})"
          + ("" if okk else "  [FAIL]"))
    return okk


def rep_rate(name, a, b, thr):
    """Fraction of disagreeing entries (binary masks)."""
    r = float((a != b).mean())
    okk = r < thr
    print(f"  {name:16s} disagree {r:.6f}  (gate < {thr:g})"
          + ("" if okk else "  [FAIL]"))
    return okk


def rep_scalar(name, a, b, thr):
    r = abs(float(a) - float(b)) / max(abs(float(b)), 1e-12)
    okk = r < thr
    print(f"  {name:16s} torch {float(b):.7f}  cpp {float(a):.7f}  rel {r:.6f}"
          f"  (gate < {thr:g})" + ("" if okk else "  [FAIL]"))
    return okk


ok = True
if arch == "pi3":
    td = REF or "/tmp/pi3_spy2"            # dir-style: <td>/pose16.bin ...
    t = load(f"{td}/pose16.bin", (S, 16))
    c = load(f"{prefix}.pose.bin", (S, 16))
    ok &= rep("pose16", t, c, 0.010 * scale, 0.030 * scale)
    t = load(f"{td}/local_points.bin", (S, H, W, 3))
    c = load(f"{prefix}.local_points.bin", (S, H, W, 3))
    ok &= rep("local_points", t, c, 0.010 * scale)
    t = load(f"{td}/conf.bin", (S, H, W, 1))[..., 0]
    c = load(f"{prefix}.conf.bin", (S, H, W))
    ok &= rep("conf", t, c, 0.100 * scale)
elif arch == "pi3x":
    # same output contract as pi3 (pose16 c2w row-major, local_points metric,
    # conf logits, points metric) + metric scale.
    # THRESHOLD CALIBRATION: pi3x's lp med_rel floor is ~0.015 for BOTH f16
    # and f32 (flash_attn_ext keeps K/V in f16 regardless of weight dtype;
    # the retrained pi3x decoder amplifies that noise ~9x through 36 blocks),
    # so the base threshold is pi3x-specific (pi3's floor is 0.0036).
    td = REF or "/tmp/pi3x_smoke/torch"     # prefix-style: <td>.pose16.bin ...
    t = load(f"{td}.pose16.bin", (S, 16))
    c = load(f"{prefix}.pose.bin", (S, 16))
    ok &= rep("pose16", t, c, 0.010 * scale, 0.030 * scale)
    t = load(f"{td}.local_points.bin", (S, H, W, 3))
    c = load(f"{prefix}.local_points.bin", (S, H, W, 3))
    ok &= rep("local_points", t, c, 0.020 * scale)
    t = load(f"{td}.conf.bin", (S, H, W))
    c = load(f"{prefix}.conf.bin", (S, H, W))
    ok &= rep("conf", t, c, 0.100 * scale)
    ts = float(load(f"{td}.scale.bin")[0])
    cs = float(load(f"{prefix}.scale.bin")[0])
    srel = abs(ts - cs) / ts
    print(f"  scale            torch {ts:.6f}  cpp {cs:.6f}  rel {srel:.5f}")
    ok &= srel < 0.010 * scale
elif arch == "mapanything":
    td = REF or "/tmp/ma_spy"               # dir-style: <td>/out_rays{v}.bin ...
    t = load(f"{td}/pose_raw.bin", (S, 7))
    c = load(f"{prefix}.pose_raw.bin", (S, 7))
    ok &= rep("pose_raw", t, c, 0.010 * scale, 0.050 * scale)
    t = np.stack([load(f"{td}/out_rays{v}.bin", (H, W, 3)) for v in range(S)])
    c = load(f"{prefix}.local_points.bin", (S, H, W, 3))
    ok &= rep("rays", t, c, 0.010 * scale)
    t = np.stack([load(f"{td}/out_depth{v}.bin", (H, W)) for v in range(S)])
    c = load(f"{prefix}.depth.bin", (S, H, W))
    ok &= rep("depth", t, c, 0.010 * scale)
    t = np.stack([load(f"{td}/out_conf{v}.bin", (H, W)) for v in range(S)])
    c = load(f"{prefix}.conf.bin", (S, H, W))
    ok &= rep("conf", t, c, 0.010 * scale)
    t = np.stack([load(f"{td}/out_pts3d{v}.bin", (H, W, 3)) for v in range(S)])
    c = load(f"{prefix}.points.bin", (S, H, W, 3))
    ok &= rep("pts3d", t, c, 0.020 * scale)
elif arch == "pi4":
    # pi3-family contract + metric scale (outputs are METRIC like the map-
    # anything branch). Reference: spy_torch_pi4.py (CUDA + bf16 autocast —
    # the official path; encoder/decoder noise is bf16 rounding, heads f32).
    # THRESHOLD CALIBRATION (2026-11-21, post im2col + CUDA dequant staging;
    # calibration frame set = BOTH gate entry points: the launcher's
    # teaser.png frames AND e2e_gate_matrix's kart frames, S=2; measured
    # med/max floor x >= 1.4 headroom, worst of f32/f16/q8_0 across
    # cpu/cuda/vulkan). The teaser copy-pair (identical frames, diff=0.0)
    # is a CHAOS AMPLIFIER, not a normal input: the ref's official bf16
    # autocast trajectory and any f32 trajectory diverge through the
    # 18+16-block stack + the refiner's discrete z-bin active sets
    # (bin=round(log z*256); a 1% fp drift crosses ~3 bins and rewires
    # neighbor connectivity). Evidence: ALL 9 quant x backend combos show
    # the SAME teaser points med ~0.18-0.35 (a backend bug would be
    # backend-specific); kart (real frames) floors are 3-6x lower; the
    # 130-set ETH3D bench is two-sided <= 0.3% on every metric. DECISIVE
    # PROBE (2026-11-21): pure-f32 torch (autocast disabled) on the teaser
    # gives points med 0.020 vs cpp f32 (vs 0.184 against the bf16 ref);
    # torch's OWN f32-vs-bf16 scale differs 0.74% there; cpp f32 CUDA-vs-CPU
    # agree at 0.006 — the 0.18 is the bf16 reference trajectory diverging,
    # not a porting error. The im2col
    # refactor shifted fp trajectories ~2% med on teaser (GEMM accumulation
    # order), moving the floors up from the pre-refactor calibration.
    #   pose16      med 0.0376 (q8_0 cuda teaser) -> 0.053  max 0.2295 -> 0.33
    #   local_points med 0.0330 (q8_0 cuda teaser) -> 0.047  max 4.848 -> 6.8
    #   conf         med 0.0063 (q8_0 vulkan kart) -> 0.009  max 0.0265 -> 0.04
    #   points       med 0.3457 (q8_0 vulkan teaser) -> 0.49  max 4.879 -> 6.9
    #   scale        rel 0.0316 (q8_0 vulkan kart) -> 0.045
    # q6_K is BELOW the gate floor: its metric-scale rel reaches 0.12 (5-13x
    # the f32 floor) and pose_raw med 0.086 — the K tier for pi4 stops at
    # q8_0 (metric models are scale-sensitive; see gate_matrix.md).
    # RE-MEASURED 2026-11-28 on these very kart frames (re-converted q6_K and
    # a first-ever q5_K, q8_0 control reproducing the 11-28 log digit for
    # digit): both 0/3. q6_K pose16 med 0.123-0.133, local_points 0.069-0.083
    # (thr 0.047), points 0.75-0.80 (thr 0.49), scale rel 0.065-0.085 (thr
    # 0.045), tracks_2d mean 25 (thr 3.6); q5_K pose16 0.038/0.065/0.058,
    # local_points 0.126/0.153/0.140, conf 0.0086/0.0117/0.0094 (thr 0.009),
    # scale rel 0.020/0.048/0.032, tracks_2d mean 17.7-19.4. The response is
    # NOT monotonic in bit width (q5_K: better pose / scale / tracking, 2x
    # worse local_points) — neither tier is shipped. Raw log:
    # results/pi4/gate_matrix_pi4_k_tiers_2026-11-28.log
    # TRACKING f32-vs-f32 NOISE FLOOR (2026-11-21, kart S=2 512, spy "f32"
    # probe; after the 5 layout fixes: warp-idx interleaved, info view
    # offset 2*4B, mask {Ntot,36}, permute destination semantics, acc
    # pixel-first cont). Graph == official formula BIT-EXACT (numpy replay
    # of cpp inputs vs cpp upflow/upinfo cos 1.0); all residual is upstream
    # conv-kernel fp noise amplified by unfold*2:
    #   tracks_2d  med 0.00000  p99 2.294  max 14.68  cos 0.9999981
    #   visibility med 0.000145 max 0.0299 cos 0.9999949
    #   track_conf med 0.000159 max 0.0300 cos 0.9999961
    # TRACKING GATE CALIBRATION (p2s8, 2026-11-22, vs the bf16-autocast ref
    # pi4_kart_trk; ALL 9 combos f32/f16/q8_0 x cpu/cuda/vulkan measured,
    # kart S=2 512; thresholds = worst floor x >= 1.4 headroom, FLAT across
    # quants — the tracking floor is dominated by the bf16 reference
    # trajectory divergence (chaos amplifier through the tracker's
    # unfold*2), NOT by weight quant: q8_0 tracks mean 1.32-1.81 sits
    # BETWEEN f32's 1.28-2.50 and f16's 1.30-2.49, so the geometry-style
    # 3x quant multiplier would be dishonest here). Worst floors (mean/max):
    #   tracks_2d    2.501 / 87.28  (vulkan f32; cuda 1.43/77.6, cpu 1.28/70.7)
    #   visibility   0.01043 / 0.2045 (vulkan f16)
    #   track_conf   0.00788 / 0.2111 (vulkan f16)
    #   dynamic_mask 0.00657 / 0.1319 (vulkan q8_0 / cpu q8_0)
    #   tracks_3d    0.1019 / 1.794  (cpu q8_0 / vulkan f32; valid-only,
    #                NaN-mask agreement worst 0.997517 cpu q8_0)
    # MotionMask itself is tight (f32-vs-f32 dynamic_mask mean 0.00155,
    # cos 0.99996 after the neg-mod pad / FPN-merge / skip-add-order fixes);
    # its bf16-ref floor above comes from the encoder bf16 trajectory.
    # F16ACT TIER CALIBRATION (p9b, 2026-11-23, --f16-act encoder island,
    # CUDA-only; ALL 6 cells f32/f16/q8_0 x kart/teaser measured vs the
    # same bf16 refs). The island's f16 activation rounding shifts the
    # trajectory like another quant step; worst floors (kart f16 unless
    # noted) x >= 1.4 headroom -> tier overrides:
    #   pose16       med 0.04090 (teaser q8_0) -> 0.058  max 0.25662 -> 0.36
    #   tracks_2d    mean 3.0639 -> 4.3   (max 80.1 < 125 unchanged)
    #   visibility   mean 0.013853 -> 0.020  max 0.23178 (f32) -> 0.33
    #   track_conf   mean 0.009414 -> 0.014  max 0.21668 -> 0.31
    #   tracks_3d    mean 0.114227 -> 0.16  (max 1.814 < 2.6 unchanged;
    #                NaN agree worst 0.998560 > 0.996 unchanged)
    # local_points/conf/points/scale/dynamic_mask floors stay >= 1.4x
    # inside the default thresholds (lp med worst 0.0288, points med
    # worst 0.295, scale rel worst 0.0208) — no override needed.
    if F16ACT:
        thr_pose = (0.058, 0.36)
        thr_trk = {"tracks_2d": (4.3, 125.0), "visibility": (0.020, 0.33),
                   "track_conf": (0.014, 0.31), "dynamic_mask": (0.010, 0.20),
                   "tracks_3d": (0.16, 2.6)}
    else:
        thr_pose = (0.053, 0.33)
        thr_trk = {"tracks_2d": (3.6, 125.0), "visibility": (0.015, 0.30),
                   "track_conf": (0.012, 0.30), "dynamic_mask": (0.010, 0.20),
                   "tracks_3d": (0.15, 2.6)}
    td = REF or "/tmp/mapggml/ref/pi4"       # dir-style: <td>/pose_raw.bin ...
    # the gate runs square res x res (RES[pi4]=512); infer from the dump size
    # like the dust3r branch instead of the 518 default
    n = np.fromfile(f"{prefix}.local_points.bin", np.float32).size // 3
    H = W = int(round((n / S) ** 0.5))
    # pose parity uses the METRIC c2w (pose16, S x 16) — same tensor the
    # pi3/pi3x branches gate on; the CLI writes it as .pose.bin
    t = load(f"{td}/pose16.bin", (S, 16))
    c = load(f"{prefix}.pose.bin", (S, 16))
    ok &= rep("pose16", t, c, *thr_pose)
    t = load(f"{td}/local_points.bin", (S, H, W, 3))
    c = load(f"{prefix}.local_points.bin", (S, H, W, 3))
    ok &= rep("local_points", t, c, 0.047, 6.8)
    t = load(f"{td}/conf.bin", (S, H, W))
    c = load(f"{prefix}.conf.bin", (S, H, W))
    ok &= rep("conf", t, c, 0.009, 0.04)
    t = load(f"{td}/points.bin", (S, H, W, 3))
    c = load(f"{prefix}.points.bin", (S, H, W, 3))
    ok &= rep("points", t, c, 0.49, 6.9)
    ts = float(load(f"{td}/scale.bin")[0])
    cs = float(load(f"{prefix}.scale.bin")[0])
    srel = abs(ts - cs) / ts
    print(f"  scale            torch {ts:.6f}  cpp {cs:.6f}  rel {srel:.5f}")
    ok &= srel < 0.045 * scale
    # tracking gate (p2s8): runs only when BOTH sides have tracking dumps
    # (old geometry-only refs keep working). tracks_3d carries NaN outside
    # the frame — compare on the jointly-finite mask and gate the NaN-mask
    # agreement separately.
    if os.path.exists(f"{td}/tracks_2d.bin") and \
            os.path.exists(f"{prefix}.tracks.bin"):
        def trep(name, t, c, thr_mean, thr_max):
            m = np.isfinite(t) & np.isfinite(c)
            d = np.abs(t[m] - c[m])
            mean, mx = float(d.mean()), float(d.max())
            okk = mean < thr_mean and mx < thr_max
            print(f"  {name:16s} max {mx:.5f}  mean {mean:.6f}"
                  f"  (gate mean < {thr_mean:g}, max < {thr_max:g})"
                  + ("" if okk else "  [FAIL]"))
            return okk
        t = load(f"{td}/tracks_2d.bin", (S, H, W, 2))
        c = load(f"{prefix}.tracks.bin", (S, H, W, 2))
        ok &= trep("tracks_2d", t, c, *thr_trk["tracks_2d"])
        t = load(f"{td}/trk_visibility.bin", (S, H, W))
        c = load(f"{prefix}.visibility.bin", (S, H, W))
        ok &= trep("visibility", t, c, *thr_trk["visibility"])
        t = load(f"{td}/trk_conf.bin", (S, H, W))
        c = load(f"{prefix}.track_conf.bin", (S, H, W))
        ok &= trep("track_conf", t, c, *thr_trk["track_conf"])
        t = load(f"{td}/dynamic_mask.bin", (S, H, W))
        c = load(f"{prefix}.dynamic_mask.bin", (S, H, W))
        ok &= trep("dynamic_mask", t, c, *thr_trk["dynamic_mask"])
        t = load(f"{td}/tracks_3d.bin", (S, H, W, 3))
        c = load(f"{prefix}.tracks_3d.bin", (S, H, W, 3))
        ok &= trep("tracks_3d", t, c, *thr_trk["tracks_3d"])
        agree = float((np.isfinite(t) == np.isfinite(c)).mean())
        print(f"  tracks_3d NaN    agree {agree:.6f}  (gate > 0.996)")
        ok &= agree > 0.996
elif arch == "dust3r":
    # pair-wise M5: NO pose (the model has no pose head; global alignment is
    # an out-of-network optimizer). local_points s0 = head1 pts3d (view1
    # frame), s1 = head2 pts3d_in_other_view (view2's points, view1 frame);
    # conf = 1+exp; depth = pts3d z.  The spy dumps the two views as separate
    # (H,W,*) files, joined here in the s0/s1 order the C++ emits.
    # Resolution follows the actual dumps (the gate runs square res x res).
    td = REF or "/tmp/mapggml/ref/dust3r"    # dir-style: <td>/pts3d_view1.bin ...
    n = np.fromfile(f"{prefix}.local_points.bin", np.float32).size // 3
    H = W = int(round((n / S) ** 0.5))
    t = np.stack([load(f"{td}/pts3d_view1.bin", (H, W, 3)),
                  load(f"{td}/pts3d_view2_in_view1.bin", (H, W, 3))])
    c = load(f"{prefix}.local_points.bin", (S, H, W, 3))
    ok &= rep("local_points", t, c, 0.020 * scale)
    t = np.stack([load(f"{td}/conf_view1.bin", (H, W, 1))[..., 0],
                  load(f"{td}/conf_view2.bin", (H, W, 1))[..., 0]])
    c = load(f"{prefix}.conf.bin", (S, H, W))
    ok &= rep("conf", t, c, 0.100 * scale)
elif arch == "moge2":
    # monocular family (MoGe-2): NO pose. .local_points.bin is the camera-
    # frame METRIC point map (force_projection rebuilds it from depth +
    # intrinsics), .depth.bin the camera-z, .mask.bin the binary sigmoid>0.5
    # validity, .intrinsics.bin the NORMALIZED 3x3 (fx/fy relative to W/H,
    # cx=cy=0.5) recovered host-side, .scale.bin the exp(scale head) factor.
    # Reference: spy_torch_moge2.py (fp32, apply_mask=False, S=1).
    #
    # THRESHOLD CALIBRATION (2026-12-07, gate frames = view 0 of
    # /tmp/frames518.bin; worst floor over cpu/cuda/vulkan x 1.5 headroom):
    #                        f16  (cpu / cuda / vulkan)        thr
    #   local_points med_rel 0.00046 / 0.00109 / 0.00190   ->  0.0030
    #   depth        med_rel 0.00039 / 0.00051 / 0.00206   ->  0.0032
    #   mask         disagree 0.00006 / 0.00045 / 0.00222  ->  0.0034
    #   intrinsics   rel      0.00008 / 0.00065 / 0.00023  ->  0.0010
    #   scale        rel      0.00043 / 0.00121 / 0.00261  ->  0.0040
    #                        q8_0 (cpu / cuda / vulkan)       thr
    #   local_points med_rel 0.00192 / 0.01520 / 0.00189   ->  0.0230
    #   depth        med_rel 0.00441 / 0.01977 / 0.00104   ->  0.0300
    #   mask         disagree 0.00079 / 0.00124 / 0.00244  ->  0.0037
    #   intrinsics   rel      0.00281 / 0.00471 / 0.00326  ->  0.0071
    #   scale        rel      0.00177 / 0.01409 / 0.00309  ->  0.0212
    # q8_0 does NOT follow the global 3x scale constant (CUDA's q8_0 point
    # floor is 8x the f16 one, the mask is quant-independent), so the table is
    # explicit per quant. The host-side focal/shift solve is a damped LM
    # standing in for scipy least_squares(method='lm', ftol=1e-3); on
    # identical inputs it matches scipy to rel 7e-6, so the intrinsics floor
    # is input-noise amplification of the closed-form focal ratio, not a
    # solver mismatch. The mask floor is the fraction of pixels sitting on
    # the sigmoid == 0.5 contour.
    td = REF or "/tmp/mapggml/ref/moge2"     # dir-style: <td>/local_points.bin ...
    S = 1
    n = np.fromfile(f"{prefix}.local_points.bin", np.float32).size // 3
    H = W = int(round((n / S) ** 0.5))
    # (points med_rel, depth med_rel, mask disagree, fx/fy rel, scale rel)
    THR = {"f16": (0.0030, 0.0032, 0.0034, 0.0010, 0.0040),
           "q8_0": (0.0230, 0.0300, 0.0037, 0.0071, 0.0212)}
    tp, tdp, tm, ti, ts = THR.get(q, THR["f16"])
    t = load(f"{td}/local_points.bin", (S, H, W, 3))
    c = load(f"{prefix}.local_points.bin", (S, H, W, 3))
    ok &= rep_rel("local_points", c, t, tp)
    t = load(f"{td}/depth.bin", (S, H, W))
    c = load(f"{prefix}.depth.bin", (S, H, W))
    ok &= rep_rel("depth", c, t, tdp)
    t = load(f"{td}/mask.bin", (S, H, W))
    c = load(f"{prefix}.mask.bin", (S, H, W))
    ok &= rep_rate("mask", c, t, tm)
    t = load(f"{td}/intrinsics.bin", (S, 3, 3))
    c = load(f"{prefix}.intrinsics.bin", (S, 3, 3))
    ok &= rep_scalar("intrinsics fx", c[0, 0, 0], t[0, 0, 0], ti)
    ok &= rep_scalar("intrinsics fy", c[0, 1, 1], t[0, 1, 1], ti)
    ok &= rep_scalar("intrinsics cx", c[0, 0, 2], t[0, 0, 2], ti)
    ok &= rep_scalar("intrinsics cy", c[0, 1, 2], t[0, 1, 2], ti)
    ts_ = float(load(f"{td}/scale.bin")[0])
    cs_ = float(load(f"{prefix}.scale.bin")[0])
    ok &= rep_scalar("scale", cs_, ts_, ts)
    # normal head: only when BOTH sides carry it (moge-2-vitl has none)
    import os
    if os.path.exists(f"{td}/normal.bin") and os.path.exists(f"{prefix}.normal.bin"):
        t = load(f"{td}/normal.bin", (S, H, W, 3))
        c = load(f"{prefix}.normal.bin", (S, H, W, 3))
        ok &= rep("normal", c, t, 0.050 * scale)
elif arch == "vggt":
    td = REF or "/tmp/vggt1b_torch"         # prefix-style: <td>.pose.bin ...
    t = load(f"{td}.pose.bin", (S, 9))
    c = load(f"{prefix}.pose.bin", (S, 9))
    ok &= rep("pose_enc", t, c, 0.005 * scale, 0.030 * scale)
    t = load(f"{td}.depth.bin", (S, H, W))
    c = load(f"{prefix}.depth.bin", (S, H, W))
    # depth floors recalibrated 2026-11-25 (lev14-vk5, patch 0015) on the
    # LCG gate frames, per-quant instead of one scale constant — the floors
    # do NOT scale with the quant noise:
    #   f16: Vulkan floor 0.00791 with norm.comp `precise` (IEEE-pinned,
    #        no driver FMA contraction) vs 0.00440 contracted; CPU 0.00027,
    #        CUDA 0.00207. The precise semantics are REQUIRED for pi4's
    #        subgroup-norm bit-exact parity, so the Vulkan f16 floor moves
    #        and the threshold follows it (0.00791 x 1.5).
    #   q8_0: measured 0.01458 (was borderline at the old 0.015); x1.5.
    #   q5_K: frame-dependent floor — CPU 0.05879 / CUDA 0.03592 /
    #        Vulkan 0.05290 on these LCG frames (all three backends FAIL
    #        the old 0.03); canonical-frame floors are much lower. 0.09 =
    #        worst backend floor (CPU 0.05879) x 1.53. Tier retired
    #        2026-11-28 (best pointmaps/ATE, worst depth/AUC@5/rotation).
    DTHR = {"f32": 0.005, "f16": 0.012, "q8_0": 0.022, "q5_K": 0.09}
    ok &= rep("depth", t, c, DTHR.get(q, 0.005 * scale))
    t = load(f"{td}.depth_conf.bin", (S, H, W))
    c = load(f"{prefix}.depth_conf.bin", (S, H, W))
    ok &= rep("depth_conf", t, c, 0.030 * scale)
    # the official point head (view0-frame world pointmap): dump_torch_vggt
    # has always emitted .points.bin/.points_conf.bin, but the C++ CLI only
    # started writing them in 2026-09-24 — compare when both sides exist
    import os
    if os.path.exists(f"{td}.points.bin") and \
            os.path.exists(f"{prefix}.points.bin"):
        t = load(f"{td}.points.bin", (S, H, W, 3))
        c = load(f"{prefix}.points.bin", (S, H, W, 3))
        ok &= rep("points", t, c, 0.030 * scale)
        t = load(f"{td}.points_conf.bin", (S, H, W))
        c = load(f"{prefix}.points_conf.bin", (S, H, W))
        ok &= rep("points_conf", t, c, 0.100 * scale)
elif arch == "vggt_omega":
    # vggt family contract at 512x512 (the omega ckpt's own resolution):
    # pose_enc (S,9) + depth (S,H,W) + depth_conf (S,H,W).  The torch
    # reference is dump_torch_stages.py's ref.npz (a directory of stage
    # dumps), NOT prefix-style bins like the other families; the resolution
    # is fixed here instead of the S H W argv (the matrix calls this branch
    # without them, matching the historical e2e_gate.sh omega flow).
    S, H, W = 2, 512, 512
    td = REF or "/tmp/vggt_stages_512"
    ref = np.load(f"{td}/ref.npz")
    # the 416-reproduce / 256-text variants gate at their own resolutions:
    # derive the geometry from the reference itself so one branch serves all
    # three omega checkpoints (REF points at the matching stages dir)
    S, H, W = ref["depth"].shape
    c = load(f"{prefix}.pose.bin", (S, 9))
    # per-quant thresholds calibrated to the canonical-frame floors with
    # >= 1.4x margin; the pose floors are dominated by the fov tail on OOD
    # random frames.  Historical note: q5_K was removed for omega on
    # 2026-09-30 (dominated by q6_K); its floors were frame-dependent
    # (~0.27% benign frames vs ~10% on these LCG frames) — see git history.
    # q6_K depth recalibrated 2026-11-25 (lev14-vk5): the LCG gate frames
    # carry a frame-dependent floor on ALL backends (CPU 0.01555 / CUDA
    # 0.01930 / Vulkan 0.02418 with precise, 0.02718 contracted; canonical
    # frames pass at 0.00655/0.00532/0.00857). 0.035 = worst floor x1.45.
    FLOOR = {"q6_K": (0.040, 0.170, 0.035)}   # (pose med, pose max, depth med)
    pmed, pmax, dthr = FLOOR.get(q, (0.010 * scale, 0.050 * scale,
                                     0.005 * scale))
    ok &= rep("pose_enc", ref["pose_enc"], c, pmed, pmax)
    c = load(f"{prefix}.depth.bin", (S, H, W))
    ok &= rep("depth", ref["depth"], c, dthr)
    c = load(f"{prefix}.depth_conf.bin", (S, H, W))
    ok &= rep("depth_conf", ref["depth_conf"], c, 0.050 * scale)
else:
    raise SystemExit(f"unknown arch {arch}")

print("  GATE: " + ("PASS" if ok else "FAIL") + f"  [{arch} {q}]")
sys.exit(0 if ok else 1)
