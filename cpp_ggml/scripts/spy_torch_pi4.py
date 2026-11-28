#!/usr/bin/env python3
"""Dump Pi4 stage tensors for parity debugging against the C++ builder.

Usage (CUDA torch + FlexGEMM b2fadb29 required — the sparse refiner is
CUDA-only; PYTHONPATH=<pi4-src>:<conda site-packages> when not the default):
  python3 scripts/spy_torch_pi4.py <frames.bin> <H> <W> <S> <out_dir> [tracking]

Pass the literal 6th argument "tracking" to also run the official motion
branch (query_frame=0): motion-decoder step0 frame/global + readout dumps
and motion_out = readout[:, 5:] (S, P, C) — the C++ --tracking .motion.bin
contract (ne{C,P,S} flat == numpy (S,P,C)).

The official forward runs bf16 autocast for the encoder/decoder and F32
heads (pi4.models.pi4.forward); this dump mirrors that exact path, so the
C++ F32 graph's noise floor against these files includes torch's bf16
rounding — gate thresholds must be calibrated against it.

Layout notes (iron rule #4 — write both sides verbatim):
  - torch token tensors (S, T, C) equal the C++ {C, T, S} flat layout
    (numpy reshape(S, T, C) of the C++ ne{C, T, S} bytes).
  - torch image/point grids (S, H, W, ch) equal the C++ {W, H, ch, S}
    flat layout (numpy reshape(S, H, W, ch)).
  - camera raw12 = [t(3) | rot(9) row-major] per view -> (S, 12).
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

# optional 7th arg "f32": disable bf16 autocast globally (decisive probe —
# separates the torch bf16 reference floor from cpp porting deviations)
if len(sys.argv) > 7 and sys.argv[7] == "f32":
    import contextlib
    torch.autocast = lambda *a, **k: contextlib.nullcontext()

DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV != "cuda":
    sys.exit(
        "spy_torch_pi4: CUDA torch is REQUIRED (pi4's FlexGEMM sparse "
        "refiner is CUDA-only). Use e.g. the anaconda 'python3.13' env "
        "python (torch 2.7.1+cu126) and install FlexGEMM from the pinned "
        "commit b2fadb29.")

CPP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CPP / "third_party" / "pi4-src"))
from pi4 import Pi4  # noqa: E402
from pi4.models.refiner import DepthRefiner  # noqa: E402

frames_bin, H, W, S, out_dir = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]),
                                int(sys.argv[4]), sys.argv[5])
tracking = len(sys.argv) > 6 and sys.argv[6] == "tracking"
outdir = Path(out_dir)
outdir.mkdir(parents=True, exist_ok=True)

manifest = []


def save(name, arr):
    arr = np.ascontiguousarray(arr.detach().float().cpu().numpy())
    arr.tofile(outdir / f"{name}.bin")
    md5 = hashlib.md5((outdir / f"{name}.bin").read_bytes()).hexdigest()[:10]
    manifest.append(f"{name} {arr.shape} {md5}")
    print(f"  {name} {arr.shape} {md5}", flush=True)


frames = np.fromfile(frames_bin, dtype=np.float32).reshape(S, 3, H, W)
model = Pi4.from_pretrained(str(CPP / "models/pytorch/pi4/model.safetensors"))
model = model.to(DEV).eval()

enc = model.encoder
gdec = model.geometry_decoder

# ---- encoder hooks ----
enc.blocks[0].register_forward_hook(
    lambda m, i, o: save("enc_blk0", o))                  # (S, 5+P, C) bf16
enc.blocks[11].register_forward_hook(
    lambda m, i, o: save("enc_blk11", o))
enc.blocks[17].register_forward_hook(
    lambda m, i, o: save("enc_blk17", o))
enc.projection.register_forward_hook(
    lambda m, i, o: save("enc_out", o))                   # (S, P, C) f32

# ---- decoder hooks (frame/global blocks fire 16x — counter-guard) ----
dec_counter = {"frame": 0, "global": 0}


def _frame_hook(m, i, o):
    if dec_counter["frame"] == 0:
        save("dec_step0_frame", o)                        # (S, 5+P, C) bf16
    dec_counter["frame"] += 1


def _global_hook(m, i, o):
    if dec_counter["global"] == 0:
        save("dec_step0_global", o)                       # (S*(5+P), C) bf16
    dec_counter["global"] += 1


gdec.frame_block.register_forward_hook(_frame_hook)
gdec.global_block.register_forward_hook(_global_hook)
gdec.readout.register_forward_hook(
    lambda m, i, o: save("readout_out", o))               # (S, 5+P, C)

# ---- point head per frame (ConvPyramid fires once per frame) ----
ph_counter = {"n": 0}


def _points_hook(m, i, o):
    # o = (coords (1,H,W,3), prefix (1,Hp,Wp,512))
    save(f"phead_f{ph_counter['n']}_coords", o[0])        # (1, H, W, 3) f32
    ph_counter["n"] += 1


model.point_head.points.register_forward_hook(_points_hook)
conf_counter = {"n": 0}
model.point_head.confidence.output.register_forward_hook(
    lambda m, i, o: save(f"pconf_f{conf_counter['n']}", o)
    or conf_counter.__setitem__("n", conf_counter["n"] + 1))  # (1,1,H,W)

# ---- refiner per-frame trace: inputs + per-iteration log depths ----
_orig_refine = DepthRefiner.forward
ref_counter = {"n": 0}


def _refine_trace(self, rays, log_depth, feature):
    f = ref_counter["n"]
    save(f"ref_f{f}_logdepth_in", log_depth[0])           # (H, W) coarse
    save(f"ref_f{f}_rays_in", rays[0])                    # (H, W, 2)
    save(f"ref_f{f}_feature", feature[0])                 # (1026, Hp, Wp) proj input
    ld = log_depth
    # replicate the official loop to capture per-iteration residuals
    condition = self.feature_projector(feature.float())
    save(f"ref_f{f}_cond", condition[0])                  # (512, Hp, Wp)
    import torch as _t
    batch_size, height, width = ld.shape
    batch, rows, columns = _t.meshgrid(
        _t.arange(batch_size, device=rays.device),
        _t.arange(height, device=rays.device),
        _t.arange(width, device=rays.device), indexing="ij")
    for it in range(3):
        bins = _t.round(ld.float() * 256).long()
        bins = bins - bins.amin(dim=(1, 2), keepdim=True)
        coordinates = _t.stack((batch, rows, columns, bins), dim=-1).reshape(-1, 4).int()
        feats = _t.cat((rays, ld[..., None]), dim=-1).reshape(-1, 3).float()
        shape = _t.Size((batch_size, height, width,
                         int(bins.max().item()) + 1, 3))
        residual = self.network(feats, coordinates, shape, condition)
        save(f"ref_f{f}_iter{it}_residual", residual.reshape(height, width))
        ld = ld + residual.float().reshape_as(ld)
        save(f"ref_f{f}_iter{it}_logdepth", ld[0])
    depth = ld.exp()[..., None]
    ref_counter["n"] += 1
    return _t.cat((rays * depth, depth), dim=-1)


DepthRefiner.forward = _refine_trace

# ---- camera / metric head raw outputs ----
model.camera_head.pose.register_forward_hook(
    lambda m, i, o: save("pose_raw", o.reshape(S, 12)))   # (S, 12) f32
model.metric_head.output.register_forward_hook(
    lambda m, i, o: save("scale_logit", o.reshape(1)))    # (1,) f32 (exp outside)

# ---- motion decoder hooks (tracking only; blocks fire 8x — counter) ----
if tracking:
    mdec = model.motion_decoder
    mdec_counter = {"frame": 0, "global": 0}

    def _mframe_hook(m, i, o):
        if mdec_counter["frame"] == 0:
            save("mdec_step0_frame", o)                   # (S, 5+P, C) bf16
        mdec_counter["frame"] += 1

    def _mglobal_hook(m, i, o):
        if mdec_counter["global"] == 0:
            save("mdec_step0_global", o)                  # (S*(5+P), C) bf16
        mdec_counter["global"] += 1

    mdec.frame_block.register_forward_hook(_mframe_hook)
    mdec.global_block.register_forward_hook(_mglobal_hook)

    def _mreadout_hook(m, i, o):
        save("mdec_readout", o)                           # (S, 5+P, C)
        # official forward takes motion_decoder(...)[:, 5:]; (S, P, C) ==
        # C++ {C, P, S} ne0-fast flat bytes (.motion.bin contract)
        save("motion_out", o[:, 5:])

    mdec.readout.register_forward_hook(_mreadout_hook)

    # ---- tracker hooks (leaf modules + counters; shared modules fire
    # per chunk/iteration — last-write-wins otherwise, pitfall #11) ----
    trk = model.tracker
    trk_counter = {"proj": 0, "mfeat": 0, "fmap": 0, "warp": 0,
                   "refine": 0, "flow": 0}

    def _trk_proj_hook(m, i, o):
        save(f"trk_proj_f{trk_counter['proj']}", o)       # (1, P, 1024)
        trk_counter["proj"] += 1

    trk.proj[1].register_forward_hook(_trk_proj_hook)     # Linear leaf

    def _trk_mfeat_hook(m, i, o):
        save(f"trk_mfeat_f{trk_counter['mfeat']}", o[0])  # (1, 128, h2, w2)
        trk_counter["mfeat"] += 1

    trk.motion_features.register_forward_hook(_trk_mfeat_hook)
    trk.rgb_encoder.register_forward_hook(
        lambda m, i, o: save("trk_rgb", o))               # (S, 128, h2, w2)

    def _trk_fmap_hook(m, i, o):
        save(f"trk_fmap_f{trk_counter['fmap']}", o)       # (1, 64, h2, w2)
        trk_counter["fmap"] += 1

    trk.head.fmap_conv.register_forward_hook(_trk_fmap_hook)
    trk.head.hidden_conv.register_forward_hook(
        lambda m, i, o: save("trk_hidden0", o))           # (S, 64, h2, w2)

    def _trk_warp_pre(m, args):
        it = trk_counter["warp"]
        # cat(ref 64 | sampled 64 | hidden 64 | flow 2) on dim1
        save(f"trk_sampled_iter{it}", args[0][:, 64:128])

    def _trk_warp_hook(m, i, o):
        save(f"trk_projected_iter{trk_counter['warp']}", o)  # (S,64,h2,w2)
        trk_counter["warp"] += 1

    trk.head.warp_linear.register_forward_pre_hook(_trk_warp_pre)
    trk.head.warp_linear.register_forward_hook(_trk_warp_hook)

    def _trk_refine_hook(m, i, o):
        # decode returns (chunk, 32, h2, w2) — NO batch dim (the batch dim
        # is only added by TrackingRefinement.forward, which is never called)
        save(f"trk_refined_iter{trk_counter['refine']}", o)
        trk_counter["refine"] += 1

    # TrackingHead.forward calls refine_net.encode/.decode DIRECTLY (never
    # refine_net.forward) — a module hook would never fire; wrap decode
    _orig_decode = trk.head.refine_net.decode

    def _decode_trace(pyramid, height, width):
        out = _orig_decode(pyramid, height, width)
        _trk_refine_hook(None, None, out)
        return out

    trk.head.refine_net.decode = _decode_trace

    def _trk_flow_hook(m, i, o):
        save(f"trk_flowhead_iter{trk_counter['flow']}", o)  # (S, 4, h2, w2)
        trk_counter["flow"] += 1

    trk.head.flow_head.register_forward_hook(_trk_flow_hook)
    trk.head.upsample_weight.register_forward_hook(
        lambda m, i, o: save("trk_upw", 0.25 * o))        # (S, 36, h2, w2)

    # convex_upsample is a module-level FUNCTION (not an nn.Module) — wrap
    # it to capture raw up_flow/up_information (S,2,H,W) BEFORE the
    # query-relative subtraction / coordinate-grid addition
    import pi4.models.heads.tracking as _trkmod
    _orig_cu = _trkmod.convex_upsample

    def _cu_trace(flow, information, weights):
        uf, ui = _orig_cu(flow, information, weights)
        save("trk_upflow", uf)
        save("trk_upinfo", ui)
        return uf, ui

    _trkmod.convex_upsample = _cu_trace

    # ---- motion mask hooks (MotionMask loops frames internally: every
    # leaf fires S times — counters; block-level dumps kept for frame 0
    # only, the per-frame graph is identical) ----
    mm = model.motion_mask
    mm_counter = {"enc": 0, "proj": 0, "fus": 0, "res": 0,
                  "up0": 0, "up1": 0, "up3": 0, "s0": 0, "s1": 0, "out": 0}

    def _mm_enc_pre(m, args):
        save(f"mmask_rgb1024_f{mm_counter['enc']}", args[0])  # (1,3,1024,1024)

    def _mm_enc_hook(m, i, o):
        s = mm_counter["enc"]
        for name, t in zip(("fine", "middle", "coarse"), o):
            save(f"mmask_{name}_f{s}", t)    # (1,256,h,w) FPN outputs
        mm_counter["enc"] += 1

    mm.encoder.register_forward_pre_hook(_mm_enc_pre)
    mm.encoder.register_forward_hook(_mm_enc_hook)
    for bi, blk in enumerate(mm.encoder.blocks):
        def _blk_hook(m, i, o, bi=bi):
            if mm_counter["enc"] == 0:      # frame 0 only
                save(f"mmask_blk{bi}", o)   # (1,h,w,C) channel-last
        blk.register_forward_hook(_blk_hook)

    def _mm_proj_hook(m, i, o):
        save(f"mmask_mproj_f{mm_counter['proj']}", o)   # (1,P,256)
        mm_counter["proj"] += 1

    mm.motion_projection.register_forward_hook(_mm_proj_hook)

    def _mm_fus_hook(m, i, o):
        save(f"mmask_fusion_f{mm_counter['fus']}", o)   # (1,256,64,64)
        mm_counter["fus"] += 1

    mm.fusion.register_forward_hook(_mm_fus_hook)

    def _mm_res_hook(m, i, o):
        save(f"mmask_res_f{mm_counter['res']}", o)
        mm_counter["res"] += 1

    mm.residual.register_forward_hook(_mm_res_hook)

    def _mm_up_hook(key, shape):
        def _h(m, i, o):
            save(f"mmask_{key}_f{mm_counter[key]}", o)
            mm_counter[key] += 1
        return _h

    mm.output_upscaling[0].register_forward_hook(_mm_up_hook("up0", None))
    mm.output_upscaling[1].register_forward_hook(_mm_up_hook("up1", None))
    mm.output_upscaling[3].register_forward_hook(_mm_up_hook("up3", None))
    mm.conv_s1.register_forward_hook(_mm_up_hook("s1", None))
    mm.conv_s0.register_forward_hook(_mm_up_hook("s0", None))

    def _mm_out_hook(m, i, o):
        save(f"mmask_logits_f{mm_counter['out']}", o)   # (1,1,256,256)
        mm_counter["out"] += 1

    mm.output.register_forward_hook(_mm_out_hook)
    mm.register_forward_hook(
        lambda m, i, o: save("mmask_logits", o))        # (S,H,W) pre-sigmoid

# ---- inference (official bf16 autocast path; motion when tracking) ----
images = torch.from_numpy(frames).unsqueeze(0).to(DEV)
with torch.no_grad():
    preds = model(images, query_frame=0 if tracking else None)

save("local_points", preds["local_points"][0] * float(preds["metric_scale"][0]))
save("conf", preds["confidence"][0])                      # (S, H, W) sigmoid
save("scale", preds["metric_scale"].reshape(1))           # (1,) metric factor
# C++ contract (mapanything precedent): pose.bin is METRIC — translations
# are multiplied by metric_scale before the SVD-orthonormalised c2w is
# written (the official forward keeps native scale; save_visualization
# applies metric_scale itself).
pose16 = preds["camera_poses"][0].clone()
pose16[:, :3, 3] *= float(preds["metric_scale"][0])
save("pose16", pose16.reshape(S, 16))
# world points in the pi3-family contract: metric pose @ metric local points
# (official lift/save_visualization semantics: world = scale*(R@p + t), so the
# FULL metric c2w (pose16, t already scaled) must be used — a native-t variant
# mismatches the C++ world points by ~scale on the translation term)
with torch.no_grad():
    p16 = pose16.reshape(S, 4, 4).float()
    lp = preds["local_points"][0].float() * float(preds["metric_scale"][0])
    world = torch.einsum("sij,shwj->shwi", p16[:, :3, :3], lp) \
        + p16[:, :3, 3][:, None, None]
    save("points", world)
if tracking:
    # final tracker contract: tracks_2d (S,H,W,2) full-res pixel coords
    # relative to the query frame; visibility/conf already sigmoided in
    # pi4.forward — matches the C++ .tracks/.visibility/.track_conf bins
    save("tracks_2d", preds["tracks_2d"][0])
    save("trk_visibility", preds["visibility"][0])
    save("trk_conf", preds["tracking_confidence"][0])
    # motion mask + lifted 3D tracks (NaN outside the frame — np.save raw)
    save("dynamic_mask", preds["dynamic_mask"][0])      # (S,H,W) sigmoid
    save("tracks_3d", preds["tracks_3d"][0])            # (S,H,W,3) w/ NaN
(outdir / "MANIFEST.txt").write_text("\n".join(manifest) + "\n")
print(f"wrote {len(manifest)} dumps to {outdir}")
