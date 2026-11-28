#!/usr/bin/env python3
"""Decompose the cpp-vs-torch metric-scale gap of the official ETH3D protocol.

The bench's `metric_scale` is pr_metric_norm_factor = the avg-dis normalisation
factor of the predicted METRIC points in view0 = msf * native_avgdis, where
msf = the raw MetricHead output and native_avgdis = avg distance from camera0
of the NATIVE (unscaled) predicted points. Comparing a raw msf against that
factor (or two of them computed with different masks) is meaningless; this
probe separates the two and pins which side of torch cpp sits on:

  torch: official model under autocast bf16 (official) / f16 / disabled (fp32)
         -> raw msf, native mean/median distance to camera0, native |t_view1|
  cpp:   vggt-cli -> scale.bin (raw msf), local_points.bin + pose.bin
         (ALL pi4 cpp outputs are METRIC = native * scale.bin; scale the
         TRANSLATION only, R is orthonormal) -> the same three statistics

Layout (ggml ne[0] fastest <=> numpy C-order last axis fastest):
  .pose.bin         (S,4,4) f32 row-major c2w (translation at flat 3/7/11)
  .local_points.bin (S,H,W,3) f32 camera-frame points
  .scale.bin        (1,) f32 raw metric scale
  distance = |R_i p + t_i| per pixel with (R_i,t_i) = c2w_i (all pixels, no mask;
  mean-dis is dominated by a few far pixels, quote median-dis for robustness).
One csv row: set, then (msf, mean, median, t) x {bf16, f16, off, cpp};
summarise with summarize_autocast_probe.py.

usage: <cuda-torch-python> autocast_probe.py <out.csv> [stride] [gguf]
"""
import sys, os, gc, subprocess, tempfile
CPP = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
sys.path.insert(0, f"{CPP}/scripts")
os.chdir(CPP)
import numpy as np, torch
import bench_official_eth3d as B

out_csv = sys.argv[1]
stride = int(sys.argv[2]) if len(sys.argv) > 2 else 5
gguf = sys.argv[3] if len(sys.argv) > 3 else "models/gguf/pi4-f32.gguf"

class A: pass
args = A()
for k, v in dict(data_root=os.path.expanduser("~/cloudViewer_data/extract/map_anything_test_data"),
                 metadata_dir="../data/map-anything-benchmarking/metadata",
                 cli="build-cuda/bin/vggt-cli", gguf=gguf, arch="pi4",
                 pi4_ckpt="models/pytorch/pi4/model.safetensors",
                 resolution="512x336", num_views=2, num_sets=130).items():
    setattr(args, k, v)

_orig_autocast = torch.autocast
MODE = {"dtype": None}
def patched_autocast(device_type, dtype=None, enabled=True, **kw):
    # pi4.forward asks for bfloat16 explicitly; override only that request
    if device_type == "cuda" and MODE["dtype"] is not None:
        if MODE["dtype"] == "off":
            return _orig_autocast(device_type, enabled=False, **kw)
        return _orig_autocast(device_type, dtype=MODE["dtype"], enabled=enabled, **kw)
    return _orig_autocast(device_type, dtype=dtype, enabled=enabled, **kw)

def native_stats(ext, lp):
    # ext (S,4,4) c2w, lp (S,H,W,3) camera-frame points (same scale for both)
    R, t = ext[:, :3, :3], ext[:, :3, 3]
    world = torch.einsum("sij,shwj->shwi", R, lp) + t[:, None, None]
    d = world.norm(dim=-1)                    # (S,H,W) distance to camera0
    return d.mean().item(), d.median().item(), t[1].norm().item()

def cpp_raw(batch):
    imgs = torch.stack([v["img"] for v in batch], dim=1)
    _, S, _, H, W = imgs.shape
    with tempfile.TemporaryDirectory() as td:
        imgs[0].cpu().contiguous().numpy().tofile(f"{td}/frames.bin")
        proc = subprocess.run(
            [args.cli, "--model", args.gguf, "--bin", f"{td}/frames.bin",
             "--H", str(H), "--W", str(W), "--S", str(S), "--out-prefix", f"{td}/o"],
            capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr[-800:])
        def rd(name, shape):
            return torch.from_numpy(
                np.fromfile(f"{td}/o.{name}", dtype=np.float32).reshape(shape))
        ext, lp = rd("pose.bin", (S, 4, 4)), rd("local_points.bin", (S, H, W, 3))
        scale = rd("scale.bin", (1,))[0].item()
    ext = ext.clone(); ext[:, :3, 3] /= scale  # back to the native frame
    return (scale,) + native_stats(ext, lp / scale)

torch.manual_seed(777); np.random.seed(777)
dataset = B.make_dataset(args)
loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)
loader.dataset.set_epoch(0)
torch_model = B.Pi4LocalWrapper(args.pi4_ckpt)
rows = []
for it, batch in enumerate(loader):
    if it % stride:
        continue
    for view in batch:
        view["idx"] = view["idx"][2:]
    ignore = {"depthmap", "dataset", "label", "instance", "idx", "true_shape", "rng",
              "data_norm_type"}
    for view in batch:
        for k in view.keys():
            if k not in ignore:
                view[k] = view[k].cuda(non_blocking=True)
    imgs = torch.stack([v["img"] for v in batch], dim=1)
    out = {}
    torch.autocast = patched_autocast
    try:
        for name, mode in (("bf16", torch.bfloat16), ("f16", torch.float16), ("off", "off")):
            MODE["dtype"] = mode
            with torch.no_grad():
                pr = torch_model.model(imgs)
            out[name] = ((pr["metric_scale"].reshape(-1)[0].float().item(),)
                         + native_stats(pr["camera_poses"][0], pr["local_points"][0]))
    finally:
        torch.autocast = _orig_autocast
        MODE["dtype"] = None
    del pr; gc.collect(); torch.cuda.empty_cache()   # the cpp CLI needs the VRAM
    out["cpp"] = cpp_raw(batch)
    rows.append((it,) + out["bf16"] + out["f16"] + out["off"] + out["cpp"])
    print(it, ["%.5f" % x for x in rows[-1][1:]], flush=True)

with open(out_csv, "w") as f:
    f.write("set," + ",".join(f"{n}_{k}" for n in ("bf16", "f16", "off", "cpp")
                             for k in ("msf", "mean", "median", "t")) + "\n")
    for r in rows:
        f.write(("%d," + "%.9g," * 15 + "%.9g\n") % r)
print(f"wrote {out_csv} ({len(rows)} sets); summarise with summarize_autocast_probe.py")
