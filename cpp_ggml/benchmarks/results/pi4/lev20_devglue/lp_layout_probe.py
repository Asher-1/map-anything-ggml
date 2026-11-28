#!/usr/bin/env python3
"""Per-pixel scale/layout probe for the pi4 cpp outputs vs the official torch model.

Establishes which scale each cpp file carries (all METRIC = native * scale.bin)
by direct per-pixel comparison against the official model's native outputs:
  local_points.bin : |cpp| / |torch native| per-pixel ratio quantiles == scale
  points.bin       : world (view0) median vs torch native * msf
  pose.bin         : t / scale vs torch native translation

usage: <cuda-torch-python> lp_layout_probe.py <set> [<set> ...]
"""
import sys, os, subprocess, tempfile
CPP = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
sys.path.insert(0, f"{CPP}/scripts")
os.chdir(CPP)
import numpy as np, torch
import bench_official_eth3d as B

class A: pass
args = A()
for k, v in dict(data_root=os.path.expanduser("~/cloudViewer_data/extract/map_anything_test_data"),
                 metadata_dir="../data/map-anything-benchmarking/metadata",
                 cli="build-cuda/bin/vggt-cli", gguf="models/gguf/pi4-f32.gguf", arch="pi4",
                 pi4_ckpt="models/pytorch/pi4/model.safetensors",
                 resolution="512x336", num_views=2, num_sets=130).items():
    setattr(args, k, v)
want = [int(x) for x in sys.argv[1:]] or [0]
torch.manual_seed(777); np.random.seed(777)
dataset = B.make_dataset(args)
loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)
loader.dataset.set_epoch(0)
torch_model = B.Pi4LocalWrapper(args.pi4_ckpt)
np.set_printoptions(precision=4, suppress=True)
for it, batch in enumerate(loader):
    if it not in want:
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
    _, S, _, H, W = imgs.shape
    with torch.no_grad():
        pr = torch_model.model(imgs)
    t_lp = pr["local_points"][0].float().cpu().numpy()           # (S,H,W,3) native camera frame
    t_ext = pr["camera_poses"][0].float().cpu().numpy()          # (S,4,4) native c2w
    t_msf = pr["metric_scale"].reshape(-1)[0].item()
    del pr
    with tempfile.TemporaryDirectory() as td:
        imgs[0].cpu().contiguous().numpy().tofile(f"{td}/frames.bin")
        subprocess.run([args.cli, "--model", args.gguf, "--bin", f"{td}/frames.bin", "--H", str(H),
                        "--W", str(W), "--S", str(S), "--out-prefix", f"{td}/o"], check=True,
                       capture_output=True)
        rd = lambda n, sh: np.fromfile(f"{td}/o.{n}", dtype=np.float32).reshape(sh)  # noqa: E731
        lp, pts, ext, depth = (rd("local_points.bin", (S, H, W, 3)), rd("points.bin", (S, H, W, 3)),
                               rd("pose.bin", (S, 4, 4)), rd("depth.bin", (S, H, W)))
        scale = float(rd("scale.bin", (1,))[0])
    print(f"=== set {it}: torch msf {t_msf:.5f}  cpp scale {scale:.5f}  (ratio {scale/t_msf:+.5f})")
    print("torch native ext t:", t_ext[:, :3, 3].reshape(-1), "  cpp ext t/scale:", (ext[:, :3, 3] / scale).reshape(-1))
    for s in range(S):
        t_d = np.linalg.norm(t_lp[s], axis=-1); c_d = np.linalg.norm(lp[s], axis=-1)
        print(f" view{s}: |local_points| median torch {np.median(t_d):.5f} cpp {np.median(c_d):.5f}; "
              f"cpp z median {np.median(lp[s,...,2]):.5f}  depth.bin median {np.median(depth[s]):.5f}  "
              f"torch z median {np.median(t_lp[s,...,2]):.5f}")
        print(f"        per-pixel cpp/torch |lp| ratio quantiles [1,10,50,90,99]% "
              f"{np.percentile(c_d / t_d, [1, 10, 50, 90, 99])}")
    tR, tt = t_ext[:, :3, :3], t_ext[:, :3, 3]
    t_world = np.einsum("sij,shwj->shwi", tR, t_lp) + tt[:, None, None]
    for s in range(S):
        d = np.linalg.norm(pts[s], axis=-1); td = np.linalg.norm(t_world[s], axis=-1)
        print(f" view{s} world points.bin: median {np.median(d):.5f}  torch native {np.median(td):.5f}  "
              f"torch metric {np.median(td)*t_msf:.5f}  metric/native {np.median(d)/np.median(td):.5f}")
