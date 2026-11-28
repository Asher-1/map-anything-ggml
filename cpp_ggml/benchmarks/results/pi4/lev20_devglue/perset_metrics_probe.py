#!/usr/bin/env python3
"""Per-set official-protocol metrics for torch vs cpp (which side is closer to GT).

Runs the SAME metric code as bench_official_eth3d.py (get_all_info_... +
mapanything.utils.metrics) on selected sets and prints one row per set:
z_depth_abs_rel, pointmaps_abs_rel, metric_scale_abs_rel, pose_ate_rmse for the
torch side (official autocast bf16) and for the cpp CLI given by $PROBE_CLI
(default build-cuda/bin/vggt-cli). cpp env knobs (MAPGGML_NO_DEVGLUE, ...) are
inherited by the subprocess, so "is this lev20's device glue?" is one env var.

usage: <cuda-torch-python> perset_metrics_probe.py <out.csv> <set,set,...> [--no-torch]
"""
import sys, os, gc
CPP = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
sys.path.insert(0, f"{CPP}/scripts")
os.chdir(CPP)
import numpy as np, torch
import bench_official_eth3d as B
from mapanything.utils.metrics import (m_rel_ae, evaluate_ate)

out_csv, sets = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
with_torch = "--no-torch" not in sys.argv

class A: pass
args = A()
for k, v in dict(data_root=os.path.expanduser("~/cloudViewer_data/extract/map_anything_test_data"),
                 metadata_dir="../data/map-anything-benchmarking/metadata",
                 cli=os.environ.get("PROBE_CLI", "build-cuda/bin/vggt-cli"),
                 gguf="models/gguf/pi4-f32.gguf", arch="pi4",
                 pi4_ckpt="models/pytorch/pi4/model.safetensors",
                 resolution="512x336", num_views=2, num_sets=130).items():
    setattr(args, k, v)

def metrics(batch, preds):
    gt_info, pr_info, valid_masks = B.get_all_info_for_metric_computation(batch, preds)
    b = 0
    zd = np.mean([m_rel_ae(gt_info["z_depths"][v][b].numpy(), pr_info["z_depths"][v][b].numpy(),
                          valid_masks[v][b].numpy()) for v in range(len(batch))])
    pm = np.mean([m_rel_ae(gt_info["pts3d"][v][b].numpy(), pr_info["pts3d"][v][b].numpy(),
                          valid_masks[v][b].numpy()) for v in range(len(batch))])
    ate = float(np.asarray(evaluate_ate(gt_traj=[gt_info["poses"][v][b] for v in range(len(batch))],
                                        est_traj=[pr_info["poses"][v][b] for v in range(len(batch))])).ravel()[0])
    if gt_info["metric_scale"] is None:
        return zd, pm, float("nan"), ate
    gtn, prn = gt_info["metric_scale"][b].item(), pr_info["metric_scale"][b].item()
    return zd, pm, abs(prn - gtn) / gtn, ate

torch.manual_seed(777); np.random.seed(777)
dataset = B.make_dataset(args)
loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)
loader.dataset.set_epoch(0)
torch_model = B.Pi4LocalWrapper(args.pi4_ckpt) if with_torch else None
rows = []
for it, batch in enumerate(loader):
    if it not in sets:
        continue
    for view in batch:
        view["idx"] = view["idx"][2:]
    ignore = {"depthmap", "dataset", "label", "instance", "idx", "true_shape", "rng",
              "data_norm_type"}
    for view in batch:
        for k in view.keys():
            if k not in ignore:
                view[k] = view[k].cuda(non_blocking=True)
    t = (float("nan"),) * 4
    if with_torch:
        with torch.no_grad():
            t = metrics(batch, torch_model(batch))
        gc.collect(); torch.cuda.empty_cache()
    c = metrics(batch, B.cpp_predictions(batch, args))
    rows.append((it,) + t + c)
    print(f"set {it:3d}  torch z_depth {t[0]:.5f} pm {t[1]:.5f} scale {t[2]:.5f} ate {t[3]:.5f} | "
          f"cpp z_depth {c[0]:.5f} pm {c[1]:.5f} scale {c[2]:.5f} ate {c[3]:.5f}", flush=True)

with open(out_csv, "w") as f:
    f.write("set,torch_zdepth,torch_pm,torch_scale,torch_ate,cpp_zdepth,cpp_pm,cpp_scale,cpp_ate\n")
    for r in rows:
        f.write("%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n" % r)
a = np.array(rows, dtype=np.float64)
for k, lab in ((1, "z_depth_abs_rel"), (2, "pointmaps_abs_rel"), (3, "metric_scale_abs_rel"), (4, "pose_ate")):
    print(f"{lab:22s} mean torch {np.nanmean(a[:,k]):.6f}  cpp {np.nanmean(a[:,k+4]):.6f}  "
          f"cpp better on {(a[:,k+4] < a[:,k]).sum()}/{len(a)} sets")
