#!/usr/bin/env python3
"""Official torch MoGe-2 steady-state latency (the reference arm of the
same-session three-way comparison). Mirrors the harness that produced
benchmarks/results/moge2/bench_torch_moge2_cuda.json:
fp32 weights, `infer()` only, warmup 3 / repeats 10, p50 reported.
"""
import json, sys, time, os
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "moge-src"))
from moge.model.v2 import MoGeModel  # noqa: E402

H, W = 518, 518
CKPT = os.environ.get("MOGE2_CKPT",
                      os.path.join(ROOT, "models", "pytorch", "moge2", "model.pt"))
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/bench_torch_moge2.json"
WARMUP, REPEATS = 3, 10

dev = torch.device("cuda")
model = MoGeModel.from_pretrained(CKPT).to(dev).eval()
torch.set_grad_enabled(False)

# frames518_s1.bin is the same normalized float32 tensor the cpp CLI reads
frames = np.fromfile("/tmp/frames518_s1.bin", dtype=np.float32)
frames = frames.reshape(1, H, W, 3)          # (S, H, W, 3) already mean/std applied
x = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous().to(dev)  # (S,3,H,W)

def one():
    # MUST match scripts/spy_torch_moge2.py (the gate reference): the default
    # resolution_level=9 resolves to num_tokens=3600 and RESIZES the image,
    # which is a different model run than the cpp CLI's fixed 518x518 / 37x37
    # grid. use_fp16=False too — the cpp f16 tier is a weight dtype, not an
    # autocast island, and the gate reference is the fp32 arm.
    model.infer(x, num_tokens=(H // 14) * (W // 14), resolution_level=9,
                force_projection=True, apply_mask=False, use_fp16=False)

for _ in range(WARMUP):
    one()
torch.cuda.synchronize()

ts = []
for _ in range(REPEATS):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    one()
    torch.cuda.synchronize()
    ts.append((time.perf_counter() - t0) * 1000.0)

ts_sorted = sorted(ts)
p50 = ts_sorted[len(ts_sorted) // 2]
p95 = ts_sorted[min(len(ts_sorted) - 1, int(len(ts_sorted) * 0.95))]
nparam = sum(p.numel() for p in model.parameters()) / 1e6

res = {
    "harness": "torch-official-moge2",
    "device": "cuda",
    "weight_dtype": "fp32",
    "H": H, "W": W, "S": 1,
    "tracking": False,
    "warmup": WARMUP, "repeats": REPEATS,
    "params_M": round(nparam, 1),
    "infer_ms_p50": round(p50, 2),
    "infer_ms_p95": round(p95, 2),
    "infer_ms_mean": round(sum(ts) / len(ts), 2),
    "times_ms": [round(t, 2) for t in ts],
}
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps({k: res[k] for k in
                  ("infer_ms_p50", "infer_ms_p95", "infer_ms_mean", "params_M")}))
