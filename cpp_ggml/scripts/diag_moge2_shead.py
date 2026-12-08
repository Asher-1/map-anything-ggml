#!/usr/bin/env python3
"""Attribute the MoGe-2 q8_0 `metric_scale` error: shead WEIGHTS vs CLS TOKEN.

`scripts/diag_moge2_teaser.py` shows the q8_0 depth med_rel of 0.073 on
`assets/teaser.png` is almost entirely one global scalar: `metric_scale`
(cpp 5.5103 vs torch 5.1803, rel 6.4%). The official `infer()` computes

    metric_scale = exp(scale_head(cls_token))      # moge/model/v2.py:204/219

so the error budget is (CLS token) + (shead weights) + (exp). This probe splits
the first two, because the answer decides whether the CONVERTER should exclude
`shead.*` from quantization (`shead.*` is 2.24 MB of the 411.6 MB q8_0 GGUF —
0.54%, so the size argument for keeping it quantized is weak).

Method: fake-quantize ONLY the `scale_head` weights to q8_0 (ggml Q8_0: per
32-element block, d = amax/127, round-to-nearest) and re-run the official
`forward()` with everything else untouched. Whatever the scale moves by is the
shead weights' share; the remainder of the measured cpp-vs-torch delta is
therefore CLS-token noise that the q8_0 encoder already produced.

RESULT (2026-12-08, teaser.png @ 518x518, num_tokens=1369):
    A official fp32                      scale 5.180327
    B shead weights -> q8_0              scale 5.187247  rel 0.00134
    C cpp q8_0 (measured, CPU build)     scale 5.419770  rel 0.04622
    => shead weights explain 3.0% of the log-space scale error; 97% is the
       CLS TOKEN. Do NOT bother excluding shead.* from the converter.

LAYOUT: `scale_head` is nn.Sequential(Linear(1024,1024), act, Linear(1024,1024),
act, Linear(1024,1)), so the state_dict keys are `0.weight` / `2.weight` /
`4.weight` (+ biases) — the same indices the GGUF stores as `shead.0/2/4`. In
the GGUF only the 2-D weights are quantized (the biases stay F32), so the same
rule is applied here.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
CPP = REPO / "cpp_ggml"
MOGE_SRC = CPP / "third_party" / "moge-src"
sys.path.insert(0, str(MOGE_SRC))


def q8_0(w):
    """ggml Q8_0: per 32-element block, d = amax/127, values round(x/d)."""
    flat = w.reshape(-1, 32).float()
    d = flat.abs().amax(1, keepdim=True) / 127.0
    d = torch.where(d > 0, d, torch.ones_like(d))
    q = torch.clamp(torch.round(flat / d), -127, 127)
    return (q * d).reshape(w.shape).to(w.dtype)


def load_image(path, res):
    """Square res x res in [0,1], torch (1,3,H,W) — same as the recon script."""
    img = Image.open(path).convert("RGB").resize((res, res), Image.BICUBIC)
    x = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(x.transpose(2, 0, 1))[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(REPO / "assets" / "teaser.png"))
    ap.add_argument("--res", type=int, default=518)
    ap.add_argument("--measured-cpp-scale", type=float, default=5.419770,
                    help="the cpp q8_0 metric_scale this run is attributed "
                         "against (default: the CPU-build teaser value)")
    args = ap.parse_args()

    from moge.model.v2 import MoGeModel
    m = MoGeModel.from_pretrained(
        str(CPP / "models" / "pytorch" / "moge2" / "model.pt")).eval().float()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = m.to(dev)
    img = load_image(args.image, args.res).to(dev)
    nt = (args.res // 14) * (args.res // 14)
    sd = {k: v.clone() for k, v in m.scale_head.state_dict().items()}
    print(f"image {Path(args.image).name} {args.res}x{args.res} "
          f"num_tokens={nt} device={dev}")
    print("scale_head:", {k: tuple(v.shape) for k, v in sd.items()})

    with torch.no_grad():
        s0 = float(m.forward(img, num_tokens=nt)["metric_scale"].reshape(-1)[0])
    print(f"  A official fp32                    scale {s0:.6f}")

    new = {k: (q8_0(v) if (k.endswith("weight") and v.dim() == 2) else v)
           for k, v in sd.items()}
    werr = max(float((new[k] - sd[k]).abs().max()) for k in sd
               if k.endswith("weight") and sd[k].dim() == 2)
    m.scale_head.load_state_dict(new)
    with torch.no_grad():
        s1 = float(m.forward(img, num_tokens=nt)["metric_scale"].reshape(-1)[0])
    print(f"    (fake-q8 max weight delta {werr:.5f})")
    print(f"  B shead weights -> q8_0            scale {s1:.6f}  "
          f"rel {abs(s1 - s0) / s0:.5f}")

    meas = args.measured_cpp_scale
    print(f"  C cpp q8_0 (measured)              scale {meas:.6f}  "
          f"rel {abs(meas - s0) / s0:.5f}")
    d_shead = np.log(s1) - np.log(s0)
    d_meas = np.log(meas) - np.log(s0)
    share = d_shead / d_meas if d_meas else float("nan")
    print(f"    log-space: shead {d_shead:+.5f}  measured {d_meas:+.5f}")
    print(f"    => shead weights explain {100 * share:.1f}% of the scale error; "
          f"the rest is the CLS TOKEN (encoder quant noise)")

    m.scale_head.load_state_dict(sd)
    with torch.no_grad():
        _, cls = m.encoder(img, args.res // 14, args.res // 14,
                           return_class_token=True)
        base_log = float(m.scale_head(cls).reshape(-1)[0])
    print(f"  D the CLS token must move the pre-exp output by "
          f"{np.log(meas) - base_log:+.5f} to reach the measured scale")
    print(f"    cls token {tuple(cls.shape)} absmax {float(cls.abs().max()):.3f} "
          f"rms {float(cls.pow(2).mean().sqrt()):.3f}")


if __name__ == "__main__":
    main()
