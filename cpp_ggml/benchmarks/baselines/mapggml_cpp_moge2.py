"""Official MoGe evaluation baseline driving the C++ (ggml) MoGe-2 runtime.

Drop-in replacement for `baselines/moge.py` under the official
`moge/scripts/eval_baseline.py` harness:

    python3 moge/scripts/eval_baseline.py \
        --baseline cpp_ggml/benchmarks/baselines/mapggml_cpp_moge2.py \
        --config configs/eval/moge2.json --mg moge2 \
        -o out.json -- <this baseline's own flags>

PROTOCOL (identical to the torch baseline on both sides)
--------------------------------------------------------
* The patch grid comes from the OFFICIAL formula, not from the input size:
      aspect_ratio = original_width / original_height
      base_h = round((num_tokens / aspect_ratio) ** 0.5)
      base_w = round((num_tokens * aspect_ratio) ** 0.5)
  and `--num_tokens` defaults to the official resolution_level mapping
  `min_tokens + (resolution_level / 9) * (max_tokens - min_tokens)` with the
  checkpoint's `num_tokens_range` (1200..3600 for moge-2-vitl).
  NOTE: the repo's vendored reference
  (`mapanything/models/external/moge/models/v2.py`) truncates this grid with
  `int()` while the official `moge-src` rounds it. The two agree on the 518x518
  gate grid (37x37) but diverge at other aspect ratios, so this baseline —
  which runs under the OFFICIAL harness — uses `round()`.
* The encoder input is the image resized to (base_h*14, base_w*14) with
  `F.interpolate(mode='bilinear', align_corners=False, antialias=True)`, i.e.
  byte-for-byte the official `DINOv2Encoder.forward` preprocessing.
* The head output is resized to the ORIGINAL (H, W): that is what `--out-size`
  does, and it is why the C++ focal/shift solve and force_projection run at the
  original resolution exactly like the official `infer()`.
* `apply_mask=False` (the official `infer_for_evaluation` contract): the C++
  CLI never masks points/depth with +inf, so nothing has to be undone here.

ONE PROCESS PER SHAPE
---------------------
`vggt-cli --serve` keeps the 1.3 GB weights and the built graph resident; the
baseline starts one server per (encoder H, W, output H, W) shape and feeds it
`"<frames.bin> <out_prefix>"` lines. A per-sample process would pay the GGUF
load + graph build (~1.8 s) for every image.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import click
import numpy as np
import torch
import torch.nn.functional as F

from moge.test.baseline import MGEBaselineInterface


class Baseline(MGEBaselineInterface):
    def __init__(
        self,
        cli: str,
        gguf: str,
        num_tokens: Optional[int],
        resolution_level: int,
        device: str,
        work_dir: str,
        f32_accuracy: bool,
        tokens_range: List[int],
    ):
        super().__init__()
        self.cli = cli
        self.gguf = gguf
        self.resolution_level = resolution_level
        self.f32_accuracy = f32_accuracy
        self.tokens_range = tokens_range
        if num_tokens is None:
            lo, hi = tokens_range
            num_tokens = int(lo + (resolution_level / 9) * (hi - lo))
        self.num_tokens = num_tokens
        self.device = torch.device(device)
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=str(self.work_dir))
        self._server = None
        self._server_key = None

    # ------------------------------------------------------------------ load
    @click.command()
    @click.option("--cli", type=str, required=True,
                  help="Path to the vggt-cli binary.")
    @click.option("--gguf", type=str, required=True,
                  help="Path to the moge2 GGUF (f16 or q8_0).")
    @click.option("--num_tokens", type=int, default=None,
                  help="Base ViT tokens; default follows --resolution_level.")
    @click.option("--resolution_level", type=int, default=9,
                  help="Official resolution level (9 = the paper protocol).")
    @click.option("--device", type=str, default="cuda:0")
    @click.option("--work_dir", type=str, default="/tmp/mapggml_moge2_eval")
    @click.option("--f32-accuracy", is_flag=True,
                  help="Pass --f32-accuracy to vggt-cli (exact-F32 attention).")
    @click.option("--tokens_range", type=str, default="1200,3600",
                  help="Checkpoint num_tokens_range (min,max).")
    @staticmethod
    def load(cli, gguf, num_tokens, resolution_level, device, work_dir,
             f32_accuracy, tokens_range):
        lo, hi = (int(x) for x in tokens_range.split(","))
        return Baseline(cli, gguf, num_tokens, resolution_level, device,
                        work_dir, f32_accuracy, [lo, hi])

    # ------------------------------------------------------------- internals
    def _grid(self, height: int, width: int):
        ar = width / height
        base_h = round((self.num_tokens / ar) ** 0.5)
        base_w = round((self.num_tokens * ar) ** 0.5)
        return base_h, base_w

    def _ensure_server(self, enc_h: int, enc_w: int, out_h: int, out_w: int):
        key = (enc_h, enc_w, out_h, out_w)
        if self._server is not None and self._server_key == key:
            return
        self.close()
        cmd = [self.cli, "--model", self.gguf, "--serve",
               "--S", "1", "--H", str(enc_h), "--W", str(enc_w),
               "--out-size", str(out_h), str(out_w)]
        if self.f32_accuracy:
            cmd.append("--f32-accuracy")
        self._server = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self._server_key = key

    def close(self):
        if self._server is not None:
            try:
                self._server.stdin.close()
            except Exception:
                pass
            self._server.wait()
            self._server = None
            self._server_key = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------- inference
    @torch.inference_mode()
    def infer_for_evaluation(self, image: torch.FloatTensor,
                             intrinsics: Optional[torch.Tensor] = None):
        return self._infer(image)

    @torch.inference_mode()
    def infer(self, image: torch.FloatTensor,
              intrinsics: Optional[torch.Tensor] = None):
        return self._infer(image)

    def _infer(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        # the official `infer()` drops the batch dim when the input was (3,H,W);
        # the harness feeds exactly that, and compute_metrics indexes the
        # predictions with the UNBATCHED gt mask, so match it.
        omit_batch_dim = image.dim() == 3
        if omit_batch_dim:
            image = image.unsqueeze(0)
        assert image.shape[0] == 1, "MoGe-2 is monocular (batch must be 1)"
        img = image.to("cpu", torch.float32)
        _, _, out_h, out_w = img.shape
        base_h, base_w = self._grid(out_h, out_w)
        enc_h, enc_w = base_h * 14, base_w * 14
        # official DINOv2Encoder.forward preprocessing (antialias on)
        enc = F.interpolate(img, (enc_h, enc_w), mode="bilinear",
                            align_corners=False, antialias=True)

        self._ensure_server(enc_h, enc_w, out_h, out_w)
        tmp = Path(self._tmp.name)
        frames_path = tmp / "frames.bin"
        prefix = tmp / "out"
        enc.numpy().astype(np.float32).tofile(frames_path)
        self._server.stdin.write(f"{frames_path} {prefix}\n")
        self._server.stdin.flush()
        resp = self._server.stdout.readline().strip()
        if resp != "OK":
            raise RuntimeError(f"vggt-cli --serve failed: {resp!r}")

        points = np.fromfile(f"{prefix}.local_points.bin", dtype=np.float32)
        depth = np.fromfile(f"{prefix}.depth.bin", dtype=np.float32)
        mask = np.fromfile(f"{prefix}.mask.bin", dtype=np.float32)
        kn = np.fromfile(f"{prefix}.intrinsics.bin", dtype=np.float32)
        dev = self.device
        out = {
            "points_metric": torch.from_numpy(
                points.reshape(1, out_h, out_w, 3)),
            "depth_metric": torch.from_numpy(
                depth.reshape(1, out_h, out_w)),
            "intrinsics": torch.from_numpy(kn.reshape(1, 3, 3)),
            "mask": torch.from_numpy(
                mask.reshape(1, out_h, out_w) > 0.5),
        }
        if omit_batch_dim:
            out = {k: v.squeeze(0) for k, v in out.items()}
        return {k: v.to(dev) for k, v in out.items()}
