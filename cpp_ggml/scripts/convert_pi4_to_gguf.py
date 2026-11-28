#!/usr/bin/env python3
"""Convert the Pi4 checkpoint (yyfz233/Pi4, model.safetensors) to GGUF for
the mapggml C++ runtime.

Pi4 = "pi^4: A Foundation Model for 4D Scene Geometry and Motion"
(Physical Intelligence Team, Shanghai AI Lab; pi3 lineage, custom encoder).

Key mapping (torch -> mapggml GGUF):
  encoder.*                   -> enc.*     (custom ViT: patch_embed k16 s16,
                                             5 prefix tokens, 18 blocks eps
                                             1e-5 scaled=True, dual-scale
                                             intermediate (11,17) + projection)
  geometry_decoder.*          -> gdec.*    (register_tokens + 16 steps of
                                             frame/global blocks with
                                             TimeGates + readout)
  point_head.*                -> phead.*   (ConvPyramid points + ConfidenceHead)
  depth_refiner.*             -> ref.*     (feature_projector + SparseUNet
                                             over a 4D (b,row,col,bin) grid;
                                             submanifold conv3x3x3 weights are
                                             (out,3,3,3,in) and stay F32)
  camera_head.*               -> mhead.*   (raw pose Linear(512->12); the host
                                             does the SVD orthogonalization)
  metric_head.*               -> shead.*   (learnable token + 2 CrossBlocks;
                                             output.exp() = metric scale)
  motion_decoder.*            -> mdec.*    (8-step motion decoder: same
                                             Block/SpatialCondition/TimeGates
                                             structure as gdec, condition fed
                                             from the geometry decoder output)
  tracker.*                   -> trk.*     (proj + motion_features ConvPyramid
                                             + rgb_encoder CNN + head: RAFT-style
                                             5-iter TrackingHead with DPT decode
                                             and convex upsample)
  motion_mask.*               -> mmask.*   (ImageEncoder + motion projection +
                                             conv fusion + GN residual +
                                             ConvTranspose upscaling)

Architecture metadata: general.architecture="pi4", patch_size=16,
embed_dim=1024, num_heads=16, enc_depth=18, dec_steps=16. The ImageNet
mean/std live in pi4.forward (not in the checkpoint), so they are written
into the metadata here.

Usage:
  python3 scripts/convert_pi4_to_gguf.py models/pytorch/pi4/model.safetensors \
      models/gguf/pi4-f16.gguf --outtype f16
"""
import argparse
import ctypes
import os
import re
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFWriter
from gguf.constants import GGMLQuantizationType
from safetensors.torch import load_file

QTYPES = {
    "q8_0": (GGMLQuantizationType.Q8_0, 32, 34),
    "q6_K": (GGMLQuantizationType.Q6_K, 256, 210),
    "q5_K": (GGMLQuantizationType.Q5_K, 256, 176),
}

FILE_TYPE = {
    "f32": 0, "f16": 1, "q8_0": 8, "q6_K": 15, "q5_K": 13,
}

# Every official tensor is mapped (phase 2 completed the tracking path:
# motion decoder + tracker + motion mask, 712 tensors / ~135M params).

# 2-D Linear weights get quantized; everything else (conv kernels incl.
# submanifold conv3x3x3, GroupNorm/LayerNorm params, token/buffer params)
# stays at the outtype float. Pi4 has NO fused qkv split problem: the
# attention consumes one qkv matrix per block, split here like pi3 so the
# C++ rope/attention path can reuse the existing q/k/v layout.
_LINEAR_PAT = re.compile(
    r"\.(attn\.(qkv|q|k|v)|attn\.proj|mlp\.fc1|mlp\.fc2|mlp\.layers|"
    r"projects|projection|linear_out|"
    r"res_conv[123]|more_mlps\.[02]|pose|"
    r"input_proj|linear|fuse_proj\.[02]|out_proj|"
    r"projects_x|projects_y|output|"
    r"condition\.(geometry|output|time)|gates\.proj|"
    r"proj\.[02])\.weight$")


def is_linear_weight(key: str) -> bool:
    return bool(_LINEAR_PAT.search(key))


def rename_key(k: str) -> str:
    if k.startswith("encoder."):
        return "enc." + k[len("encoder."):]
    if k.startswith("geometry_decoder."):
        return "gdec." + k[len("geometry_decoder."):]
    if k.startswith("point_head."):
        return "phead." + k[len("point_head."):]
    if k.startswith("depth_refiner."):
        return "ref." + k[len("depth_refiner."):]
    if k.startswith("camera_head."):
        return "mhead." + k[len("camera_head."):]
    if k.startswith("metric_head."):
        return "shead." + k[len("metric_head."):]
    if k.startswith("motion_decoder."):
        return "mdec." + k[len("motion_decoder."):]
    if k.startswith("tracker."):
        return "trk." + k[len("tracker."):]
    if k.startswith("motion_mask."):
        return "mmask." + k[len("motion_mask."):]
    return k


# ggml caps tensor names at GGML_MAX_NAME=64 chars; the tracker DPT head's
# official path (head.refine_net.dpt_head.scratch.refinenetN...) reaches 73.
# Compress the redundant middle segments — the C++ tracker graph (phase 2)
# consumes the SHORT names; keep this table in sync with its w() lookups.
_NAME_ALIAS = [
    ("trk.head.refine_net.dpt_head.scratch.", "trk.head.dpt."),
    ("trk.head.refine_net.temporal_blocks.", "trk.head.tblk."),
]


def quantize_k(ctypes_lib, t, qt):
    """Quantize a torch (out,in) f32 matrix via ggml_quantize_chunk (ctypes).

    Same layout contract as the field-proven pi3x/mapanything converters:
    torch rows = ggml rows (ne1), torch last dim = ggml ne0 = block axis,
    so the contiguous torch memory IS the ggml src layout; dst is reshaped
    (out, in//blck*tsize) and gguf-py reverses the shape on write. Verified
    by dequant round-trip: shead.output/mhead.pose/ref.out_proj all come
    back at corr 0.99998 (the normal q8_0 floor). Do NOT transpose here.
    """
    dtype, blck, tsize = QTYPES[qt]
    # drift guard: cross-check the hard-coded table against the loaded ggml
    # (a wrong tsize makes dst too small -> segfault inside quantize_chunk)
    ts = ctypes_lib.ggml_type_size(int(dtype))
    bs = ctypes_lib.ggml_blck_size(int(dtype))
    assert (bs, ts) == (blck, tsize), (qt, "ggml says", bs, ts, "table says", blck, tsize)
    rows, cols = t.shape
    dst = np.empty(rows * cols // blck * tsize, dtype=np.uint8)
    src = np.ascontiguousarray(t)
    n = ctypes_lib.ggml_quantize_chunk(
        int(dtype),
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        dst.ctypes.data_as(ctypes.c_void_p),
        0, rows, cols, None)
    assert n == dst.size, (n, dst.size)
    return dst.reshape(rows, cols // blck * tsize), dtype


def find_ggml_lib() -> str:
    root = Path(__file__).resolve().parent.parent
    candidates = []
    if os.environ.get("MAPGGML_BUILD_DIR"):
        candidates.append(Path(os.environ["MAPGGML_BUILD_DIR"]) / "lib")
    candidates += sorted(root.glob("build-*/lib"))
    for d in candidates:
        for so in ("libggml-cpu.so", "libggml-cpu.dylib", "libggml-cpu.dll"):
            p = d / so
            if p.exists():
                return str(p)
    raise FileNotFoundError(
        "libggml-cpu not found; build first (cmake --build cpp_ggml/build-cpu) "
        "or set MAPGGML_BUILD_DIR")


def load_ggml_lib():
    lib = ctypes.CDLL(find_ggml_lib())
    lib.ggml_quantize_chunk.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_type_size.restype = ctypes.c_size_t
    lib.ggml_type_size.argtypes = [ctypes.c_int]
    lib.ggml_blck_size.restype = ctypes.c_int
    lib.ggml_blck_size.argtypes = [ctypes.c_int]
    return lib


def count_prefix(sd: dict, prefix: str, level: int) -> int:
    # count unique block indices at the given dot-level (e.g. enc.blocks.N)
    return len({k.split(".")[level] for k in sd
                if k.startswith(prefix) and k.count(".") > level})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("output")
    ap.add_argument("--outtype", default="f16",
                    choices=["f32", "f16", "q8_0", "q6_K", "q5_K"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.outtype in ("q8_0", "q6_K", "q5_K"):
        ctypes_lib = load_ggml_lib()
    else:
        ctypes_lib = None

    print(f"loading {args.checkpoint} ...")
    sd = load_file(args.checkpoint)
    assert isinstance(sd, dict) and sd, "unexpected checkpoint format"

    mapped = {}
    for k, t in sd.items():
        nk = rename_key(k)
        assert nk != k, f"unmapped key: {k}"
        for a, b in _NAME_ALIAS:
            nk = nk.replace(a, b)
        assert len(nk) < 64, f"name exceeds ggml GGML_MAX_NAME: {nk}"
        # split the fused qkv (the C++ attention consumes separate q/k/v)
        if nk.endswith(".attn.qkv.weight") and t.ndim == 2:
            rows = t.shape[0] // 3
            base = nk[: -len(".attn.qkv.weight")]
            for j, nm in enumerate(("q", "k", "v")):
                mapped[f"{base}.attn.{nm}.weight"] = t[j * rows:(j + 1) * rows, :]
            continue
        if nk.endswith(".attn.qkv.bias") and t.ndim == 1:
            rows = t.shape[0] // 3
            base = nk[: -len(".attn.qkv.bias")]
            for j, nm in enumerate(("q", "k", "v")):
                mapped[f"{base}.attn.{nm}.bias"] = t[j * rows:(j + 1) * rows]
            continue
        # FlexGEMM SubmanifoldConv3d weights are 5D (out, 3, 3, 3, in); the
        # C++ graph consumes them as 2D (27*in, out) with flatten order
        # k = k0*9 + k1*3 + k2 (see Pi4Impl::submconv in vggt_graph.cpp)
        if re.search(r"\.(conv1|conv2)\.weight$", nk) and t.ndim == 5:
            co, k0, k1, k2, ci = t.shape
            assert (k0, k1, k2) == (3, 3, 3), nk
            mapped[nk] = t.reshape(co, k0 * k1 * k2 * ci)
            continue
        mapped[nk] = t
    n_trk = sum(1 for k in mapped if k.startswith(("mdec.", "trk.", "mmask.")))
    print(f"tensors: {len(mapped)} mapped ({n_trk} tracking), 0 dropped")
    assert n_trk > 700, "expected ~712 tracking tensors; key drift?"

    # Pi4 normalizes with the ImageNet constants hardcoded in pi4.forward.
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    meta = {
        "general.name": "pi4",
        "general.architecture": "pi4",
        "pi4.dtype": args.outtype,
        "pi4.patch_size": 16,
        "pi4.embed_dim": 1024,
        "pi4.num_heads": 16,
        "pi4.enc_depth": count_prefix(mapped, "enc.blocks.", 2),
        # TimeGates are SHARED across steps; the step count lives in the
        # encoding buffer's first dim (steps, 128)
        "pi4.dec_steps": int(mapped["gdec.frame_gates.encoding"].shape[0]),
        "pi4.motion_steps": int(mapped["mdec.frame_gates.encoding"].shape[0]),
        # The encoder concatenates blocks 11 and 17 (norm applied, patch
        # tokens only) and projects the 2048-dim concat back to 1024.
        "pi4.intermediate_blocks": "11,17",
        # ImageNet mean/std (pi4.models.pi4.forward, not checkpoint buffers).
        "pi4.img_mean": mean,
        "pi4.img_std": std,
        "pi4.notes": "camera head outputs raw [t(3)|rot(9)]; the host does the "
                     "SVD orthogonalization (pi4.models.heads.camera). "
                     "SparseUNet submanifold conv weights are (out,3,3,3,in) "
                     "and stay F32; tracking weights (mdec/trk/mmask) included.",
    }

    if args.dry_run:
        for k, v in meta.items():
            print(f"  {k} = {v}")
        print(f"would write {len(mapped)} tensors to {args.output}")
        return

    out = GGUFWriter(args.output, "pi4")
    for k, v in meta.items():
        if isinstance(v, list):
            out.add_array(k, list(v))
        elif isinstance(v, int):
            out.add_uint32(k, v)
        else:
            out.add_string(k, str(v))
    out.add_uint32("general.file_type", FILE_TYPE[args.outtype])

    def coerce(t: torch.Tensor, name: str):
        t = t.detach().float()
        if args.outtype == "f16" and is_linear_weight(name) and t.ndim == 2:
            t = t.half()
        return t.cpu().contiguous().numpy()

    for i, (k, t) in enumerate(mapped.items()):
        # Block quantization groups along ggml's FASTEST axis ne0 = the
        # torch LAST dim (gguf-py reverses the shape on write). Skip when
        # ne0 is not block-aligned or the total element count is not a
        # multiple of the block size (K-quant super-blocks span rows).
        ne0 = t.shape[-1]
        nel = int(t.numel())
        if (ctypes_lib is not None and is_linear_weight(k) and t.ndim == 2
                and ne0 % QTYPES[args.outtype][1] == 0
                and nel % QTYPES[args.outtype][1] == 0):
            q, dtype = quantize_k(ctypes_lib, t.detach().float(), args.outtype)
            out.add_tensor(k, q, raw_dtype=dtype)
        else:
            out.add_tensor(k, coerce(t, k))
        if (i + 1) % 300 == 0:
            print(f"  {i + 1}/{len(mapped)}")

    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()
    size = Path(args.output).stat().st_size / 1e9
    print(f"wrote {args.output} ({size:.2f} GB, {len(mapped)} tensors)")


if __name__ == "__main__":
    main()
