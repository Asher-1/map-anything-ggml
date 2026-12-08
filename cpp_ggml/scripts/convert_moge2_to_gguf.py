#!/usr/bin/env python3
"""Convert the MoGe-2 checkpoint (Ruicheng/moge-2-vitl, model.pt) to GGUF for
the mapggml C++ runtime.

MoGe-2 = "MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp
Details" (Wang et al., 2025). Single-view model: DINOv2 ViT-L/14 encoder ->
ConvStack neck (5-level pyramid, uv-concatenated) -> points / mask ConvStack
heads + an MLP scale head on the cls token. The camera intrinsics are NOT a
network output: the host recovers focal/shift from the point map with a
Levenberg-Marquardt solve (moge/utils/geometry_numpy.py), then reprojects.

Key mapping (torch -> mapggml GGUF):
  encoder.backbone.*           -> bb.*        (DINOv2 ViT-L/14: no rope, no
                                             qk-norm, LayerScale, LN eps 1e-6;
                                             fused attn.qkv is split to q/k/v)
  encoder.output_projections.N -> encproj.N   (1x1 conv 1024 -> dim_out, the
                                             taps are SUMMED, not stacked)
  neck.*                      -> neck.*     (ConvStack: input_blocks 1x1,
                                             res_blocks, resamplers,
                                             output_blocks)
  points_head.*               -> phead.*
  mask_head.*                 -> mhead.*
  scale_head.*                -> shead.*    (MLP on the last tap's cls token)
  normal_head.*               -> nhead.*    (absent in moge-2-vitl)

Dropped (counted): encoder.image_mean / encoder.image_std (written into the
metadata instead) and encoder.backbone.mask_token (MAE training only).

Coercion (omega rule): 2-D Linear weights follow the outtype; every other
tensor (conv kernels incl. ConvTranspose2d, GroupNorm/LayerNorm params,
cls_token / pos_embed) stays f32 -- matching convert_pi4_to_gguf.py.
Conv2d/ConvTranspose2d kernels are copied verbatim: torch (out,in,kh,kw) and
(in,out,kh,kw) C-order ARE the ggml ne{kw,kh,in,out} / ne{kw,kh,out,in}
layouts the existing conv_transpose_2d_p0 call sites already gate against.

Every structural constant of model_config is written into the metadata, so
the C++ builder never hard-codes one:
  moge2.intermediate_layers   [5,11,17,23]   taps into the 24 encoder blocks
  moge2.dim_out               1024           encoder projection width
  moge2.<stack>.dim_in/dim_out/dim_res_blocks/num_res_blocks/resamplers
  moge2.<stack>.in_norm/hidden_norm        (0 none, 1 layer_norm=GN(1,C),
                                            2 group_norm=GN(C//32,C),
                                            3 instance_norm)
  moge2.remap_output          "exp"          (linear|sinh|exp|sinh_exp)
  moge2.num_tokens_range      [1200,3600]
  moge2.scale_head.dims       [1024,1024,1024,1]

Resampler enum: 0 conv_transpose, 1 bilinear, 2 nearest, 3 pixel_shuffle,
4 pixel_unshuffle, 5 avg_pool, 6 max_pool. The vitl checkpoint uses
conv_transpose x3 + bilinear x1 and in_norm/hidden_norm = none (the
ResidualConvBlocks therefore carry ONLY layers.2 / layers.5 convs and an
Identity skip).

Usage:
  python3 scripts/convert_moge2_to_gguf.py \
      models/pytorch/moge2/model.pt models/gguf/moge2-f16.gguf --outtype f16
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

QTYPES = {
    "q8_0": (GGMLQuantizationType.Q8_0, 32, 34),
    "q6_K": (GGMLQuantizationType.Q6_K, 256, 210),
    "q5_K": (GGMLQuantizationType.Q5_K, 256, 176),
}

FILE_TYPE = {
    "f32": 0, "f16": 1, "q8_0": 8, "q6_K": 15, "q5_K": 13,
}

RESAMPLER_ENUM = {
    "conv_transpose": 0, "bilinear": 1, "nearest": 2, "pixel_shuffle": 3,
    "pixel_unshuffle": 4, "avg_pool": 5, "max_pool": 6,
}
NORM_ENUM = {"none": 0, "layer_norm": 1, "group_norm": 2, "instance_norm": 3}

# 2-D Linear weights get quantized; everything else (conv kernels, norms,
# tokens, pos_embed) stays at the outtype float. The DINOv2 attention ships a
# FUSED qkv, which is split below -- the q/k/v patterns therefore list the
# POST-SPLIT names (a missing entry silently leaves the attention in f32;
# symptom: identical f16 and f32 outputs).
_LINEAR_PAT = re.compile(
    r"(\.attn\.(q|k|v)|\.attn\.proj|\.mlp\.fc1|\.mlp\.fc2|"
    r"^shead\.\d+)\.weight$")


def is_linear_weight(key: str) -> bool:
    return bool(_LINEAR_PAT.search(key))


_PREFIX_MAP = [
    ("encoder.backbone.", "bb."),
    ("encoder.output_projections.", "encproj."),
    ("points_head.", "phead."),
    ("mask_head.", "mhead."),
    ("normal_head.", "nhead."),
    ("scale_head.", "shead."),
    ("neck.", "neck."),
]

# Explicitly dropped keys (counted in the dry-run / write summary).
_DROP = ("encoder.image_mean", "encoder.image_std",
         "encoder.backbone.mask_token")


def rename_key(k: str) -> str:
    for a, b in _PREFIX_MAP:
        if k.startswith(a):
            return b + k[len(a):]
    return k


def quantize_k(ctypes_lib, t, qt):
    """Quantize a torch (out,in) f32 matrix via ggml_quantize_chunk (ctypes).

    Same layout contract as the field-proven pi3x/mapanything/pi4 converters:
    torch rows = ggml rows (ne1), torch last dim = ggml ne0 = block axis, so
    the contiguous torch memory IS the ggml src layout; dst is reshaped
    (out, in//blck*tsize) and gguf-py reverses the shape on write. Do NOT
    transpose here.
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


def _stack_meta(mc: dict, name: str, out: dict) -> None:
    """Write one ConvStack's model_config into the metadata dict."""
    cfg = mc.get(name)
    if cfg is None:
        return
    p = f"moge2.{name}"
    n_lvl = len(cfg["dim_res_blocks"])

    def _per_level(v):
        # ConvStack accepts a scalar (itertools.repeat) or a per-level list,
        # and None for "Identity at every level" (neck.dim_out is null).
        if v is None:
            return [None] * n_lvl
        if isinstance(v, (list, tuple)):
            return list(v)
        return [v] * n_lvl

    out[f"{p}.dim_in"] = [int(v) for v in _per_level(cfg["dim_in"])]
    # null -> -1 (Identity: no weights, the builder skips the conv)
    out[f"{p}.dim_out"] = [-1 if v is None else int(v)
                           for v in _per_level(cfg["dim_out"])]
    out[f"{p}.dim_res_blocks"] = [int(v) for v in cfg["dim_res_blocks"]]
    nrb = cfg["num_res_blocks"]
    nrb = nrb if isinstance(nrb, list) else [int(nrb)] * n_lvl
    out[f"{p}.num_res_blocks"] = [int(v) for v in nrb]
    res = cfg["resamplers"]
    res = res if isinstance(res, list) else [res] * (n_lvl - 1)
    out[f"{p}.resamplers"] = [RESAMPLER_ENUM[r] for r in res]
    out[f"{p}.in_norm"] = NORM_ENUM[cfg["res_block_in_norm"]]
    out[f"{p}.hidden_norm"] = NORM_ENUM[cfg["res_block_hidden_norm"]]
    out[f"{p}.dim_times_res_block_hidden"] = int(
        cfg.get("dim_times_res_block_hidden", 1))
    out[f"{p}.activation"] = cfg.get("activation", "relu")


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
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    assert isinstance(ck, dict) and "model" in ck and "model_config" in ck, \
        "unexpected checkpoint format (expected {'model', 'model_config'})"
    sd, mc = ck["model"], ck["model_config"]

    mapped, dropped = {}, []
    for k, t in sd.items():
        if k in _DROP:
            dropped.append(k)
            continue
        nk = rename_key(k)
        # "neck." maps onto itself, so the guard checks the PREFIX SET, not a
        # name change: an unknown prefix must fail loudly, never be written
        # under its raw torch name.
        assert any(k.startswith(p) for p, _ in _PREFIX_MAP), \
            f"unmapped key: {k}"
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
        mapped[nk] = t

    # Sanity: the Resampler's ConvTranspose2d ships a real 2x2 kernel. The
    # constructor broadcasts weight[:, :, :1, :1] over all four taps, but
    # training updates them afterwards, so the CHECKPOINT is NOT broadcast --
    # the nearest-upsample + 1x1-conv shortcut must NOT be used. The builder
    # runs ggml_conv_transpose_2d_p0 on the verbatim (in,out,2,2) kernel, the
    # same call the vggt DPT resize_layers already gate against.
    n_ct = 0
    for k, t in mapped.items():
        if re.search(r"\.resamplers\.\d+\.0\.weight$", k):
            n_ct += 1
            assert t.shape[2:] == (2, 2), (k, tuple(t.shape))
            broadcast = torch.equal(t, t[:, :, :1, :1].expand_as(t))
            if broadcast:
                print(f"  note: {k} is still broadcast (untrained resampler)")
    print(f"tensors: {len(mapped)} mapped, {len(dropped)} dropped "
          f"({', '.join(dropped)}); {n_ct} ConvTranspose2d kernels (2x2, "
          f"verbatim)")

    enc = mc["encoder"]
    meta = {
        # general.architecture is written by GGUFWriter(path, "moge2") itself;
        # adding it here would duplicate the key.
        "general.name": "moge2",
        "moge2.dtype": args.outtype,
        "moge2.patch_size": 14,
        "moge2.embed_dim": int(sd["encoder.backbone.cls_token"].shape[-1]),
        "moge2.num_heads": 16,
        "moge2.enc_depth": len({k.split(".")[2] for k in mapped
                                if k.startswith("bb.blocks.")}),
        # taps into the encoder blocks; each tap passes bb.norm
        # (DINOv2 get_intermediate_layers(norm=True)) and drops the registers
        "moge2.intermediate_layers": [int(v) for v in enc["intermediate_layers"]],
        "moge2.dim_out": int(enc["dim_out"]),
        "moge2.scale_head.dims": [int(v) for v in mc["scale_head"]["dims"]],
        "moge2.remap_output": mc["remap_output"],
        "moge2.num_tokens_range": [int(v) for v in mc["num_tokens_range"]],
        "moge2.has_normal_head": "normal_head" in mc,
        "moge2.img_mean": [float(v) for v in sd["encoder.image_mean"].flatten()],
        "moge2.img_std": [float(v) for v in sd["encoder.image_std"].flatten()],
        "moge2.notes": "monocular: points/mask come from the ConvStack heads, "
                       "the cls-token MLP head gives exp(metric_scale); focal "
                       "and z-shift are recovered HOST-side (LM over a 64x64 "
                       "nearest-downsampled point map, scipy least_squares "
                       "x0=0 ftol=1e-3 method='lm'), then the point map is "
                       "reprojected from depth + intrinsics (force_projection).",
    }
    for stack in ("neck", "points_head", "mask_head", "normal_head"):
        _stack_meta(mc, stack, meta)

    if args.dry_run:
        for k, v in meta.items():
            print(f"  {k} = {v}")
        print("  --- mapped tensors ---")
        for k in sorted(mapped):
            print(f"  {k:52s} {tuple(mapped[k].shape)}"
                  f"{'  [quant]' if is_linear_weight(k) and mapped[k].ndim == 2 else ''}")
        print(f"would write {len(mapped)} tensors to {args.output}")
        return

    out = GGUFWriter(args.output, "moge2")
    for k, v in meta.items():
        if isinstance(v, list):
            out.add_array(k, list(v))
        elif isinstance(v, bool):
            out.add_bool(k, v)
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
        # Block quantization groups along ggml's FASTEST axis ne0 = the torch
        # LAST dim (gguf-py reverses the shape on write). Skip when ne0 is not
        # block-aligned or the total element count is not a multiple of the
        # block size (K-quant super-blocks span rows).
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

    # type distribution check (AGENTS.md §2 step 3)
    from gguf import GGUFReader
    r = GGUFReader(args.output)
    dist = {}
    for t in r.tensors:
        dist[str(t.tensor_type)] = dist.get(str(t.tensor_type), 0) + 1
    print("type distribution:", ", ".join(f"{k}={v}" for k, v in sorted(dist.items())))


if __name__ == "__main__":
    main()
