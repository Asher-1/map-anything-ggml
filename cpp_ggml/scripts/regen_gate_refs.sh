#!/usr/bin/env bash
# Regenerate the gate-matrix torch reference caches wiped by /tmp cleanup
# (p9b full-fleet regression, 2026-11-23). CPU system torch (2.13.0+cpu) —
# the spy scripts auto-fall back to CPU; the launcher gate has historically
# passed with CPU-generated refs. Frames MUST match e2e_gate_matrix.sh:
# N-view families /tmp/frames518.bin, dust3r/omega /tmp/frames512.bin,
# moge2 /tmp/frames518_s1.bin (view 0 of /tmp/frames518.bin — derived here
# exactly the way the matrix derives it).
# mapanything additionally needs the dinov2 hub REPO cached at
# ~/.cache/torch/hub/facebookresearch_dinov2_main (git clone --depth 1
# https://github.com/facebookresearch/dinov2; the spy forces
# pretrained=False — the HF checkpoint carries every encoder weight).
set -uo pipefail
cd "$(dirname "$0")/.."
# repo ROOT on the path (mapanything package lives there; launcher uses ".")
export PYTHONPATH="$(dirname "$PWD")${MAPGGML_PYTHONPATH:+:$MAPGGML_PYTHONPATH}"
log() { echo "== $* =="; }

log pi3
python3 scripts/spy_torch_pi3.py /tmp/frames518.bin 518 518 2 /tmp/pi3_spy2 \
  > /tmp/regen_pi3.log 2>&1 && echo PI3_OK || echo PI3_FAIL

log mapanything
python3 scripts/spy_torch_mapanything.py /tmp/frames518.bin 518 518 2 /tmp/ma_spy \
  > /tmp/regen_ma.log 2>&1 && echo MA_OK || echo MA_FAIL

log vggt1b
python3 scripts/dump_torch_vggt.py /tmp/frames518.bin 518 518 2 /tmp/vggt1b_torch \
  > /tmp/regen_vggt.log 2>&1 && echo VGGT_OK || echo VGGT_FAIL

log dust3r
python3 scripts/spy_torch_dust3r.py /tmp/frames512.bin 512 512 2 /tmp/mapggml/ref/dust3r \
  > /tmp/regen_dust3r.log 2>&1 && echo DUST3R_OK || echo DUST3R_FAIL

log omega
python3 scripts/dump_torch_stages.py models/pytorch/vggt-omega/vggt_omega_1b_512.pt \
  /tmp/frames512.bin 512 512 2 /tmp/vggt_stages_512 \
  > /tmp/regen_omega.log 2>&1 && echo OMEGA_OK || echo OMEGA_FAIL

log moge2
python3 -c '
import numpy as np
r = 518; n = 3 * r * r
a = np.fromfile("/tmp/frames518.bin", dtype=np.float32)
assert a.size == 2 * n, a.size
a[:n].tofile("/tmp/frames518_s1.bin")
' && python3 scripts/spy_torch_moge2.py /tmp/frames518_s1.bin 518 518 1 \
  /tmp/mapggml/ref/moge2 > /tmp/regen_moge2.log 2>&1 \
  && echo MOGE2_OK || echo MOGE2_FAIL
echo REGEN_DONE