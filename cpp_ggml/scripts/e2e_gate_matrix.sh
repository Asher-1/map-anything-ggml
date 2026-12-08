#!/usr/bin/env bash
# (arch x quant x backend) parity gate matrix against fixed torch f32 refs.
#
# Usage:
#   scripts/e2e_gate_matrix.sh                # full matrix
#   scripts/e2e_gate_matrix.sh pi3 f16 q8_0   # arch/quant filter
#   MAPGGML_F16ACT=1 scripts/e2e_gate_matrix.sh pi4 "f16 q8_0"
#     -> pi4 --f16-act encoder-island tier: CUDA+Vulkan (the island is a
#        no-op on CPU), cmp uses the f16act-calibrated thresholds
set -uo pipefail
cd "$(dirname "$0")/.."
export MAPGGML_F16ACT=${MAPGGML_F16ACT:-0}

S=2   # default view count; every supported family gates at S=2 (dust3r is
     # pair-wise). Monocular arches override it through VIEWS below.
OUT=/tmp/gate_matrix/out
mkdir -p /tmp/gate_matrix

declare -A GGUF=(
  [vggt_omega_q6_K]=models/gguf/vggt-omega-1b-512-q6_K.gguf
  [vggt_omega_f16]=models/gguf/vggt-omega-1b-512-f16.gguf
  [vggt_omega_q8_0]=models/gguf/vggt-omega-1b-512-q8_0.gguf
  [pi3_f16]=models/gguf/pi3-f16.gguf
  [pi3_q8_0]=models/gguf/pi3-q8_0.gguf
  [pi3_q5_K]=models/gguf/pi3-q5_K.gguf
  [pi3x_f16]=models/gguf/pi3x-f16.gguf
  [pi3x_q8_0]=models/gguf/pi3x-q8_0.gguf
  [pi3x_q6_K]=models/gguf/pi3x-q6_K.gguf
  [mapanything_f16]=models/gguf/mapanything-f16.gguf
  [mapanything_q8_0]=models/gguf/mapanything-q8_0.gguf
  [mapanything_q5_K]=models/gguf/mapanything-q5_K.gguf
  [vggt_f16]=models/gguf/vggt-1b-f16.gguf
  [vggt_q8_0]=models/gguf/vggt-1b-q8_0.gguf
  [dust3r_f16]=models/gguf/dust3r-f16.gguf
  [dust3r_q8_0]=models/gguf/dust3r-q8_0.gguf
  [dust3r_q6_K]=models/gguf/dust3r-q6_K.gguf
  [pi4_f16]=models/gguf/pi4-f16.gguf
  [pi4_q8_0]=models/gguf/pi4-q8_0.gguf
  [moge2_f16]=models/gguf/moge2-f16.gguf
  [moge2_q8_0]=models/gguf/moge2-q8_0.gguf
  # Retired tiers (local + HF removed, NOT gate-covered):
  #   pi4_q6_K       metric-scale rel 0.12, pose_raw med 0.086 (5-13x floor);
  #                   re-gated 2026-11-28 on the kart frames: 0/3
  #   pi4_q5_K       never shipped: 0/3 on the same frames 2026-11-28 (local_points
  #                   med_rel 0.126-0.153 vs thr 0.047, tracking 5/5 FAIL;
  #                   results/pi4/gate_matrix_pi4_k_tiers_2026-11-28.log)
  #   mapanything_q6_K no headline best on the 11-27 bench; q5_K measured
  #                   2026-11-28 as its replacement
  #   vggt_q5_K      best pointmap/ATE but worst depth/AUC@5/rotation
  #   the f32 GGUFs  retired 2026-11-28 (incl. pi4's: a dev probe only,
  #                   regenerate with convert_pi4_to_gguf.py --outtype f32)
  # Re-adding a GGUF here needs its file back + a cmp_gate_matrix.py tier.
)
# dust3r runs at 512x512 (patch 16, pair-wise); pi4 at 512 (patch 16, +1
# base rope is resolution-agnostic); the N-view families at 518 (patch 14).
# The cmp refs default to each arch's historical cache path.
declare -A RES=([dust3r]=512 [vggt_omega]=512 [pi4]=512 [moge2]=518)
# per-arch view count. MoGe-2 is MONOCULAR: its builder hard-fails S != 1,
# so the matrix derives a deterministic S=1 frame file (first view of the
# S=2 matrix frames) instead of running the global S.
declare -A VIEWS=([moge2]=1)
# derive the S=1 frame file from the S=2 matrix frames (view 0, byte-identical
# prefix) so the moge2 ref and the moge2 run always see the same pixels.
derive_s1() {
  python3 -c '
import sys, numpy as np
r = int(sys.argv[1]); n = 3 * r * r
a = np.fromfile(f"/tmp/frames{r}.bin", dtype=np.float32)
assert a.size == 2 * n, f"expected S=2 frames, got {a.size / n} views"
a[:n].tofile(f"/tmp/frames{r}_s1.bin")
' "$1"
}
# per-arch torch-ref override: the reference dump must come from the SAME
# frames the matrix runs — pi4's matrix frames are the kart.mp4 extract
# (/tmp/frames512.bin), NOT the launcher's teaser frames (cmp defaults to
# /tmp/mapggml/ref/pi4 which holds the launcher's teaser-frame ref).
# pi4_kart_trk = the bf16-autocast spy WITH tracking (geometry dumps are
# ref-vs-ref identical to pi4_kart within med 1e-4; it adds tracks_2d/
# trk_visibility/trk_conf/dynamic_mask/tracks_3d for the p2s8 gate)
declare -A REFS=([pi4]=/tmp/mapggml/ref/pi4_kart_trk [moge2]=/tmp/mapggml/ref/moge2)
ARCHS=(${1:-vggt_omega pi3 pi3x mapanything vggt dust3r pi4 moge2})
# QUANTS is a filter: each arch runs the quants it still ships (q6_K =
# omega/pi3x/dust3r, q5_K = pi3/mapanything; f32 is no longer shipped by any
# arch — the f16 GGUF stages F32 weights and is the accuracy tier). The CPU
# backend stages the encoder's
# quantized weights as F32 (cpu_dequant_prefixes() in vggt_graph.cpp);
# MAPGGML_CPU_NATIVE_QUANT=1 would run the pre-2026-11-28 native path,
# whose floors exceed these thresholds — the script unsets it so a stale
# shell variable can never gate the wrong path.
QUANTS=(${2:-f16 q8_0 q6_K q5_K})
unset MAPGGML_CPU_NATIVE_QUANT
BUILDS=(build-cpu build-cuda build-vulkan)
# the f16-act island only engages on CUDA/Vulkan — gating CPU
# would silently re-test the default path under f16act thresholds
[[ "$MAPGGML_F16ACT" == "1" ]] && BUILDS=(build-cuda build-vulkan)

fails=0; total=0
for arch in "${ARCHS[@]}"; do
  for q in "${QUANTS[@]}"; do
    gguf="${GGUF[${arch}_${q}]-}"
    [[ -z "$gguf" || ! -f "$gguf" ]] && continue
    for build in "${BUILDS[@]}"; do
      [[ -x "$build/bin/vggt-cli" ]] || continue
      total=$((total + 1))
      echo "== $arch $q $build =="
      res="${RES[$arch]:-518}"
      s="${VIEWS[$arch]:-$S}"
      frames=/tmp/frames${res}.bin
      if [[ "$s" == "1" ]]; then
        frames=/tmp/frames${res}_s1.bin
        [[ -f "$frames" ]] || derive_s1 "$res"
      fi
      extra=(); [[ "$arch" == "pi4" ]] && extra+=(--tracking)
      [[ "$MAPGGML_F16ACT" == "1" && "$arch" == "pi4" ]] && extra+=(--f16-act)
      if ! "$build/bin/vggt-cli" --model "$gguf" --bin "$frames" \
           --H "$res" --W "$res" --S "$s" "${extra[@]}" \
           --out-prefix "$OUT" >/dev/null 2>&1; then
        echo "  CLI FAILED"
        fails=$((fails + 1)); continue
      fi
      if ! python3 scripts/cmp_gate_matrix.py "$arch" "$OUT" "$q" \
           "${REFS[$arch]:-}" "$s" "$res" "$res"; then
        fails=$((fails + 1))
      fi
    done
  done
done
echo "=================================="
echo "MATRIX: $((total - fails))/$total PASS, $fails FAIL"
exit $((fails > 0))
