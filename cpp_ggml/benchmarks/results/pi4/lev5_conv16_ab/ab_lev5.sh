#!/usr/bin/env bash
# lev5 A/B: phead conv3x3_rep F16 weight (MAPGGML_NO_CONV16 env toggle).
# Same binary, same load, alternating ctrl/new × 3 rounds × 2 backends.
# Loaded-day: GPU ~17% desktop (Xorg/gnome-shell/chrome).
set -uo pipefail
cd /home/asher/develop/code/dl/map-anything-ggml/cpp_ggml
OUT=/tmp/lev5_ab; mkdir -p "$OUT"
FRAMES=/tmp/vggt_smoke/frames_512.bin
GGUF=models/gguf/pi4-f16.gguf
REPEATS=7; WARMUP=2

run_one() {
  local build=$1 tag=$2 round=$3
  local env_prefix=""
  [[ "$tag" == "ctrl" ]] && env_prefix="MAPGGML_NO_CONV16=1"
  local pfx="$OUT/${build}_${tag}_r${round}"
  echo "  [$build $tag round$round]"
  env $env_prefix "$build/bin/vggt-cli" \
    --model "$GGUF" --bin "$FRAMES" --H 512 --W 512 --S 2 \
    --tracking --f16-act --timing --warmup $WARMUP --repeats $REPEATS \
    --out-prefix "$pfx" 2>"$OUT/${build}_${tag}_r${round}.stderr"
  # extract the timing JSON line
  grep -o '{"backend".*}' "$OUT/${build}_${tag}_r${round}.stderr" \
    > "$OUT/${build}_${tag}_r${round}.json" || true
}

for round in 1 2 3; do
  echo "=== round $round ==="
  for build in build-cuda build-vulkan; do
    run_one "$build" ctrl "$round"
    run_one "$build" new  "$round"
  done
done
echo "=== done ==="