#!/usr/bin/env bash
# same-load A/B for the phead GN/pad f16 island (builder change + ggml
# patch 0008 Vulkan GN f16; CUDA GN f16 = patch 0005).
# BOTH arms run --f16-act (encoder island on): ctrl = phead island
# disabled (P8-PROBE build), new = current. Isolates the phead delta.
set -uo pipefail
cd /home/asher/develop/code/dl/map-anything-ggml/cpp_ggml
mkdir -p /tmp/ab_p0008
for r in 1 2 3; do
  for be in cuda vulkan; do
    for v in ctrl new; do
      CLI=build-$be/bin/vggt-cli
      [ $v = ctrl ] && CLI=/tmp/vggt-cli-ctrl-p0008-$be
      B=$(echo $be | tr a-z A-Z); [ $be = vulkan ] && B=Vulkan
      python3 benchmarks/bench_latency.py --cli "$CLI" \
        --models-dir models/gguf --model pi4 --quants f16 \
        --frames /tmp/vggt_smoke/frames_512.bin \
        --H 512 --W 512 --S 2 --repeats 7 --warmup 2 --f16-act \
        --out /tmp/ab_p0008 > /dev/null 2>&1
      mv /tmp/ab_p0008/latency_pi4_512x512x2_f16act_${B}0.json \
         /tmp/ab_p0008/${B}0_${v}_r$r.json
      echo "round $r $be $v done"
    done
  done
done
for be in cuda vulkan; do
  for v in ctrl new; do
    CLI=build-$be/bin/vggt-cli
    [ $v = ctrl ] && CLI=/tmp/vggt-cli-ctrl-p0008-$be
    B=$(echo $be | tr a-z A-Z); [ $be = vulkan ] && B=Vulkan
    python3 benchmarks/bench_latency.py --cli "$CLI" \
      --models-dir models/gguf --model pi4 --quants f16 \
      --frames /tmp/vggt_smoke/frames_512.bin \
      --H 512 --W 512 --S 2 --repeats 7 --warmup 2 --f16-act --tracking \
      --out /tmp/ab_p0008 > /dev/null 2>&1
    mv /tmp/ab_p0008/latency_pi4_512x512x2_tracking_f16act_${B}0.json \
       /tmp/ab_p0008/trk_${B}0_${v}.json
    echo "tracking $be $v done"
  done
done
echo AB-DONE