#!/usr/bin/env bash
# same-load A/B for ggml patch 0007 (Vulkan fused submconv).
# ctrl = vk16-era builder (git-staged src/vggt_graph.cpp: im2col-f16 on
#        Vulkan levels 0/1, f16a CUDA-only) linked against the SAME
#        libggml-vulkan.so (0006/0007 are additive; ctrl never emits
#        CUSTOM nodes nor f16 NORM on Vulkan).
# new  = current builder (Vulkan fused submconv levels 0/1).
set -uo pipefail
cd /home/asher/develop/code/dl/map-anything-ggml/cpp_ggml
mkdir -p /tmp/ab_p0007
CTRL=/tmp/vggt-cli-ctrl-p0007
NEW=build-vulkan/bin/vggt-cli
for r in 1 2 3; do
  for v in ctrl new; do
    CLI=$CTRL; [ $v = new ] && CLI=$NEW
    python3 benchmarks/bench_latency.py --cli "$CLI" \
      --models-dir models/gguf --model pi4 --quants f16 \
      --frames /tmp/vggt_smoke/frames_512.bin \
      --H 512 --W 512 --S 2 --repeats 7 --warmup 2 \
      --out /tmp/ab_p0007 > /dev/null 2>&1
    mv /tmp/ab_p0007/latency_pi4_512x512x2_Vulkan0.json \
       /tmp/ab_p0007/${v}_r$r.json
    echo "round $r $v done"
  done
done
for v in ctrl new; do
  CLI=$CTRL; [ $v = new ] && CLI=$NEW
  python3 benchmarks/bench_latency.py --cli "$CLI" \
    --models-dir models/gguf --model pi4 --quants f16 \
    --frames /tmp/vggt_smoke/frames_512.bin \
    --H 512 --W 512 --S 2 --repeats 7 --warmup 2 --tracking \
    --out /tmp/ab_p0007 > /dev/null 2>&1
  mv /tmp/ab_p0007/latency_pi4_512x512x2_tracking_Vulkan0.json \
     /tmp/ab_p0007/trk_${v}.json
  echo "tracking $v done"
done
echo AB-DONE