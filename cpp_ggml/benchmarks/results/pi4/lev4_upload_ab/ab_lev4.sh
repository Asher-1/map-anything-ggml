#!/usr/bin/env bash
# same-load A/B for the CUDA batched-async refiner upload (lev4).
# SAME binary both arms; MAPGGML_SYNC_UPLOAD=1 restores the legacy
# per-tensor_set sync path (ctrl), unset = batched async + one tail sync
# + full source pinning (new). Geometry default path + tracking.
set -uo pipefail
cd /home/asher/develop/code/dl/map-anything-ggml/cpp_ggml
mkdir -p /tmp/ab_lev4
for r in 1 2 3; do
  for v in ctrl new; do
    ENVV=""; [ $v = ctrl ] && ENVV="MAPGGML_SYNC_UPLOAD=1"
    env $ENVV python3 benchmarks/bench_latency.py --cli build-cuda/bin/vggt-cli \
      --models-dir models/gguf --model pi4 --quants f16 \
      --frames /tmp/vggt_smoke/frames_512.bin \
      --H 512 --W 512 --S 2 --repeats 7 --warmup 2 \
      --out /tmp/ab_lev4 > /dev/null 2>&1
    mv /tmp/ab_lev4/latency_pi4_512x512x2_CUDA0.json \
       /tmp/ab_lev4/CUDA0_${v}_r$r.json
    echo "round $r $v done"
  done
done
for v in ctrl new; do
  ENVV=""; [ $v = ctrl ] && ENVV="MAPGGML_SYNC_UPLOAD=1"
  env $ENVV python3 benchmarks/bench_latency.py --cli build-cuda/bin/vggt-cli \
    --models-dir models/gguf --model pi4 --quants f16 \
    --frames /tmp/vggt_smoke/frames_512.bin \
    --H 512 --W 512 --S 2 --repeats 7 --warmup 2 --tracking \
    --out /tmp/ab_lev4 > /dev/null 2>&1
  mv /tmp/ab_lev4/latency_pi4_512x512x2_tracking_CUDA0.json \
     /tmp/ab_lev4/trk_CUDA0_${v}.json
  echo "tracking $v done"
done
echo AB-DONE