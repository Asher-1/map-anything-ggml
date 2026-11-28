#!/bin/bash
# usage: md5run.sh <tag>   (env vars pass through) -> md5 of geo(teaser 512) + tracking(kart 512) outputs for both backends
tag=$1
for b in cuda vulkan; do
  build-$b/bin/vggt-cli --model models/gguf/pi4-f16.gguf --bin /tmp/frames512.bin --H 512 --W 512 --S 2 --tracking --out-prefix /tmp/s7/base/${tag}_${b}_trk >/dev/null 2>&1
  build-$b/bin/vggt-cli --model models/gguf/pi4-f16.gguf --bin /tmp/vggt_smoke/frames_512.bin --H 512 --W 512 --S 2 --out-prefix /tmp/s7/base/${tag}_${b}_geo >/dev/null 2>&1
done
(cd /tmp/s7/base && for f in ${tag}_cuda_trk ${tag}_vulkan_trk; do for s in local_points conf pose pose_raw tracks_3d tracks_2d vis dynamic_mask; do [ -f $f.$s.bin ] && md5sum $f.$s.bin; done; done; for f in ${tag}_cuda_geo ${tag}_vulkan_geo; do for s in local_points conf pose pose_raw scale; do [ -f $f.$s.bin ] && md5sum $f.$s.bin; done; done) | awk '{print $2, $1}' | sed "s/${tag}_//"
