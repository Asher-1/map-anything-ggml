#!/bin/bash
# usage: md5run.sh <tag> <backend> <tier> [run|md5]
# run  : one inference -> /tmp/s10/<tag>_<tier>.{json,*.bin}   + md5 list
# md5  : only md5 of existing outputs
cd /home/asher/develop/code/dl/map-anything-ggml/cpp_ggml
tag=$1; b=$2; tier=$3; mode=${4:-run}
extra=${EXTRA:-}; extra=${EXTRA:-}; et=${extra// /_}; p=/tmp/s10/out_${tag}_${tier}_${et}
if [ "$mode" = run ]; then
  build-$b/bin/vggt-cli --model models/gguf/pi4-$tier.gguf --bin /tmp/vggt_smoke/frames_512.bin \
     --H 512 --W 512 --S 2 --out-prefix $p --warmup 3 --repeats 10 --timing $extra 2>$p.err | grep '^{' | tail -1 > $p.json
fi
for e in pose pose_raw scale depth local_points conf points; do
  [ -f $p.$e.bin ] && echo "$(md5sum < $p.$e.bin | cut -c1-32) $e"
done | md5sum | cut -c1-32
