#!/bin/bash
# usage: md5track.sh <tag> <backend> <tier>   (env: extra CLI flags via EXTRA)
# md5 over all output files of one --tracking run (warmup 1 / repeats 2,
# same protocol as the former md5all.sh -> e13127e3 baseline).
cd /home/asher/develop/code/dl/map-anything-ggml/cpp_ggml
tag=$1; b=$2; tier=$3; extra=${EXTRA:-}; et=${extra// /_}
p=/tmp/p5/lev24/track_${tag}_${tier}_${et}
rm -f $p.*
build-$b/bin/vggt-cli --model models/gguf/pi4-$tier.gguf --bin /tmp/vggt_smoke/frames_512.bin \
   --H 512 --W 512 --S 2 --out-prefix $p --warmup 1 --repeats 2 --timing --tracking $extra 2>$p.err >/dev/null
ls $p.* | grep -v '\.err$\|meta\.json$' | sort | xargs md5sum | awk '{print $1}' | md5sum | cut -c1-32
