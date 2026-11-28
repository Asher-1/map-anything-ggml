#!/bin/bash
# usage: stage.sh <cli> <tag> [env assignments...] ; prints stage p50s averaged over N runs
cli=$1; tag=$2; n=${3:-4}; shift 3
for r in $(seq 1 $n); do
  env "$@" $cli --model models/gguf/pi4-f16.gguf --bin /tmp/vggt_smoke/frames_512.bin --H 512 --W 512 --S 2 --out-prefix /tmp/s7/t/st_$tag --warmup 3 --repeats 10 --timing 2>&1 | grep '^{' | tail -1
done | python3 -c "
import sys,json
R=[json.loads(l)['timing_ms'] for l in sys.stdin if l.startswith('{')]
keys=['inference_p50','stage1_p50','stage2_point_head','stage3_refiner']
for k in keys: print('  %-18s %s  mean %.1f'%(k,' '.join('%.1f'%r[k] for r in R), sum(r[k] for r in R)/len(R)))
"
