#!/bin/bash
# usage: stage2.sh <cli> [n] ; prints inference p50 + refiner/glue breakdown (p50 rows)
cli=$1; n=${2:-10}
for r in $(seq 1 $n); do
  $cli --model models/gguf/pi4-f16.gguf --bin /tmp/vggt_smoke/frames_512.bin --H 512 --W 512 --S 2 --out-prefix /tmp/s7/t/s2 --warmup 3 --repeats 10 --timing 2>&1 | grep '^{' | tail -1
done | python3 -c "
import sys,json
R=[json.loads(l)['timing_ms'] for l in sys.stdin if l.startswith('{')]
keys=['inference_p50','stage1_p50','stage2_point_head','stage3_refiner','refiner_host_idx','refiner_idx_slots','refiner_idx_fill','refiner_get']
for k in keys: print('  %-18s %s  med %.1f'%(k,' '.join('%.1f'%r.get(k,0) for r in R), sorted(r.get(k,0) for r in R)[len(R)//2]))
"
